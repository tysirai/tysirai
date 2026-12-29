"""scripts/face_demo.py and the face pack parts it runs: the pipeline it builds, the gallery
checks, the rows and labels of the demo."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).parents[2] / "scripts" / "face_demo.py"
_spec = importlib.util.spec_from_file_location("face_demo", SCRIPT)
assert _spec is not None and _spec.loader is not None
face_demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(face_demo)
from tysirai.core.schema import read_raw  # noqa: E402
from tysirai.core.schema.graph import load_document  # noqa: E402
from tysirai.packs.face import demo as pack  # noqa: E402  (the parts the script runs)
from tysirai.runtime.pipeline import provenance  # noqa: E402
from tysirai.runtime.sinks import annotate  # noqa: E402

EXAMPLE = SCRIPT.parents[1] / "examples" / "pipelines" / "face_demo_full.json"


def test_the_script_runs_the_example_pipeline_for_the_default_stack() -> None:
    built = face_demo.pipeline(
        read_raw(face_demo.STACK), "video.mp4", "faces.jsonl", "faces.mp4", 1, None
    )
    example = read_raw(EXAMPLE)
    example["nodes"]["video"]["args"]["every"] = 1
    assert built == example
    camera = face_demo.pipeline(read_raw(face_demo.STACK), "0", "faces.jsonl", every=2)
    assert camera["nodes"]["video"]["args"] == {"camera": 0, "every": 2}
    assert "annotated" not in camera["nodes"]  # no --video-out
    stack = read_raw(face_demo.STACK)
    stack["nodes"]["log"] = stack["nodes"].pop("quality")  # a stack node named like a sink
    stack["nodes"]["gallery"]["inputs"] = dict(stack["nodes"]["gallery"]["inputs"])
    stack["outputs"]["quality"] = "log:quality"
    stack["runtime"] = {"placement": {"age": "cpu"}}
    built = face_demo.pipeline(stack, "video.mp4", "faces.jsonl")
    assert built["nodes"]["log"]["type"] == "face.EDifFIQA@1"  # kept, not overwritten
    assert built["nodes"]["log_"]["type"] == "face.DemoLog@1"
    assert built["runtime"] == {"placement": {"age": "cpu"}}


def test_the_script_refuses_a_stack_with_sinks_and_other_commands(
    capsys: pytest.CaptureFixture[str],
) -> None:
    stack = read_raw(face_demo.STACK)
    stack["nodes"]["extra"] = {"type": "io.JSONL@1", "args": {"path": "x"}, "inputs": {}}
    with pytest.raises(SystemExit, match="source or sink nodes"):
        face_demo.check_stack(stack)
    lines = ["threshold 0.8\n", "set gallery.threshold 0.1\n", "pause\n"]
    assert list(face_demo.commands(lines)) == ["threshold 0.8\n", "pause\n"]
    assert "ignored 'set gallery.threshold 0.1'" in capsys.readouterr().err


def test_recognition_outputs_of_another_node_are_not_given_to_the_sinks() -> None:
    stack = read_raw(face_demo.STACK)
    stack["nodes"]["match"] = stack["nodes"].pop("gallery")
    for port in ("identity", "similarity", "gallery"):
        stack["outputs"][port] = f"match:{port}"
    doc = face_demo.pipeline(stack, "clip.mp4", "faces.jsonl", "out.mp4")
    for sink in ("log", "annotated"):
        assert not {"identity", "similarity", "gallery"} & set(doc["nodes"][sink]["inputs"])
    sink = pack.DemoLog.__new__(pack.DemoLog)
    sink.node = object()  # a node named `gallery` that is not a gallery: no names
    assert sink.names == []


def test_a_missing_age_is_json_null() -> None:
    assert pack.finite(23.456) == 23.5
    assert pack.finite(math.nan) is None and pack.finite(math.inf) is None
    assert json.loads(json.dumps({"age": pack.finite(math.nan)})) == {"age": None}


@pytest.mark.parametrize(
    ("node", "args"), [("embed", {"layers": 50}), ("align112", {"margin": 0.4})]
)
def test_a_gallery_needs_the_recognition_nodes_of_the_gallery_stack(
    tmp_path: Path, node: str, args: dict
) -> None:
    demo = SCRIPT.parents[1] / "examples" / "stacks" / "face_demo.json"
    pack.check_embed(load_document(demo))
    doc = json.loads(demo.read_text())
    doc["nodes"][node]["args"] = {**doc["nodes"][node].get("args", {}), **args}
    other = tmp_path / "other.json"
    other.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(SystemExit, match=node):
        pack.check_embed(load_document(other))


@pytest.mark.parametrize(
    ("node", "port", "source"),
    [
        ("embed", "faces", "align224:faces"),  # another alignment feeds the recognition
        ("every112", "faces", "align224:faces"),
        ("every112", "valid", "other:valid"),  # a detector input from another node
        ("align112", "images", "small"),
    ],
)
def test_a_gallery_needs_the_face_path_of_the_gallery_stack(
    tmp_path: Path, node: str, port: str, source: str
) -> None:
    doc = json.loads((SCRIPT.parents[1] / "examples" / "stacks" / "face_demo.json").read_text())
    doc["nodes"][node]["inputs"][port] = source
    other = tmp_path / "other.json"
    other.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(SystemExit, match=f"`{port}` of `{node}`"):
        pack.check_embed(load_document(other))


def test_the_gallery_detector_must_be_a_node_of_the_component() -> None:
    from types import SimpleNamespace

    def model(nodes: dict, landmarks: str = "") -> SimpleNamespace:
        spec = {k: SimpleNamespace(type="face.YuNet@1", args=a) for k, (a, _) in nodes.items()}
        if landmarks:
            spec["align112"] = SimpleNamespace(inputs={"landmarks": landmarks})
        layers = {k: torch.nn.Linear(2, 2) for k in nodes}
        for k, (_, w) in nodes.items():
            torch.nn.init.constant_(layers[k].weight, w)
            torch.nn.init.zeros_(layers[k].bias)
        executor = SimpleNamespace(node=lambda k: layers[k])
        return SimpleNamespace(document=SimpleNamespace(nodes=spec), executor=executor)

    built = model({"det__detect": ({"score": 0.6}, 1.0)})
    same = model({"faces__detect": ({"score": 0.6}, 1.0)}, "faces__detect:landmarks")
    pack.check_detector(same, built, "faces")
    for running in (
        model({"faces__fake": ({"score": 0.6}, 1.0)}, "faces__fake:landmarks"),  # top level
        model({"faces__detect": ({"score": 0.9}, 1.0)}, "faces__detect:landmarks"),
        model({"faces__detect": ({"score": 0.6}, 2.0)}, "faces__detect:landmarks"),  # weights
    ):
        with pytest.raises(SystemExit, match="not the detector"):
            pack.check_detector(running, built, "faces")


def test_an_unreadable_photo_refuses_the_gallery(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    (tmp_path / "ann").mkdir()
    (tmp_path / "ann" / "1.jpg").write_bytes(b"not an image")
    with pytest.raises(SystemExit, match="cannot read"):
        pack.load_gallery(lambda **_: {}, tmp_path, "cpu")


def test_the_gallery_detector_is_the_one_that_feeds_the_alignment() -> None:
    from types import SimpleNamespace

    def graph(landmarks: str) -> SimpleNamespace:
        return SimpleNamespace(nodes={"align112": SimpleNamespace(inputs={"landmarks": landmarks})})

    components = {"age": "tysirai/MiVOLO-v2-Age@v1", "faces": "file:///det"}
    found = pack.face_detector(graph("faces__detect:landmarks"), components)
    assert found == ("faces", "file:///det")
    with pytest.raises(SystemExit, match="detector"):
        pack.face_detector(graph("my_landmarks:landmarks"), components)
    # `a` (inner node b__x) and `a__b` (inner node x) both claim a__b__x
    nested = {"a": "file:///one", "a__b": "file:///two"}
    with pytest.raises(SystemExit, match="one published"):
        pack.face_detector(graph("a__b__x:landmarks"), nested)
    same = {"a": "file:///one", "a__b": "file:///one"}
    assert pack.face_detector(graph("a__b__x:landmarks"), same)[1] == "file:///one"


def test_a_gallery_needs_the_identity_outputs(tmp_path: Path) -> None:
    doc = json.loads((SCRIPT.parents[1] / "examples" / "stacks" / "face_demo.json").read_text())
    del doc["outputs"]["identity"]
    other = tmp_path / "other.json"
    other.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(SystemExit, match="identity"):
        pack.check_embed(load_document(other))


@pytest.mark.parametrize(
    "change",
    [
        {"outputs": {"gallery": "other:gallery"}},  # the number from another matcher
        {"nodes": {"gallery": {"type": "face.Gallery@1"}}},
        {"nodes": {"gallery": {"inputs": {"embedding": "other:embedding"}}}},
    ],
)
def test_a_gallery_needs_one_gallery_node_for_its_outputs(tmp_path: Path, change: dict) -> None:
    doc = json.loads((SCRIPT.parents[1] / "examples" / "stacks" / "face_demo.json").read_text())
    doc["outputs"].update(change.get("outputs", {}))
    for name, fields in change.get("nodes", {}).items():
        doc["nodes"][name].update(fields)
    other = tmp_path / "other.json"
    other.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(SystemExit, match="`gallery`"):
        pack.check_embed(load_document(other))


def test_an_identity_keeps_its_name_across_galleries() -> None:
    import torch

    class Node:
        def set_gallery(self, names: list[str], embeddings: torch.Tensor) -> None:
            self.names, self.embeddings = names, embeddings

    node, people = Node(), []
    pack.set_people(node, people, ["ann", "bob"], torch.tensor([[1.0, 0], [0, 1.0]]))
    pack.set_people(node, people, ["cid", "ann"], torch.tensor([[1.0, 1], [2.0, 0]]))
    assert people == node.names == ["ann", "bob", "cid"]  # index 1 is still bob
    assert torch.equal(node.embeddings, torch.tensor([[2.0, 0], [0, 0], [1.0, 1]]))


def test_min_quality_hides_the_age_of_poor_faces() -> None:
    assert pack.shown_age(31.24, 0.5, None) == 31.2
    assert pack.shown_age(31.24, 0.5, 0.3) == 31.2
    assert pack.shown_age(31.24, 0.2, 0.3) is None
    assert pack.shown_age(float("nan"), 0.9, 0.3) is None


def test_the_log_names_the_files_of_each_component() -> None:
    files = {"model.safetensors": "ab" * 32}
    stack = type("Stack", (), {})()
    stack.components = {"det": "org/det@v1", "age": "file:///local/age"}
    stack.component_provenance = {
        "det": {"name": "org/det@v1", "host": "hf", "revision": "r1", "files": files}
    }
    assert provenance(stack) == {
        "det": {"model": "org/det@v1", "host": "hf", "revision": "r1", "files": files},
        "age": {"model": "file:///local/age"},  # a local folder: no published record
    }


def test_the_detector_is_found_by_its_threshold() -> None:
    class Executor:
        def __init__(self) -> None:
            self.keys = {"align": "a", "det/yunet": "b"}

        def node(self, name: str) -> object:
            return type("N", (), {"score_threshold": 0.6} if name == "det/yunet" else {})()

    assert pack.detector_node(Executor()) == "det/yunet"


def test_the_gallery_takes_the_largest_face_and_the_mean_per_person(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    import numpy as np
    import torch

    for person, photos in {"anë": ["1.png", "2.png"], "bob": ["1.png", "notes.txt"]}.items():
        (tmp_path / person).mkdir()
        for i, name in enumerate(photos):
            if name.endswith(".png"):
                _, data = cv2.imencode(".png", np.full((4, 4, 3), i, np.uint8))
                (tmp_path / person / name).write_bytes(data.tobytes())
            else:
                (tmp_path / person / name).write_text("not a photo")
    (tmp_path / "empty").mkdir()

    def stack(images: torch.Tensor) -> dict[str, torch.Tensor]:
        v = float(images[0, 0, 0, 0])  # the photo: 0 or 1
        boxes = torch.tensor([[0, 0, 1, 1], [0, 0, 3, 3.0]])  # the second face is larger
        return {"boxes": boxes, "embedding": torch.tensor([[9.0, 9.0], [v, 1.0]])}

    names, means = pack.load_gallery(stack, tmp_path, "cpu")
    assert names == ["anë", "bob"]
    assert torch.equal(means, torch.tensor([[0.5, 1.0], [0.0, 1.0]]))
    (tmp_path / "bob" / "2.jpg").touch()
    with pytest.raises(SystemExit, match="cannot read this photo"):
        pack.load_gallery(stack, tmp_path, "cpu")

    with pytest.raises(SystemExit, match="no face"):
        pack.load_gallery(stack, tmp_path / "empty", "cpu")


def test_a_label_at_the_edge_stays_inside_the_frame() -> None:
    pytest.importorskip("cv2")
    import torch

    image = torch.zeros(3, 120, 160, dtype=torch.uint8)
    row = {"track": 12, "age": None, "quality": 0.24, "identity": "p2", "box": [150, 0, 8, 8]}
    bgr = annotate(image, [row["box"]], [pack.label(row)])
    assert bgr.shape == (120, 160, 3)
    green = (bgr[..., 1] == 200) & (bgr[..., 0] == 0)
    rows, cols = green.nonzero()
    assert rows.min() == 0 and cols.max() <= 159 and cols.min() < 100  # moved left, not cut


def test_a_saved_stack_with_every_face_at_version_1_keeps_its_gallery(tmp_path: Path) -> None:
    doc = json.loads((SCRIPT.parents[1] / "examples" / "stacks" / "face_demo.json").read_text())
    doc["nodes"]["every112"]["type"] = "face.EveryFace@1"
    old = tmp_path / "old.json"
    old.write_text(json.dumps(doc), encoding="utf-8")
    pack.check_embed(load_document(old))
