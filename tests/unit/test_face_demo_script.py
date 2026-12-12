"""scripts/face_demo.py: valid JSON for a missing age, the slots actually used, and no output
over the input video."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch
import yaml

SCRIPT = Path(__file__).parents[2] / "scripts" / "face_demo.py"
_spec = importlib.util.spec_from_file_location("face_demo", SCRIPT)
assert _spec is not None and _spec.loader is not None
face_demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(face_demo)

DEMO_INPUTS = type(
    "Document", (), {"inputs": {"images": "image", "frames": "frame_index"}, "nodes": {}}
)()


def test_a_missing_age_is_json_null() -> None:
    assert face_demo.finite(23.456) == 23.5
    assert face_demo.finite(math.nan) is None and face_demo.finite(math.inf) is None
    assert json.loads(json.dumps({"age": face_demo.finite(math.nan)})) == {"age": None}


def test_the_log_records_the_slots_actually_used(tmp_path: Path) -> None:
    doc = json.loads(
        (SCRIPT.parents[1] / "examples" / "stacks" / "face_age_video.json").read_text()
    )
    stack = tmp_path / "stack.yaml"  # build() reads YAML stacks too
    stack.write_text(yaml.safe_dump(doc), encoding="utf-8")
    assert face_demo.effective_slots(str(stack), {"age": "file:///x"}) == {
        "detector": "tysirai/YuNet-FaceDet@v1",
        "age": "file:///x",
    }


def test_an_output_cannot_be_the_input_video(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    video.write_bytes(b"x")
    face_demo.check_outputs(str(video), [str(tmp_path / "log.jsonl"), None])
    face_demo.check_outputs("0", [str(video)])  # a camera
    with pytest.raises(SystemExit, match="input video"):
        face_demo.check_outputs(str(video), [str(tmp_path / "." / "clip.avi")])


def test_threshold_commands_reach_the_detector_and_bad_ones_are_ignored() -> None:
    class Stream:
        def __init__(self) -> None:
            self.calls: list[tuple] = []

        def set_param(self, node: str, name: str, value: float) -> None:
            self.calls.append((node, name, value))

    stream = Stream()
    face_demo.control(stream, "det/yunet", ["threshold 0.8\n", "threshold 2\n", "hello\n"])
    assert stream.calls == [("det/yunet", "score_threshold", 0.8)]


def test_pause_resume_and_gallery_commands() -> None:
    import threading

    class Stream:
        def set_param(self, node: str, name: str, value: float) -> None:
            raise AssertionError("no threshold command was given")

    paused, given = threading.Event(), []

    def gallery(folder: Path) -> int:
        if folder.name == "empty":
            raise SystemExit("no face found")
        if folder.name == "broken":
            raise RuntimeError("a damaged photo")
        given.append(folder.name)
        return 2

    lines = ["pause\n", "gallery lab\n", "gallery empty\n", "gallery broken\n",
             "gallery  my lab \n", "resume\n", "pause now\n"]  # fmt: skip
    face_demo.control(Stream(), "det", lines, paused, gallery)
    assert given == ["lab", "my lab"] and not paused.is_set()  # a failed gallery is ignored
    face_demo.control(Stream(), "det", ["pause\n"], paused, gallery)
    assert paused.is_set()


@pytest.mark.parametrize(
    ("node", "args"), [("embed", {"layers": 50}), ("align112", {"margin": 0.4})]
)
def test_a_gallery_needs_the_recognition_nodes_of_the_gallery_stack(
    tmp_path: Path, node: str, args: dict
) -> None:
    demo = SCRIPT.parents[1] / "examples" / "stacks" / "face_demo.json"
    face_demo.check_embed(face_demo.load_document(demo))
    doc = json.loads(demo.read_text())
    doc["nodes"][node]["args"] = {**doc["nodes"][node].get("args", {}), **args}
    other = tmp_path / "other.json"
    other.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(SystemExit, match=node):
        face_demo.check_embed(face_demo.load_document(other))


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
        face_demo.check_embed(face_demo.load_document(other))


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
    face_demo.check_detector(same, built, "faces")
    for running in (
        model({"faces__fake": ({"score": 0.6}, 1.0)}, "faces__fake:landmarks"),  # top level
        model({"faces__detect": ({"score": 0.9}, 1.0)}, "faces__detect:landmarks"),
        model({"faces__detect": ({"score": 0.6}, 2.0)}, "faces__detect:landmarks"),  # weights
    ):
        with pytest.raises(SystemExit, match="not the detector"):
            face_demo.check_detector(running, built, "faces")


def test_an_unreadable_photo_refuses_the_gallery(tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    (tmp_path / "ann").mkdir()
    (tmp_path / "ann" / "1.jpg").write_bytes(b"not an image")
    with pytest.raises(SystemExit, match="cannot read"):
        face_demo.load_gallery(lambda **_: {}, tmp_path, "cpu")


def test_the_gallery_detector_is_the_one_that_feeds_the_alignment() -> None:
    from types import SimpleNamespace

    def graph(landmarks: str) -> SimpleNamespace:
        return SimpleNamespace(nodes={"align112": SimpleNamespace(inputs={"landmarks": landmarks})})

    components = {"age": "tysirai/MiVOLO-v2-Age@v1", "faces": "file:///det"}
    found = face_demo.face_detector(graph("faces__detect:landmarks"), components)
    assert found == ("faces", "file:///det")
    with pytest.raises(SystemExit, match="detector"):
        face_demo.face_detector(graph("my_landmarks:landmarks"), components)
    # `a` (inner node b__x) and `a__b` (inner node x) both claim a__b__x
    nested = {"a": "file:///one", "a__b": "file:///two"}
    with pytest.raises(SystemExit, match="one published"):
        face_demo.face_detector(graph("a__b__x:landmarks"), nested)
    same = {"a": "file:///one", "a__b": "file:///one"}
    assert face_demo.face_detector(graph("a__b__x:landmarks"), same)[1] == "file:///one"


def test_a_gallery_needs_the_identity_outputs(tmp_path: Path) -> None:
    doc = json.loads((SCRIPT.parents[1] / "examples" / "stacks" / "face_demo.json").read_text())
    del doc["outputs"]["identity"]
    other = tmp_path / "other.json"
    other.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(SystemExit, match="identity"):
        face_demo.check_embed(face_demo.load_document(other))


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
        face_demo.check_embed(face_demo.load_document(other))


def test_the_frame_index_is_given_only_to_a_stack_that_reads_it() -> None:
    from types import SimpleNamespace

    from tysirai.data.readers.video import Frame

    frame = Frame(index=7, time=0.25, image=torch.zeros(3, 4, 4, dtype=torch.uint8))
    images_only = SimpleNamespace(document=SimpleNamespace(inputs={"images": "image"}))
    both = SimpleNamespace(document=SimpleNamespace(inputs={"images": "image", "frames": "x"}))
    assert set(face_demo.frame_inputs(images_only, frame, "cpu")) == {"images"}
    assert face_demo.frame_inputs(both, frame, "cpu")["frames"].tolist() == [7]


def test_the_frame_readers_that_run_share_one_executor(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    def node(*refs: str) -> SimpleNamespace:
        return SimpleNamespace(inputs={f"in{i}": ref for i, ref in enumerate(refs)})

    nodes = {
        "pre": node("images"),  # hypothetical stack: `pre` reads the frame, `prep` does not
        "prep": node("pre:x"),
        "det": node("images", "prep:x"),
        "filt": node("det:x"),  # between two readers: in the group
        "quality": node("det:x"),  # after the readers, read by none: its own executor
        "align": node("images", "filt:x"),
        "spare": node("images"),
    }
    order = ["pre", "prep", "det", "filt", "quality", "align"]  # `spare` feeds no output
    stack = SimpleNamespace(
        document=SimpleNamespace(inputs={"images": "image"}, nodes=nodes),
        executor=SimpleNamespace(order=order),
    )
    seen: dict = {}
    monkeypatch.setattr(face_demo, "StreamExecutor", lambda executor, **kw: seen.update(kw))
    face_demo.stream_executor(stack)
    assert seen["executors"] == {"frame": ["pre", "prep", "det", "filt", "align"]}
    assert set(seen["edges"]) == {"images"}
    stack.executor.order = ["quality"]  # no running node reads the frame: no group
    face_demo.stream_executor(stack)
    assert seen["executors"] is None


def test_an_identity_keeps_its_name_across_galleries() -> None:
    import torch

    class Node:
        def set_gallery(self, names: list[str], embeddings: torch.Tensor) -> None:
            self.names, self.embeddings = names, embeddings

    node, people = Node(), []
    face_demo.set_people(node, people, ["ann", "bob"], torch.tensor([[1.0, 0], [0, 1.0]]))
    face_demo.set_people(node, people, ["cid", "ann"], torch.tensor([[1.0, 1], [2.0, 0]]))
    assert people == node.names == ["ann", "bob", "cid"]  # index 1 is still bob
    assert torch.equal(node.embeddings, torch.tensor([[2.0, 0], [0, 0], [1.0, 1]]))


def test_min_quality_hides_the_age_of_poor_faces() -> None:
    assert face_demo.shown_age(31.24, 0.5, None) == 31.2
    assert face_demo.shown_age(31.24, 0.5, 0.3) == 31.2
    assert face_demo.shown_age(31.24, 0.2, 0.3) is None
    assert face_demo.shown_age(float("nan"), 0.9, 0.3) is None


def test_the_log_names_the_files_of_each_component() -> None:
    files = {"model.safetensors": "ab" * 32}
    stack = type("Stack", (), {})()
    stack.components = {"det": "org/det@v1", "age": "file:///local/age"}
    stack.component_provenance = {
        "det": {"name": "org/det@v1", "host": "hf", "revision": "r1", "files": files}
    }
    assert face_demo.provenance(stack) == {
        "models": {
            "det": {"model": "org/det@v1", "host": "hf", "revision": "r1", "files": files},
            "age": {"model": "file:///local/age"},  # a local folder: no published record
        }
    }


def test_the_detector_is_found_by_its_threshold() -> None:
    class Executor:
        def __init__(self) -> None:
            self.keys = {"align": "a", "det/yunet": "b"}

        def node(self, name: str) -> object:
            return type("N", (), {"score_threshold": 0.6} if name == "det/yunet" else {})()

    assert face_demo.detector_node(Executor()) == "det/yunet"


def test_the_two_outputs_cannot_be_one_file(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="twice"):
        face_demo.check_outputs("0", [str(tmp_path / "a.mp4"), str(tmp_path / "." / "a.mp4")])
    face_demo.check_outputs("0", [str(tmp_path / "a.jsonl"), str(tmp_path / "a.mp4"), None])


def test_the_writer_rate_is_the_rate_of_the_file(monkeypatch: pytest.MonkeyPatch) -> None:
    cv2 = pytest.importorskip("cv2")
    opened: list[str] = []

    class Capture:
        def __init__(self, source: str) -> None:
            opened.append(source)

        def get(self, prop: int) -> float:
            return {"a.mp4": 25.0}.get(opened[-1], 0.0)

        def release(self) -> None:
            opened.append("released")

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    assert face_demo.frame_rate("a.mp4") / 2 == 12.5
    assert face_demo.frame_rate("b.mp4") == 30.0  # the file gives no rate
    assert opened == ["a.mp4", "released", "b.mp4", "released"]
    assert face_demo.frame_rate(0) == 30.0 and len(opened) == 4  # a camera is not opened twice


def test_the_gallery_takes_the_largest_face_and_the_mean_per_person(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    import numpy as np
    import torch

    for person, photos in {"ann": ["1.png", "2.png"], "bob": ["1.png", "notes.txt"]}.items():
        (tmp_path / person).mkdir()
        for i, name in enumerate(photos):
            if name.endswith(".png"):
                cv2.imwrite(str(tmp_path / person / name), np.full((4, 4, 3), i, np.uint8))
            else:
                (tmp_path / person / name).write_text("not a photo")
    (tmp_path / "empty").mkdir()

    def stack(images: torch.Tensor) -> dict[str, torch.Tensor]:
        v = float(images[0, 0, 0, 0])  # the photo: 0 or 1
        boxes = torch.tensor([[0, 0, 1, 1], [0, 0, 3, 3.0]])  # the second face is larger
        return {"boxes": boxes, "embedding": torch.tensor([[9.0, 9.0], [v, 1.0]])}

    names, means = face_demo.load_gallery(stack, tmp_path, "cpu")
    assert names == ["ann", "bob"]
    assert torch.equal(means, torch.tensor([[0.5, 1.0], [0.0, 1.0]]))

    with pytest.raises(SystemExit, match="no face"):
        face_demo.load_gallery(stack, tmp_path / "empty", "cpu")


def test_a_late_output_keeps_its_time_but_not_its_image(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from tysirai.data.readers.video import Frame

    class Stream:  # every frame read before the first output, as in a stall
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def run_indexed(self, inputs):  # type: ignore[no-untyped-def]
            n = sum(1 for _ in inputs)
            yield from ((seq, {}) for seq in (0, n - 1))

    monkeypatch.setattr(face_demo, "StreamExecutor", Stream)
    monkeypatch.setattr(face_demo, "detector_node", lambda executor: "det")
    monkeypatch.setattr(face_demo, "control", lambda *args: None)
    frames = (Frame(i, i / 30, torch.zeros(3, 2, 2, dtype=torch.uint8)) for i in range(100))
    stack = type(
        "Stack", (), {"executor": type("E", (), {"order": []})(), "document": DEMO_INPUTS}
    )()
    (first, _), (last, _) = face_demo.streamed(stack, frames, "cpu")
    assert (first.index, first.time, first.image.numel()) == (0, 0.0, 0)
    assert last.index == 99 and last.image.numel() == 12


def test_frames_after_a_pause_keep_their_own_index(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    import torch

    from tysirai.data.readers.video import Frame

    class Stream:  # every input comes out, numbered from 0 as the stream executor does
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def run_indexed(self, inputs):  # type: ignore[no-untyped-def]
            yield from ((seq, {}) for seq, _ in enumerate(inputs))

    monkeypatch.setattr(face_demo, "StreamExecutor", Stream)
    monkeypatch.setattr(face_demo, "detector_node", lambda executor: "det")
    monkeypatch.setattr(face_demo, "control", lambda *args: None)
    paused = threading.Event()

    def frames():  # type: ignore[no-untyped-def]
        for i in range(8):
            paused.set() if i in (2, 3, 4) else paused.clear()  # pause during frames 2 to 4
            yield Frame(i, i / 30, torch.zeros(3, 2, 2, dtype=torch.uint8))

    stack = type(
        "Stack", (), {"executor": type("E", (), {"order": []})(), "document": DEMO_INPUTS}
    )()
    out = face_demo.streamed(stack, frames(), "cpu", paused=paused)
    assert [frame.index for frame, _ in out] == [0, 1, 5, 6, 7]


def test_a_label_at_the_edge_stays_inside_the_frame() -> None:
    pytest.importorskip("cv2")
    import torch

    image = torch.zeros(3, 120, 160, dtype=torch.uint8)
    row = {"track": 12, "age": None, "quality": 0.24, "identity": "p2", "box": [150, 0, 8, 8]}
    bgr = face_demo.draw(image, [row])
    assert bgr.shape == (120, 160, 3)
    green = (bgr[..., 1] == 200) & (bgr[..., 0] == 0)
    rows, cols = green.nonzero()
    assert rows.min() == 0 and cols.max() <= 159 and cols.min() < 100  # moved left, not cut
