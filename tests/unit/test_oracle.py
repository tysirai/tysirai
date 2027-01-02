"""Oracle components (#207): a stack slot filled with `oracle:<output>=<field>` gives the true
values of the evaluation samples in place of the component, for error attribution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch

import tysirai.packs.age  # the age tags
import tysirai.packs.face  # noqa: F401  (the box tags)
from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.core.compose import compose, open_local
from tysirai.core.graph import GraphError
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.data.loaders import register_labels
from tysirai.eval.evaluator import EvaluationError, evaluate
from tysirai.eval.protocol import Protocol
from tysirai.hosts.integrity import sha256_file
from tysirai.nodes.oracle import Oracle, feed, select
from tysirai.runs.store import RunStore

pytest.importorskip("datasets")
pytest.importorskip("torchvision")
PIL = pytest.importorskip("PIL.Image")

_IMAGES = Tensor("B", 3, "H", "W", dtype="uint8")
_BOXES = Tensor("B", 4, semantic="det.boxes")


@register_node("oracletest.WholeImage@1")
class WholeImage(Node):
    """A poor detector: the box of the whole image."""

    inputs: ClassVar[dict[str, Port]] = {"images": _IMAGES}
    outputs: ClassVar[dict[str, Port]] = {"boxes": _BOXES}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        b, _, h, w = inputs["images"].shape
        return {"boxes": torch.tensor([[0.0, 0.0, w, h]] * b)}


@register_node("oracletest.BoxAge@1")
class BoxAge(Node):
    """Half the mean value of the pixels in the box (`x0, y0, x1, y1`)."""

    inputs: ClassVar[dict[str, Port]] = {"images": _IMAGES, "boxes": _BOXES}
    outputs: ClassVar[dict[str, Port]] = {"years": Tensor("B", semantic="age.real")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        years = []
        for image, box in zip(inputs["images"], inputs["boxes"].long(), strict=True):
            x0, y0, x1, y1 = box.tolist()
            years.append(image[:, y0:y1, x0:x1].float().mean() / 2)
        return {"years": torch.stack(years)}


def read_truth(root: Path, files: list[str]) -> dict[str, dict[str, Any]]:
    table = json.loads((root / "truth.json").read_text(encoding="utf-8"))
    return {rel: table[Path(rel).name] for rel in files if Path(rel).name in table}


register_labels("oracletest.truth", read_truth)

# file, size (w, h), gray value of the face square, its box (x0, y0, x1, y1); age = value / 2
IMAGES = [
    ("a.png", (12, 10), 40, [2, 3, 6, 7]),
    ("b.png", (8, 8), 100, [1, 1, 5, 4]),  # another size: a batch is split by shape
    ("c.png", (12, 10), 60, [5, 2, 11, 9]),
]


def stack(default: str) -> dict[str, Any]:
    return {
        "schema": "graph/1",
        "task": "toy/age",
        "inputs": {"images": "image"},
        "slots": {"detector": default},
        "nodes": {
            "det": {"type": "graph", "source": "${detector}", "inputs": {"images": "images"}},
            "age": {
                "type": "oracletest.BoxAge@1",
                "inputs": {"images": "images", "boxes": "det:face:boxes"},
            },
        },
        "outputs": {"age:years": "age:years"},
    }


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "data" / "Boxes"
    (copy / "test").mkdir(parents=True)
    truth = {}
    for name, size, value, box in IMAGES:
        image = PIL.new("RGB", size)
        image.paste((value,) * 3, tuple(box))
        image.save(copy / "test" / name)
        truth[name] = {"age": value / 2, "box": box}
    (copy / "truth.json").write_text(json.dumps(truth), encoding="utf-8")
    rels = [f"test/{name}" for name, *_ in IMAGES]
    card = DatasetCard.parse(
        {
            "name": "lab/Boxes-Age",
            "version": "v1",
            "title": "Boxes",
            "tasks": ["toy/age"],
            "license": {
                "name": "unknown",
                "redistribution": "unstated",
                "commercial": "unstated",
                "checked": "2026-12-12",
            },
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{path}", "media": {"image": "image"}},
            "layers": {
                "age": {"type": "age.real", "scheme": "years"},
                "box": {"type": "det.boxes", "scheme": "face box x0, y0, x1, y1"},
            },
            "splits": {"test": {"size": len(IMAGES)}},
            "variants": {
                "folder": {
                    "format": "image-folder",
                    "labels": "oracletest.truth",
                    "columns": {"image": "path", "age": "age", "box": "box"},
                    "splits": {"test": rels},
                    "files": {rel: sha256_file(copy / rel) for rel in rels},
                }
            },
        }
    )
    catalog = tmp_path / "catalog"
    card.save(catalog / "Boxes-Age")
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    protocol = Protocol.parse(
        {
            "protocol": "protocol/2",
            "name": "toy/boxes",
            "version": "v1",
            "title": "Toy ages in boxes",
            "task": "toy/age",
            "inputs": {"images": "image"},
            "target": "age",
            "prediction": "age:years",
            "preprocessing": "none",
            "metrics": ["mae"],
            "primary": "mae",
            "groups": {"all": {"title": "All"}},
            "datasets": [
                {"name": "test", "dataset": "lab/Boxes-Age@v1", "split": "test", "group": "all"}
            ],
        }
    )
    detector = tmp_path / "detector"
    GraphModel(
        {
            "schema": "graph/1",
            "inputs": {"images": "image"},
            "nodes": {"find": {"type": "oracletest.WholeImage@1", "inputs": {"images": "images"}}},
            "outputs": {"face:boxes": "find:boxes"},
        }
    ).save_pretrained(detector)
    return {
        "protocol": protocol,
        "catalogs": [catalog],
        "store": RunStore(tmp_path / "runs"),
        "detector": f"file://{detector.as_posix()}",
    }


def run(env: dict[str, Any], model: GraphModel) -> Any:
    options = {"device": "cpu", "batch_size": 3, "catalogs": env["catalogs"]}
    return evaluate(model, env["protocol"], store=env["store"], **options)


def test_the_oracle_gives_the_true_boxes_and_the_error_of_the_detector(
    env: dict[str, Any], tmp_path: Path
) -> None:
    detected = run(env, compose(stack(env["detector"])))
    assert detected.metrics["datasets"]["test"]["mae"] > 5  # the whole image dilutes the face
    model = compose(stack(env["detector"]), slots={"detector": "oracle:face:boxes=box"})
    assert model.components == {"det": "oracle:face:boxes=box"}
    perfect = run(env, model)
    assert perfect.metrics["datasets"]["test"]["mae"] == pytest.approx(0.0)
    assert perfect.record["complexity"] is None  # the cost of a stack without its component
    assert perfect.record["oracles"] == ["box"]  # kept off the leaderboards
    with pytest.raises(EvaluationError, match="not chosen by a slot"):  # not even the stored run
        run(env, GraphModel(model.document))
    saved = GraphModel.from_pretrained(model.save_pretrained(tmp_path / "stack"))
    assert saved.components == model.components
    with pytest.raises(EvaluationError, match="not chosen by a slot"):
        run(env, saved)
    with pytest.raises(Exception, match="ground truth of an evaluation"):
        model(images=torch.zeros(1, 3, 8, 8, dtype=torch.uint8))  # no values out of a run


def test_an_oracle_needs_a_field_of_the_samples_and_an_output_of_the_default(
    env: dict[str, Any],
) -> None:
    with pytest.raises(EvaluationError, match="the oracles read \\['size'\\]"):
        run(env, compose(stack(env["detector"]), slots={"detector": "oracle:face:boxes=size"}))
    with pytest.raises(GraphError, match="no output 'face:scores'"):
        compose(stack(env["detector"]), slots={"detector": "oracle:face:scores=box"})
    with pytest.raises(GraphError, match="default component of its slot"):
        compose(stack("oracle:face:boxes=box"))
    literal = stack(env["detector"])
    literal["nodes"]["det"]["source"] = "oracle:face:boxes=box"  # not a slot: opened as a source
    with pytest.raises(Exception) as caught:
        compose(literal)
    assert "default component" not in str(caught.value)


def test_an_oracle_reads_no_weights_of_the_component_it_replaces(
    env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tysirai
    from tysirai import api
    from tysirai.hosts.filesystem import FilesystemHost

    host = FilesystemHost("lab", str(tmp_path / "store"), cache=tmp_path / "cache")
    host.publish(tmp_path / "detector", "lab/Find", "v1")
    oracle = {"detector": "oracle:face:boxes=box"}
    whole = compose(stack(env["detector"]), open_local, slots=oracle)  # opens the component
    (tmp_path / "detector" / "model.safetensors").unlink()

    def refused(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the component was opened with its weights")

    monkeypatch.setattr(api, "load", refused)
    monkeypatch.setattr(host, "fetch", refused)
    of_folder = compose(stack(env["detector"]), slots=oracle)
    of_host = tysirai.build(stack("lab/Find@v1"), slots=oracle, hosts=[host])
    assert of_folder.document == whole.document  # so the record of a run is the same
    assert of_folder.document.nodes == of_host.document.nodes
    assert of_folder.components == of_host.components == {"det": "oracle:face:boxes=box"}
    assert of_folder.oracle_nodes == {"det"} and of_folder.component_provenance == {}
    with pytest.raises(GraphError, match="no output 'face:scores'"):
        tysirai.build(
            stack("lab/Find@v1"), slots={"detector": "oracle:face:scores=box"}, hosts=[host]
        )


def test_only_the_caller_chooses_an_oracle_and_no_truth_is_left_after_a_failure(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    model = compose(stack(env["detector"]), slots={"detector": "oracle:face:boxes=box"})
    published = GraphModel(model.document)  # a graph that brings its own oracle node
    with pytest.raises(EvaluationError, match="not chosen by a slot"):
        run(env, published)
    from tysirai.eval import evaluator

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("scoring failed")

    monkeypatch.setattr(evaluator, "_append_part", broken)
    with pytest.raises(RuntimeError, match="scoring failed"):
        run(env, model)
    with pytest.raises(Exception, match="ground truth of an evaluation"):
        model(images=torch.zeros(1, 3, 8, 8, dtype=torch.uint8))


def test_the_values_go_to_the_thread_that_selected_them() -> None:
    import threading

    from tysirai.nodes import oracle as module

    node = module.Oracle({"face:boxes": {"field": "box", "dims": ["B", 4]}})
    model = torch.nn.ModuleDict({"det": node})
    module.feed(model, {"box": [[0, 0, 1, 1]]})
    module.select(model, [0], torch.device("cpu"))
    errors: list[Exception] = []

    def other() -> None:
        try:
            node()
        except RuntimeError as exc:
            errors.append(exc)

    thread = threading.Thread(target=other)
    thread.start()
    thread.join()
    assert len(errors) == 1  # another thread gets no truth, and leaves it for the owner
    assert node()["face:boxes"].tolist() == [[0.0, 0.0, 1.0, 1.0]]


def test_the_truth_of_items_of_different_sizes_is_a_list() -> None:
    spec = {"field": "points", "dims": ["B", "N"], "dtype": "float32", "ragged": True}
    node = Oracle(outputs={"found": spec})
    assert Oracle.outputs_for({"outputs": {"found": spec}})["found"].ragged is True
    feed(node, {"points": [[1.0], [1.0, 2.0], [3.0]]})
    select(node, [1, 2], torch.device("cpu"))
    assert [row.tolist() for row in node()["found"]] == [[1.0, 2.0], [3.0]]
