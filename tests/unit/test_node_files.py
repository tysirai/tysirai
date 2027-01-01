"""Files of a node in the folder of a saved model (`Node.save_files`, `Node.load_files`)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
import torch

from tysirai.core.compose import compose
from tysirai.core.model import META_NAME, GraphModel, IntegrityError
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor


@register_node("test.FileScale@1")
class FileScale(Node):
    """Multiplies by a number that is only in its file, not in the state dict."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", 2)}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", 2, semantic="cls.logits")}

    def __init__(self, file: str = "params/scale.txt") -> None:
        super().__init__()
        self.file, self.scale = file, 1.0

    def save_files(self, folder: Path) -> list[str]:
        path = folder / self.file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(str(self.scale), encoding="utf-8")
        return [self.file]

    def load_files(self, folder: Path) -> None:
        self.scale = float((folder / self.file).read_text(encoding="utf-8"))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": inputs["x"] * self.scale}


def _doc(*files: str) -> dict[str, Any]:
    nodes, last = {}, "x"
    for i, file in enumerate(files):
        nodes[f"n{i}"] = {"type": "test.FileScale@1", "args": {"file": file}, "inputs": {"x": last}}
        last = f"n{i}:y"
    return {
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": nodes,
        "outputs": {"y": last},
    }


def _saved(folder: Path, *files: str) -> Path:
    model = GraphModel(_doc(*files or ("params/scale.txt",)))
    for i, name in enumerate(model.executor.keys):
        model.executor.node(name).scale = 3.0 + i  # type: ignore[assignment]
    return model.save_pretrained(folder)


X = torch.ones(1, 2)


def test_a_run_tells_another_file_and_another_build(
    tmp_path: Path, classifier_doc: dict[str, Any]
) -> None:
    """Neither changes the state dict. A model without them keeps the identity of its old runs."""
    from tysirai.eval.evaluator import model_identity, weights_hash
    from tysirai.runs.store import canonical_hash

    folder = _saved(tmp_path / "m")
    model = GraphModel.from_pretrained(folder)
    first = model_identity(model)
    assert model_identity(GraphModel.from_pretrained(folder)) == first
    model.executor.node("n0").scale = 4.0  # type: ignore[assignment]
    changed = model_identity(model)
    assert changed.pop("files") != first.pop("files") and changed == first

    both = GraphModel(_doc("a.txt", "b.txt"))
    for name in ("n0", "n1"):  # two components of a stack can use one name
        both.executor.node(name).file = "a.txt"  # type: ignore[assignment]
    assert list(both.node_files()) == ["n0:a.txt", "n1:a.txt"]

    plain = GraphModel(classifier_doc)
    graph = canonical_hash(json.loads(plain.document.to_json()))
    assert model_identity(plain) == {"graph": graph, "weights": weights_hash(plain)}
    plain.backend = "onnx"
    assert model_identity(plain)["backend"] == "onnx"


def test_files_are_saved_checked_and_loaded(tmp_path: Path) -> None:
    folder = _saved(tmp_path / "m", "a/one.txt", "two.txt")
    files = json.loads((folder / META_NAME).read_text(encoding="utf-8"))["files"]
    assert list(files) == ["config.json", "model.safetensors", "a/one.txt", "two.txt"]
    assert GraphModel.from_pretrained(folder)(x=X)["y"].tolist() == [[12.0, 12.0]]
    (folder / "a/one.txt").write_text("5", encoding="utf-8")
    with pytest.raises(IntegrityError, match=r"a/one.txt does not match"):
        GraphModel.from_pretrained(folder)


@pytest.mark.parametrize("name", ["config.json", "Model.safetensors", "training.json"])
def test_a_node_cannot_take_a_file_of_the_model(tmp_path: Path, name: str) -> None:
    with pytest.raises(IntegrityError, match="file of the model"):
        _saved(tmp_path / "m", name)


def test_a_file_has_one_name(tmp_path: Path) -> None:
    with pytest.raises(IntegrityError, match="write it as"):
        _saved(tmp_path / "m", "./config.json")


def test_two_nodes_cannot_write_one_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="written twice"):
        _saved(tmp_path / "m", "one.txt", "One.txt")


@pytest.mark.parametrize(
    "name", ["../out.txt", "a\\b.txt", "/out.txt", "C:/out.txt", "a/../b", "./a"]
)
def test_a_recorded_name_stays_in_the_folder(tmp_path: Path, name: str) -> None:
    folder = _saved(tmp_path / "m")
    meta = json.loads((folder / META_NAME).read_text(encoding="utf-8"))
    meta["files"][name] = "0" * 64
    (folder / META_NAME).write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(IntegrityError, match="invalid file path"):
        GraphModel.from_pretrained(folder)


def test_a_link_cannot_lead_outside(tmp_path: Path) -> None:
    folder = _saved(tmp_path / "m")
    outside = tmp_path / "outside.txt"
    outside.write_bytes((folder / "params/scale.txt").read_bytes())
    (folder / "params/scale.txt").unlink()
    try:
        (folder / "params/scale.txt").symlink_to(outside)
    except OSError:
        pytest.skip("no right to make links")
    with pytest.raises(IntegrityError, match="outside the folder"):
        GraphModel.from_pretrained(folder)


def test_a_stack_copies_the_files_of_its_components(tmp_path: Path) -> None:
    source = f"file://{_saved(tmp_path / 'm').as_posix()}"
    stack = compose(
        {
            "schema": "graph/1",
            "inputs": {"x": "features"},
            "nodes": {"part": {"type": "graph", "source": source, "inputs": {"x": "x"}}},
            "outputs": {"y": "part:y"},
        }
    )
    assert stack(x=X)["y"].tolist() == [[3.0, 3.0]]
    again = GraphModel.from_pretrained(stack.save_pretrained(tmp_path / "stack"))
    assert again(x=X)["y"].tolist() == [[3.0, 3.0]]


def test_the_feature_runner_copies_the_files(tmp_path: Path) -> None:
    from tysirai.train.features import _runner

    model = GraphModel.from_pretrained(_saved(tmp_path / "m"))
    runner, _ = _runner(model, "n0:y")
    assert runner.node("n0").scale == 3.0


def test_a_recipe_refuses_a_node_with_files(tmp_path: Path) -> None:
    from tysirai.train.trainer import TrainingError, _model

    graph = tmp_path / "graph.json"
    graph.write_text(json.dumps(_doc("one.txt")), encoding="utf-8")
    recipe: Any = SimpleNamespace(
        model=str(graph), file=Path, init="random", seed=0, objective=None, read_outputs=[]
    )
    with pytest.raises(TrainingError, match="keep files of their own"):
        _model(recipe, False)
