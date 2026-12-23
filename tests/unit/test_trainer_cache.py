"""A frozen first part of the graph: its outputs are computed once and cached (#395)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch

pytest.importorskip("accelerate")
datasets = pytest.importorskip("datasets")
PIL = pytest.importorskip("PIL.Image")

from tysirai.core.model import GraphModel  # noqa: E402
from tysirai.core.node import Node  # noqa: E402
from tysirai.core.registry import register_node  # noqa: E402
from tysirai.core.types import Port, Tensor  # noqa: E402
from tysirai.train import trainer  # noqa: E402
from tysirai.train.recipe import Recipe  # noqa: E402
from tysirai.train.trainer import TrainingError, train  # noqa: E402


@register_node("cachetest.Backbone@1")
class Backbone(Node):
    """Features of the pixels, with dropout (it must stay off while frozen)."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "D")}

    def __init__(self, pixels: int = 48, dim: int = 8) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(pixels, dim)
        self.dropout = torch.nn.Dropout(0.5)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = inputs["images"].float().flatten(1) / 255
        return {"features": torch.tanh(self.linear(self.dropout(x)))}


@register_node("cachetest.Head@1")
class Head(Node):
    """Two class scores from the features."""

    inputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {
        "logits": Tensor("B", 2),
        "score": Tensor("B", semantic="age.real"),
    }

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(dim, 2)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        logits = self.linear(inputs["features"])
        return {"logits": logits, "score": logits.softmax(-1)[:, 1]}


GRAPH = {
    "schema": "graph/1",
    "inputs": {"images": "image"},
    "nodes": {
        "backbone": {"type": "cachetest.Backbone@1", "inputs": {"images": "images"}},
        "head": {"type": "cachetest.Head@1", "inputs": {"features": "backbone:features"}},
    },
    "outputs": {"age:score": "head:score"},
}  # fmt: skip


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    return tmp_path / "cache" / "features"


def _rows(n: int = 16) -> Any:
    rng = np.random.default_rng(0)
    images = [PIL.fromarray(rng.integers(0, 255, (4, 4, 3), dtype=np.uint8)) for _ in range(n)]
    return datasets.Dataset.from_dict({"image": images, "label": [i % 2 for i in range(n)]})


def _recipe(tmp_path: Path, **changes: Any) -> Recipe:
    (tmp_path / "graph.json").write_text(json.dumps(GRAPH), encoding="utf-8")
    data = {
        "recipe": "recipe/1",
        "model": str(tmp_path / "graph.json"),
        "data": {"train": [{"dataset": "toy/Text@v1", "split": "train"}], "target": "label"},
        "loss": {"type": "cross_entropy", "logits": "head:logits"},
        "optimizer": {"name": "adam", "lr": 0.05},
        "steps": 20,
        "batch_size": 4,
        "checkpoint_every": 100,
        "freeze": ["backbone"],
    }
    return Recipe.model_validate({**data, **changes})


def _losses(out: Path) -> list[float]:
    lines = (out / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["loss"] for line in lines]


def _run(recipe: Recipe, out: Path) -> tuple[Path, list[str]]:
    said: list[str] = []
    folder = train(recipe, out, data=_rows(), device="cpu", progress=said.append)
    return folder, [m for m in said if m.startswith("feature cache")]


def test_the_cache_gives_the_same_losses_and_keeps_the_frozen_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache: Path
) -> None:
    recipe = _recipe(tmp_path)
    folder, said = _run(recipe, tmp_path / "cached")
    assert said == ["feature cache: computed 16 rows"] and len(list(cache.glob("*.npz"))) == 1
    with monkeypatch.context() as patch:  # the same run with the frozen nodes run every step
        patch.setattr(trainer, "_prefix", lambda *args: "turned off by the test")
        plain, said = _run(recipe, tmp_path / "plain")
    assert said == ["feature cache: off, turned off by the test"]
    assert np.allclose(_losses(tmp_path / "cached"), _losses(tmp_path / "plain"), atol=1e-5)
    torch.manual_seed(recipe.seed)  # the initial weights of the runs
    start = GraphModel(GRAPH)
    for trained in (folder, plain):
        weights = GraphModel.from_pretrained(trained).state_dict()
        for name, value in start.state_dict().items():
            assert torch.equal(weights[name], value) == (".backbone." in name)


def test_the_cache_is_read_again_and_follows_the_frozen_weights(
    tmp_path: Path, cache: Path
) -> None:
    _, said = _run(_recipe(tmp_path), tmp_path / "a")
    assert said == ["feature cache: computed 16 rows"]
    _, said = _run(_recipe(tmp_path), tmp_path / "b")
    assert len(said) == 1 and said[0].startswith("feature cache: read 16 rows")
    _, said = _run(_recipe(tmp_path, seed=1), tmp_path / "c")  # other initial weights
    assert said == ["feature cache: computed 16 rows"] and len(list(cache.glob("*.npz"))) == 2
    for path in cache.glob("*.npz"):
        path.write_bytes(b"broken")
    _, said = _run(_recipe(tmp_path), tmp_path / "d")  # an unreadable file is computed again
    assert said == ["feature cache: computed 16 rows"]


def test_the_cache_is_bypassed_when_it_would_be_wrong(tmp_path: Path, cache: Path) -> None:
    _, said = _run(_recipe(tmp_path, data={
        "train": [{"dataset": "toy/Text@v1", "split": "train"}], "target": "label",
        "augment": {"hflip": 0.5},
    }), tmp_path / "augmented")  # fmt: skip
    assert said == ["feature cache: off, the training rows are augmented"]
    _, said = _run(_recipe(tmp_path, freeze=["head"]), tmp_path / "head")
    assert len(said) == 1 and said[0].startswith("feature cache: off")
    assert not cache.exists()
    with pytest.raises(TrainingError, match=r"no node \[.neck.\]"):
        _run(_recipe(tmp_path, freeze=["neck"]), tmp_path / "unknown")
