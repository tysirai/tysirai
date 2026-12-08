"""Training from a recipe: the loss goes down, and a stopped run resumes exactly."""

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

import tysirai.packs.str.nodes  # noqa: E402, F401  (str.CTCTokenizer)
from tysirai.core.model import GraphModel  # noqa: E402
from tysirai.core.node import Node  # noqa: E402
from tysirai.core.registry import register_node  # noqa: E402
from tysirai.core.types import Port, Tensor  # noqa: E402
from tysirai.train.recipe import Recipe  # noqa: E402
from tysirai.train.trainer import TrainingError, train  # noqa: E402


@register_node("traintest.Columns@1")
class Columns(Node):
    """Scores per image column: a linear layer over the pixels of each column, with dropout
    (so the random states matter for an exact resume)."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", "T", "K")}

    def __init__(self, height: int, classes: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(3 * height, classes)
        self.dropout = torch.nn.Dropout(0.1)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = inputs["images"].float() / 255
        b, c, h, w = x.shape
        columns = x.permute(0, 3, 1, 2).reshape(b, w, c * h)
        return {"logits": self.linear(self.dropout(columns))}


GRAPH = {
    "schema": "graph/1",
    "task": "str/recognition",
    "inputs": {"images": "image"},
    "nodes": {
        "cols": {"type": "traintest.Columns@1", "args": {"height": 4, "classes": 3},
                 "inputs": {"images": "images"}},
        "decode": {"type": "str.CTCTokenizer@1", "args": {"characters": "ab", "max_length": 8},
                   "inputs": {"logits": "cols:logits"}},
    },
    "outputs": {"text:labels": "decode:labels"},
}  # fmt: skip


def _data(n: int = 16) -> Any:
    """Images of 8 columns: a dark column pair is an `a`, a bright one a `b`; blank between."""
    torch.manual_seed(1)
    images, texts = [], []
    for i in range(n):
        text = ["ab", "ba", "aa", "bb"][i % 4]
        pixels = torch.full((4, 8, 3), 128, dtype=torch.uint8)
        for k, ch in enumerate(text):
            pixels[:, 1 + 4 * k : 3 + 4 * k] = 20 if ch == "a" else 240
        images.append(PIL.fromarray(pixels.numpy()))
        texts.append(text)
    return datasets.Dataset.from_dict({"image": images, "text": texts})


def _recipe(tmp_path: Path, **changes: Any) -> Recipe:
    (tmp_path / "graph.json").write_text(json.dumps(GRAPH), encoding="utf-8")
    data = {
        "recipe": "recipe/1",
        "model": str(tmp_path / "graph.json"),
        "data": {"train": [{"dataset": "toy/Text@v1", "split": "train"}]},
        "loss": {"type": "ctc", "logits": "cols:logits"},
        "optimizer": {"name": "adam", "lr": 0.1},
        "schedule": {"name": "cosine", "warmup_steps": 2},
        "steps": 200,
        "batch_size": 4,
        "checkpoint_every": 100,
    }
    return Recipe.model_validate({**data, **changes})


def _losses(out: Path) -> list[float]:
    lines = (out / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["loss"] for line in lines]


def test_the_loss_goes_down_and_the_model_reads_the_text(tmp_path: Path) -> None:
    out = tmp_path / "run"
    folder = train(_recipe(tmp_path), out, data=_data(), device="cpu")
    losses = _losses(out)
    assert len(losses) == 200 and sum(losses[-5:]) < 0.25 * sum(losses[:5])
    model = GraphModel.from_pretrained(folder).eval()
    rows = _data()
    images = torch.stack([torch.from_numpy(np.array(r["image"])).permute(2, 0, 1) for r in rows])
    with torch.no_grad():
        assert model(images=images)["text:labels"] == rows["text"]
    assert sorted(p.name for p in (out / "checkpoints").iterdir()) == [
        "step-000000100", "step-000000200"
    ]  # fmt: skip
    assert json.loads((out / "train.json").read_text(encoding="utf-8"))["steps"] == 200


def test_a_stopped_run_resumes_exactly(tmp_path: Path) -> None:
    recipe = _recipe(tmp_path, steps=12, checkpoint_every=100)
    whole = train(recipe, tmp_path / "whole", data=_data(), device="cpu")
    train(recipe, tmp_path / "parts", data=_data(), device="cpu", stop_after=5)
    assert len(_losses(tmp_path / "parts")) == 5
    parts = train(recipe, tmp_path / "parts", data=_data(), device="cpu", resume=True)
    assert _losses(tmp_path / "parts") == _losses(tmp_path / "whole")
    a = GraphModel.from_pretrained(whole).state_dict()
    b = GraphModel.from_pretrained(parts).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_recipes_that_do_not_fit_are_refused(tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match="no output"):
        train(_recipe(tmp_path, loss={"type": "ctc", "logits": "cols:nothing"}), tmp_path / "a",
              data=_data(), device="cpu")  # fmt: skip
    with pytest.raises(TrainingError, match="fewer than one batch"):
        train(_recipe(tmp_path, batch_size=64), tmp_path / "b", data=_data(), device="cpu")
    train(_recipe(tmp_path, steps=1), tmp_path / "c", data=_data(), device="cpu")
    with pytest.raises(TrainingError, match="not empty"):
        train(_recipe(tmp_path, steps=1), tmp_path / "c", data=_data(), device="cpu")
    with pytest.raises(ValueError, match="node:port"):
        _recipe(tmp_path, loss={"type": "ctc", "logits": "cols"})


def test_the_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    import tysirai
    from tysirai.cli.main import app

    recipe = _recipe(tmp_path, steps=2)
    path = tmp_path / "recipe.json"
    path.write_text(recipe.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr("tysirai.train.trainer._data", lambda r: _data())
    result = CliRunner().invoke(
        app, ["train", str(path), "--out", str(tmp_path / "run"), "--device", "cpu"]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "run" / "model" / "config.json").is_file()
    assert callable(tysirai.train)  # tysirai.train(recipe, out) is the same function
