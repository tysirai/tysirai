"""`ema` (#822): the moving average of the weights, which the run is judged by and saves."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from safetensors.torch import load_file

from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.train import trainer
from tysirai.train.progress import load_checkpoint_model
from tysirai.train.recipe import Recipe
from tysirai.train.trainer import train

datasets = pytest.importorskip("datasets")
pytest.importorskip("accelerate")

DECAY = 0.7


@register_node("ematest.Norm@1")
class Norm(Node):
    """A batch normalization, whose buffers are copied, a dropout and a linear layer."""

    inputs = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}  # noqa: RUF012
    outputs: dict[str, Port] = {"logits": Tensor("B", 2, semantic="cls.logits")}  # noqa: RUF012

    def __init__(self) -> None:
        super().__init__()
        self.norm, self.drop = torch.nn.BatchNorm2d(3), torch.nn.Dropout(0.5)
        self.head = torch.nn.Linear(3 * 8 * 8, 2)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = self.norm(inputs["images"].float() / 255)
        return {"logits": self.head(self.drop(x.flatten(1)))}


def rows(n: int, seed: int) -> Any:
    draw = np.random.default_rng(seed)
    images = [Image.fromarray(draw.integers(0, 256, (8, 8, 3), np.uint8)) for _ in range(n)]
    return datasets.Dataset.from_dict({"image": images, "label": [i % 2 for i in range(n)]})


def recipe(tmp_path: Path, **changes: Any) -> Recipe:
    graph = {
        "schema": "graph/1", "task": "image-classification", "inputs": {"images": "image"},
        "nodes": {"net": {"type": "ematest.Norm@1", "inputs": {"images": "images"}}},
        "outputs": {"cls:logits": "net:logits"},
    }  # fmt: skip
    (tmp_path / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    toy = {"dataset": "toy/Images@v1"}
    return Recipe.model_validate(
        {
            "recipe": "recipe/1", "model": str(tmp_path / "graph.json"),
            "data": {"train": [{**toy, "split": "train"}], "val": [{**toy, "split": "val"}],
                     "target": "label"},
            "loss": {"type": "cross_entropy", "logits": "net:logits"},
            "optimizer": {"name": "adam", "lr": 0.05},
            "epochs": 3, "batch_size": 4, "checkpoint_every": 1, "ema": {"decay": DECAY},
            **changes,
        }
    )  # fmt: skip


def run(chosen: Recipe, out: Path, **options: Any) -> Path:
    train(chosen, out, data=rows(8, 0), val_data=rows(20, 1), device="cpu", **options)
    return out


def weights(out: Path) -> dict[str, torch.Tensor]:
    return GraphModel.from_pretrained(out / "model").state_dict()


def equal(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_the_saved_model_is_the_average(tmp_path: Path) -> None:
    out = run(recipe(tmp_path), tmp_path / "ema")
    steps = [load_file(p / "model.safetensors") for p in sorted((out / "checkpoints").iterdir())]
    assert len(steps) == 6
    want = dict(steps[0])
    for now in steps[1:]:
        for k, v in now.items():  # by hand; the statistics of the normalization are copied
            buffer = "running" in k or "tracked" in k
            want[k] = v if buffer else DECAY * want[k] + (1 - DECAY) * v
    saved = weights(out)
    assert saved.keys() == want.keys()
    for k, v in saved.items():
        torch.testing.assert_close(v, want[k])
    assert not equal(saved, steps[-1])
    assert json.loads((out / "train.json").read_text(encoding="utf-8"))["ema"] == {"decay": DECAY}
    # an evaluation of the last checkpoint reads the same weights
    assert equal(load_checkpoint_model(out / "checkpoints" / "step-000000006").state_dict(), saved)
    # the training itself does not see the average
    plain = run(recipe(tmp_path, ema=None), tmp_path / "plain")
    assert (plain / "log.jsonl").read_bytes() == (out / "log.jsonl").read_bytes()
    assert equal(weights(plain), steps[-1])
    assert "ema" not in json.loads((plain / "train.json").read_text(encoding="utf-8"))


def test_the_validation_and_the_selection_use_the_average(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen, scores = [], iter([0.5, 0.9, 0.7])

    def validate(model: GraphModel, *_: Any) -> dict[str, Any]:
        seen.append({k: v.clone() for k, v in model.state_dict().items()})
        return {"n": 20, "accuracy": next(scores)}

    monkeypatch.setattr(trainer, "_validate", validate)
    out = run(recipe(tmp_path, select={"metric": "accuracy"}), tmp_path / "run")
    for step, model in zip((2, 4, 6), seen, strict=True):
        folder = out / "checkpoints" / f"step-{step:09d}"
        assert equal(load_checkpoint_model(folder).state_dict(), model)
    assert equal(weights(out), seen[1])


def test_resume_is_exact(tmp_path: Path) -> None:
    chosen = recipe(tmp_path)
    whole = run(chosen, tmp_path / "whole")
    parts = run(chosen, tmp_path / "parts", stop_after=3)
    run(chosen, parts, resume=True)
    assert equal(weights(whole), weights(parts))
    for name in ("log.jsonl", "val.jsonl"):
        assert (whole / name).read_bytes() == (parts / name).read_bytes()


def test_what_is_refused(tmp_path: Path) -> None:
    lora = {"nodes": ["net"], "target_modules": ["head"]}
    with pytest.raises(ValueError, match="ema: not with adapter yet"):
        recipe(tmp_path, adapter=lora)
    for decay in (0, 1, float("nan")):
        with pytest.raises(ValueError, match="decay"):
            recipe(tmp_path, ema={"decay": decay})
