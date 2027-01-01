"""`--workers` (#820): processes that read the batches ahead give the training of the loop."""

from __future__ import annotations

import json
import multiprocessing
import signal
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from typer.testing import CliRunner

from tysirai.cli.main import app
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.train import trainer
from tysirai.train.recipe import Recipe
from tysirai.train.trainer import TrainingError, train

datasets = pytest.importorskip("datasets")
pytest.importorskip("accelerate")


@register_node("workertest.Drop@1")
class Drop(Node):
    """A linear layer after a dropout, which draws from the global generator of torch."""

    inputs = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}  # noqa: RUF012
    outputs: dict[str, Port] = {"logits": Tensor("B", 2, semantic="cls.logits")}  # noqa: RUF012

    def __init__(self) -> None:
        super().__init__()
        self.drop, self.head = torch.nn.Dropout(0.5), torch.nn.Linear(3 * 8 * 8, 2)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"logits": self.head(self.drop(inputs["images"].flatten(1).float() / 255))}


def rows(n: int = 10) -> Any:
    draw = np.random.default_rng(0)
    images = [Image.fromarray(draw.integers(0, 256, (12, 12, 3), np.uint8)) for _ in range(n)]
    names = [f"train/{i}" for i in range(n)]
    return datasets.Dataset.from_dict(
        {"sample_id": names, "image": images, "label": [i % 2 for i in range(n)]}
    )


def recipe(tmp_path: Path, **changes: Any) -> Recipe:
    graph = {
        "schema": "graph/1", "task": "image-classification", "inputs": {"images": "image"},
        "nodes": {"net": {"type": "workertest.Drop@1", "inputs": {"images": "images"}}},
        "outputs": {"cls:logits": "net:logits"},
    }  # fmt: skip
    (tmp_path / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    transforms = [{"name": "RandomCrop", "args": {"size": 8}}, {"name": "ColorJitter",
                  "args": {"brightness": 0.5}}]  # fmt: skip
    return Recipe.model_validate(
        {
            "recipe": "recipe/1", "model": str(tmp_path / "graph.json"),
            "data": {"train": [{"dataset": "toy/Images@v1", "split": "train"}], "target": "label",
                     "augment": {"hflip": 0.5, "transforms": transforms}},
            "loss": {"type": "cross_entropy", "logits": "net:logits"},
            "optimizer": {"name": "adam", "lr": 0.01}, "schedule": {"name": "constant"},
            "steps": 9, "batch_size": 4, "device_batch_size": 2, "checkpoint_every": 100,
            **changes,
        }
    )  # fmt: skip


def result(out: Path) -> tuple[str, dict[str, torch.Tensor]]:
    log = (out / "log.jsonl").read_text(encoding="utf-8")
    return log, GraphModel.from_pretrained(out / "model").state_dict()


def same(a: Path, b: Path) -> None:
    (log_a, w_a), (log_b, w_b) = result(a), result(b)
    assert log_a == log_b and all(torch.equal(w_a[k], w_b[k]) for k in w_a)


def test_workers_give_the_training_of_the_loop(tmp_path: Path) -> None:
    """With a dropout, random transforms, parts of a step, and several epochs of two steps."""
    chosen, said = recipe(tmp_path), []
    for n in (0, 1, 4):
        train(chosen, tmp_path / str(n), data=rows(), device="cpu", workers=n, progress=said.append)
        assert not multiprocessing.active_children()
    assert [s for s in said if s.startswith("data: ")] == [
        "data: read in the loop, augment.transforms draws from the generator of torch",
        "data: read ahead by 1 workers",
        "data: read ahead by 4 workers",
    ]
    assert any(s.startswith("step 9: loss ") and s.endswith(" s per step") for s in said)
    same(tmp_path / "0", tmp_path / "1")
    same(tmp_path / "0", tmp_path / "4")


def test_a_run_stopped_by_a_signal_resumes_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai import signals
    from tysirai.train import trainer

    chosen = recipe(tmp_path)
    train(chosen, tmp_path / "whole", data=rows(), device="cpu")
    before, moved, calls = signal.getsignal(signal.SIGTERM), trainer._to, []

    def hit(*args: Any) -> Any:  # two parts per step: the signal comes in the first one of step 4
        calls.append(1)
        if len(calls) == 7:
            signal.raise_signal(signal.SIGTERM)
        return moved(*args)

    out = tmp_path / "parts"
    monkeypatch.setattr(signals, "_may_wait", False)  # restored after the test
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        signals.exit_on_signals(wait=True)
        with monkeypatch.context() as patch:
            patch.setattr(trainer, "_to", hit)
            with pytest.raises(SystemExit):
                train(chosen, out, data=rows(), device="cpu", workers=2)
    finally:
        signal.signal(signal.SIGTERM, before)
    assert not multiprocessing.active_children()
    assert [p.name for p in (out / "checkpoints").iterdir()] == ["step-000000004"]
    train(chosen, out, data=rows(), device="cpu", workers=1, resume=True)
    same(tmp_path / "whole", out)


def test_a_wrong_image_stops_the_run_at_its_step(tmp_path: Path) -> None:
    good = rows()
    wrong = Image.fromarray(np.full((12, 12), 40000, np.uint16))
    images = [*good["image"][:9], wrong]
    data = datasets.Dataset.from_dict(
        {"sample_id": good["sample_id"][:], "image": images, "label": good["label"][:]}
    ).cast_column("image", datasets.Image())
    said = []
    for n in (0, 2):
        out = tmp_path / str(n)
        with pytest.raises(ValueError, match=r"^train/9 is not an 8-bit image") as err:
            train(recipe(tmp_path), out, data=data, device="cpu", workers=n)
        said.append((str(err.value), (out / "log.jsonl").read_text(encoding="utf-8")))
    assert said[0] == said[1]
    assert not multiprocessing.active_children()


def test_where_workers_are_not_used(tmp_path: Path) -> None:
    said: list[str] = []
    custom = rows().with_transform(lambda batch: batch)  # code of the user, which has no pickle
    options: dict[str, Any] = {"data": custom, "device": "cpu", "progress": said.append}
    train(recipe(tmp_path, steps=1), tmp_path / "custom", workers=2, **options)
    assert "data: read in the loop, the rows have a transform of the dataset" in said
    with pytest.raises(TrainingError, match="workers must be 0 or more"):
        train(recipe(tmp_path), tmp_path / "x", workers=-1, **options)
    (tmp_path / "probe.yaml").write_text("recipe: probe/1\n", encoding="utf-8")
    call = ["train", str(tmp_path / "probe.yaml"), "--out", str(tmp_path / "p"), "--workers", "2"]
    ran = CliRunner().invoke(app, call)
    assert ran.exit_code != 0 and "of a recipe/1 recipe only" in " ".join(ran.output.split())


@pytest.mark.parametrize("slow", [True, False])
def test_a_run_that_waits_for_its_data_warns_once(
    slow: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # #1102
    read, forward = trainer._read_images, Drop.forward

    def reading(*args: Any) -> Any:
        time.sleep(0.05 if slow else 0)
        return read(*args)

    def step(self: Drop, **inputs: Any) -> dict[str, Any]:
        time.sleep(0.01)
        return forward(self, **inputs)

    monkeypatch.setattr(trainer, "_read_images", reading)
    monkeypatch.setattr(Drop, "forward", step)
    monkeypatch.setattr(trainer, "WAIT_STEPS", range(4, 13))
    changed = recipe(tmp_path, steps=30, device_batch_size=4)
    for stop, warnings in ((11, 0), (None, int(slow))):  # a short run is not judged
        said: list[str] = []
        train(changed, tmp_path / f"out{stop}", data=rows(), stop_after=stop, progress=said.append)
        assert sum("the model waits for its data" in s for s in said) == warnings, said


def test_the_warning_names_only_what_can_help_in_the_run(tmp_path: Path) -> None:
    plain, frozen = recipe(tmp_path), recipe(tmp_path, freeze=["net"])
    said = trainer._waits(0.654, plain, 0, False, False)
    assert "for 65% of the time of a step" in said and "--workers 4" in said
    assert "freeze_cache" not in said
    assert "more than 4 --workers" in trainer._waits(0.5, plain, 4, False, False)
    assert "freeze_cache" in trainer._waits(0.5, frozen, 0, False, False)
    for custom, cached in ((True, False), (False, True)):  # there the workers are not used
        assert "--workers" not in trainer._waits(0.5, frozen, 0, custom, cached)
