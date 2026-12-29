"""Every target is checked before the first step, whatever the loss (#937)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from datasets import Dataset, Features, Image, List, Value

pytest.importorskip("accelerate")

from tysirai.check import _targets
from tysirai.train.losses import LossError, multilabel_targets
from tysirai.train.recipe import Recipe
from tysirai.train.trainer import TrainingError, _model, check_targets, row_shapes, train

N = 12
CASES = [
    ("l1", 1, 0.5, float("nan"), Value("float32"), "nan .* not one finite number"),
    ("mse", 1, 0.5, None, Value("float32"), "None .* not one finite number"),
    ("l1", 1, [0.5], [0.5], List(Value("float32")), "not one finite number"),  # it would broadcast
    ("bce", 3, [1, 0, -1], [0, 1], List(Value("int64")), "has 3 classes"),
    ("bce", 3, [1, None, 0], [0, 1, 2], List(Value("int64")), r"a label is 1, 0, -1"),
    ("bce", 3, [1.0, float("nan"), 0.0], [0.9, 0, 1], List(Value("float32")), "a label is 1, 0"),
    ("cross_entropy", 3, 2, 3, Value("int64"), "labels are 0 to 2"),
    ("ctc", 0, "ab", "international", Value("string"), "needs 13 frames; the model gives 12"),
]


def graph(folder: Path, classes: int) -> str:
    """A linear head on 8 x 8 images, or for no class 12 frames of a CTC decoder."""
    inner: dict[str, Any] = {
        "pre": {"type": "cls.ImagePreprocess@1", "args": {"resize": 8, "crop": 8},
                "inputs": {"images": "image"}},
        "flat": {"type": "torch.nn.Flatten", "inputs": {"x": "pre:pixels"}},
    }  # fmt: skip
    if classes:
        inner["head"] = {
            "type": "cls.LinearHead@1", "args": {"in_features": 192, "num_classes": classes},
            "inputs": {"features": "flat:out"},
        }  # fmt: skip
        out = {"cls:logits": "head:logits", "cls:probs": "head:probs"}
    else:
        inner["line"] = {"type": "torch.nn.Linear", "inputs": {"x": "flat:out"},
                         "args": {"in_features": 192, "out_features": 324}}  # fmt: skip
        inner["head"] = {"type": "torch.nn.Unflatten", "inputs": {"x": "line:out"},
                         "args": {"dim": 1, "unflattened_size": [12, 27]}}  # fmt: skip
        inner["read"] = {
            "type": "str.CTCTokenizer@1", "inputs": {"logits": "head:out"},
            "args": {"characters": "abcdefghijklmnopqrstuvwxyz", "max_length": 25},
        }  # fmt: skip
        out = {"text:labels": "read:labels"}
    path = folder / f"graph-{classes}.json"
    document = {"schema": "graph/1", "task": "demo/task", "inputs": {"image": "image"},
                "nodes": inner, "outputs": out}  # fmt: skip
    path.write_text(json.dumps(document), encoding="utf-8")
    return str(path)


def rows(good: Any, last: Any, kind: Any) -> Dataset:
    draw = np.random.default_rng(0)
    return Dataset.from_dict(
        {
            "sample_id": [f"s{i}" for i in range(N)],
            "image": [draw.integers(0, 255, (8, 8, 3), np.uint8) for _ in range(N)],
            "label": [good] * (N - 1) + [last],
        },
        features=Features({"sample_id": Value("string"), "image": Image(), "label": kind}),
    )


def recipe(folder: Path, loss: str, classes: int, **data: Any) -> Recipe:
    split = [{"dataset": "x/y@v1", "split": "train"}]
    return Recipe.model_validate({
        "recipe": "recipe/1", "model": graph(folder, classes),
        "data": {"train": split, "target": "label", **data},
        "loss": {"type": loss, "logits": "head:logits" if classes else "head:out"},
        "optimizer": {"name": "sgd", "lr": 1e-4}, "schedule": {"name": "constant"},
        "steps": 2, "batch_size": 2,
    })  # fmt: skip


@pytest.mark.parametrize(("loss", "classes", "good", "bad", "kind", "why"), CASES)
def test_a_bad_last_target_stops_before_the_first_step(
    tmp_path: Path, loss: str, classes: int, good: Any, bad: Any, kind: Any, why: str
) -> None:
    made = recipe(tmp_path, loss, classes)
    first = "s0" if isinstance(good, list) and loss == "l1" else f"s{N - 1}"
    match = f"sample '{first}': label .*{why}.*; (1|{N}) of the {N} training rows"
    data = rows(good, bad, kind)
    with pytest.raises(TrainingError, match=match):
        train(made, tmp_path / "run", device="cpu", data=data)
    log = tmp_path / "run" / "log.jsonl"
    assert not log.is_file() or not log.read_text()
    with pytest.raises(TrainingError, match=match):  # of `tysirai train --check`
        _targets(made, data, None, _model(made, False)[0].eval())
    if loss == "ctc" or first == "s0":  # no validation with ctc; no good row to train on
        return
    fine = rows(good, good, kind)
    val = {"val": [{"dataset": "x/y@v1", "split": "val"}]}
    with pytest.raises(TrainingError, match=r"1 of the 12 validation rows"):
        train(recipe(tmp_path, loss, classes, **val), tmp_path / "val", device="cpu", data=fine,
              val_data=data)  # fmt: skip


def test_a_ctc_target_is_checked_with_the_frames_of_its_own_image(tmp_path: Path) -> None:
    made, data = recipe(tmp_path, "ctc", 0), rows("ab", "aabb", Value("string"))
    model = _model(made, False)[0]
    # a batch of narrower images gave 3 frames; its own image gives the 12 of the model
    shapes = row_shapes(model.train(), data, made, "image", "cpu", None)
    assert check_targets(data, made, model, (2, 3, 27), shapes) is None and model.training
    with pytest.raises(TrainingError, match="needs 6 frames; the model gives 3"):
        check_targets(data, made, model, (2, 3, 27))
    odd = rows("ab", "a-b", Value("string"))
    said: list[str] = []
    train(made, tmp_path / "odd", device="cpu", data=odd, progress=said.append)
    assert any("1 of the 12 targets have characters" in line for line in said)
    found = _targets(made, odd, None, model)
    assert found.status == "warn" and "1 of the 12 targets" in found.detail


def test_bce_refuses_what_is_not_a_label() -> None:
    kept = multilabel_targets([[1, 0, -1, None, float("nan")]])
    assert torch.equal(kept.isnan(), torch.tensor([[False, False, True, True, True]]))
    for wrong in (2, 255, 0.9):
        with pytest.raises(LossError, match="1, 0, -1 and null"):
            multilabel_targets([[1, wrong]])
