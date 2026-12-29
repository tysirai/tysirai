"""`loss.label_smoothing` (#822): the smoothed targets of the `cross_entropy` loss."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from tysirai.train.losses import make_loss
from tysirai.train.recipe import Recipe


def recipe(**loss: Any) -> Recipe:
    return Recipe.model_validate(
        {
            "recipe": "recipe/1", "model": "graph.json",
            "data": {"train": [{"dataset": "toy/Images@v1", "split": "train"}], "target": "label"},
            "loss": {"type": "cross_entropy", "logits": "net:logits", **loss},
            "optimizer": {"name": "sgd", "lr": 0.1}, "steps": 1, "batch_size": 2,
        }
    )  # fmt: skip


def test_the_loss_is_that_of_the_smoothed_targets() -> None:
    scores, targets = torch.randn(5, 4, generator=torch.Generator().manual_seed(0)), [0, 3, 1, 1, 2]
    smoothed = 0.9 * torch.eye(4)[targets] + 0.1 / 4
    want = -(smoothed * scores.log_softmax(-1)).sum(-1).mean()
    got = make_loss("cross_entropy", None, "x:y", None, 0.1)(scores, targets)  # type: ignore[arg-type]
    torch.testing.assert_close(got, want)


def test_what_a_recipe_may_say() -> None:
    made = recipe().loss
    assert made is not None and made.label_smoothing == 0
    assert recipe(label_smoothing=0.1).loss != made
    for value in (-0.1, 1, float("nan"), True):
        with pytest.raises(ValueError, match="label_smoothing"):
            recipe(label_smoothing=value)
    with pytest.raises(ValueError, match="label_smoothing is for the cross_entropy loss only"):
        recipe(type="l1", label_smoothing=0.1)
