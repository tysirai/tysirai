"""The metric cards agree with the metric names and the constants of the code."""

from __future__ import annotations

import pytest

from tysirai.eval.metrics.card import card_for, metric_cards
from tysirai.eval.metrics.classification import BINARY_METRICS
from tysirai.eval.metrics.multiclass import MULTICLASS_METRICS
from tysirai.eval.metrics.segmentation import SEGMENTATION_METRICS
from tysirai.eval.metrics.vqa import VQA_METRICS
from tysirai.eval.protocol import CLASS_METRICS, NUMBER_METRICS, TEXT_METRICS
from tysirai.runs.leaderboard.build import NUMERIC_PER_SAMPLE, PER_SAMPLE
from tysirai.runs.leaderboard.spec import LOWER_IS_BETTER

NAMES = {
    "text": TEXT_METRICS,
    "number": (*NUMBER_METRICS, *CLASS_METRICS, "cs@5"),
    "binary": BINARY_METRICS,
    "multiclass": MULTICLASS_METRICS,
    "multilabel": ("auroc_mean", "auroc_edema"),
    "detection": ("ap", "ap@hard"),
    "verification": ("eer", "eer_roc", "tar@far1"),
    "segmentation": SEGMENTATION_METRICS,
    "vqa": VQA_METRICS,
}
PAIRS = [(family, name) for family, names in NAMES.items() for name in names]


@pytest.mark.parametrize(("family", "name"), PAIRS)
def test_every_metric_name_has_one_card(family: str, name: str) -> None:
    card_for(family, name)  # raises unless exactly one card matches


def test_every_card_is_used() -> None:
    assert {card_for(*pair).name for pair in PAIRS} == set(metric_cards())


def test_direction_agrees_with_the_boards() -> None:
    # hd95 is lower too; the boards do not know it yet (no segmentation board)
    lower = {c.name for c in metric_cards().values() if c.direction == "lower"}
    assert lower >= LOWER_IS_BETTER
    assert lower - LOWER_IS_BETTER == {"eer", "eer_roc", "hd95"}


def test_per_sample_agrees_with_the_boards() -> None:
    cards = metric_cards()
    for name, column in PER_SAMPLE.items():
        assert cards[name].per_sample == column
    for name in NUMERIC_PER_SAMPLE:
        assert cards[name].per_sample is not None
    assert all(c.aggregate == "mean" for c in cards.values() if c.per_sample)


def test_a_segmentation_protocol_gets_the_pixel_card() -> None:
    assert card_for("segmentation", "accuracy").name == "pixel_accuracy"
    assert card_for("binary", "accuracy").name == "accuracy"
    with pytest.raises(KeyError):
        card_for("text", "accuracy")


def test_the_reference_page_lists_every_card() -> None:
    from pathlib import Path

    page = (Path(__file__).parents[2] / "docs/reference/metrics.md").read_text(encoding="utf-8")
    assert all(f"| `{name}` |" in page for name in metric_cards())
