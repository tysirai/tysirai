"""The metric cards agree with the metric names of the code, and the boards read them."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from tysirai.eval.metrics.card import (
    MetricCard,
    card_for,
    in_family,
    metric_cards,
    per_sample_of,
)
from tysirai.eval.metrics.classification import BINARY_METRICS
from tysirai.eval.metrics.coco import METRICS as COCO_METRICS
from tysirai.eval.metrics.multiclass import CALIBRATION_METRICS, MULTICLASS_METRICS
from tysirai.eval.metrics.segmentation import SEGMENTATION_METRICS
from tysirai.eval.metrics.vqa import VQA_METRICS
from tysirai.eval.protocol import CLASS_METRICS
from tysirai.runs.leaderboard.spec import Primary

NAMES = {
    "text": ("word_accuracy", "one_minus_ned"),
    "number": ("mae", "epsilon_error", *CLASS_METRICS, "cs@5"),
    "binary": BINARY_METRICS,
    "multiclass": (
        *MULTICLASS_METRICS,
        *CALIBRATION_METRICS,
        "aurc",
        "augrc",
        "accuracy@cov80",
        "coverage@err5",
    ),
    "multilabel": (
        "auroc_mean",
        "auroc_edema",
        "ece_mean",
        "ece_edema",
        "brier_mean",
        "brier_edema",
    ),
    "detection": ("ap", "ap@hard", *COCO_METRICS),
    "verification": ("eer", "eer_roc", "tar@far1", "tar@far0.01", "min_dcf@0.01"),
    "segmentation": SEGMENTATION_METRICS,
    "vqa": VQA_METRICS,
    "generation": ("frechet", "mmd"),
}
PAIRS = [(family, name) for family, names in NAMES.items() for name in names]


@pytest.mark.parametrize(("family", "name"), PAIRS)
def test_every_metric_name_has_one_card(family: str, name: str) -> None:
    card_for(family, name)  # raises unless exactly one card matches


def test_every_card_is_used() -> None:
    assert {card_for(*pair).name for pair in PAIRS} == set(metric_cards())


def test_the_boards_read_direction_and_per_sample_from_the_cards() -> None:
    assert [Primary(metric=m).lower_is_better for m in ("mae", "eer", "hd95", "cs@5", "ap")] == [
        True, True, True, False, False,
    ]  # fmt: skip
    with pytest.raises(ValueError, match="no metric card"):  # no silent highest-first
        Primary(metric="unknown")
    assert per_sample_of("word_accuracy") == "correct"  # a field of TextScores
    assert per_sample_of("mae") == "absolute_error"
    assert per_sample_of("exact_match_closed") == "samples"
    assert per_sample_of("accuracy") is None and per_sample_of("ap@hard") is None


def test_a_pack_registers_its_cards_by_entry_point() -> None:
    from importlib.metadata import entry_points

    points = {p.name: p.value for p in entry_points(group="tysirai.metrics")}
    assert points["age"] == "tysirai.packs.age.metrics"
    assert in_family("number", "epsilon_error")


def test_cards_of_an_outside_package_are_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from importlib.metadata import EntryPoint

    from tysirai.eval.metrics import card

    text = (Path(card.__file__).parent / "cards" / "mae.yaml").read_text(encoding="utf-8")
    (tmp_path / "outside_cards").mkdir()
    (tmp_path / "outside_cards" / "rmse.yaml").write_text(
        text.replace("name: mae", "name: rmse"), encoding="utf-8"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    point = EntryPoint(name="outside", value="outside_cards", group="tysirai.metrics")
    monkeypatch.setattr(card, "entry_points", lambda group: [point])
    card._registry.cache_clear()
    try:
        assert "rmse" in card.metric_cards()
        assert "epsilon_error" not in card.metric_cards()  # read from the entry points only
    finally:
        card._registry.cache_clear()


def test_formula_and_symbols_come_together() -> None:
    data = card_for("number", "mae").model_dump()
    assert data["formula"] and data["symbols"]
    for change, message in (
        ({"symbols": {}}, "come together"),
        ({"formula": None}, "come together"),
        ({"symbols": {"z": "nothing"}}, "not in the formula"),
    ):
        with pytest.raises(ValueError, match=message):
            MetricCard.model_validate(data | change)


def test_a_segmentation_protocol_gets_the_pixel_card() -> None:
    assert card_for("segmentation", "accuracy").name == "pixel_accuracy"
    assert card_for("binary", "accuracy").name == "accuracy"
    with pytest.raises(KeyError):
        card_for("text", "accuracy")


def test_the_reference_page_has_the_formulas_of_the_cards() -> None:
    script = Path(__file__).parents[2] / "scripts" / "metric_formulas.py"
    done = subprocess.run(
        [sys.executable, str(script), "--check"], capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_the_reference_page_lists_every_card() -> None:
    page = (Path(__file__).parents[2] / "docs/reference/metrics.md").read_text(encoding="utf-8")
    assert all(f"| `{name}` |" in page for name in metric_cards())
