"""Text metrics against the values of the DTR study (tests/fixtures/str/metrics.json)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tysirai.eval.metrics.text import normalize, one_minus_ned, score_texts

pytest.importorskip("rapidfuzz")

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "str" / "metrics.json"
REFERENCE = json.loads(FIXTURE.read_text(encoding="utf-8"))
CASES = REFERENCE["cases"]


@pytest.mark.parametrize("case", CASES, ids=[f"{c['prediction']}|{c['label']}" for c in CASES])
def test_equal_to_dtr(case: dict) -> None:
    pred, label = normalize(case["prediction"]), normalize(case["label"])
    assert [pred, label] == case["normalized"]
    assert (pred == label) is case["correct"]
    assert one_minus_ned(pred, label) == pytest.approx(case["one_minus_ned"], abs=1e-12)


def test_means_equal_to_dtr() -> None:
    scores = score_texts([c["prediction"] for c in CASES], [c["label"] for c in CASES])
    assert scores.n == len(CASES)
    assert scores.word_accuracy == pytest.approx(REFERENCE["mean"]["word_accuracy"], abs=1e-12)
    assert scores.one_minus_ned == pytest.approx(REFERENCE["mean"]["one_minus_ned"], abs=1e-12)
    assert scores.correct == tuple(c["correct"] for c in CASES)


def test_normalization_options() -> None:
    assert normalize("Molly's 7", lowercase=False, keep="A-Za-z") == "Mollys"
    assert normalize("Molly's", keep=None) == "molly's"
    assert normalize("ABC", lowercase=False, keep=None) == "ABC"


def test_score_errors() -> None:
    with pytest.raises(ValueError, match="predictions for"):
        score_texts(["a"], ["a", "b"])
    with pytest.raises(ValueError, match="no sample"):
        score_texts([], [])
