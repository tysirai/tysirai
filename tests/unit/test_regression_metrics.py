"""Numeric metrics against values computed by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tysirai.eval.metrics.regression import (
    class_of,
    cumulative_score,
    epsilon_error,
    group_names,
    mae_by_group,
    mae_by_layer,
    score_numbers,
)

PRED = [10.0, 25.0, 30.0, 52.0, 71.0]
TRUE = [12.0, 20.0, 30.0, 45.0, 70.0]
# absolute errors: 2, 5, 0, 7, 1 -> MAE 15 / 5 = 3.0; within 5 years: 4 of 5


def test_mae_and_cumulative_score() -> None:
    scores = score_numbers(PRED, TRUE, metrics=["mae", "cs@5", "cs@1"])
    assert scores.values == {"mae": 3.0, "cs@5": 0.8, "cs@1": 0.4}
    assert (scores.n, scores.total, scores.no_face, scores.failures) == (5, 5, 0, 0)
    assert cumulative_score(np.array([3.0]), np.array([0.0]), 3) == 1.0  # the bound is included


def test_epsilon_error() -> None:
    # x = mu + sigma: 1 - exp(-1/2); x = mu: 0; sigma = 0 and x != mu: 1
    value = epsilon_error(
        np.array([12.0, 20.0, 5.0]), np.array([10.0, 20.0, 4.0]), np.array([2.0, 3.0, 0.0])
    )
    assert value == pytest.approx((1 - math.exp(-0.5) + 0 + 1) / 3)
    assert epsilon_error(np.array([4.0]), np.array([4.0]), np.array([0.0])) == 0.0
    with pytest.raises(ValueError, match="negative"):
        epsilon_error(np.array([1.0]), np.array([1.0]), np.array([-1.0]))


def test_mae_by_group() -> None:
    assert group_names([0, 13, 20]) == ["0-12", "13-19", "20+"]
    groups = mae_by_group(np.array(PRED), np.array(TRUE), [0, 13, 40])
    # 0-12: label 12 (error 2); 13-39: labels 20, 30 (errors 5, 0); 40+: 45, 70 (errors 7, 1)
    assert groups == {
        "0-12": {"n": 1, "mae": 2.0},
        "13-39": {"n": 2, "mae": 2.5},
        "40+": {"n": 2, "mae": 4.0},
    }
    assert mae_by_group(np.array([1.0]), np.array([5.0]), [10])["10+"] == {"n": 0, "mae": None}


def test_mae_by_layer() -> None:
    # errors 2, 5, 0, 7, 1; the third sample has no value and is in no group
    values = ["m", "f", None, "f", "m"]
    assert mae_by_layer(np.array(PRED), np.array(TRUE), values) == {
        "f": {"n": 2, "mae": 6.0},
        "m": {"n": 2, "mae": 1.5},
    }
    found = [True, True, True, False, True]  # the fourth sample is not scored
    layers = {"sex": values, "eyes": [None] * 5, "skin": ["a", "a", "a", "b", "a"]}
    scores = score_numbers(PRED, TRUE, metrics=["mae"], found=found, layers=layers)
    assert scores.as_dict()["mae_by_layer"] == {  # eyes: no value; skin b: not scored, kept
        "sex": {"f": {"n": 1, "mae": 5.0}, "m": {"n": 2, "mae": 1.5}},
        "skin": {"a": {"n": 4, "mae": 2.0}, "b": {"n": 0, "mae": None}},
    }
    with pytest.raises(ValueError, match="share a text"):
        score_numbers(PRED, TRUE, metrics=["mae"], layers={"sex": [1, "1", None, 1, 1]})
    assert "mae_by_layer" not in score_numbers(PRED, TRUE, metrics=["mae"]).as_dict()
    with pytest.raises(ValueError, match="one value per sample"):
        score_numbers(PRED, TRUE, metrics=["mae"], layers={"sex": values[:2]})


def test_missing_faces_and_failures_are_counted_not_scored() -> None:
    preds = [10.0, None, 99.0, 30.0]
    scores = score_numbers(
        preds, [12.0, 20.0, 30.0, 30.0], metrics=["mae"], found=[True, True, False, True]
    )
    # scored: samples 0 and 3 (errors 2 and 0); sample 1 has no number, sample 2 no face
    assert (scores.n, scores.total, scores.no_face, scores.failures) == (2, 4, 1, 1)
    assert scores.values["mae"] == 1.0
    assert score_numbers([None], [1.0], metrics=["mae"]).values == {"mae": None}


def test_clip_bounds_the_predictions() -> None:
    scores = score_numbers([-5.0, 130.0], [0.0, 120.0], metrics=["mae"], clip=(0.0, 120.0))
    assert scores.values["mae"] == 0.0


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="one entry per sample"):
        score_numbers([1.0], [1.0, 2.0], metrics=["mae"])
    with pytest.raises(ValueError, match="standard deviations"):
        score_numbers([1.0], [1.0], metrics=["epsilon_error"])
    with pytest.raises(ValueError, match="unknown metric"):
        score_numbers([1.0], [1.0], metrics=["rmse"])


def test_non_finite_values() -> None:
    scores = score_numbers([math.nan, math.inf, 12.0], [10.0, 10.0, 10.0], metrics=["mae"])
    assert (scores.n, scores.failures, scores.values["mae"]) == (1, 2, 2.0)
    with pytest.raises(ValueError, match="finite"):
        score_numbers([1.0], [math.nan], metrics=["mae"])
    with pytest.raises(ValueError, match="finite"):
        score_numbers([1.0], [1.0], metrics=["epsilon_error"], stds=[math.inf])


def test_class_accuracy_and_one_off() -> None:
    edges = [0, 3, 10, 20, 30]  # classes 0-2, 3-9, 10-19, 20-29, 30+
    labels = [1.0, 3.0, 9.0, 25.0, 80.0]
    assert class_of(np.array(labels), edges).tolist() == [0, 1, 1, 3, 4]
    # predicted classes: right, right, two away, one away, right
    s = score_numbers(
        [0.0, 1.0, 3.0, 2.0, 4.0], labels, metrics=["class_accuracy", "one_off"], classes=edges
    )
    assert s.get("class_accuracy") == pytest.approx(3 / 5)
    assert s.get("one_off") == pytest.approx(4 / 5)
    # a label below the first edge is in no class: never right, not even one-off
    s = score_numbers(
        [0.0, 0.0], [5.0, 10.0], metrics=["class_accuracy", "one_off"], classes=[10, 20]
    )
    assert s.get("class_accuracy") == 0.5 and s.get("one_off") == 0.5
    with pytest.raises(ValueError, match="class edges"):
        score_numbers([0.0], [1.0], metrics=["class_accuracy"])
