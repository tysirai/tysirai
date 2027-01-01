"""Metrics of a model that may leave out the samples it is unsure about (#965)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from tysirai.eval.metrics.multiclass import score_multiclass
from tysirai.eval.protocol import Protocol, ProtocolError
from tysirai.eval.scorers import score_records

METRICS = ["aurc", "augrc", "accuracy@cov80", "coverage@err5"]


def score(probs: Any, labels: Any, metrics: list[str] | None = None, **kwargs: Any) -> Any:
    metrics = metrics or METRICS
    given = [None if p is None else list(p) for p in probs]
    options = {"resamples": 0, "primary": metrics[0]} | kwargs
    return score_multiclass(given, list(labels), k=len(next(p for p in given if p)),
                            metrics=metrics, **options)  # fmt: skip


def binary(confidence: list[float], right: list[int]) -> tuple[list[list[float]], list[int]]:
    """Two classes: class 0 is always chosen, with the given confidence."""
    return [[c, 1 - c] for c in confidence], [1 - r for r in right]


def noisy(n: int = 500, k: int = 4, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, k, n)
    logits = rng.normal(size=(n, k)) + 1.5 * np.eye(k)[labels]
    e = np.exp(logits)
    return e / e.sum(1, keepdims=True), labels


def test_the_values_by_hand() -> None:
    # answered in this order: right, right, wrong, right, wrong
    probs, labels = binary([0.95, 0.9, 0.8, 0.7, 0.6], [1, 1, 0, 1, 0])
    found = score(probs, labels, ["aurc", "augrc", "accuracy@cov60", "accuracy@cov61",
                                  "coverage@err25", "coverage@err5", "coverage@err40"])  # fmt: skip
    assert found.get("aurc") == pytest.approx((0 + 0 + 1 / 3 + 1 / 4 + 2 / 5) / 5)
    assert found.get("augrc") == pytest.approx((0 + 0 + 0.5 + 1 + 1.5) / 25)
    assert found.get("accuracy@cov60") == pytest.approx(2 / 3)
    assert found.get("accuracy@cov61") == pytest.approx(3 / 4)  # a part of a sample is a sample
    assert found.get("coverage@err25") == 0.8  # 1 of 4 is 25%, after 1 of 3
    assert found.get("coverage@err5") == 0.4
    assert found.get("coverage@err40") == 1.0


def test_a_model_that_is_always_right_and_one_that_never_is() -> None:
    probs, labels = binary([0.9, 0.8, 0.7], [1, 1, 1])
    assert [score(probs, labels).get(m) for m in METRICS] == [0, 0, 1, 1]
    probs, labels = binary([0.9, 0.8, 0.7], [0, 0, 0])
    assert [score(probs, labels).get(m) for m in METRICS] == [1, 0.5, 0, 0]


def test_equal_confidences_are_taken_together() -> None:
    probs, labels = binary([0.7] * 10, [1] * 7 + [0] * 3)
    found = score(probs, labels, [*METRICS, "coverage@err30"])
    assert found.get("aurc") == pytest.approx(0.3)  # the error of the model
    assert found.get("augrc") == pytest.approx(0.15)
    assert found.get("accuracy@cov80") == pytest.approx(0.7)
    assert found.get("coverage@err5") == 0  # no limit on the confidence keeps a part of them
    assert found.get("coverage@err30") == 1


def test_the_order_of_the_files_does_not_count() -> None:
    probs, labels = noisy()
    probs = np.round(probs, 1)  # many equal confidences
    probs[:, 0] += 1 - probs.sum(1)
    probs = np.clip(probs, 0, 1)
    probs /= probs.sum(1, keepdims=True)
    probs = np.round(probs, 6)
    order = np.random.default_rng(1).permutation(len(labels))
    assert score(probs, labels).as_dict() == score(probs[order], labels[order]).as_dict()


def test_only_the_order_of_the_confidences_counts() -> None:
    probs, labels = noisy(k=2)
    top = probs.argmax(1)
    flat = 0.5 + (probs.max(1) - 0.5) ** 3  # another confidence, the same order and classes
    other = np.where(np.eye(2)[top] == 1, flat[:, None], 1 - flat[:, None])
    assert score(probs, labels).values == score(other, labels).values


def test_accuracy_on_every_sample_is_the_accuracy() -> None:
    probs, labels = noisy()
    found = score(probs, labels, ["accuracy", "accuracy@cov100", "accuracy@cov1"])
    assert found.get("accuracy@cov100") == found.get("accuracy") < found.get("accuracy@cov1")


def test_augrc_is_the_formula_of_the_paper() -> None:
    """Traub et al. (2024), equation 7, with the AUROC of telling right from wrong answers."""
    metrics = pytest.importorskip("sklearn.metrics")
    for digits in (12, 1):  # without and with equal confidences
        probs, labels = noisy(k=2)
        top = np.round(probs.max(1), digits)
        probs = np.where(np.eye(2)[probs.argmax(1)] == 1, top[:, None], 1 - top[:, None])
        right = probs.argmax(1) == labels
        acc, auroc = right.mean(), metrics.roc_auc_score(right, probs.max(1))
        want = (1 - auroc) * acc * (1 - acc) + (1 - acc) ** 2 / 2
        assert score(probs, labels).get("augrc") == pytest.approx(want)


def test_a_missing_answer_comes_last_and_is_wrong() -> None:
    probs, labels = binary([0.9, 0.8, 0.51, 0.51], [1, 1, 1, 1])
    given: list[Any] = [None, *probs]
    found = score(given, [0, *labels], [*METRICS, "accuracy", "coverage@err20"])
    assert found.failures == 1 and found.get("accuracy") == 0.8
    assert found.get("accuracy@cov80") == 1
    assert found.get("aurc") == pytest.approx((1 / 5) / 5)
    assert found.get("coverage@err20") == 0.8  # it is not answered, whatever the limit
    curve = found.as_dict()["error_at_coverage"]
    assert curve[15] == 0 and curve[-1] == pytest.approx(0.2)


def test_the_curve_is_saved_with_these_metrics_only() -> None:
    probs, labels = noisy()
    curve = score(probs, labels).as_dict()["error_at_coverage"]
    assert len(curve) == 20  # at 5%, 10%, ... 100% of the samples
    found = score(probs, labels, ["accuracy", "accuracy@cov5", "accuracy@cov50"])
    assert curve[0] == pytest.approx(1 - found.get("accuracy@cov5"))
    assert curve[9] == pytest.approx(1 - found.get("accuracy@cov50"))
    assert curve[-1] == pytest.approx(1 - found.get("accuracy"))
    assert "error_at_coverage" not in score(probs, labels, ["accuracy"]).as_dict()


def protocol(metrics: list[str]) -> dict[str, Any]:
    return {
        "protocol": "protocol/2", "name": "toy/kinds", "version": "v1", "title": "Toy",
        "task": "toy/kinds", "inputs": {"images": "image"}, "target": "label",
        "prediction": "cls:probs", "preprocessing": "none", "metrics": metrics,
        "primary": metrics[0], "multiclass": {"classes": ["a", "b", "c", "d"]},
        "groups": {"all": {"title": "All"}},
        "datasets": [{"name": "test", "dataset": "lab/Toy@v1", "split": "test", "group": "all"}],
    }  # fmt: skip


def test_a_protocol_and_the_interval_of_whole_patients() -> None:
    spec = Protocol.parse(protocol(METRICS))
    probs, labels = noisy(120)
    records = [
        {"sample_id": str(i), "prediction": p.tolist(), "label": int(y)}
        for i, (p, y) in enumerate(zip(probs, labels, strict=True))
    ]
    scores, line = score_records(spec, spec.datasets[0], records, cluster=None)
    found = scores.as_dict()
    low, high = found["aurc_interval"]
    assert low < found["aurc"] < high and line.startswith("aurc ")
    patients = np.arange(120) // 6
    wide = score(probs, labels, resamples=300, clusters=patients).as_dict()["aurc_interval"]
    assert wide != [low, high]
    averages = spec.averages({"test": scores})
    assert averages["all"]["aurc"] == found["aurc"]


@pytest.mark.parametrize(
    "metric", ["accuracy@cov0", "accuracy@cov101", "coverage@err0", "coverage@err100", "aurc@5"]
)
def test_wrong_names_are_refused(metric: str) -> None:
    with pytest.raises(ProtocolError):
        Protocol.parse(protocol([metric]))


def test_these_metrics_need_probabilities_of_one_class() -> None:
    data = protocol(["aurc"])
    del data["multiclass"]
    with pytest.raises(ProtocolError, match="multiclass"):
        Protocol.parse(data)


def test_a_resample_of_a_board_is_the_metric_on_the_drawn_samples() -> None:
    from tysirai.eval.metrics.multiclass import _metric, fill_missing
    from tysirai.runs.leaderboard.build import _resampled_multiclass

    probs, labels = noisy(60)
    answered = np.arange(60) % 10 > 0
    weights = np.random.default_rng(0).multinomial(60, np.full(60, 1 / 60), size=5)
    for metric in METRICS:
        filled = fill_missing(probs, labels, answered, metric)
        drawn = [np.repeat(np.arange(60), w) for w in weights]
        want = [_metric(metric, filled[i], labels[i]) for i in drawn]
        part = (filled, labels, answered, metric, np.ones(60))
        got = _resampled_multiclass(part, weights)
        assert got == pytest.approx(want)
