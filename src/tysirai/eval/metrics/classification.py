"""Metrics of binary classification, the positive class being 1 (a blink, for example).

- `accuracy`, `precision`, `recall`, `f1`, `specificity` (TN / (TN + FP)), from the counts
  `tp`, `fp`, `tn`, `fn`; a zero denominator gives 0, as scikit-learn with `zero_division=0`.
- By a layer (`by`): the same metrics per value of the layer (left and right eye), and
  `f1_macro_by`, the mean F1 over the values.
- A sample without a prediction is wrong (metric cards, `missing: wrong`): it counts as the
  other class of its label, a false negative or a false positive. With no prediction at all,
  the metrics are unavailable.
- `f1_interval`: 95% percentile bootstrap of F1, 2,000 resamples, NumPy `default_rng(0)`.
  Resampling the samples with replacement draws the four counts from a multinomial over the
  cells of the confusion table, so the interval is drawn from the counts directly. With clusters
  (the images of one patient) whole clusters are drawn, and their counts are summed.
- `multiclass_metrics`, for more than two classes: `accuracy` and `f1_macro`, the mean F1 over
  the classes that are a label or a prediction (as scikit-learn `f1_score(average="macro")`).

Built on: numpy.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "BINARY_METRICS",
    "BinaryScores",
    "binary_counts",
    "binary_metrics",
    "multiclass_metrics",
    "score_binary",
]

BINARY_METRICS = ("accuracy", "precision", "recall", "f1", "specificity", "f1_macro_by")
BOOTSTRAP = 2000


def binary_counts(predictions: np.ndarray, labels: np.ndarray) -> dict[str, int]:
    """`tp`, `fp`, `tn`, `fn` and `n` of 0/1 predictions against 0/1 labels."""
    p, y = np.asarray(predictions) == 1, np.asarray(labels) == 1
    tp, fp = int(np.sum(p & y)), int(np.sum(p & ~y))
    fn, tn = int(np.sum(~p & y)), int(np.sum(~p & ~y))
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "n": tp + fp + tn + fn}


def multiclass_metrics(predictions: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """`accuracy` and `f1_macro` of class predictions against class labels."""
    p, y = np.asarray(predictions), np.asarray(labels)
    f1 = []
    for c in np.union1d(p, y):
        tp = int(((p == c) & (y == c)).sum())
        f1.append(_ratio(2 * tp, int((p == c).sum()) + int((y == c).sum())))
    return {"accuracy": float((p == y).mean()), "f1_macro": float(np.mean(f1))}


def _ratio(a: float, b: float) -> float:
    return a / b if b else 0.0


def binary_metrics(counts: dict[str, int]) -> dict[str, float]:
    """The five metrics of a confusion table."""
    tp, fp, tn, fn = counts["tp"], counts["fp"], counts["tn"], counts["fn"]
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    return {
        "accuracy": _ratio(tp + tn, tp + fp + tn + fn),
        "precision": precision,
        "recall": recall,
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),  # = 2PR / (P + R), and 0 when both are 0
        "specificity": _ratio(tn, tn + fp),
    }


def _f1_interval(
    pred: np.ndarray, true: np.ndarray, clusters: np.ndarray | None
) -> tuple[float, float] | None:
    n = len(true)
    if n == 0 or (clusters is not None and np.unique(clusters).size < 2):
        return None
    rng = np.random.default_rng(0)
    if clusters is None:
        counts = binary_counts(pred, true)
        cells = np.array([counts["tp"], counts["fp"], counts["tn"], counts["fn"]]) / n
        tp, fp, _, fn = rng.multinomial(n, cells, size=BOOTSTRAP).T
    else:
        k = int(clusters.max()) + 1
        draws = rng.multinomial(k, np.full(k, 1 / k), size=BOOTSTRAP)
        cells = [(pred == 1) & (true == 1), (pred == 1) & (true == 0), (pred == 0) & (true == 1)]
        tp, fp, fn = (draws @ np.bincount(clusters[c], minlength=k) for c in cells)
    denominator = 2 * tp + fp + fn
    f1 = np.divide(2 * tp, denominator, out=np.zeros(BOOTSTRAP), where=denominator > 0)
    low, high = np.percentile(f1, [2.5, 97.5])
    return float(low), float(high)


@dataclass
class BinaryScores:
    """Scores of one dataset of binary predictions."""

    n: int
    """Samples with a prediction."""
    total: int
    """Samples of the dataset."""
    failures: int = 0
    """Samples without a prediction; scored as wrong."""
    counts: dict[str, int] = field(default_factory=dict)
    values: dict[str, float | None] = field(default_factory=dict)
    interval: tuple[float, float] | None = None
    """95% bootstrap interval of F1."""
    by: dict[str, dict[str, float | int]] = field(default_factory=dict)
    """Value of the `by` layer to its counts and metrics."""

    def get(self, metric: str) -> float | None:
        return self.values[metric]

    def as_dict(self) -> dict[str, object]:
        out: dict[str, object] = {**self.counts, **self.values}  # counts["n"]: all samples
        out |= {"n": self.n, "total": self.total, "failures": self.failures}
        if self.interval is not None:
            out["f1_interval"] = list(self.interval)
        if self.by:
            out["by"] = self.by
        return out


def score_binary(
    predictions: list[float | None],
    labels: list[float],
    *,
    metrics: list[str],
    by: list[str] | None = None,
    names: Mapping[str, str] | None = None,
    clusters: np.ndarray | None = None,
) -> BinaryScores:
    """Score one dataset: `predictions[i]` 0 or 1 (`None` when the model gave none), `labels[i]`
    0 or 1, and `by[i]` the value of the `by` layer of sample `i`, needed by `f1_macro_by`. The
    samples are grouped by that value; `names` gives the name shown for a value, and two values
    may not be shown under one name. With `clusters`, the cluster number of each sample, the
    interval draws whole clusters; one cluster gives no interval."""
    if "f1_macro_by" in metrics and by is None:
        raise ValueError("f1_macro_by needs the values of the `by` layer")
    sizes = {len(x) for x in (predictions, labels, by, clusters) if x is not None}
    if len(sizes) > 1:
        raise ValueError(
            f"predictions, labels, by and clusters have different lengths: {sorted(sizes)}"
        )
    kept = [i for i, p in enumerate(predictions) if p is not None]
    given = [*labels, *(p for p in predictions if p is not None)]
    bad = sorted({repr(v) for v in given if v not in (0, 1)})
    if bad:  # checked before any conversion: 0.9 is not class 0
        raise ValueError(f"binary metrics take the classes 0 and 1, got {bad[:5]}")
    true = np.array(labels, dtype=np.int64)
    pred = np.array(
        [1 - y if p is None else p for p, y in zip(predictions, true, strict=True)], dtype=np.int64
    )
    counts = binary_counts(pred, true)
    every = binary_metrics(counts)
    per: dict[str, dict[str, float | int]] = {}
    if by is not None and kept:  # no scored sample: no group, metrics unavailable
        if any(v is None for v in by):  # "None" would join the missing values
            raise ValueError("by: a sample has no value of the layer")
        values = np.array([str(v) for v in by], dtype=object)
        groups, inverse = np.unique(values, return_inverse=True)
        shown = {g: (names or {}).get(g, g) for g in groups.tolist()}
        clash = sorted(n for n, k in Counter(shown.values()).items() if k > 1)
        if clash:
            raise ValueError(f"by: several values are shown as {clash}; rename them")
        order = np.argsort(inverse, kind="stable")  # one sort, then one slice per group
        ends = np.cumsum(np.bincount(inverse, minlength=len(groups)))[:-1]
        for value, rows in zip(groups.tolist(), np.split(order, ends), strict=True):
            part = binary_counts(pred[rows], true[rows])
            per[shown[value]] = {**part, **binary_metrics(part)}
    if per:
        every["f1_macro_by"] = float(np.mean([float(v["f1"]) for v in per.values()]))
    scored: dict[str, float | None] = {m: (every.get(m) if kept else None) for m in metrics}
    return BinaryScores(
        n=len(kept),
        total=len(predictions),
        failures=len(predictions) - len(kept),
        counts=counts,
        values=scored,
        interval=_f1_interval(pred, true, clusters) if kept else None,
        by=per,
    )
