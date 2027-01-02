"""Metrics of single-label classification: each sample has one of K classes (K >= 2), and the
model gives one probability per class.

- The predicted class is the one of the highest probability (the first on ties, as
  `numpy.argmax`).
- `accuracy`: the share of samples whose predicted class is the label.
- `balanced_accuracy`: the mean recall over the classes that are a label (scikit-learn
  `balanced_accuracy_score`).
- `f1_macro`: the mean F1 over the classes that are a label or a prediction (scikit-learn
  `f1_score(average="macro")`).
- `quadratic_kappa`: Cohen's kappa of the predicted classes with quadratic weights, for
  ordered classes such as a disease grade (scikit-learn `cohen_kappa_score`); NaN when it is
  undefined (one class only in both the labels and the predictions).
- `auroc`: the mean one-vs-rest AUROC of the probabilities of each class, over the classes
  with both label values; with two classes, the AUROC of the probability of class 1 (the
  two columns may rank differently within the tolerance of the sum).
- `ece` and `brier`: the expected calibration error (15 bins of the highest probability) and
  the Brier score (`tysirai.eval.metrics.calibration`); not in the default list.

A sample without a prediction is scored as its metric card says (`missing`, decision 64):
`wrong` (the accuracy-type metrics) gives it a probability of 1 on the class after its label;
`worst` gives it the worst answer for that sample: for `quadratic_kappa` the class farthest from
its label, for `auroc` a score of -1 on its class and 2 on every other, outside the
probabilities (`fill_missing`).

Only the metrics asked for are computed: `auroc` and `quadratic_kappa` need scikit-learn.

`score_multiclass` scores one dataset of a protocol: the predictions (one probability per
class, or `None` when the model gave none) and the labels (the class numbers 0 to K-1), with
`<primary>_interval`, the 95% percentile bootstrap interval of the primary metric (2,000
resamples of the samples, NumPy `default_rng(0)`); for `accuracy`, the exact binomial interval
(`tysirai.eval.stats.proportion_ci`).

Built on: scikit-learn (`roc_auc_score`, through `class_aurocs`, and `cohen_kappa_score`), numpy.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from tysirai.eval.metrics.classification import multiclass_metrics as _accuracy_f1
from tysirai.eval.metrics.multilabel import class_aurocs
from tysirai.eval.metrics.selective import SELECTIVE, error_curve, selective

__all__ = [
    "CALIBRATION_METRICS",
    "MULTICLASS_METRICS",
    "MulticlassScores",
    "fill_missing",
    "multiclass_scores",
    "quadratic_kappa",
    "score_multiclass",
    "whole_softmax",
]

MULTICLASS_METRICS = ("accuracy", "balanced_accuracy", "f1_macro", "auroc", "quadratic_kappa")
CALIBRATION_METRICS = ("ece", "brier")
BOOTSTRAP = 2000
TOLERANCE = 1e-3
"""Largest distance of the sum of the probabilities of a sample from 1."""
NOT_PROBABILITIES = (
    "the scores are not probabilities (each in [0, 1], summing to 1): give the softmax"
)


def multiclass_scores(
    probs: np.ndarray, labels: np.ndarray, metrics: Sequence[str] = MULTICLASS_METRICS
) -> dict[str, float]:
    """The `metrics` of `(N, K)` probabilities against `(N,)` class numbers; `auroc` is NaN
    when no class has both label values."""
    p, y = _check(probs, labels)
    return {m: _metric(m, p, y) for m in metrics}


def _metric(name: str, p: np.ndarray, y: np.ndarray) -> float:
    if name == "auroc":
        aurocs = class_aurocs(p, np.eye(p.shape[1])[y])
        if p.shape[1] == 2:
            return float(aurocs[1])
        defined = aurocs[~np.isnan(aurocs)]
        return float(defined.mean()) if defined.size else float("nan")
    if name in CALIBRATION_METRICS:
        from tysirai.eval.metrics import calibration

        return calibration.ece(p, y) if name == "ece" else calibration.brier(p, y)
    if SELECTIVE.fullmatch(name):
        return selective(name, p, y)
    predicted = p.argmax(axis=1)
    if name == "quadratic_kappa":
        return quadratic_kappa(y, predicted, p.shape[1])
    if name == "balanced_accuracy":
        return float(np.mean([(predicted[y == c] == c).mean() for c in np.unique(y)]))
    if name in ("accuracy", "f1_macro"):
        return _accuracy_f1(predicted, y)[name]
    raise ValueError(f"{name!r} is not a single-label metric")


def quadratic_kappa(
    labels: np.ndarray, predicted: np.ndarray, k: int, weights: np.ndarray | None = None
) -> float:
    """Cohen's kappa with quadratic weights over the classes 0 to `k`-1, with optional sample
    `weights` (the draws of a board); NaN when undefined: with quadratic weights, only when
    the labels and the predictions of the counted samples are one and the same class."""
    from sklearn.metrics import cohen_kappa_score

    counted = slice(None) if weights is None else np.asarray(weights) > 0
    if np.unique(np.concatenate([labels[counted], predicted[counted]])).size < 2:
        return float("nan")  # checked here: no warning filter is changed, for any thread
    value = cohen_kappa_score(
        labels, predicted, labels=list(range(k)), weights="quadratic", sample_weight=weights
    )
    return float(value)


@dataclass
class MulticlassScores:
    """Scores of one dataset of single-label predictions."""

    n: int
    """Samples with a prediction."""
    total: int
    """Samples of the dataset."""
    primary: str
    failures: int = 0
    """Samples without a prediction; scored by the `missing` field of each metric card."""
    values: dict[str, float | None] = field(default_factory=dict)
    interval: tuple[float, float] | None = None
    """95% bootstrap interval of the primary metric."""
    curve: list[float] = field(default_factory=list)
    """The error on the 5%, 10%, ... 100% of the samples with the highest confidence, for a
    protocol with a metric of `tysirai.eval.metrics.selective`."""
    no_face: int | None = None
    """Samples that the protocol leaves out, since its prefix found nothing in them."""

    def get(self, metric: str) -> float | None:
        return self.values[metric]

    def as_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"n": self.n, "total": self.total, "failures": self.failures}
        if self.no_face is not None:
            out["no_face"] = self.no_face
        out |= self.values
        if self.interval is not None:
            out[f"{self.primary}_interval"] = list(self.interval)
        if self.curve:
            out["error_at_coverage"] = self.curve
        return out


def score_multiclass(
    predictions: Sequence[Sequence[float] | None],
    labels: Sequence[int],
    *,
    k: int,
    metrics: Sequence[str],
    primary: str,
    resamples: int = BOOTSTRAP,
    clusters: np.ndarray | None = None,
) -> MulticlassScores:
    """Score one dataset: `predictions[i]` one probability per class (`None` when the model
    gave none), `labels[i]` the class number. Scores that are not probabilities (a value out of
    [0, 1], or a sum above 1) are refused, never turned into probabilities: the AUROC of
    logits is not the AUROC of their softmax. A sum below 1 is that of a model with classes that
    the protocol does not have (#1162); `whole_softmax` refuses it for the others. With `clusters`,
    the cluster number of each sample (the patient), the interval draws whole clusters; one
    cluster gives no interval."""
    from tysirai.eval.stats import proportion_ci, resampled_ci, row_resamples

    total = len(predictions)
    if len(labels) != total:
        raise ValueError(f"{total} predictions for {len(labels)} labels")
    answered = np.array(
        [p is not None and np.isfinite(np.asarray(p, float)).all() for p in predictions], bool
    )
    kept = int(answered.sum())
    if not total:
        return MulticlassScores(0, 0, primary, 0, dict.fromkeys(metrics))
    # no answer at all is still scored: each missing row is filled as its card says
    uniform = [1 / k] * k  # a placeholder that passes the checks; `fill_missing` replaces it
    rows = [p if ok else uniform for p, ok in zip(predictions, answered, strict=True)]
    if any(np.shape(r) != (k,) for r in rows):
        raise ValueError(f"expected {k} probabilities per sample, one per class")
    probs, truth = _check(np.array(rows, dtype=np.float64), np.array(labels))
    found = {m: _metric(m, fill_missing(probs, truth, answered, m), truth) for m in metrics}
    values = {m: (None if np.isnan(found[m]) else found[m]) for m in metrics}
    interval = None
    if resamples and primary == "accuracy" and total:  # each sample is right or wrong: no draws
        filled = fill_missing(probs, truth, answered, primary)
        interval = proportion_ci(filled.argmax(axis=1) == truth, clusters)
    elif resamples and (clusters is None or np.unique(clusters).size > 1):
        rng = np.random.default_rng(0)
        filled = fill_missing(probs, truth, answered, primary)
        draws = np.array(
            [
                _metric(primary, filled[i], truth[i])
                for i in row_resamples(total, clusters, resamples, rng)
            ]
        )
        if not np.isnan(draws).all():
            interval = resampled_ci(draws)
    asked = next((m for m in metrics if SELECTIVE.fullmatch(m)), None)
    curve = [] if asked is None else error_curve(fill_missing(probs, truth, answered, asked), truth)
    return MulticlassScores(kept, total, primary, total - kept, values, interval, curve)


def fill_missing(
    probs: np.ndarray, labels: np.ndarray, answered: np.ndarray, metric: str
) -> np.ndarray:
    """`probs` with the rows of the samples without a prediction (`answered` False) replaced
    as the card of `metric` says: `wrong`, a probability of 1 on the class after the label;
    `worst`, on the class farthest from the label for `quadratic_kappa`, and for `auroc` a score
    of -1 on the class of the label and 2 on every other. For the metrics of `selective`, a wrong
    class with a confidence below every probability: it is the last answer, not the surest."""
    from tysirai.eval.metrics.card import card_for

    missing = ~np.asarray(answered, dtype=bool)
    if not missing.any():
        return probs
    out = np.array(probs, dtype=np.float64)
    k = out.shape[1]
    rows = np.flatnonzero(missing)
    truth = np.asarray(labels)[rows]
    worst = card_for("multiclass", metric).missing == "worst"
    if SELECTIVE.fullmatch(metric):
        out[rows] = -2.0
        out[rows, (truth + 1) % k] = -1.0
    elif worst and metric == "auroc":
        out[rows] = 2.0
        out[rows, truth] = -1.0
    else:
        far = np.where(2 * truth < k, k - 1, 0)
        out[rows] = 0.0
        out[rows, far if worst else (truth + 1) % k] = 1.0  # one-hot on a wrong class
    return out


def _check(probs: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(probs, dtype=np.float64)
    raw = np.asarray(labels)
    if p.ndim != 2 or p.shape[1] < 2 or raw.shape != (len(p),):
        raise ValueError(f"probabilities {p.shape} and labels {raw.shape}: expected (N, K), (N,)")
    if raw.size and not np.array_equal(raw, np.round(raw)):
        raise ValueError("labels are class numbers, not fractions")
    y = raw.astype(np.int64)
    if y.size and (np.min(y) < 0 or np.max(y) >= p.shape[1]):
        raise ValueError(f"labels are class numbers 0 to {p.shape[1] - 1}")
    if p.size and (np.min(p) < 0 or np.max(p) > 1 or np.max(p.sum(axis=1)) > 1 + TOLERANCE):
        raise ValueError(NOT_PROBABILITIES)
    return p, y


def whole_softmax(rows: Sequence[Sequence[float] | None]) -> None:
    """Refuse the answers (`None` and values that are not finite aside) that are no softmax over
    all the classes of the model: called where the scores come in, before any is left out."""
    given = np.array([r for r in rows if r is not None and np.isfinite(r).all()], np.float64)
    if given.size and (
        np.min(given) < 0 or np.max(given) > 1 or np.max(np.abs(given.sum(axis=1) - 1)) > TOLERANCE
    ):
        raise ValueError(NOT_PROBABILITIES)
