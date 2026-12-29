"""Metrics of multi-label classification: each sample has 0, 1 or several of K classes.

- `auroc_<class>`: the area under the ROC curve of the scores of one class, over the samples
  whose label of that class is 0 or 1 (an uncertain or missing label is skipped). A class
  with only one label value among those samples has no AUROC (NaN).
- `auroc_mean`: the mean of the defined per-class AUROCs, the main metric of the chest X-ray
  boards (CheXNet, CheXpert).
- `ece_<class>` and `brier_<class>`: the calibration of the probabilities of one class against
  its positive label (`binary_ece` and `binary_brier` of `tysirai.eval.metrics.calibration`),
  over the answered samples whose label of that class is 0 or 1; `ece_mean` and `brier_mean`
  their means over the defined classes. Scores outside [0, 1] are refused: they are not
  probabilities.
- `auroc_resamples`: `auroc_mean` on bootstrap resamples of the samples (NumPy
  `default_rng(seed)`), for the interval of `tysirai.eval.stats.resampled_ci`.

A sample without a prediction is left out of the calibration metrics (`missing: excluded`) and
takes the worst score in the others (metric cards, `missing: worst`, #839): below every score of
the dataset on a class where it is positive, above every score where it is negative
(`fill_missing`), so no answer can score lower than a missing one.

Labels are an `(N, K)` array: 1 positive, 0 negative, any other value (NaN, -1) not scored.

`score_multilabel` scores one dataset of a protocol: the predictions (one score per class, or
`None` when the model gave none) and the labels, with `auroc_mean_interval`, the 95%
percentile interval of `auroc_resamples`.

Built on: scikit-learn (`roc_auc_score`), numpy.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "THRESHOLD_METRICS",
    "MultilabelScores",
    "auroc_resamples",
    "calibration_metrics",
    "class_aurocs",
    "fill_missing",
    "is_threshold_metric",
    "metric_name",
    "multilabel_metrics",
    "score_multilabel",
]

BOOTSTRAP = 2000


def class_aurocs(
    scores: np.ndarray, labels: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """The AUROC of each class, `(K,)`; NaN for a class without both label values. `weights`
    `(N,)` counts each sample (how often a bootstrap resample draws it; 0 leaves it out)."""
    from sklearn.metrics import roc_auc_score

    s, y = _check(scores, labels)
    w = np.ones(len(s)) if weights is None else np.asarray(weights, dtype=np.float64)
    out = np.full(s.shape[1], np.nan)
    for k in range(s.shape[1]):
        scored = ((y[:, k] == 0) | (y[:, k] == 1)) & (w > 0)
        truth, counts = y[scored, k], w[scored]
        if counts[truth == 1].sum() > 0 and counts[truth == 0].sum() > 0:
            out[k] = roc_auc_score(truth, s[scored, k], sample_weight=counts)
    return out


def multilabel_metrics(
    scores: np.ndarray, labels: np.ndarray, names: Sequence[str]
) -> dict[str, float]:
    """`auroc_mean` and `auroc_<name>` per class (the name in lower case, `_` for other
    characters: `Pleural Effusion` gives `auroc_pleural_effusion`)."""
    aurocs = class_aurocs(scores, labels)
    if len(names) != aurocs.size:
        raise ValueError(f"{len(names)} class names for {aurocs.size} classes")
    keys = [metric_name(n) for n in names]
    if len(set(keys)) != len(keys):
        raise ValueError(f"two class names give one metric name: {keys}")
    if RESERVED & set(keys):
        raise ValueError(
            f"a class name gives {sorted(RESERVED)}: the name of the mean or its interval"
        )
    return {"auroc_mean": _mean(aurocs), **{k: float(a) for k, a in zip(keys, aurocs, strict=True)}}


RESERVED = {"auroc_mean", "auroc_mean_interval"}
"""Keys of the mean and its interval: no class may give them."""


def metric_name(name: str, metric: str = "auroc") -> str:
    """The metric of one class: `Pleural_Thickening` gives `auroc_pleural_thickening`."""
    return f"{metric}_{re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')}"


CALIBRATION = ("ece", "brier")
THRESHOLD_METRICS = ("sensitivity", "specificity", "f1")
"""Metrics per class at a decision threshold, which `tysirai.eval.fit` takes from another run."""


def is_threshold_metric(name: str) -> bool:
    """`sensitivity_<class>`, `specificity_<class>`, `f1_<class>` or one of their means."""
    return name.startswith(tuple(f"{m}_" for m in THRESHOLD_METRICS))


def calibration_metrics(
    probs: np.ndarray, labels: np.ndarray, names: Sequence[str]
) -> dict[str, float]:
    """`ece_<name>` and `brier_<name>` per class, and their means `ece_mean` and `brier_mean`,
    of `(N, K)` probabilities against `(N, K)` labels (1, 0, other values not scored)."""
    from tysirai.eval.metrics.calibration import binary_brier, binary_ece

    p, y = _check(probs, labels)
    if p.size and (np.min(p) < 0 or np.max(p) > 1):
        raise ValueError("the scores are not probabilities (each in [0, 1]): give the sigmoid")
    out: dict[str, float] = {}
    for metric, fn in (("ece", binary_ece), ("brier", binary_brier)):
        values = []
        for k, name in enumerate(names):
            scored = (y[:, k] == 0) | (y[:, k] == 1)
            values.append(fn(p[scored, k], y[scored, k]))
            out[metric_name(name, metric)] = values[-1]
        out[f"{metric}_mean"] = _mean(np.array(values))
    return out


@dataclass
class MultilabelScores:
    """Scores of one dataset of multi-label predictions."""

    n: int
    """Samples with a prediction."""
    total: int
    """Samples of the dataset."""
    failures: int = 0
    """Samples without a prediction; scored with the worst scores."""
    values: dict[str, float | None] = field(default_factory=dict)
    interval: tuple[float, float] | None = None
    """95% bootstrap interval of `auroc_mean`."""

    def get(self, metric: str) -> float | None:
        return self.values[metric]

    def as_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"n": self.n, "total": self.total, "failures": self.failures}
        out |= self.values
        if self.interval is not None:
            out["auroc_mean_interval"] = list(self.interval)
        return out


def score_multilabel(
    predictions: Sequence[Sequence[float] | None],
    labels: Sequence[Sequence[Any]],
    *,
    names: Sequence[str],
    metrics: Sequence[str],
    resamples: int = BOOTSTRAP,
    clusters: np.ndarray | None = None,
) -> MultilabelScores:
    """Score one dataset: `predictions[i]` one score per class of `names` (`None` when the
    model gave none), `labels[i]` one label per class (1, 0; -1 or `None` not scored). With
    `clusters`, the cluster number of each sample (the patient), the interval draws whole
    clusters; one cluster gives no interval."""
    from tysirai.eval.stats import resampled_ci

    # a row with a non-finite score is a failure, as in the evaluator
    answered = np.array(
        [p is not None and np.isfinite(np.asarray(p, float)).all() for p in predictions], bool
    )
    kept = int(answered.sum())
    total, k = len(predictions), len(names)
    if len(labels) != total:
        raise ValueError(f"{total} predictions for {len(labels)} labels")
    if not kept:
        return MultilabelScores(0, total, total, dict.fromkeys(metrics))
    rows = [p if ok else [0.0] * k for p, ok in zip(predictions, answered, strict=True)]
    if any(np.shape(r) != (k,) for r in rows):
        raise ValueError(f"expected {k} scores and {k} labels per sample, one per class")
    truth = np.array([[np.nan if v is None else v for v in row] for row in labels], np.float64)
    if truth.shape != (total, k):
        raise ValueError(f"expected {k} scores and {k} labels per sample, one per class")
    scores = fill_missing(np.array(rows, dtype=np.float64), truth, answered)
    found = multilabel_metrics(scores, truth, names)
    if any(m.split("_")[0] in CALIBRATION for m in metrics):
        found |= calibration_metrics(np.array(rows)[answered], truth[answered], names)
    values = {m: (None if np.isnan(found[m]) else found[m]) for m in metrics}
    if clusters is not None and np.unique(clusters).size < 2:
        resamples = 0
    draws = (
        auroc_resamples(scores, truth, resamples=resamples, clusters=clusters)
        if resamples
        else None
    )
    interval = None if draws is None or np.isnan(draws).all() else resampled_ci(draws)
    return MultilabelScores(kept, total, total - kept, values, interval)


def fill_missing(scores: np.ndarray, labels: np.ndarray, answered: np.ndarray) -> np.ndarray:
    """`scores` `(N, K)` with the rows of the samples without a prediction (`answered`
    False) set to the worst scores: 1 below the lowest score of the answered samples on a class
    where the label is 1, 1 above the highest on every other."""
    missing = ~np.asarray(answered, dtype=bool)
    if not missing.any() or missing.all():
        return scores
    out = np.array(scores, dtype=np.float64)
    low = np.nextafter(np.nanmin(out[~missing]) - 1.0, -np.inf)  # below, even at 2**54
    high = np.nextafter(np.nanmax(out[~missing]) + 1.0, np.inf)
    out[missing] = np.where(np.asarray(labels)[missing] == 1, low, high)
    return out


def auroc_resamples(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    resamples: int = BOOTSTRAP,
    seed: int = 0,
    clusters: np.ndarray | None = None,
) -> np.ndarray:
    """`auroc_mean` on `resamples` bootstrap resamples of the samples, or of their `clusters`."""
    from tysirai.eval.stats import row_resamples

    s, y = _check(scores, labels)
    rng = np.random.default_rng(seed)
    # shortcut: one roc_auc_score per class and resample (seconds for the NIH test split);
    # rank the scores once per class if boards with many resamples get slow
    draws = row_resamples(len(s), clusters, resamples, rng)  # one resample in memory
    return np.array([_mean(class_aurocs(s[i], y[i])) for i in draws])


def _mean(aurocs: np.ndarray) -> float:
    defined = aurocs[~np.isnan(aurocs)]
    return float(defined.mean()) if defined.size else float("nan")


def _check(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    if s.ndim != 2 or s.shape != y.shape:
        raise ValueError(f"scores {s.shape} and labels {y.shape}: expected two (N, K) arrays")
    return s, y
