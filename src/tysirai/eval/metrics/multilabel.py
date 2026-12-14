"""Metrics of multi-label classification: each sample has 0, 1 or several of K classes.

- `auroc_<class>`: the area under the ROC curve of the scores of one class, over the samples
  whose label of that class is 0 or 1 (an uncertain or missing label is skipped). A class
  with only one label value among those samples has no AUROC (NaN).
- `auroc_mean`: the mean of the defined per-class AUROCs, the main metric of the chest X-ray
  boards (CheXNet, CheXpert).
- `auroc_resamples`: `auroc_mean` on bootstrap resamples of the samples (NumPy
  `default_rng(seed)`), for the interval of `tysirai.eval.stats.resampled_ci`.

Labels are an `(N, K)` array: 1 positive, 0 negative, any other value (NaN, -1) not scored.

Built on: scikit-learn (`roc_auc_score`), numpy.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

__all__ = ["auroc_resamples", "class_aurocs", "multilabel_metrics"]

BOOTSTRAP = 2000


def class_aurocs(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The AUROC of each class, `(K,)`; NaN for a class without both label values."""
    from sklearn.metrics import roc_auc_score

    s, y = _check(scores, labels)
    out = np.full(s.shape[1], np.nan)
    for k in range(s.shape[1]):
        scored = (y[:, k] == 0) | (y[:, k] == 1)
        truth = y[scored, k]
        if truth.size and 0 < truth.sum() < truth.size:
            out[k] = roc_auc_score(truth, s[scored, k])
    return out


def multilabel_metrics(
    scores: np.ndarray, labels: np.ndarray, names: Sequence[str]
) -> dict[str, float]:
    """`auroc_mean` and `auroc_<name>` per class (the name in lower case, `_` for other
    characters: `Pleural Effusion` gives `auroc_pleural_effusion`)."""
    aurocs = class_aurocs(scores, labels)
    if len(names) != aurocs.size:
        raise ValueError(f"{len(names)} class names for {aurocs.size} classes")
    keys = [f"auroc_{re.sub(r'[^a-z0-9]+', '_', n.lower()).strip('_')}" for n in names]
    if len(set(keys)) != len(keys):
        raise ValueError(f"two class names give one metric name: {keys}")
    if "auroc_mean" in keys:
        raise ValueError("a class name gives auroc_mean, the name of the mean")
    return {"auroc_mean": _mean(aurocs), **{k: float(a) for k, a in zip(keys, aurocs, strict=True)}}


def auroc_resamples(
    scores: np.ndarray, labels: np.ndarray, *, resamples: int = BOOTSTRAP, seed: int = 0
) -> np.ndarray:
    """`auroc_mean` on `resamples` bootstrap resamples of the samples."""
    s, y = _check(scores, labels)
    rng = np.random.default_rng(seed)
    # shortcut: one roc_auc_score per class and resample (seconds for the NIH test split);
    # rank the scores once per class if boards with many resamples get slow
    draws = (rng.integers(0, len(s), len(s)) for _ in range(resamples))  # one resample in memory
    return np.array([_mean(class_aurocs(s[i], y[i])) for i in draws])


def _mean(aurocs: np.ndarray) -> float:
    defined = aurocs[~np.isnan(aurocs)]
    return float(defined.mean()) if defined.size else float("nan")


def _check(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s, y = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    if s.ndim != 2 or s.shape != y.shape:
        raise ValueError(f"scores {s.shape} and labels {y.shape}: expected two (N, K) arrays")
    return s, y
