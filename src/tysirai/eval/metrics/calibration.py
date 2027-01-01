"""Calibration metrics: is a probability of 0.8 right 80% of the time (#696).

- `ece`: the expected calibration error of single-label probabilities (Guo et al., 2017): the
  samples are put in `BINS` bins of equal width by their confidence, the highest probability;
  a confidence `c` goes in bin `ceil(c * BINS) - 1` (bins `(lo, hi]`, the first takes 0). The
  ECE is the mean over the bins, weighted by their share of the samples, of
  `|accuracy - mean confidence|`.
- `brier`: the Brier score of single-label probabilities (Brier, 1950): the mean over the
  samples of `sum_k (p_k - y_k)^2`, `y` the one-hot label; from 0 to 2.
- `binary_ece` and `binary_brier`: the same for the probability of one class of a multi-label
  protocol, its positive label as the outcome: the confidence is the probability itself, and
  the Brier score the mean of `(p - y)^2`, from 0 to 1.

`weights` counts each sample (how often a resample of a board draws it; 0 leaves it out).

Only probabilities are scored: the caller refuses other scores. A model that rescales its
probabilities (the TorchXRayVision classifiers map each threshold to 0.5) is scored on the
probabilities it gives.

Built on: numpy.
"""

from __future__ import annotations

import numpy as np

__all__ = ["BINS", "binary_brier", "binary_ece", "brier", "ece"]

BINS = 15


def _ece(
    confidence: np.ndarray, outcome: np.ndarray, bins: int, weights: np.ndarray | None
) -> float:
    w = np.ones(len(confidence)) if weights is None else np.asarray(weights, np.float64)
    if not w.sum() > 0:
        return float("nan")
    index = np.clip(np.ceil(confidence * bins).astype(np.int64) - 1, 0, bins - 1)
    gap = np.bincount(index, w * (outcome - confidence), minlength=bins)  # sum per bin
    return float(np.abs(gap).sum()) / float(w.sum())


def _mean(values: np.ndarray, weights: np.ndarray | None) -> float:
    if weights is None:
        return float(values.mean()) if values.size else float("nan")
    total = float(np.sum(weights))
    return float(weights @ values) / total if total > 0 else float("nan")


def ece(
    probs: np.ndarray, labels: np.ndarray, bins: int = BINS, weights: np.ndarray | None = None
) -> float:
    """ECE of `(N, K)` probabilities against `(N,)` class numbers; NaN without samples."""
    p, y = np.asarray(probs, np.float64), np.asarray(labels, np.int64)
    return _ece(p.max(axis=1), (p.argmax(axis=1) == y).astype(np.float64), bins, weights)


def brier(probs: np.ndarray, labels: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Brier score of `(N, K)` probabilities against `(N,)` class numbers."""
    p, y = np.asarray(probs, np.float64), np.asarray(labels, np.int64)
    return _mean(((p - np.eye(p.shape[1])[y]) ** 2).sum(axis=1), weights)


def binary_ece(
    probs: np.ndarray, labels: np.ndarray, bins: int = BINS, weights: np.ndarray | None = None
) -> float:
    """ECE of `(N,)` probabilities of one class against `(N,)` labels 0 or 1."""
    return _ece(np.asarray(probs, np.float64), np.asarray(labels, np.float64), bins, weights)


def binary_brier(probs: np.ndarray, labels: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Brier score of `(N,)` probabilities of one class against `(N,)` labels 0 or 1."""
    p, y = np.asarray(probs, np.float64), np.asarray(labels, np.float64)
    return _mean((p - y) ** 2, weights)
