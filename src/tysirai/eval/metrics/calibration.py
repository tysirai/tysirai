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

Only probabilities are scored: the caller refuses other scores. A model that rescales its
probabilities (the TorchXRayVision classifiers map each threshold to 0.5) is scored on the
probabilities it gives.

Built on: numpy.
"""

from __future__ import annotations

import numpy as np

__all__ = ["BINS", "binary_brier", "binary_ece", "brier", "ece"]

BINS = 15


def _ece(confidence: np.ndarray, outcome: np.ndarray, bins: int) -> float:
    if not confidence.size:
        return float("nan")
    index = np.clip(np.ceil(confidence * bins).astype(np.int64) - 1, 0, bins - 1)
    count = np.bincount(index, minlength=bins)
    gap = np.bincount(index, outcome - confidence, minlength=bins)  # sum per bin
    return float(np.abs(gap).sum()) / int(count.sum())


def ece(probs: np.ndarray, labels: np.ndarray, bins: int = BINS) -> float:
    """ECE of `(N, K)` probabilities against `(N,)` class numbers; NaN without samples."""
    p, y = np.asarray(probs, np.float64), np.asarray(labels, np.int64)
    return _ece(p.max(axis=1), (p.argmax(axis=1) == y).astype(np.float64), bins)


def brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """Brier score of `(N, K)` probabilities against `(N,)` class numbers."""
    p, y = np.asarray(probs, np.float64), np.asarray(labels, np.int64)
    if not p.size:
        return float("nan")
    return float(((p - np.eye(p.shape[1])[y]) ** 2).sum(axis=1).mean())


def binary_ece(probs: np.ndarray, labels: np.ndarray, bins: int = BINS) -> float:
    """ECE of `(N,)` probabilities of one class against `(N,)` labels 0 or 1."""
    return _ece(np.asarray(probs, np.float64), np.asarray(labels, np.float64), bins)


def binary_brier(probs: np.ndarray, labels: np.ndarray) -> float:
    """Brier score of `(N,)` probabilities of one class against `(N,)` labels 0 or 1."""
    p, y = np.asarray(probs, np.float64), np.asarray(labels, np.float64)
    return float(((p - y) ** 2).mean()) if p.size else float("nan")
