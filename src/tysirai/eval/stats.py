"""Confidence intervals and rank groups by bootstrap (TYSIR.md 9.4.5, items 1 and 2).

The value of a row is the unweighted mean, over datasets, of a per-sample metric (word
accuracy is the mean of 0 and 1 values). The bootstrap resamples the samples of each dataset
separately, so every resample keeps the datasets and their sizes:

- `mean_of_means_ci`: percentile interval of the value of one row;
- `rank_groups`: rows in rank order share a group while their paired difference with the
  first row of the group is not significant (its interval contains 0). Comparing with the
  first row, not with the previous one, keeps a group from chaining rows that differ.

A per-sample value may be NaN: a sample without a value (an age model that found no face, or
gave no number) is left out of its row, and out of the paired differences with it. `weights`
gives each dataset its weight in the mean (default: equal; they are normalized).

A metric that is not a mean of per-sample values (AP sums counts over the images) is
resampled by its own code; `resampled_ci` and `resampled_rank_groups` take the value of each
resample, the same resamples for every row (paired):

- `resampled_ci`: percentile interval of the resampled values of one row;
- `resampled_rank_groups`: the rule of `rank_groups` on the resampled differences.

The resamples come from `numpy.random.default_rng(seed)`: the same inputs, seed and library
versions give the same intervals and groups.

Built on: scipy.stats.bootstrap, numpy.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = ["mean_of_means_ci", "rank_groups", "resampled_ci", "resampled_rank_groups"]


def mean_of_means_ci(
    datasets: Sequence[Sequence[float] | np.ndarray[Any, Any]],
    *,
    confidence: float = 0.95,
    resamples: int = 1000,
    seed: int = 0,
    weights: Sequence[float] | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap interval of the (weighted) mean over datasets of per-sample values.

    Each dataset is resampled on its own (stratified bootstrap); NaN values are left out. A
    dataset needs at least one value. A dataset whose values are all equal (one sample, for
    example) gives the same mean in every resample: it enters as a fixed value, with its
    weight in the mean over datasets.
    """
    from scipy.stats import bootstrap

    data = [np.asarray(d, dtype=np.float64) for d in datasets]
    if not data or any(d.ndim != 1 for d in data):
        raise ValueError("every dataset needs at least one per-sample value")
    data = [d[~np.isnan(d)] for d in data]
    if any(d.size == 0 for d in data):
        raise ValueError("every dataset needs at least one per-sample value")
    w = np.ones(len(data)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (len(data),) or (w <= 0).any():
        raise ValueError("one positive weight per dataset")
    total = float(w.sum())  # weights of 1 keep the arithmetic of the unweighted mean
    constant = [bool(np.all(d == d[0])) for d in data]
    varying = [d for d, c in zip(data, constant, strict=True) if not c]
    vw = [float(x) for x, c in zip(w, constant, strict=True) if not c]
    fixed = sum(float(d[0]) * float(x) for d, x, c in zip(data, w, constant, strict=True) if c)
    if not varying:  # no variation: the interval is the value
        value = fixed / total
        return value, value

    def statistic(*samples: Any, axis: int = -1) -> Any:
        means = [x * s.mean(axis=axis) for x, s in zip(vw, samples, strict=True)]
        return (fixed + np.sum(means, axis=0)) / total

    result = bootstrap(
        varying,
        statistic,
        n_resamples=resamples,
        batch=max(1, min(resamples, 100)),
        vectorized=True,
        paired=False,
        confidence_level=confidence,
        method="percentile",
        rng=np.random.default_rng(seed),
    )
    low, high = result.confidence_interval
    return float(low), float(high)


def rank_groups(
    rows: Sequence[Sequence[Sequence[float]]],
    *,
    confidence: float = 0.95,
    resamples: int = 1000,
    seed: int = 0,
    weights: Sequence[float] | None = None,
) -> list[int]:
    """Rank group (1, 2, ...) of each row; `rows` are in rank order, best first.

    A row holds per-sample values per dataset, on the same samples in the same order for every
    row (paired); a NaN value leaves its sample out of the differences with that row. A row
    joins the group of the row before it when the interval of its paired difference with the
    first row of that group contains 0.
    """
    groups: list[int] = []
    leader: Sequence[Sequence[float]] | None = None
    for row in rows:
        if leader is None:
            groups.append(1)
            leader = row
            continue
        if len(row) != len(leader) or any(
            len(a) != len(b) for a, b in zip(row, leader, strict=True)
        ):
            raise ValueError("rows must hold the same datasets with the same samples")
        diff = [
            np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
            for a, b in zip(leader, row, strict=True)
        ]
        low, high = mean_of_means_ci(
            diff, confidence=confidence, resamples=resamples, seed=seed, weights=weights
        )
        if low <= 0.0 <= high:
            groups.append(groups[-1])
        else:
            groups.append(groups[-1] + 1)
            leader = row
    return groups


def resampled_ci(values: np.ndarray, *, confidence: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the values of one row over the resamples."""
    tail = (1 - confidence) / 2 * 100
    low, high = np.nanpercentile(np.asarray(values, dtype=np.float64), [tail, 100 - tail])
    return float(low), float(high)


def resampled_rank_groups(rows: Sequence[np.ndarray], *, confidence: float = 0.95) -> list[int]:
    """`rank_groups` for rows given as their values on the same resamples, best row first."""
    groups: list[int] = []
    leader: np.ndarray | None = None
    for row in rows:
        row = np.asarray(row, dtype=np.float64)
        if leader is None:
            groups.append(1)
            leader = row
            continue
        if row.shape != leader.shape:
            raise ValueError("rows must hold the same resamples")
        low, high = resampled_ci(leader - row, confidence=confidence)
        if low <= 0.0 <= high:
            groups.append(groups[-1])
        else:
            groups.append(groups[-1] + 1)
            leader = row
    return groups
