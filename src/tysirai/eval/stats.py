"""Confidence intervals and rank groups by bootstrap.

The value of a row is the unweighted mean, over datasets, of a per-sample metric (word
accuracy is the mean of 0 and 1 values). The bootstrap resamples the samples of each dataset
separately, so every resample keeps the datasets and their sizes:

- `mean_of_means_ci`: percentile interval of the value of one row;
- `rank_groups`: rows in rank order share a group while their paired difference with the
  first row of the group is not significant. Comparing with the first row, not with the
  previous one, keeps a group from chaining rows that differ. The comparisons of a board (one
  per row after the first) are corrected with Holm's method at the family-wise level
  `1 - confidence` (decision 64): the p-value of a comparison is the two-sided bootstrap
  p-value of the difference, and a row starts a new group when its comparison is rejected.
  Since the leader of a row depends on the earlier decisions, the decisions are made again
  with the leaders they give until they no longer change (`holm_groups`).

A per-sample value may be NaN: a sample without a value (an age model that found no face, or
gave no number) is left out of its row, and out of the paired differences with it. `weights`
gives each dataset its weight in the mean (default: equal; they are normalized).

`clusters` gives, per dataset, the cluster id of each sample (the patient of an X-ray, for
example), or None. A dataset with cluster ids is resampled by whole clusters, and its mean in a
resample is the mean of the samples of the drawn clusters; samples of one patient are not
independent, so resampling them one by one gives intervals that are too narrow. Without any
cluster ids the samples are resampled one by one, as before.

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

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

__all__ = [
    "NoCommonSamples",
    "mean_of_means_ci",
    "rank_groups",
    "resampled_ci",
    "resampled_rank_groups",
]

_BATCH = 100
"""Resamples drawn at once by the cluster bootstrap."""


class NoCommonSamples(ValueError):
    """Two rows have no sample that both score on one dataset: no paired difference."""

    def __init__(self, rows: tuple[int, int], dataset: int) -> None:
        super().__init__(
            f"rows {rows[0]} and {rows[1]} share no scored sample on dataset {dataset}"
        )
        self.rows = rows
        self.dataset = dataset


def mean_of_means_ci(
    datasets: Sequence[Sequence[float] | np.ndarray[Any, Any]],
    *,
    confidence: float = 0.95,
    resamples: int = 1000,
    seed: int = 0,
    weights: Sequence[float] | None = None,
    clusters: Sequence[Sequence[Any] | None] | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap interval of the (weighted) mean over datasets of per-sample values.

    Each dataset is resampled on its own (stratified bootstrap); NaN values are left out. A
    dataset needs at least one value. A dataset whose values are all equal (one sample, for
    example) gives the same mean in every resample: it enters as a fixed value, with its
    weight in the mean over datasets. With `clusters`, see the module docstring.
    """
    from scipy.stats import bootstrap

    data = [np.asarray(d, dtype=np.float64) for d in datasets]
    if not data or any(d.ndim != 1 for d in data):
        raise ValueError("every dataset needs at least one per-sample value")
    if clusters is not None and len(clusters) != len(data):
        raise ValueError("one cluster list (or None) per dataset")
    if clusters is not None and any(c is not None for c in clusters):
        return _cluster_ci(data, clusters, weights, confidence, resamples, seed)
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


def _cluster_ci(
    data: list[np.ndarray],
    clusters: Sequence[Sequence[Any] | None],
    weights: Sequence[float] | None,
    confidence: float,
    resamples: int,
    seed: int,
) -> tuple[float, float]:
    """`mean_of_means_ci` with whole clusters drawn; a dataset without ids has one cluster per
    sample. The draws are multinomial counts of the clusters, in batches (bounded memory).
    Clusters without a scored sample are left out, as samples without a value are."""
    draws = _cluster_draws(data, clusters, weights, resamples, seed)
    return resampled_ci(draws, confidence=confidence)


def _cluster_draws(
    data: list[np.ndarray],
    clusters: Sequence[Sequence[Any] | None],
    weights: Sequence[float] | None,
    resamples: int,
    seed: int,
) -> np.ndarray:
    """The (weighted) mean over datasets on each resample of whole clusters (a dataset without
    ids has one cluster per sample)."""
    # scipy.stats.bootstrap draws single observations; a ratio of cluster sums over cluster
    # counts would need it to resample two paired arrays per dataset and the datasets apart,
    # which its `paired` option does not combine, so the draws are made here
    data = [np.asarray(d, dtype=np.float64) for d in data]
    w = np.ones(len(data)) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (len(data),) or (w <= 0).any():
        raise ValueError("one positive weight per dataset")
    rng = np.random.default_rng(seed)
    total = np.zeros(resamples)
    for d, ids, x in zip(data, clusters, w, strict=True):
        keep = ~np.isnan(d)
        if not keep.any():
            raise ValueError("every dataset needs at least one per-sample value")
        if ids is not None and len(ids) != d.size:
            raise ValueError("one cluster id per sample")
        own = np.arange(d.size) if ids is None else np.asarray(ids)
        _, inverse = np.unique(own[keep], return_inverse=True)
        sums = np.bincount(inverse, weights=d[keep])
        counts = np.bincount(inverse).astype(np.float64)
        n = sums.size
        for start in range(0, resamples, _BATCH):
            size = min(_BATCH, resamples - start)
            draws = rng.multinomial(n, np.full(n, 1 / n), size=size).astype(np.float64)
            total[start : start + size] += x * (draws @ sums) / (draws @ counts)
    return total / float(w.sum())


def rank_groups(
    rows: Sequence[Sequence[Sequence[float]]],
    *,
    confidence: float = 0.95,
    resamples: int = 1000,
    seed: int = 0,
    weights: Sequence[float] | None = None,
    clusters: Sequence[Sequence[Any] | None] | None = None,
) -> list[int]:
    """Rank group (1, 2, ...) of each row; `rows` are in rank order, best first.

    A row holds per-sample values per dataset, on the same samples in the same order for every
    row (paired); a NaN value leaves its sample out of the differences with that row. A row
    starts a new group when its paired difference with the first row of the group before it
    is significant after Holm's correction (`holm_groups`). `clusters` as in
    `mean_of_means_ci`. Raises `NoCommonSamples` when a row and its leader share no scored
    sample on a dataset.
    """
    for row in rows[1:]:
        if len(row) != len(rows[0]) or any(
            len(a) != len(b) for a, b in zip(row, rows[0], strict=True)
        ):
            raise ValueError("rows must hold the same datasets with the same samples")

    def p_value(leader: int, i: int) -> float:
        diff = [
            np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
            for a, b in zip(rows[leader], rows[i], strict=True)
        ]
        for d, values in enumerate(diff):
            if np.isnan(values).all():
                raise NoCommonSamples((leader, i), d)
        ids = [None] * len(diff) if clusters is None else list(clusters)
        return _p_value(_cluster_draws(diff, ids, weights, resamples, seed))

    return holm_groups(len(rows), p_value, 1 - confidence)


def holm_groups(n: int, p_value: Callable[[int, int], float], alpha: float) -> list[int]:
    """Rank groups of `n` rows in rank order: row `i` starts a new group when the comparison
    with its leader (the first row of the group before it), `p_value(leader, i)`, is rejected
    by Holm's method over the comparisons of the rows at the family-wise level `alpha`.

    The leaders depend on the decisions, so the decisions are made again with the p-values of
    the leaders they give, until a pass repeats an earlier one. When the passes cycle, no
    grouping agrees with its leaders, and a row starts a group only when every pass of the cycle
    rejects it (the fewer groups: no difference is claimed that one pass does not support)."""
    if n == 0:
        return []
    cache: dict[tuple[int, int], float] = {}

    def p(leader: int, i: int) -> float:
        if (leader, i) not in cache:
            cache[(leader, i)] = p_value(leader, i)
        return cache[(leader, i)]

    passes = [[False] * n]  # first pass: no comparison rejected, one group
    while True:  # ends: there are finitely many decisions
        leaders = _leaders(passes[-1])
        now = [False, *_holm([p(leaders[i], i) for i in range(1, n)], alpha)]
        if now in passes:  # a fixed point is a cycle of one pass
            cycle = passes[passes.index(now) :]
            final = [all(c[i] for c in cycle) for i in range(n)]
            return [int(g) for g in np.cumsum(final) + 1]
        passes.append(now)


def _leaders(rejected: list[bool]) -> list[int]:
    """The row each row is compared with: the first row of the group of the row before it."""
    out, first = [0], 0
    for i in range(1, len(rejected)):
        out.append(first)
        if rejected[i]:
            first = i
    return out


def _holm(ps: list[float], alpha: float) -> list[bool]:
    """Holm's step-down rejections of the p-values `ps` at the family-wise level `alpha`."""
    order = sorted(range(len(ps)), key=lambda j: ps[j])
    out = [False] * len(ps)
    for step, j in enumerate(order):
        if ps[j] > alpha / (len(ps) - step):
            break
        out[j] = True
    return out


def _p_value(draws: np.ndarray) -> float:
    """Two-sided bootstrap p-value of a difference of 0 from its resampled values."""
    d = np.asarray(draws, dtype=np.float64)
    d = d[~np.isnan(d)]
    if d.size == 0:
        return 1.0
    return float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))


def resampled_ci(values: np.ndarray, *, confidence: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the values of one row over the resamples."""
    tail = (1 - confidence) / 2 * 100
    low, high = np.nanpercentile(np.asarray(values, dtype=np.float64), [tail, 100 - tail])
    return float(low), float(high)


def resampled_rank_groups(rows: Sequence[np.ndarray], *, confidence: float = 0.95) -> list[int]:
    """`rank_groups` for rows given as their values on the same resamples, best row first."""
    values = [np.asarray(row, dtype=np.float64) for row in rows]
    if any(v.shape != values[0].shape for v in values[1:]):  # no row: no group
        raise ValueError("rows must hold the same resamples")
    return holm_groups(
        len(values), lambda leader, i: _p_value(values[leader] - values[i]), 1 - confidence
    )
