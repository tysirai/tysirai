"""Confidence intervals and rank groups by bootstrap.

The value of a row is the unweighted mean, over datasets, of a per-sample metric (word
accuracy is the mean of 0 and 1 values). The bootstrap resamples the samples of each dataset
separately, so every resample keeps the datasets and their sizes:

- `mean_of_means_ci`: percentile interval of the value of one row;
- `rank_groups`: rows in rank order share a group while they do not differ from the first row
  of the group. Comparing with the first row, not with the previous one, keeps a group from
  chaining rows that differ. Which rows differ is decided for all the pairs at once, with the
  step-down max-T bootstrap (Romano and Wolf, 2005): two rows differ when their studentized
  difference is above the `confidence` quantile of the largest studentized deviation over the
  pairs, on the same resamples; the quantile is then taken again over the pairs not yet found
  different, until nothing changes. The first row of a group is chosen by the scores that are
  tested, so a correction for the comparisons with it alone is not enough (#756).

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

`cluster_index` gives the cluster of each sample id of a dataset, from its card: the one lookup of
the boards, of `compare` and of the scorers. `row_resamples` draws the rows of a resample for a
metric that is computed again on them.

The resamples come from `numpy.random.default_rng(seed)`: the same inputs, seed and library
versions give the same intervals and groups.

Built on: scipy.stats.bootstrap, numpy.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from tysirai.catalog.cards import Cluster, ClusterList

__all__ = [
    "NoCommonSamples",
    "cluster_index",
    "mean_of_means_ci",
    "rank_groups",
    "resampled_ci",
    "resampled_rank_groups",
    "row_resamples",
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


def cluster_index(cluster: Cluster | ClusterList, ids: Iterable[Any]) -> np.ndarray:
    """The cluster number (0, 1, ...) of each sample id; `ValueError` for an id without one."""
    return np.unique([cluster.of(str(i)) for i in ids], return_inverse=True)[1]


def row_resamples(
    n: int, clusters: np.ndarray | None, resamples: int, rng: np.random.Generator
) -> Iterator[np.ndarray]:
    """The row numbers of each bootstrap resample of `n` samples. With `clusters` (the cluster
    number of each sample) whole clusters are drawn, so the size of a resample can differ."""
    if clusters is None:
        for _ in range(resamples):
            yield rng.integers(0, n, n)
        return
    if len(clusters) != n:
        raise ValueError("one cluster number per sample")
    order = np.argsort(clusters, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(clusters))[:-1])
    for _ in range(resamples):
        yield np.concatenate([members[c] for c in rng.integers(0, len(members), len(members))])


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
    starts a new group when it differs from the first row of the group before it (module
    docstring). `clusters` as in `mean_of_means_ci`. Raises `NoCommonSamples` when two rows
    share no scored sample on a dataset.
    """
    for row in rows[1:]:
        if len(row) != len(rows[0]) or any(
            len(a) != len(b) for a, b in zip(row, rows[0], strict=True)
        ):
            raise ValueError("rows must hold the same datasets with the same samples")
    if len(rows) < 2:
        return [1] * len(rows)
    first, second = np.triu_indices(len(rows), 1)
    w = np.ones(len(rows[0])) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (len(rows[0]),) or (w <= 0).any():
        raise ValueError("one positive weight per dataset")
    ids = [None] * len(rows[0]) if clusters is None else list(clusters)
    rng = np.random.default_rng(seed)
    observed, drawn = np.zeros(first.size), np.zeros((resamples, first.size))
    for d, (own, x) in enumerate(zip(ids, w / w.sum(), strict=True)):
        values = np.stack([np.asarray(row[d], dtype=np.float64) for row in rows], axis=1)
        if np.isnan(values).any():  # the samples that both rows of a pair score
            # shortcut: samples x pairs in memory; take the pairs in parts if a board with
            # missing answers gets hundreds of thousands of samples and dozens of rows
            values = values[:, first] - values[:, second]
            scored = (~np.isnan(values)).astype(np.float64)
            if not (found := scored.any(axis=0)).all():
                pair = int(np.argmin(found))
                raise NoCommonSamples((int(first[pair]), int(second[pair])), d)
            values = np.nan_to_num(values)
            pairs = True
        else:
            scored, pairs = np.ones((len(values), 1)), False
        if own is not None:
            inverse = np.unique(np.asarray(own), return_inverse=True)[1]
            values, scored = _sums(values, inverse), _sums(scored, inverse)

        def means(draws: np.ndarray, *data: Any) -> np.ndarray:
            total, count, by_pair = data
            weight = draws @ count
            mean = (draws @ total) / np.where(weight > 0, weight, np.nan)
            return mean if by_pair else mean[:, first] - mean[:, second]

        data = (values, scored, pairs)
        n = len(values)
        observed += x * means(np.ones((1, n)), *data)[0]
        for start in range(0, resamples, _BATCH):  # every pair on the same draws
            size = min(_BATCH, resamples - start)
            draws = rng.multinomial(n, np.full(n, 1 / n), size=size).astype(np.float64)
            drawn[start : start + size] += x * means(draws, *data)
    # a resample that drew no sample of a pair says nothing about it
    drawn = np.where(np.isnan(drawn), observed, drawn)
    return _groups(len(rows), _differ(observed, drawn, 1 - confidence))


def _sums(values: np.ndarray, inverse: np.ndarray) -> np.ndarray:
    """The sum of each column over the samples of each cluster."""
    return np.stack([np.bincount(inverse, weights=column) for column in values.T], axis=1)


def _differ(observed: np.ndarray, drawn: np.ndarray, alpha: float) -> np.ndarray:
    """Which pairs of rows differ, at the family-wise level `alpha`: `observed` has the
    difference of each pair, `drawn` (resamples x pairs) its value on each resample."""
    error = drawn.std(axis=0, ddof=1)
    fixed = error < 1e-12  # the same difference on every resample: equal rows, or a sure one
    scale = np.where(fixed, 1.0, error)
    t = np.where(fixed, np.where(np.abs(observed) < 1e-12, 0.0, np.inf), np.abs(observed) / scale)
    null = np.where(fixed, 0.0, np.abs(drawn - observed) / scale)
    place = math.ceil((len(drawn) + 1) * (1 - alpha) - 1e-9)  # p = (1 + k) / (resamples + 1)
    differ = np.zeros(t.size, dtype=bool)
    if place > len(drawn):  # too few resamples for this level: nothing can be claimed
        return differ
    while not differ.all():
        largest = np.sort(null[:, ~differ].max(axis=1))
        found = ~differ & (t > largest[place - 1])
        if not found.any():
            break
        differ |= found
    return differ


def _groups(n: int, differ: np.ndarray) -> list[int]:
    """The rank groups of `n` rows from the decision of each pair (`np.triu_indices` order)."""
    apart = np.zeros((n, n), dtype=bool)
    apart[np.triu_indices(n, 1)] = differ
    groups, leader = [1], 0
    for i in range(1, n):
        new = bool(apart[leader, i])
        groups.append(groups[-1] + new)
        leader = i if new else leader
    return groups


def _p_value(draws: np.ndarray) -> float:
    """Two-sided bootstrap p-value of a difference of 0 from its resampled values: twice
    `(1 + k) / (resamples + 1)`, `k` the resamples on the rarer side of 0, as in `_differ`. It is
    never 0: the smallest value is `2 / (resamples + 1)`."""
    d = np.asarray(draws, dtype=np.float64)
    d = d[~np.isnan(d)]
    if d.size == 0:
        return 1.0
    k = min(np.count_nonzero(d <= 0), np.count_nonzero(d >= 0))
    return float(min(1.0, 2 * (1 + k) / (d.size + 1)))


def resampled_ci(values: np.ndarray, *, confidence: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the values of one row over the resamples."""
    tail = (1 - confidence) / 2 * 100
    low, high = np.nanpercentile(np.asarray(values, dtype=np.float64), [tail, 100 - tail])
    return float(low), float(high)


def resampled_rank_groups(
    values: Sequence[float], rows: Sequence[np.ndarray], *, confidence: float = 0.95
) -> list[int]:
    """`rank_groups` for a metric that is not a mean: the value of each row, best row first, and
    its values on the same resamples."""
    drawn = [np.asarray(row, dtype=np.float64) for row in rows]
    if len(values) != len(drawn) or any(v.shape != drawn[0].shape for v in drawn[1:]):
        raise ValueError("rows must hold the same resamples, and one value each")
    if len(drawn) < 2:
        return [1] * len(drawn)
    first, second = np.triu_indices(len(drawn), 1)
    value, on = np.asarray(values, dtype=np.float64), np.stack(drawn, axis=1)
    if not (np.isfinite(value).all() and np.isfinite(on).all()):
        raise ValueError("the values and their resamples must be finite")
    differ = _differ(value[first] - value[second], on[:, first] - on[:, second], 1 - confidence)
    return _groups(len(drawn), differ)
