"""Metrics of verification trials: equal error rate, its bootstrap interval, TAR at a FAR.

A trial compares two samples (two voices, two faces) and has a score, higher for "same
relation". Positive trials are counted once each; negative trials are pooled, so a positive
paired with several negatives weighs once in the false rejection rate (the convention of
speaker verification: target trials once, non-target trials many-to-one).

A trial without a score (a failed clip) takes the lowest score (metric cards, `missing:
lowest`, decision 64): below the lowest score of the dataset, so it ranks below every scored
trial. A threshold at or below that score (`tar_at_far` when the failed trials tie at the
chosen false acceptance rate) still accepts the failed trials.

- EER: the threshold where the false acceptance rate (negatives at or above it) and the false
  rejection rate (positives below it) are closest, over the scores of the trials; the EER is
  their mean there.
- EER over the ROC (`eer_roc`): the same, over the operating points of scikit-learn
  `roc_curve` (collinear points dropped, as `drop_intermediate=True`), every trial counted
  (`compute_eer` of the ported code). It can differ from `eer` in the third decimal.
- EER interval: percentile bootstrap, 2,000 resamples, positives and negatives resampled
  independently with replacement at their own sizes, NumPy `RandomState(0)`; 95%. This takes the
  trials as independent. With clusters (the speaker of each clip) whole clusters are drawn, NumPy
  `default_rng(0)`: when `a` is drawn `w_a` times, a trial between the clusters `a` and `b` counts
  `w_a * w_b` times and a trial inside `a` counts `w_a` times (`eer_interval_clusters`).
- TAR@FAR=x%: the share of positives at or above the negative of rank `floor(x% * n)`
  from the top (`tar_at_far.py` of the ported code).

Ported from a speaker verification evaluation code (MIT, see NOTICE): `evaluate.py`
(`compute_eer_weighted`, `compute_eer`, `bootstrap_eer_ci_weighted`) and `tar_at_far.py`;
`eer_roc` follows `roc_curve` of scikit-learn (BSD-3-Clause), so that the numbers of that code
are reproduced to the last digit.

Built on: numpy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

__all__ = ["VerificationScores", "eer", "eer_interval", "eer_interval_clusters", "eer_roc",
           "score_trials", "tar_at_far"]  # fmt: skip

TAR = re.compile(r"^tar@far([1-9][0-9]?)$")
"""`tar@far1`: TAR at a FAR of 1%."""
BOOTSTRAP = 2000


def eer(positives: np.ndarray, negatives: np.ndarray) -> float:
    """Equal error rate of positive and negative trial scores; NaN without one of the two."""
    pos = np.sort(np.asarray(positives, dtype=np.float64))
    neg = np.sort(np.asarray(negatives, dtype=np.float64))
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thresholds = np.unique(np.concatenate([pos, neg]))
    frr = np.searchsorted(pos, thresholds, side="left") / len(pos)
    far = (len(neg) - np.searchsorted(neg, thresholds, side="left")) / len(neg)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2)


def eer_roc(positives: np.ndarray, negatives: np.ndarray) -> float:
    """EER over the operating points of scikit-learn `roc_curve` (see the module docstring)."""
    pos = np.asarray(positives, dtype=np.float64)
    neg = np.asarray(negatives, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(scores, kind="mergesort")[::-1]  # as `_binary_clf_curve`
    scores, labels = scores[order], labels[order]
    ends = np.r_[np.where(np.diff(scores))[0], len(labels) - 1]
    tps = np.cumsum(labels)[ends]
    fps = 1 + ends - tps
    if len(fps) > 2:  # drop_intermediate: keep the points where the curve turns
        keep = np.where(np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True])[0]
        fps, tps = fps[keep], tps[keep]
    fpr = np.r_[0, fps] / fps[-1]
    fnr = 1 - np.r_[0, tps] / tps[-1]
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def eer_interval(
    positives: np.ndarray, negatives: np.ndarray, *, n: int = BOOTSTRAP, seed: int = 0
) -> tuple[float, float]:
    """95% percentile bootstrap interval of the EER (see the module docstring)."""
    pos = np.asarray(positives, dtype=np.float64)
    neg = np.asarray(negatives, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), float("nan")
    rng = np.random.RandomState(seed)
    values = []
    for _ in range(n):
        p = pos[rng.randint(0, len(pos), size=len(pos))]
        q = neg[rng.randint(0, len(neg), size=len(neg))]
        values.append(eer(p, q))
    # the percentiles as the reference code writes them, bit for bit (2.500000000000002)
    low, high = np.percentile(values, [(1 - 0.95) / 2 * 100, (1 + 0.95) / 2 * 100])
    return float(low), float(high)


def eer_interval_clusters(
    scores: np.ndarray, labels: np.ndarray, clusters: np.ndarray, *, n: int = BOOTSTRAP
) -> tuple[tuple[float, float] | None, int]:
    """95% percentile bootstrap interval of the EER with whole clusters drawn, and the resamples
    left out because they have no positive or no negative trial. `clusters` holds the cluster
    numbers of the two clips of each trial, `(trials, 2)`; one cluster gives no interval."""
    k = int(clusters.max()) + 1 if len(clusters) else 0
    if np.unique(clusters).size < 2:
        return None, 0
    # the scores are sorted once: a resample changes only how often each trial counts
    thresholds, place = np.unique(np.asarray(scores, dtype=np.float64), return_inverse=True)
    a, b = clusters.T
    same, pos = a == b, np.asarray(labels) == 1
    rng = np.random.default_rng(0)
    values = []
    for _ in range(n):
        drawn = rng.multinomial(k, np.full(k, 1 / k))
        weight = np.where(same, drawn[a], drawn[a] * drawn[b])
        p, q = (np.bincount(place[s], weight[s], len(thresholds)) for s in (pos, ~pos))
        if p.sum() == 0 or q.sum() == 0:
            continue
        frr = (np.cumsum(p) - p) / p.sum()
        far = (q.sum() - (np.cumsum(q) - q)) / q.sum()
        i = int(np.argmin(np.abs(far - frr)))
        values.append((far[i] + frr[i]) / 2)
    if not values:
        return None, n
    low, high = np.percentile(values, [2.5, 97.5])
    return (float(low), float(high)), n - len(values)


def tar_at_far(positives: np.ndarray, negatives: np.ndarray, far: float) -> float:
    """Share of positives at or above the threshold of FAR `far`: the negative of rank
    `floor(far * n)` from the top, counted from 0, as in the ported code. Without ties,
    `floor(far * n) + 1` negatives are at or above it, slightly more than a `far` share (10 of
    901 at 1%)."""
    pos = np.asarray(positives, dtype=np.float64)
    neg = np.sort(np.asarray(negatives, dtype=np.float64))
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    k = max(0, min(int(np.floor(far * len(neg))), len(neg) - 1))
    return float(np.mean(pos >= neg[len(neg) - 1 - k]))


@dataclass
class VerificationScores:
    """Scores of one dataset of trials."""

    n: int
    """Trials with a score."""
    positives: int
    negatives: int
    failures: int = 0
    """Trials with a clip without a finite embedding; scored with the lowest score."""
    values: dict[str, float | None] = field(default_factory=dict)
    interval: tuple[float, float] | None = None
    """95% bootstrap interval of the EER."""
    left_out: int = 0
    """Resamples without a positive or a negative trial, which the interval leaves out."""

    def get(self, metric: str) -> float | None:
        return self.values[metric]

    def as_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"n": self.n, "positives": self.positives}
        out |= {"negatives": self.negatives, "failures": self.failures, **self.values}
        if self.interval is not None:
            out["eer_interval"] = list(self.interval)
        return out


def score_trials(
    scores: list[float | None],
    labels: list[int],
    *,
    metrics: list[str],
    clusters: np.ndarray | None = None,
) -> VerificationScores:
    """Score one dataset of trials: `scores[i]` of trial `i` (`None` when it failed),
    `labels[i]` 1 for a positive trial, 0 for a negative one. With `clusters`, the cluster numbers
    of the two clips of each trial (their speakers), the interval draws whole clusters."""
    if clusters is not None and clusters.shape != (len(scores), 2):
        raise ValueError("two cluster numbers per trial")
    given = [s for s in scores if s is not None]
    # below the lowest even where 1 is lost (2**54); no score at all: no trial, no metric
    low = float(np.nextafter(min(given) - 1.0, -np.inf)) if given else 0.0
    kept = [(low if s is None else s, y) for s, y in zip(scores, labels, strict=True) if given]
    pos = np.array([s for s, y in kept if y == 1], dtype=np.float64)
    neg = np.array([s for s, y in kept if y == 0], dtype=np.float64)
    values: dict[str, float | None] = {}
    interval, left_out = None, 0
    for metric in metrics:
        if metric == "eer":
            value = eer(pos, neg)
            if clusters is None:
                interval = eer_interval(pos, neg)
            elif kept:
                every, truth = (np.array(x) for x in zip(*kept, strict=True))
                interval, left_out = eer_interval_clusters(every, truth, clusters)
        elif metric == "eer_roc":
            value = eer_roc(pos, neg)
        elif (match := TAR.match(metric)) is not None:
            value = tar_at_far(pos, neg, int(match.group(1)) / 100)
        else:
            raise ValueError(f"not a verification metric: {metric!r}")
        values[metric] = None if np.isnan(value) else value
    return VerificationScores(
        n=len(given), positives=len(pos), negatives=len(neg),
        failures=len(scores) - len(given), values=values, interval=interval, left_out=left_out,
    )  # fmt: skip
