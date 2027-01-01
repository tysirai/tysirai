"""Metrics of a model that may leave out the samples it is unsure about (#965).

The samples are answered from the highest confidence (the highest probability) to the lowest:

- `accuracy@cov<c>`: the accuracy on the `c`% of the samples with the highest confidence, rounded
  up to a whole sample.
- `coverage@err<e>`: the largest share of the samples that a limit on the confidence keeps with
  at most `e`% errors among them; 0 when there is none.
- `aurc`: the mean, over the first 1, 2, ... N samples, of the share of errors among them
  (Geifman et al., 2019).
- `augrc`: the area under the errors kept, as a share of all the samples, over the share of
  answered samples (Traub et al., 2024); from 0 to 0.5.

Samples with one confidence are taken together: each counts for the mean error of them all, so the
order of the files does not count, and no limit keeps a part of them. A sample without a
prediction has a confidence below 0 (`fill_missing` of `multiclass`): it comes last, is wrong, and
is never kept by a limit.

`coverage@err<e>` finds its limit on the samples it scores: it describes the model, and does not
promise the same errors on new samples.

Built on: numpy.
"""

from __future__ import annotations

import re

import numpy as np

__all__ = ["CURVE", "SELECTIVE", "error_curve", "selective"]

SELECTIVE = re.compile(
    r"aurc|augrc|accuracy@cov(?P<cov>[1-9][0-9]?|100)|coverage@err(?P<err>[1-9][0-9]?)"
)
"""The names of these metrics in a protocol."""
CURVE = tuple(range(5, 101, 5))
"""The shares of the samples, in percent, of `error_curve`."""


def _errors(confidence: np.ndarray, wrong: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The errors among the first 1, 2, ... N samples, and the numbers of samples after which a
    limit on the confidence can stop."""
    order = np.argsort(-confidence, kind="stable")
    c, total = confidence[order], np.cumsum(wrong[order], dtype=np.int64)
    ends = np.append(np.flatnonzero(c[1:] != c[:-1]) + 1, len(c))
    sizes = np.diff(ends, prepend=0)
    kept = np.diff(total[ends - 1], prepend=0)  # the errors of each set of equal confidences
    before = np.repeat(total[ends - 1] - kept, sizes)
    place = np.arange(1, len(c) + 1) - np.repeat(ends - sizes, sizes)
    return before + place * np.repeat(kept, sizes) / np.repeat(sizes, sizes), ends


def _first(n: int, percent: int) -> int:
    """`percent` of `n` samples, rounded up to a whole sample."""
    return -(-n * percent // 100)


def selective(name: str, probs: np.ndarray, labels: np.ndarray) -> float:
    """The metric `name` of `(N, K)` probabilities against `(N,)` class numbers; NaN without
    samples."""
    found = SELECTIVE.fullmatch(name)
    if found is None:
        raise ValueError(f"{name!r} is not a metric of a model that may leave samples out")
    n = len(labels)
    if not n:
        return float("nan")
    confidence, wrong = probs.max(axis=1), probs.argmax(axis=1) != labels
    errors, ends = _errors(confidence, wrong)
    if name == "aurc":
        return float(np.mean(errors / np.arange(1, n + 1)))
    if name == "augrc":  # the area of straight lines from (0, 0): the last point counts half
        return float((errors.sum() - errors[-1] / 2) / n**2)
    if found["cov"]:
        first = _first(n, int(found["cov"]))
        return float(1 - errors[first - 1] / first)
    ends = ends[ends <= np.count_nonzero(confidence >= 0)]  # a missing answer is never kept
    good = ends[100 * np.rint(errors[ends - 1]) <= int(found["err"]) * ends]
    return float(good[-1] / n) if good.size else 0.0


def error_curve(probs: np.ndarray, labels: np.ndarray) -> list[float]:
    """The share of errors among the 5%, 10%, ... 100% of the samples with the highest
    confidence (`CURVE`)."""
    errors, _ = _errors(probs.max(axis=1), probs.argmax(axis=1) != labels)
    return [float(errors[k - 1] / k) for k in (_first(len(labels), c) for c in CURVE)]
