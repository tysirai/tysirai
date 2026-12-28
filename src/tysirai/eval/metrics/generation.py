"""Metrics of a set of generated samples: Fréchet distance and MMD to a reference set.

Both compare the features of two sets, `(N, D)` and `(M, D)`, not a sample with its target. The
Fréchet distance falls as the sets grow, so only values made with the same numbers of samples
compare; a protocol gives that number. The spread comes from several independent sets: a
bootstrap repeats samples and raises the Fréchet distance.

Built on: torchmetrics (`FrechetInceptionDistance`, `KernelInceptionDistance`), given features
in place of the images, so its Inception network is not used.
"""

from __future__ import annotations

import warnings
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

__all__ = ["MAX_FEATURES", "SetScores", "score_sets", "set_metrics"]

MAX_FEATURES = 8192
"""The most features of the Fréchet distance: its covariances hold their square."""
SUBSET = 1000
SUBSETS = 100
"""The MMD is the mean over 100 random subsets of 1,000 samples, as the kernel Inception distance;
smaller sets are read whole."""


def _given(num_features: int) -> Any:
    """The features are the input: the network that torchmetrics applies to it."""
    import torch

    same: Any = torch.nn.Identity()
    same.num_features = num_features
    return same


def _frechet(reference: torch.Tensor, found: torch.Tensor) -> float:
    from torchmetrics.image.fid import FrechetInceptionDistance

    d = reference.shape[1]
    if d > MAX_FEATURES:
        raise ValueError(
            f"frechet: {d} values per sample, more than {MAX_FEATURES}; compare the features of "
            "an encoder (`generation.features`)"
        )
    metric = FrechetInceptionDistance(feature=_given(d))
    metric.update(reference, real=True)
    metric.update(found, real=False)
    return float(metric.compute())


def _mmd(reference: torch.Tensor, found: torch.Tensor) -> float:
    import torch
    from torchmetrics.image.kid import KernelInceptionDistance

    size = min(SUBSET, len(reference), len(found))
    whole = size == len(reference) == len(found)
    with warnings.catch_warnings(), torch.random.fork_rng(devices=[]):
        warnings.filterwarnings("ignore", message=".*will save all extracted features.*")
        torch.manual_seed(0)  # the subsets
        metric = KernelInceptionDistance(
            feature=_given(reference.shape[1]), subsets=1 if whole else SUBSETS, subset_size=size
        )
        metric.update(reference, real=True)
        metric.update(found, real=False)
        return float(metric.compute()[0])


_METRICS = {"frechet": _frechet, "mmd": _mmd}


def set_metrics(
    reference: torch.Tensor, found: torch.Tensor, metrics: Sequence[str]
) -> dict[str, float]:
    """The `metrics` of the features `found` of one generated set against `reference`."""
    if reference.shape[1] != found.shape[1]:
        raise ValueError(
            f"a generated sample has {found.shape[1]} values and one of the reference "
            f"{reference.shape[1]}"
        )
    if min(len(reference), len(found)) < 2:
        raise ValueError("a set needs two samples or more")
    if not (reference.isfinite().all() and found.isfinite().all()):
        raise ValueError("a feature is not finite (a missing cell of the reference, for example)")
    pair = reference.double(), found.double()
    return {name: _METRICS[name](*pair) for name in metrics}


@dataclass(frozen=True)
class SetScores:
    """The mean of each metric over the sets, and its standard deviation (from two sets on)."""

    n: int
    """Generated samples per set."""
    sets: int
    reference: int
    values: dict[str, list[float]]

    def get(self, metric: str) -> float | None:
        return float(np.mean(self.values[metric]))

    def as_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"n": self.n, "sets": self.sets, "reference": self.reference}
        for name, found in self.values.items():
            out[name] = float(np.mean(found))
            out[f"{name}_std"] = float(np.std(found, ddof=1)) if len(found) > 1 else None
        return out


def score_sets(records: Collection[dict[str, Any]], metrics: Sequence[str]) -> SetScores:
    """The scores of one dataset from the records of its sets."""
    rows = list(records)
    if missing := sorted({m for m in metrics for r in rows if m not in r["prediction"]}):
        raise ValueError(f"the run did not compute {missing}; its samples are not kept")
    return SetScores(
        n=rows[0]["n"], sets=len(rows), reference=len(rows[0]["samples"]),
        values={m: [r["prediction"][m] for r in rows] for m in metrics},
    )  # fmt: skip
