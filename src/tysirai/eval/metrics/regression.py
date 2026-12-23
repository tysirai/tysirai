"""Metrics of numeric predictions, for example ages: MAE, CS@k, the epsilon-error, MAE by group.

A sample without a prediction (an image where the protocol prefix found no face, or an answer
the parser could not read) is counted apart (`no_face`, `failures`) and reported next to the
metrics, never scored as a guess. Its metric card says what it scores (decision 64): the
errors (MAE, epsilon-error, MAE by group) leave it out (`missing: excluded`); the shares (CS@k,
class accuracy, one-off accuracy) count it as wrong (`missing: wrong`): their denominator is
every sample of the dataset.

- MAE: mean absolute error.
- CS@k (cumulative score): share of samples with an absolute error of at most `k`.
- Epsilon-error (apparent age, ChaLearn LAP 2015): mean of `1 - exp(-(x - mu)^2 / (2 sigma^2))`,
  with `mu` and `sigma` the mean and standard deviation of the annotators' votes. A sample with
  `sigma = 0` scores 0 when `x = mu` and 1 otherwise.
- MAE by age group: MAE over the samples whose label is in `[edge_i, edge_i+1)`; the last
  group is open (`70+`).
- Class accuracy (age groups): the label is put in its class, `[edge_i, edge_i+1)` of the class
  edges (the last class is open), and the prediction is a class index; share of samples whose
  predicted class is the class of the label.
- One-off accuracy: share of samples whose predicted class is at most one class away.

Built on: numpy.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "NumberScores",
    "class_of",
    "cumulative_score",
    "epsilon_error",
    "group_names",
    "layer_values",
    "mae",
    "mae_by_group",
    "mae_by_layer",
    "score_numbers",
]

CS = re.compile(r"cs@([1-9][0-9]?)")
"""`cs@k`, with `k` from 1 to 99."""


def mae(predictions: np.ndarray, labels: np.ndarray) -> float:
    return float(np.abs(predictions - labels).mean())


def cumulative_score(predictions: np.ndarray, labels: np.ndarray, k: float) -> float:
    return float((np.abs(predictions - labels) <= k).mean())


def epsilon_error(predictions: np.ndarray, means: np.ndarray, stds: np.ndarray) -> float:
    if (stds < 0).any():
        raise ValueError("a standard deviation is negative")
    diff = predictions - means
    with np.errstate(divide="ignore", invalid="ignore"):
        errors = np.where(
            stds > 0, 1 - np.exp(-(diff**2) / (2 * stds**2)), (diff != 0).astype(float)
        )
    return float(errors.mean())


def class_of(labels: np.ndarray, edges: list[int]) -> np.ndarray:
    """Class index of each label for the class edges `[e0, e1, ...]`: `i` for a label in
    `[e_i, e_i+1)`, the last class open; -1 below the first edge (never right)."""
    return np.searchsorted(np.asarray(edges, dtype=float), labels, side="right") - 1


def group_names(edges: list[int]) -> list[str]:
    """`0-12, 13-19, ..., 70+` for the edges `0, 13, ..., 70` (integer ages)."""
    names = [f"{a}-{b - 1}" for a, b in itertools.pairwise(edges)]
    return [*names, f"{edges[-1]}+"]


def mae_by_group(
    predictions: np.ndarray, labels: np.ndarray, edges: list[int]
) -> dict[str, dict[str, float | int | None]]:
    """Per group: its number of samples and its MAE (`None` for an empty group). A label below
    the first edge is in no group."""
    bounds = [*edges, np.inf]
    result: dict[str, dict[str, float | int | None]] = {}
    for name, lo, hi in zip(group_names(edges), bounds, bounds[1:], strict=False):
        inside = (labels >= lo) & (labels < hi)
        n = int(inside.sum())
        result[name] = {"n": n, "mae": mae(predictions[inside], labels[inside]) if n else None}
    return result


def layer_values(values: list[Any]) -> list[str]:
    """The values of a layer as their texts, in text order; `None` is no value. Two values
    with one text (`1` and `"1"`) are refused, as they would share a group."""
    kept = {v for v in values if v is not None}
    names = sorted({str(v) for v in kept})
    if len(names) != len(kept):
        raise ValueError(f"layer values {sorted(kept, key=str)} differ but share a text")
    return names


def mae_by_layer(
    predictions: np.ndarray, labels: np.ndarray, values: list[Any], names: list[str] | None = None
) -> dict[str, dict[str, float | int | None]]:
    """Per value of a layer (gender, race, ...): its number of samples and its MAE (`None` for
    a value with no sample). `names` are the values to report, by default those of `values`
    (`layer_values`). A sample whose value is `None` is in no group."""
    result: dict[str, dict[str, float | int | None]] = {}
    for name in layer_values(values) if names is None else names:
        inside = np.array([v is not None and str(v) == name for v in values], dtype=bool)
        n = int(inside.sum())
        result[name] = {"n": n, "mae": mae(predictions[inside], labels[inside]) if n else None}
    return result


@dataclass(frozen=True)
class NumberScores:
    """Scores of one dataset: the metrics over the scored samples, and what was not scored."""

    n: int
    """Samples with a prediction."""
    total: int
    """Samples of the dataset."""
    no_face: int = 0
    """Samples where the protocol prefix found no face."""
    failures: int = 0
    """Samples with a face but no number in the prediction (for example an unreadable answer)."""
    values: dict[str, float | None] = field(default_factory=dict)
    """Metric name to its value; `None` when no sample was scored."""
    by_group: dict[str, dict[str, float | int | None]] = field(default_factory=dict)
    by_layer: dict[str, dict[str, dict[str, float | int | None]]] = field(default_factory=dict)
    """Layer to the MAE of each of its values (`mae_by_layer`)."""

    def get(self, metric: str) -> float | None:
        return self.values[metric]

    def as_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"n": self.n, "total": self.total}
        out |= {"no_face": self.no_face, "failures": self.failures, **self.values}
        if self.by_group:
            out["mae_by_group"] = self.by_group
        if self.by_layer:
            out["mae_by_layer"] = self.by_layer
        return out


def score_numbers(
    predictions: list[float | None],
    labels: list[float],
    *,
    metrics: list[str],
    found: list[bool] | None = None,
    stds: list[float] | None = None,
    groups: list[int] | None = None,
    clip: tuple[float, float] | None = None,
    classes: list[int] | None = None,
    layers: dict[str, list[Any]] | None = None,
) -> NumberScores:
    """Score one dataset. `found` marks the samples where the prefix found a face; `stds` are
    needed by `epsilon_error`; `groups` are the edges of `mae_by_group`; `clip` bounds the
    predictions before scoring; `classes` are the class edges of `class_accuracy` and
    `one_off`, whose predictions are class indices; `layers` are the values of the layers of
    `mae_by_layer`, one per sample."""
    total = len(labels)
    if len(predictions) != total or (found is not None and len(found) != total):
        raise ValueError("predictions, labels and found must have one entry per sample")
    if stds is not None and len(stds) != total:
        raise ValueError("stds must have one entry per sample")
    if layers and any(len(v) != total for v in layers.values()):
        raise ValueError("layers must have one value per sample")
    if not np.isfinite(np.array(labels, dtype=float)).all() or (
        stds is not None and not np.isfinite(np.array(stds, dtype=float)).all()
    ):
        raise ValueError("labels and stds must be finite numbers")
    predictions = [None if p is None or not np.isfinite(p) else p for p in predictions]
    if "epsilon_error" in metrics and stds is None:
        raise ValueError("epsilon_error needs the standard deviations of the labels")
    if {"class_accuracy", "one_off"} & set(metrics) and not classes:
        raise ValueError("class_accuracy and one_off need the class edges")
    face = found if found is not None else [True] * total
    keep = [i for i in range(total) if face[i] and predictions[i] is not None]
    no_face = sum(not f for f in face)
    failures = sum(1 for i in range(total) if face[i] and predictions[i] is None)
    x = np.array([predictions[i] for i in keep], dtype=float)
    y = np.array([labels[i] for i in keep], dtype=float)
    if clip is not None:
        x = np.clip(x, *clip)
    values: dict[str, float | None] = {}
    for metric in metrics:
        if not keep:
            values[metric] = None
        elif metric == "mae":
            values[metric] = mae(x, y)
        elif metric == "epsilon_error":
            assert stds is not None
            values[metric] = epsilon_error(x, y, np.array([stds[i] for i in keep], dtype=float))
        elif metric in ("class_accuracy", "one_off"):
            assert classes
            label = class_of(y, classes)  # -1: in no class, never right
            off = np.abs(np.rint(x) - label)
            right = (label >= 0) & (off <= (0 if metric == "class_accuracy" else 1))
            values[metric] = float(right.sum()) / total
        elif (m := CS.fullmatch(metric)) is not None:
            values[metric] = cumulative_score(x, y, int(m.group(1))) * len(keep) / total
        else:
            raise ValueError(f"unknown metric {metric!r}")
    by_group = mae_by_group(x, y, groups) if groups else {}
    # every value of the dataset is reported, also one whose samples were all left unscored
    by_layer = {
        k: mae_by_layer(x, y, [v[i] for i in keep], names)
        for k, v in (layers or {}).items()
        if (names := layer_values(v))
    }
    return NumberScores(len(keep), total, no_face, failures, values, by_group, by_layer)
