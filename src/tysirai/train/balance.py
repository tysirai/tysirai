"""Rare classes in the training rows (#939): the weight of each class in the loss
(`loss.class_weight`), or a draw of the rows that gives each class the same share (`data.sample`).

The numbers come from the rows that train, after the `ids` files, once per run. `balanced` is the
rule of scikit-learn, `n / (K * n_c)`; `sqrt_balanced` is its square root, a weaker correction.
For several labels per sample, the weight of a label is that of its positives, `pos_weight` of
torch: the negatives over the positives, without the missing ones.

Both change what the scores mean: a rare class gets higher probabilities than its share, so the
model is less calibrated.

Built on: torch. scikit-learn (`compute_class_weight`) has the same rule for the classes, but
`tysirai[train]` does not install it, and it has none for several labels.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import torch

from tysirai.train.losses import multilabel_targets

__all__ = ["balanced_draws", "class_weights", "count_classes", "empty_classes"]

Counts = dict[str, list[int]]
"""`rows` of each class, or `negative` and `positive` of each label."""


def count_classes(
    kind: str, targets: Sequence[Any], classes: int, uncertain: str | None = None
) -> Counts:
    """The training rows of each class; for `bce`, the negatives and the positives of each label
    that the loss counts."""
    if kind == "bce":
        t = multilabel_targets(targets, uncertain or "ignore")
        return {"negative": (t == 0).sum(0).tolist(), "positive": (t == 1).sum(0).tolist()}
    return {"rows": torch.bincount(torch.tensor(targets), minlength=classes).tolist()}


def empty_classes(counts: Counts) -> list[str]:
    """What is missing to balance the classes: a class without a row, a label with one value."""
    if "rows" in counts:
        return [f"class {k} has no training row" for k, n in enumerate(counts["rows"]) if n == 0]
    return [
        f"class {k} has no {value} training row"
        for k, pair in enumerate(zip(counts["negative"], counts["positive"], strict=True))
        for value, n in zip(("negative", "positive"), pair, strict=True)
        if n == 0
    ]


def class_weights(rule: str | Sequence[float], counts: Counts) -> list[float]:
    """One weight per class: those given, or by `balanced` or `sqrt_balanced` from the counts,
    which have no empty class (`empty_classes`)."""
    if not isinstance(rule, str):
        return [float(w) for w in rule]
    if "rows" in counts:
        rows = counts["rows"]
        found = [sum(rows) / (len(rows) * n) for n in rows]
    else:
        pairs = zip(counts["negative"], counts["positive"], strict=True)
        found = [negative / positive for negative, positive in pairs]
    return [math.sqrt(w) for w in found] if rule == "sqrt_balanced" else found


def balanced_draws(targets: Sequence[Any], generator: torch.Generator) -> torch.Tensor:
    """The rows of an epoch drawn with replacement: a class first, each one alike, then one of
    its rows. There are as many draws as rows.

    A draw is `row + n * k` for the `k`-th time that the row is drawn (`n` rows, `k` from 0), so
    `draw % n` is the row, and each draw has a number of its own, for its augmentation."""
    numbers: dict[Any, int] = {}  # of the classes, in the order of the rows
    label = torch.tensor([numbers.setdefault(repr(y), len(numbers)) for y in targets])
    n, by_class, sizes = len(label), label.argsort(stable=True), label.bincount()
    first = sizes.cumsum(0) - sizes
    chosen = torch.randint(len(sizes), (n,), generator=generator)
    part = torch.rand(n, dtype=torch.float64, generator=generator)
    drawn = by_class[first[chosen] + (part * sizes[chosen]).long()]
    ordered, places = drawn.sort(stable=True)
    at = torch.arange(n)
    new = torch.ones(n, dtype=torch.bool)
    new[1:] = ordered[1:] != ordered[:-1]
    times = at - torch.where(new, at, 0).cummax(0).values  # 0, 1, 2, ... within each row
    return drawn + n * torch.empty_like(at).scatter_(0, places, times)
