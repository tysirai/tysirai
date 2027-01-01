"""Groups of samples that are in more than one split: one patient in train and test, for example.

    for pair in groups_across_splits(card):
        print(pair.one, pair.two, len(pair.groups), len(pair.rows))

This needs the card and its lists only, no copy of the data. `tysirai data audit` makes the same
comparison on a local copy. A group is what `samples.cluster` or `clusters.tsv` of the card names;
a wrong or missing name in the release is not found here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import NamedTuple

from tysirai.catalog.cards import ClusterList, DatasetCard

__all__ = ["NotListed", "Shared", "groups_across_splits", "shared_groups"]


class NotListed(ValueError):
    """The card and its lists do not say which group each sample is in."""


class Shared(NamedTuple):
    """The groups that are in the split `one` and in the split `two`."""

    one: str
    two: str
    groups: frozenset[str]
    """Can have names of persons: a public report gives only their number."""
    rows: list[int]
    """The samples of `two` that are in these groups, by their place in `two`."""


def shared_groups(splits: Mapping[str, Sequence[str]]) -> list[Shared]:
    """Every pair of splits compared; `splits` has the group of each sample of a split."""
    out = []
    for (one, first), (two, second) in combinations(splits.items(), 2):
        both = frozenset(first) & frozenset(second)
        out.append(Shared(one, two, both, [i for i, g in enumerate(second) if g in both]))
    return out


def groups_across_splits(card: DatasetCard) -> list[Shared]:
    """Every pair of splits of a card. Raises `NotListed` when the card cannot answer."""
    if card.cluster is None:
        raise NotListed("the card names no groups")
    if len(card.splits) < 2:
        raise NotListed("only one split")
    ids = _sample_ids(card)
    for split, known in card.splits.items():
        if len(ids.get(split, ())) != known.size:
            raise NotListed(f"the lists do not have one line for each sample of {split}")
    try:
        return shared_groups({s: [card.cluster.of(i) for i in ids[s]] for s in card.splits})
    except ValueError:  # its message has a sample id, which can be the name of a person
        raise NotListed("a listed sample has no group") from None


def _sample_ids(card: DatasetCard) -> dict[str, list[str]]:
    """The sample ids of each split, as far as the lists give them."""
    rule = card.samples.id
    if isinstance(card.cluster, ClusterList) and rule.startswith("{split}/"):
        out: dict[str, list[str]] = {}
        for sample in card.cluster.ids:
            out.setdefault(sample.partition("/")[0], []).append(sample)
        return out
    if rule != "{path}":
        raise NotListed("the lists do not have the sample ids")
    if card.listed is not None:
        if card.listed.hidden:
            raise NotListed("the file names are hidden in the list")
        names = card.listed.names
        return {s: sorted(names[c] for c in codes) for s, codes in card.listed.splits.items()}
    if not card.variants:
        raise NotListed("the card has no list")
    return next(iter(card.variants.values())).splits
