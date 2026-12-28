"""Saved runs of a dataset whose name or card changed since, and not its data (#891, #894).

A run records the hash of its protocol and of the card of each dataset, and both hold the name of
the dataset. A rename changes these hashes and no sample, label or score. A saved run is therefore
compared with the current protocol and card after the old name is put back into them: it is accepted
only when the hash is then the recorded one, so any other change is still found. The record of the
run is not rewritten.

The same is done for `samples.cluster`, which only the statistics of a board read, from the card of
today: a run from before the card had a cluster, or before the field existed, is accepted.

Built on: the names of the catalog (`tysirai.catalog.names`), the protocols and the cards.
"""

from __future__ import annotations

from itertools import product
from typing import Any

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.names import Names, load_names
from tysirai.catalog.source import CatalogUnavailableError
from tysirai.catalog.tiers import find_card
from tysirai.eval.protocol import Protocol
from tysirai.runs.store import canonical_hash

__all__ = ["current_data", "protocol_hashes"]


def _names() -> Names:
    """The names of the core catalog; none when it cannot be fetched, so that a run without a
    renamed dataset needs no network."""
    try:
        return load_names()
    except CatalogUnavailableError:
        return Names()


def protocol_hashes(protocol: Protocol) -> frozenset[str]:
    """The hash of the protocol, and its hashes under the old names of its datasets."""
    names = _names()
    used = sorted({d.dataset.partition("@")[0] for d in protocol.datasets})
    found = set()
    for chosen in product(*(dict.fromkeys([name, *names.all(name)]) for name in used)):
        name_of = dict(zip(used, chosen, strict=True))
        entries = [
            d.model_copy(update={"dataset": f"{name_of[base]}{at}{version}"})
            for d in protocol.datasets
            for base, at, version in [d.dataset.partition("@")]
        ]
        found.add(canonical_hash(protocol.model_copy(update={"datasets": entries}).identity()))
    return frozenset(found)


def current_data(data: Any) -> Any:
    """`identity.data` of a run with each dataset under its current name and card hash, when the
    card differs from the one of the run in its name or `samples.cluster` only; other entries
    unchanged."""
    return [_current(entry) for entry in data] if isinstance(data, list) else data


def _current(entry: dict[str, Any]) -> dict[str, Any]:
    name, _, version = str(entry.get("dataset")).partition("@")
    new = _names().current(name)
    try:
        card = find_card(f"{new}@{version}").card
    except (LookupError, ValueError):  # no catalog, no such card or an unreadable one
        return entry
    if entry.get("card_sha256") not in _hashes(card.model_copy(update={"name": name})):
        return entry
    # a private catalog can still have the card under its old name
    after = card.model_copy(update={"name": new})
    sha = canonical_hash(after.model_dump(mode="json"))
    return {**entry, "dataset": f"{new}@{version}", "card_sha256": sha}


def _hashes(card: DatasetCard) -> set[str]:
    """The hash of the card, of the card without a cluster, and of the card as it was dumped
    before the field `samples.cluster` existed."""
    doc = card.model_dump(mode="json")
    found = {canonical_hash(doc)}
    doc["samples"]["cluster"] = None
    found.add(canonical_hash(doc))
    del doc["samples"]["cluster"]
    return found | {canonical_hash(doc)}
