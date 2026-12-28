"""Saved runs of a dataset that was renamed since (#891).

A run records the hash of its protocol and of the card of each dataset, and both hold the name of
the dataset. A rename changes these hashes and no sample, label or score. A saved run is therefore
compared with the current protocol and card after the old name is put back into them: it is accepted
only when the hash is then the recorded one, so any other change is still found. The record of the
run is not rewritten.

Built on: the names of the catalog (`tysirai.catalog.names`), the protocols and the cards.
"""

from __future__ import annotations

from itertools import product
from typing import Any

from tysirai.catalog.names import load_names
from tysirai.catalog.tiers import CatalogError, find_card
from tysirai.eval.protocol import Protocol
from tysirai.runs.store import canonical_hash

__all__ = ["current_data", "protocol_hashes"]


def protocol_hashes(protocol: Protocol) -> frozenset[str]:
    """The hash of the protocol, and its hashes under the old names of its datasets."""
    names = load_names()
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
    """`identity.data` of a run with each renamed dataset under its current name and card hash,
    when the card differs from the one of the run in its name only; other entries unchanged."""
    return [_current(entry) for entry in data] if isinstance(data, list) else data


def _current(entry: dict[str, Any]) -> dict[str, Any]:
    name, _, version = str(entry.get("dataset")).partition("@")
    new = load_names().current(name)
    if new == name:
        return entry
    try:
        card = find_card(f"{new}@{version}").card
    except CatalogError:
        return entry
    before = card.model_copy(update={"name": name})
    if canonical_hash(before.model_dump(mode="json")) != entry.get("card_sha256"):
        return entry
    sha = canonical_hash(card.model_dump(mode="json"))
    return {**entry, "dataset": f"{card.name}@{version}", "card_sha256": sha}
