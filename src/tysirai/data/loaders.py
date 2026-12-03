"""Load a split of a dataset by its logical name, from a local copy found by the scanner.

    ds = tysirai.load_dataset("tysirai/IIIT5K-STR@v1", split="test")
    ds[0]  # {"sample_id": "test/0", "image": <PIL image>, "text": "PRIVATE"}

The card is found in the catalogs (`tysirai.catalog.tiers`); the copy in the local data
registry (`tysirai data scan`). The files of the split are checked against their SHA-256 before
they are read (hashed again only if their size or time changed). The columns are renamed to the
media and layer names of the card, and `sample_id` follows the card rule (`{split}/{row}`).

Built on: datasets (Hugging Face), the dataset cards and the scanner.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

from tysirai.catalog.scanner import Registry, verify_split
from tysirai.catalog.tiers import find_card

__all__ = ["DataNotFoundError", "UnpinnedDatasetWarning", "load_dataset"]


class DataNotFoundError(LookupError):
    """No local copy of the requested split is known."""


class UnpinnedDatasetWarning(UserWarning):
    """A dataset name without a version was resolved to the version of the catalog."""


def load_dataset(
    name: str,
    split: str,
    *,
    registry: Registry | None = None,
    catalogs: list[Path] | None = None,
    rehash: bool = False,
) -> Any:
    """One split of a dataset as a `datasets.Dataset` with `sample_id` and the card fields.

    The files of the split are checked against the card first; `rehash=True` hashes every file
    instead of trusting the registry for files whose size and time did not change.

    Raises `CatalogError` for an unknown name, `DataNotFoundError` when no complete local copy
    of the split is registered, and `ScanError` when a file of the copy changed.
    """
    found = find_card(name, catalogs)
    card = found.card
    if not found.pinned:
        warnings.warn(
            f"{name} has no version; using {card.name}@{card.version}. "
            "Write the version to keep results reproducible.",
            UnpinnedDatasetWarning,
            stacklevel=2,
        )
    if split not in card.splits:
        known = sorted(card.splits)
        raise DataNotFoundError(
            f"{card.name}@{card.version} has no split {split!r}; it has {known}"
        )
    registry = registry if registry is not None else Registry()
    copies = registry.find(card.name, card.version, split)
    if not copies:
        source = card.acquire.source
        raise DataNotFoundError(
            f"no local copy of {card.name}@{card.version} split {split!r}. Obtain the data "
            f"({source}), then run: tysirai data scan FOLDER"
        )
    copy = copies[0]
    paths = verify_split(copy, card, split, registry, rehash=rehash)
    variant = card.variants[copy.variant]
    try:
        import datasets
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("load_dataset needs datasets: pip install 'tysirai[data]'") from exc
    if variant.format != "parquet":
        raise DataNotFoundError(f"{card.name}: format {variant.format!r} cannot be read yet")
    data = datasets.load_dataset("parquet", data_files=[str(p) for p in paths], split="train")
    rename = {column: field for field, column in variant.columns.items() if column != field}
    data = data.select_columns(list(variant.columns.values()))
    if rename:
        data = data.rename_columns(rename)
    ids = [card.samples.id.format(split=split, row=row) for row in range(len(data))]
    data = data.add_column("sample_id", ids)
    return data.select_columns(["sample_id", *variant.columns])
