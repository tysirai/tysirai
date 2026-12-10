"""Load a split of a dataset by its logical name, from a local copy found by the scanner.

    ds = tysirai.load_dataset("tysirai/IIIT5K-STR@v1", split="test")
    ds[0]  # {"sample_id": "test/0", "image": <PIL image>, "text": "PRIVATE"}

The card is found in the catalogs (`tysirai.catalog.tiers`); the copy in the local data
registry (`tysirai data scan`). The files of the split are checked against their SHA-256 before
they are read (hashed again only if their size or time changed). The columns are renamed to the
media and layer names of the card, and `sample_id` follows the card rule (`{split}/{row}`, or
`{path}` for a folder of images).

Two formats are read: `parquet`, and `image-folder` (one image per file). The labels of a
folder of images come from the label reader that its variant names (`labels`), registered by
a pack with `register_labels`: a function of the copy folder and the image files that returns
the fields of each image.

Built on: datasets (Hugging Face), the dataset cards and the scanner.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Copy, Registry, verify_files, verify_split
from tysirai.catalog.tiers import find_card

__all__ = [
    "DataNotFoundError",
    "SplitSource",
    "UnpinnedDatasetWarning",
    "load_dataset",
    "read_split",
    "register_labels",
    "resolve_split",
    "split_ids",
]

LabelReader = Callable[[Path, list[str]], dict[str, dict[str, Any]]]
"""`(copy folder, image files) -> {file: {field: value}}`, one entry per image file."""
_label_readers: dict[str, LabelReader] = {}


def register_labels(name: str, reader: LabelReader) -> None:
    """Register the label reader `name` (for example `age.paplham`) for `image-folder` copies."""
    if name in _label_readers and _label_readers[name] is not reader:
        raise ValueError(f"label reader {name!r} is already registered")
    _label_readers[name] = reader


def _labels(name: str) -> LabelReader:
    if name not in _label_readers:
        from tysirai.core.registry import load_plugins

        load_plugins()  # packs register their readers on import
    if name not in _label_readers:
        raise DataNotFoundError(f"no label reader {name!r}; install the pack that provides it")
    return _label_readers[name]


class DataNotFoundError(LookupError):
    """No local copy of the requested split is known."""


class UnpinnedDatasetWarning(UserWarning):
    """A dataset name without a version was resolved to the version of the catalog."""


@dataclass(frozen=True)
class SplitSource:
    """Where a split is read from: its card, the registered copy and the files of the split."""

    card: DatasetCard
    copy: Copy
    split: str
    files: dict[str, str]
    """Relative path to SHA-256 (from the card) of the files of the split, in reading order."""


def resolve_split(
    name: str,
    split: str,
    *,
    registry: Registry | None = None,
    catalogs: list[Path] | None = None,
    stacklevel: int = 2,
) -> SplitSource:
    """The card and the registered copy of a split, without reading or checking the files.

    Raises `CatalogError` for an unknown name and `DataNotFoundError` when no complete local
    copy of the split is registered.
    """
    found = find_card(name, catalogs)
    card = found.card
    if not found.pinned:
        warnings.warn(
            f"{name} has no version; using {card.name}@{card.version}. "
            "Write the version to keep results reproducible.",
            UnpinnedDatasetWarning,
            stacklevel=stacklevel + 1,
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
    variant = card.variants[copy.variant]
    return SplitSource(
        card, copy, split, {rel: variant.files[rel] for rel in variant.splits[split]}
    )


def split_ids(card: DatasetCard, variant: str, split: str) -> list[str]:
    """The sample ids of a split of a variant of the card, in reading order: one per file of
    an image folder, one per row (the size of the split in the card) of parquet files."""
    if card.variants[variant].format == "parquet":
        return [card.samples.id.format(split=split, row=i) for i in range(card.splits[split].size)]
    rels = card.variants[variant].splits[split]
    return [card.samples.id.format(split=split, row=i, path=r) for i, r in enumerate(rels)]


def read_split(source: SplitSource, registry: Registry, *, rehash: bool = False) -> Any:
    """Check the files of a split (`verify_split`), then read them as a `datasets.Dataset`."""
    card, copy, split = source.card, source.copy, source.split
    paths = verify_split(copy, card, split, registry, rehash=rehash)
    variant = card.variants[copy.variant]
    try:
        import datasets
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("load_dataset needs datasets: pip install 'tysirai[data]'") from exc
    if variant.format == "image-folder":
        return _read_images(source, paths, registry, rehash)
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


def _read_images(source: SplitSource, paths: list[Path], registry: Registry, rehash: bool) -> Any:
    """A folder of images: one row per file of the split, the fields from the label reader."""
    import datasets

    card, copy, split = source.card, source.copy, source.split
    variant = card.variants[copy.variant]
    rels = list(source.files)
    labels: dict[str, dict[str, Any]] = {}
    if variant.labels is not None:
        labels = _labels(variant.labels)(Path(copy.root), rels)
        missing = [rel for rel in rels if rel not in labels]
        if missing:
            raise DataNotFoundError(
                f"{card.name}: the label reader {variant.labels!r} gives no labels for "
                f"{len(missing)} files of split {split!r}, for example {missing[0]}"
            )
        # a label that is a file of the copy (a mask) is checked like the files of the split
        root = Path(copy.root).resolve()
        files = sorted(
            {
                Path(v).resolve().relative_to(root).as_posix()
                for fields in labels.values()
                for v in fields.values()
                if isinstance(v, str)
                and Path(v).is_absolute()
                and Path(v).resolve().is_relative_to(root)
            }
        )
        verify_files(copy, card, files, registry, rehash)
    columns: dict[str, list[Any]] = {
        "sample_id": [
            card.samples.id.format(split=split, row=i, path=r) for i, r in enumerate(rels)
        ]
    }
    for name, column in variant.columns.items():
        if name in card.samples.media:
            columns[name] = [str(p) for p in paths]
        else:
            columns[name] = [labels.get(rel, {}).get(column) for rel in rels]
    data = datasets.Dataset.from_dict(columns)
    for name in card.samples.media:
        if card.samples.media[name] == "image":
            data = data.cast_column(name, datasets.Image())
    return data.select_columns(["sample_id", *variant.columns])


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
    registry = registry if registry is not None else Registry()
    source = resolve_split(name, split, registry=registry, catalogs=catalogs, stacklevel=2)
    return read_split(source, registry, rehash=rehash)
