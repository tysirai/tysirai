"""Load a split of a dataset by its logical name, from a local copy found by the scanner.

    ds = tysirai.load_dataset("tysirai/IIIT5K-STR@v1", split="test")
    ds[0]  # {"sample_id": "test/0", "image": <PIL image>, "text": "PRIVATE"}

The card is found in the catalogs (`tysirai.catalog.tiers`); the copy in the local data
registry (`tysirai data scan`). The files of the split are checked against their SHA-256 before
they are read (hashed again only if their size or time changed). The columns are renamed to the
media and layer names of the card, and `sample_id` follows the card rule (`{split}/{row}`, or
`{path}` for a folder of images).

Three formats are read: `parquet`, `image-folder` (one image per file) and `records`. The
labels of a folder of images come from the label reader that its variant names (`labels`),
registered by a pack with `register_labels`: a function of the copy folder and the image files
that returns the fields of each image; for a file that is not an image file (a MATLAB slice,
for example) it also gives the decoded image under the column of the image. A `records` copy
has its rows given by the records reader that its variant names (`labels`), registered with
`register_records`: a function of the copy folder and the files of the split that returns one
row per sample (a question about an image, for example), whose image fields are files of the
split; the rule of `sample_id`
may name columns of its rows (`{drive}/{frame}`). Audio media of a parquet copy are given undecoded
(`{"bytes", "path"}`); `tysirai.data.audio.decode_audio` reads them.

Built on: datasets (Hugging Face), the dataset cards and the scanner.
"""

from __future__ import annotations

import contextlib
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from string import Formatter
from typing import Any

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Copy, Registry, verify_split
from tysirai.catalog.tiers import find_card

__all__ = [
    "DataNotFoundError",
    "DeprecatedDatasetWarning",
    "SplitSource",
    "UnpinnedDatasetWarning",
    "WithdrawnDatasetError",
    "allowing_withdrawn",
    "check_withdrawn",
    "load_dataset",
    "read_split",
    "register_labels",
    "register_records",
    "resolve_split",
    "split_ids",
]

LabelReader = Callable[[Path, list[str]], dict[str, dict[str, Any]]]
"""`(copy folder, image files) -> {file: {field: value}}`, one entry per image file; a value
under the column of an image (a PIL image) replaces the file as the image."""
_label_readers: dict[str, LabelReader] = {}
RecordsReader = Callable[[Path, list[str]], list[dict[str, Any]]]
"""`(copy folder, files of the split) -> rows`, each `{column: value}`; a column of images, arrays,
scans or labels per point holds the path of a file of the split, relative to the copy folder, and
None for an array or a scan that the sample does not have."""
_records_readers: dict[str, RecordsReader] = {}


def register_labels(name: str, reader: LabelReader) -> None:
    """Register the label reader `name` (for example `age.paplham`) for `image-folder` copies."""
    if name in _label_readers and _label_readers[name] is not reader:
        raise ValueError(f"label reader {name!r} is already registered")
    _label_readers[name] = reader


def register_records(name: str, reader: RecordsReader) -> None:
    """Register the records reader `name` (for example `medvqa.slake`) for `records` copies."""
    if name in _records_readers and _records_readers[name] is not reader:
        raise ValueError(f"records reader {name!r} is already registered")
    _records_readers[name] = reader


def _records(name: str) -> RecordsReader:
    if name not in _records_readers:
        from tysirai.core.registry import load_plugins

        load_plugins()  # packs register their readers on import
    if name not in _records_readers:
        raise DataNotFoundError(f"no records reader {name!r}; install the pack that provides it")
    return _records_readers[name]


def _labels(name: str) -> LabelReader:
    if name not in _label_readers:
        from tysirai.core.registry import load_plugins

        load_plugins()  # packs register their readers on import
    if name not in _label_readers:
        raise DataNotFoundError(f"no label reader {name!r}; install the pack that provides it")
    return _label_readers[name]


class DataNotFoundError(LookupError):
    """No local copy of the requested split is known."""


class WithdrawnDatasetError(DataNotFoundError):
    """The card of the dataset says its authors withdrew it (`governance.status`, #477)."""


class DeprecatedDatasetWarning(UserWarning):
    """The card of the dataset says it is deprecated."""


_ALLOW_WITHDRAWN: ContextVar[bool] = ContextVar("allow_withdrawn", default=False)


def _refuse_withdrawn(card: Any) -> None:
    if card.governance.status == "withdrawn" and not _ALLOW_WITHDRAWN.get():
        raise WithdrawnDatasetError(
            f"{card.name}@{card.version} is withdrawn (its card, governance.status); to read it "
            "anyway, for an old result: --allow-withdrawn, or tysirai.data.loaders."
            "allowing_withdrawn()"
        )


def check_withdrawn(name: str, catalogs: list[Path] | None = None) -> None:
    """Raise `WithdrawnDatasetError` for a withdrawn dataset, as `resolve_split` does, before
    anything is written (a training run checks it first)."""
    _refuse_withdrawn(find_card(name, catalogs).card)


@contextlib.contextmanager
def allowing_withdrawn(allow: bool = True) -> Iterator[None]:
    """Within the block, a withdrawn dataset is read (with a warning) instead of refused: for
    the reproduction of an old result."""
    token = _ALLOW_WITHDRAWN.set(allow)
    try:
        yield
    finally:
        _ALLOW_WITHDRAWN.reset(token)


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
    needs: frozenset[str] = frozenset()
    """The media and layers that will be read: `read_split` refuses a missing array or scan."""


def resolve_split(
    name: str,
    split: str,
    *,
    registry: Registry | None = None,
    catalogs: list[Path] | None = None,
    needs: Iterable[str] = (),
    stacklevel: int = 2,
) -> SplitSource:
    """The card and the registered copy of a split, without reading or checking the files.

    `needs` names the media and the layers that will be read: a copy that its card says to be
    `without` one of them is passed over.

    Raises `CatalogError` for an unknown name and `DataNotFoundError` when no complete local
    copy of the split is registered, or none has the fields of `needs`.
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
    _refuse_withdrawn(card)
    status = card.governance.status
    if status in ("withdrawn", "deprecated"):
        warnings.warn(
            f"{card.name}@{card.version} is {status} (its card, governance.status)",
            DeprecatedDatasetWarning,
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
            + (
                f"; or, to write it from the official files: tysirai data make "
                f"{card.name}@{card.version} --from FOLDER --out NEW_FOLDER"
                if any(v.maker is not None for v in card.variants.values())
                else ""
            )
        )
    needed = set(needs)
    fits = [c for c in copies if needed.isdisjoint(card.variants[c.variant].without)]
    if not fits:
        lacks = {
            c.variant: sorted(needed.intersection(card.variants[c.variant].without)) for c in copies
        }
        have = sorted(k for k, v in card.variants.items() if needed.isdisjoint(v.without))
        raise DataNotFoundError(
            f"no local copy of {card.name}@{card.version} split {split!r} has all the fields that "
            "are needed: "
            + "; ".join(f"{name!r} is without {fields}" for name, fields in sorted(lacks.items()))
            + (f". Variants that have them: {have}" if have else ". No variant has them")
        )
    copy = fits[0]
    variant = card.variants[copy.variant]
    return SplitSource(
        card, copy, split, {rel: variant.files[rel] for rel in variant.splits[split]},
        frozenset(needed),
    )  # fmt: skip


def _row_ids(card: DatasetCard, split: str, rows: list[dict[str, Any]]) -> list[str]:
    """The ids of the rows of a records reader; the rule may name columns of the rows."""
    rule = card.samples.id
    names = {n for _, n, _, _ in Formatter().parse(rule) if n is not None} - {"split", "row"}
    for i, row in enumerate(rows):
        if lost := sorted(n for n in names if row.get(n) is None):
            raise DataNotFoundError(
                f"{card.name}: the sample id {rule!r} needs {lost}, which row {i} of split "
                f"{split!r} does not have"
            )
    ids = [rule.format(**{**row, "split": split, "row": i}) for i, row in enumerate(rows)]
    if len(set(ids)) != len(ids):
        twice = next(i for i, n in Counter(ids).items() if n > 1)
        raise DataNotFoundError(f"{card.name}: two samples of split {split!r} have the id {twice}")
    return ids


def split_ids(card: DatasetCard, copy: Copy, split: str) -> list[str]:
    """The sample ids of a split of a copy, in reading order: one per file of an image folder,
    one per row (the size of the split in the card) of parquet files and records. The reader of
    the records runs only when the ids name columns of its rows."""
    variant = copy.variant
    named = {n for _, n, _, _ in Formatter().parse(card.samples.id) if n is not None}
    if card.variants[variant].format == "records" and named - {"split", "row"}:
        reader = card.variants[variant].labels
        if reader is None:
            raise DataNotFoundError(f"{card.name}: a records variant names its reader (labels)")
        rows = _records(reader)(Path(copy.root), list(card.variants[variant].splits[split]))
        return _row_ids(card, split, rows)
    if card.variants[variant].format in ("parquet", "records"):
        return [card.samples.id.format(split=split, row=i) for i in range(card.splits[split].size)]
    rels = card.variants[variant].splits[split]
    return [card.samples.id.format(split=split, row=i, path=r) for i, r in enumerate(rels)]


def read_split(source: SplitSource, registry: Registry, *, rehash: bool = False) -> Any:
    """Check the files of a split (`verify_split`), then read them as a `datasets.Dataset`.

    A run never leaves samples out by itself, since its score would be of another set: when an
    array or a scan of `source.needs` is missing in some samples, this is an error."""
    data = _read_split(source, registry, rehash=rehash)
    for name in sorted(source.needs & set(source.card.samples.arrays) & set(data.column_names)):
        if count := data.data.column(name).null_count:
            raise DataNotFoundError(
                f"{source.card.name}: {count} of the {len(data)} samples of split "
                f"{source.split!r} have no {name!r}; use a split that lists only samples with it"
            )
    for name in sorted(source.needs & set(source.card.samples.arrays) & set(data.column_names)):
        for column, key in _sensor_columns(source.card, [name]).items():
            if count := data.data.column(column).null_count:
                raise DataNotFoundError(
                    f"{source.card.name}: {count} of the {len(data)} samples of split "
                    f"{source.split!r} have no {key} of the sensor of {name!r} ({column!r})"
                )
    return data


def _sensor_columns(card: DatasetCard, names: Iterable[str]) -> dict[str, str]:
    """The columns with what each sample says of the lidar of its scans `names`, to the key."""
    specs = [card.samples.arrays.get(name) for name in names]
    return {
        column: key
        for spec in specs
        if spec is not None and spec.sensor is not None
        for key, column in (spec.sensor.per_sample or {}).items()
    }


def _read_split(source: SplitSource, registry: Registry, *, rehash: bool) -> Any:
    card, copy, split = source.card, source.copy, source.split
    paths = verify_split(copy, card, split, registry, rehash=rehash)
    variant = card.variants[copy.variant]
    try:
        import datasets
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("load_dataset needs datasets: pip install 'tysirai[data]'") from exc
    if variant.format == "image-folder":
        return _read_images(source, paths)
    if variant.format == "records":
        return _read_records(source, paths)
    if variant.format != "parquet":
        raise DataNotFoundError(f"{card.name}: format {variant.format!r} cannot be read yet")
    data = datasets.load_dataset("parquet", data_files=[str(p) for p in paths], split="train")
    rename = {column: field for field, column in variant.columns.items() if column != field}
    more = _sensor_columns(card, variant.columns)
    data = data.select_columns(list(dict.fromkeys([*variant.columns.values(), *more])))
    if rename:
        data = data.rename_columns(rename)
    for name, kind in card.samples.media.items():
        if name not in variant.columns:
            continue
        if kind == "audio":  # the bytes of the clip: `tysirai.data.audio.decode_audio` reads them
            data = data.cast_column(name, datasets.Audio(decode=False))
        elif kind == "video":  # the bytes of the clip: `tysirai.data.video.decode_video` reads them
            data = data.cast_column(name, datasets.Video(decode=False))
    for name in _in_files(card) & set(variant.columns):
        if isinstance(data.features[name], datasets.Value):
            # text would be opened as a path: a file that the card does not list, never checked
            raise DataNotFoundError(
                f"{card.name}: the array column {name!r} of a parquet file must hold the numbers "
                f"as lists, not {data.features[name].dtype}"
            )
    ids = [card.samples.id.format(split=split, row=row) for row in range(len(data))]
    data = data.add_column("sample_id", ids)
    return data.select_columns(["sample_id", *variant.columns, *more])


def _in_files(card: DatasetCard) -> set[str]:
    """The arrays, the scans and the labels per point: a text cell is the path of a file."""
    return {*card.samples.arrays, *(n for n, layer in card.layers.items() if layer.stored)}


def _read_images(source: SplitSource, paths: list[Path]) -> Any:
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
    columns: dict[str, list[Any]] = {
        "sample_id": [
            card.samples.id.format(split=split, row=i, path=r) for i, r in enumerate(rels)
        ]
    }
    for name, column in variant.columns.items():
        if name in card.samples.media:
            given = [labels.get(rel, {}).get(column) for rel in rels]
            columns[name] = [str(p) if g is None else g for g, p in zip(given, paths, strict=True)]
        else:
            columns[name] = [labels.get(rel, {}).get(column) for rel in rels]
    data = datasets.Dataset.from_dict(columns)
    for name in card.samples.media:
        if card.samples.media[name] == "image" and name in variant.columns:
            data = data.cast_column(name, datasets.Image())
    return data.select_columns(["sample_id", *variant.columns])


def _read_records(source: SplitSource, paths: list[Path]) -> Any:
    """Rows from the records reader of the variant; image fields become images of the files
    of the split, checked like every other file, and so are the files of arrays and scans."""
    import datasets

    card, copy, split = source.card, source.copy, source.split
    variant = card.variants[copy.variant]
    if variant.labels is None:
        raise DataNotFoundError(f"{card.name}: a records variant names its reader (labels)")
    rels = list(source.files)
    rows = _records(variant.labels)(Path(copy.root), rels)
    if len(rows) != card.splits[split].size:
        raise DataNotFoundError(
            f"{card.name}: the records reader gives {len(rows)} rows for split {split!r}, "
            f"the card says {card.splits[split].size}"
        )
    where = dict(zip(rels, paths, strict=True))
    columns: dict[str, list[Any]] = {"sample_id": _row_ids(card, split, rows)}
    for name, column in variant.columns.items():
        values = [row.get(column) for row in rows]
        image = card.samples.media.get(name) == "image"
        if image or name in _in_files(card):  # a cell of an array may also hold its numbers
            files = [v for v in values if image or isinstance(v, str)]
            unknown = sorted({str(v) for v in files if v not in where})
            if unknown:
                what = "images" if image else f"files of {name!r}"
                raise DataNotFoundError(
                    f"{card.name}: {len(unknown)} {what} of split {split!r} are not files of "
                    f"the split, for example {unknown[0]}"
                )
            values = [str(where[str(v)]) if image or isinstance(v, str) else v for v in values]
        columns[name] = values
    more = _sensor_columns(card, variant.columns)
    columns.update({column: [row.get(column) for row in rows] for column in more})
    data = datasets.Dataset.from_dict(columns)
    for name, kind in card.samples.media.items():
        if kind == "image" and name in variant.columns:
            data = data.cast_column(name, datasets.Image())
    return data.select_columns(["sample_id", *variant.columns, *more])


def load_dataset(
    name: str,
    split: str,
    *,
    registry: Registry | None = None,
    catalogs: list[Path] | None = None,
    needs: Iterable[str] = (),
    rehash: bool = False,
) -> Any:
    """One split of a dataset as a `datasets.Dataset` with `sample_id` and the card fields that
    the copy has. With `needs`, a copy without one of these fields is passed over.

    The files of the split are checked against the card first; `rehash=True` hashes every file
    instead of trusting the registry for files whose size and time did not change.

    Raises `CatalogError` for an unknown name, `DataNotFoundError` when no complete local copy
    of the split is registered, and `ScanError` when a file of the copy changed.
    """
    registry = registry if registry is not None else Registry()
    source = resolve_split(
        name, split, registry=registry, catalogs=catalogs, needs=needs, stacklevel=2
    )
    return read_split(source, registry, rehash=rehash)
