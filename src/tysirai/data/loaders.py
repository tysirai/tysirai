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
import csv
import hashlib
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path
from string import Formatter
from typing import TYPE_CHECKING, Any, Literal

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.derived import Derived, bases, closure, function, trusting_code
from tysirai.catalog.listed import card_name, file_code
from tysirai.catalog.protocols import (
    ProtocolFileError,
    ProtocolSource,
    fold_codes,
    is_file_name,
    kept_codes,
    parts_of,
    row_ids,
    version_codes,
)
from tysirai.catalog.scanner import LISTED, Copy, Registry, damaged, verify_files, verify_split
from tysirai.catalog.selection import Selection, split_name, whole_id
from tysirai.catalog.tiers import Found, find_card
from tysirai.data.broken import hides_names

if TYPE_CHECKING:
    from tysirai.eval.protocol import MadeField

__all__ = [
    "DataNotFoundError",
    "DeprecatedDatasetWarning",
    "IdenticalFilesWarning",
    "RemovedSamplesWarning",
    "SplitSource",
    "UnpinnedDatasetWarning",
    "WithdrawnDatasetError",
    "allowing_withdrawn",
    "check_withdrawn",
    "load_dataset",
    "read_split",
    "register_labels",
    "register_records",
    "removal",
    "resolve_split",
    "split_ids",
]

_Codes = dict[str, tuple[str, str]]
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


class IdenticalFilesWarning(UserWarning):
    """Samples of two parts, or of two datasets, have the same file."""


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


class RemovedSamplesWarning(UserWarning):
    """Samples of the split are in `removed.tsv` of the card, so they are left out."""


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

    found: Found | None = None
    """Of a card of the format 3: the card as it was found, for the splits of `ids_of`."""
    known: dict[str, str] = field(default_factory=dict)
    """Of a card of the format 3: code of each sample of the copy to its path."""
    samples: dict[str, str] = field(default_factory=dict)
    """Of an alternative: each file to the path of its sample, which gives the id and the labels."""
    beside: dict[str, dict[str, str]] = field(default_factory=dict)
    """Of each layer in a file of its own: the image to that file."""
    tables: tuple[str, ...] = ()
    """The files with labels of many images."""
    official: SplitSource | None = None
    """Of an alternative: the official files, which have the tables."""
    removed: frozenset[str] = frozenset()
    """The samples of the split that `removed.tsv` of the card leaves out."""
    left_out: int = 0
    """Samples of the split that the alternative does not have (`missing="drop"`)."""
    selection: Selection | None = None
    """What is chosen of the split (`tysirai.catalog.selection`)."""
    chosen: frozenset[str] | None = None
    """The ids of the chosen samples."""
    bases: tuple[str, ...] = ()
    """Of a card of the format 3 with parquet files: the splits whose files are read, in order."""
    fields: Mapping[str, Derived] = field(default_factory=dict)
    """The fields that `read_split` makes from others, in the order they are needed."""

    def sample_of(self, rel: str) -> str:
        """The path in the id of the sample that a file shows."""
        return self.samples.get(rel) or card_name(rel)

    def ids_of(self, dataset: str, split: str) -> set[str] | None:
        """The ids of the samples of the copy that are in `split` of `dataset` (`name@version`, a
        version that the card knows). None when the card cannot tell."""
        if self.found is None:
            return None
        try:
            rule, (base, chosen) = self.card.samples.id, split_name(split)
            if self.card.in_rows and base in self.card.splits:
                ids = {rule.format(split=base, row=i) for i in range(self.card.splits[base].size)}
            else:
                codes = version_codes(self.found, dataset.partition("@")[2], split)
                known = row_ids(self.card) if self.card.in_rows else {
                    c: rule.format(path=path) for c, path in self.known.items()
                }  # fmt: skip
                ids = {known[c] for c in codes & known.keys()}
            # by the parts alone: with `where`, these are more samples than the split has
            return {i for i in ids if chosen is None or chosen.takes(_group(self.card, i))}
        except (ProtocolFileError, LookupError):  # LookupError: an id that needs more than a path
            return None

    @cached_property
    def _whole(self) -> frozenset[str]:
        return frozenset(_whole(self.selection, i) for i in self.chosen or ())

    def has(self, sample_id: str) -> bool:
        """Whether a sample of the split is chosen, or one of its items is."""
        return self.chosen is None or sample_id in self._whole

    @property
    def size(self) -> int:
        """The number of samples: those that are chosen, or the size in the card, or, for
        a fold of a benchmark and for an alternative, which are images, the number of files."""
        if self.chosen is not None:
            return len(self.chosen)
        known = None if self.samples or self.left_out else self.card.splits.get(self.split)
        return len(self.files) if known is None else known.size - len(self.removed)


def removal(sources: Iterable[SplitSource]) -> dict[str, Any]:
    """What a run records when samples of its splits, of one card, are left out by `removed.tsv`:
    the version of the list and their number. Empty when none is, so the id of the run stays."""
    sources = list(sources)
    ids = {i for source in sources for i in source.removed}
    if not ids or (listed := sources[0].card.removed) is None:
        return {}
    return {"removed": {"version": listed.version, "samples": len(ids)}}


def _changed_files(registry: Registry, card: DatasetCard, split: str) -> str:
    """For an error: each copy of `card` with a changed file that `split` can use, one of the
    split or of no split. A folder that is a good copy of another version, that is not there now,
    or whose variant does not have the split is left out."""
    text = ""
    for copy in damaged([c for c in registry.copies.values() if c.name == card.name]):
        if copy.version != card.version or copy.variant not in card.variants:
            continue
        splits = card.variants[copy.variant].splits
        if split in splits and Path(copy.root).is_dir():
            others = {rel for names in splits.values() for rel in names} - set(splits[split])
            if used := [rel for rel in copy.changed if rel not in others]:
                text += f"; {copy.root} has a changed {used[0]}"
    return text


def resolve_split(
    name: str,
    split: str,
    *,
    registry: Registry | None = None,
    catalogs: list[Path] | None = None,
    needs: Iterable[str] = (),
    missing: Literal["error", "drop"] = "error",
    stacklevel: int = 2,
    fields: Mapping[str, Derived] | None = None,
) -> SplitSource:
    """The card and the registered copy of a split, without reading or checking the files.

    `needs` names the media and the layers that will be read: a copy that its card says to be
    `without` one of them is passed over. The field of an alternative of the card, such as
    `image_cropped`, gives its images in place of the official ones; `missing="drop"` then leaves
    out the samples that it does not have, which are an error otherwise.

    `fields` are those made from others that `needs` and the selection can name.

    A split can have a selection after its name (`tysirai.catalog.selection`); its files are then
    checked and its labels read here, to know the samples.

    Raises `CatalogError` for an unknown name and `DataNotFoundError` when no complete local
    copy of the split is registered, or none has the fields of `needs`.
    """
    needs = {*needs}
    if "?" in split:
        registry = registry if registry is not None else Registry()
        try:
            base, rule = split_name(split)
        except ValueError as exc:
            raise DataNotFoundError(str(exc)) from None
        assert rule is not None
        wanted = {*needs, *rule.where, *rule.each}
        if not needs and wanted.isdisjoint(fields or ()):  # all fields, not only these
            wanted = wanted if find_card(name, catalogs).card.files is None else set()
        whole = resolve_split(
            name, base, registry=registry, catalogs=catalogs, needs=wanted,
            missing=missing, stacklevel=stacklevel + 1, fields=fields,
        )  # fmt: skip
        return replace(whole, selection=rule, chosen=_choose(whole, rule, registry))
    if fields:
        plain = resolve_split(
            name, split, registry=registry, catalogs=catalogs, needs=bases(needs, fields),
            missing=missing, stacklevel=stacklevel + 1,
        )  # fmt: skip
        return replace(plain, fields=closure(needs, fields))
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
    needed = set(needs)
    if card.files is not None:
        return _resolve_listed(
            found, split, registry if registry is not None else Registry(), frozenset(needed),
            missing,
        )  # fmt: skip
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
            f"no local copy of {card.name}@{card.version} split {split!r}"
            + _changed_files(registry, card, split)
            + f". Obtain the data ({source}), then run: tysirai data scan FOLDER"
            + (
                f"; or, to write it from the official files: tysirai data make "
                f"{card.name}@{card.version} --from FOLDER --out NEW_FOLDER"
                if any(v.maker is not None for v in card.variants.values())
                else ""
            )
        )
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
    out = card.removed.samples.keys() if card.removed is not None else ()
    return SplitSource(
        card, copy, split, {rel: variant.files[rel] for rel in variant.splits[split]},
        frozenset(needed),
        removed=frozenset(i for i in split_ids(card, copy, split) if i in out)
        if out else frozenset(),
    )  # fmt: skip


def _derived(data: Any, source: SplitSource, only: Iterable[str] | None = None) -> Any:
    fields = source.fields if only is None else closure(only, source.fields)
    if not fields:
        return data
    from tysirai.data.derive import derive

    return derive(data, fields, source.card, f"{source.copy.variant} {source.split}")


def _group(card: DatasetCard, sample_id: str) -> str:
    """What a part never divides: the cluster of the sample, or the sample."""
    try:
        return sample_id if card.cluster is None else card.cluster.of(sample_id)
    except ValueError as exc:
        raise DataNotFoundError(f"{card.name}: {exc}") from None


def iter_rows(data: Any) -> Iterator[dict[str, Any]]:
    """The rows of a table without media. They are read many at once: one by one, `datasets` takes
    about eight times as long."""
    for table in data.with_format("arrow").iter(10_000):
        yield from table.to_pylist()


def read_column(data: Any, name: str) -> list[Any]:
    """A column without media, read as `iter_rows` does."""
    return [row[name] for row in iter_rows(data.select_columns([name]))]


def _choose(source: SplitSource, rule: Selection, registry: Registry) -> frozenset[str]:
    whole = _read_split(source, registry, rehash=False)
    if source.chosen is not None:  # a fold of the rows of parquet files
        fold = source.chosen
        whole = whole.select(
            [i for i, sid in enumerate(read_column(whole, "sample_id")) if sid in fold]
        )
    data = _derived(_items(whole, rule.each, source.card), source, only=rule.where)
    if lost := sorted(set(rule.where) - set(data.column_names)):
        raise DataNotFoundError(f"{source.card.name}: this copy has no {lost}")
    taken: set[str] | None = None
    if rule.part is not None:  # before `where`, so the parts do not depend on it
        parts = _parts(source, whole, rule, only=rule.part)
        taken = {
            i for i, p in zip(read_column(whole, "sample_id"), parts, strict=True) if p == rule.part
        }
    ids = [
        str(row["sample_id"])
        for row in iter_rows(data.select_columns(["sample_id", *rule.where]))
        if rule.fits(row) and (taken is None or _whole(rule, row["sample_id"]) in taken)
    ]
    if not ids:
        raise DataNotFoundError(
            f"{source.card.name}: no sample of {source.split!r} fits {rule}: check the values"
        )
    return frozenset(ids)


def _whole(rule: Selection | None, sample_id: str) -> str:
    """The id in the card of a sample that can be an item of a list."""
    return whole_id(sample_id) if rule is not None and rule.each else sample_id


def _items(data: Any, each: Sequence[str], card: DatasetCard) -> Any:
    """`data` with one row for each item of the lists `each`, which belong together."""
    if not each:
        return data
    import datasets

    from tysirai.data.photos import beside

    if lost := [name for name in each if name not in data.column_names]:
        raise DataNotFoundError(f"{card.name}: each: this copy has no {lost}")
    if single := [n for n in each if isinstance(data.features[n], datasets.Value)]:
        raise ValueError(f"{card.name}: each: {single} has one value per sample, not a list")
    rows: list[int] = []
    items: dict[str, list[Any]] = {"sample_id": [], **{name: [] for name in each}}
    for i, (sample, *lists) in enumerate(
        zip(*(read_column(data, name) for name in ("sample_id", *each)), strict=True)
    ):
        sizes = {len(values or ()) for values in lists}
        if len(sizes) > 1:
            raise ValueError(f"{card.name}: each: the lists of {sample} have other lengths")
        for n in range(*sizes):
            rows.append(i)
            items["sample_id"].append(f"{sample}#{n}")
            for name, values in zip(each, lists, strict=True):
                items[name].append(values[n])
    kinds = {n: data.features[n] for n in each}
    kinds = {n: kind[0] if isinstance(kind, list) else kind.feature for n, kind in kinds.items()}
    new = datasets.Dataset.from_dict(
        items, features=datasets.Features({"sample_id": datasets.Value("string"), **kinds})
    )
    kept = data.select(rows).remove_columns(["sample_id", *each]).flatten_indices()
    return beside(kept, new).select_columns(data.column_names)


def contents(source: SplitSource, data: Any) -> list[str | None]:
    """What tells whether two samples of `data` have the same image: the SHA-256 of its file, or
    of the bytes in a parquet file. None for a sample without an image."""
    import datasets

    card, ids = (
        source.card,
        [_whole(source.selection, str(i)) for i in read_column(data, "sample_id")],
    )
    form = card.variants[source.copy.variant].format
    if form == "image-folder":
        rule, split = card.samples.id, source.split
        files = {
            rule.format(split=split, row=i, path=source.sample_of(rel)): sha
            for i, (rel, sha) in enumerate(source.files.items())
        }
        return [files.get(i) for i in ids]
    images = [n for n, kind in card.media.items() if kind == "image" and n in data.column_names]
    if not images:
        return [None] * len(ids)
    root = Path(source.copy.root)
    known = {str(root / rel): sha for rel, sha in source.files.items()}
    found: list[str | None] = []
    for row in data.select_columns(images[:1]).cast_column(images[0], datasets.Image(decode=False)):
        image = row[images[0]]
        if image is None:
            found.append(None)
        elif image["bytes"] is not None:
            found.append(hashlib.sha256(image["bytes"]).hexdigest())
        else:
            found.append(known.get(str(Path(image["path"]))))
    return found


def _parts(
    source: SplitSource, data: Any, rule: Selection, only: str | None = None
) -> list[str | None]:
    """The part of each sample of `data`; says how many are left out, of the part `only`."""
    groups = [
        _group(source.card, _whole(source.selection, str(i)))
        for i in read_column(data, "sample_id")
    ]
    parts, lost = rule.divide(groups, contents(source, data))
    _say_lost({p: n for p, n in lost.items() if only in (None, p)}, source.card.name)
    return parts


def _say_lost(lost: Mapping[str, int], name: str) -> None:
    for part, count in lost.items():
        warnings.warn(
            f"{name}: {count:,} samples are left out of {part!r}: their file is identical to one "
            "of an earlier part",
            IdenticalFilesWarning,
            stacklevel=4,
        )


def _codes_of(registry: Registry, card: DatasetCard, key: str) -> Iterator[tuple[Copy, _Codes]]:
    """The copies `key` of a card of the format 3 that are on the disk, with the path and the
    SHA-256 of each file by its code."""
    for copy in registry.copies.values():
        same = (copy.name, copy.version, copy.variant) == (card.name, card.version, key)
        if same and Path(copy.root).is_dir():
            files = copy.files.items()
            yield copy, {file_code(card_name(rel), r.sha256): (rel, r.sha256) for rel, r in files}


def _resolve_listed(
    found: Found,
    split: str,
    registry: Registry,
    needs: frozenset[str],
    missing: Literal["error", "drop"],
) -> SplitSource:
    """A split of a card of the format 3, or a fold of a benchmark. The copy needs only the files
    that are read, so a copy with a part of the release is enough for some folds."""
    card = found.card
    assert card.files is not None and card.listed is not None
    ref = f"{card.name}@{card.version}"
    if card.in_rows:
        return _resolve_rows(found, split, registry, needs)
    if card.files.format != "image-folder":
        raise DataNotFoundError(f"{ref}: format {card.files.format!r} cannot be read yet")
    try:
        want = kept_codes(found, split)
        removed = fold_codes(found, split) - want
    except ProtocolFileError as exc:
        raise DataNotFoundError(str(exc)) from None
    if removed and not want:
        raise DataNotFoundError(f"{ref}: removed.tsv leaves out every sample of {split!r}")
    most = 0
    asked = [k for k, a in card.alternatives.items() if a.field in needs]
    copies = [*_codes_of(registry, card, LISTED)]
    get, need = "", want
    if len(asked) == 1:
        key = asked[0]
        images = card.alternative_lists[key]
        get = (
            f"tysirai data download {ref} --alternative {key} --to FOLDER, tysirai data extract "
            f"{ref} --alternative {key} --from FOLDER, then "
        )
        need = want & frozenset(images.samples.values())  # the others are counted as left out
        own = [*_codes_of(registry, card, key)]
        # the names of the official images can follow from those of the alternative
        named = {
            images.samples[code]: (path, "0" * 64)
            for _, codes in own
            for code, (rel, _) in codes.items()
            if code in images.samples and (path := images.sample_path(card_name(rel))) is not None
        }
        if named:
            nothing: _Codes = {}
            copies = copies or [(replace(copy, variant=LISTED), nothing) for copy, _ in own[:1]]
            copies = [(copy, named | have) for copy, have in copies]
    for copy, have in sorted(copies, key=lambda c: not need <= c[1].keys()):
        most = max(most, len(need & have.keys()))
        listed = {rel: sha for code, (rel, sha) in have.items() if code in card.listed.names}
        if asked and not card.listed.hidden:  # the list has the paths of images that are not here
            have = {code: (rel, "0" * 64) for code, rel in card.listed.names.items()} | have
        if need <= have.keys():
            files = dict(sorted(have[code] for code in need))
            apart = {str(e.field) for e in card.listed.tree if e.read}
            wanted = apart & needs if needs else apart  # there can be one such file per sample
            try:
                beside = card.listed.beside(files, listed) if wanted else {}
            except ValueError as exc:
                raise DataNotFoundError(f"{ref}: {exc}") from None
            if asked and (wrong := sorted(needs & apart)):
                raise DataNotFoundError(f"{ref}: {wrong} are for the official images only")
            tables = card.listed.tables(listed)
            for path, entry in card.listed.tables(card.listed.names.values()).items():
                asks = needs & set(entry.table.columns if entry.table else ())
                if asks and path not in tables:  # a list with hidden names cannot tell
                    raise DataNotFoundError(f"{ref}: {path}, which has {sorted(asks)}, is missing")
            beside = {name: of for name, of in beside.items() if name in wanted}
            if needs:
                tables = {p: e for p, e in tables.items() if e.table and needs & {*e.table.columns}}
            whole = [rel for rel in files if all(rel in beside[f] for f in needs & beside.keys())]
            left_out = len(files) - len(whole)
            if left_out and missing != "drop":
                raise DataNotFoundError(
                    f"{ref}: {left_out} of the {len(files)} samples of {split!r} have no file with "
                    f"{sorted(needs & beside.keys())}; to leave them out: missing='drop'"
                )
            files = {rel: files[rel] for rel in whole}
            more = {rel: listed[rel] for of in beside.values() for rel in of.values()}
            more |= {rel: listed[rel] for rel in tables}
            source = SplitSource(
                card.with_copy(LISTED, files | more, {split: list(files)}), copy, split, files,
                needs, found, {code: card_name(rel) for code, (rel, _) in have.items()},
                beside=beside,
                tables=tuple(tables),
                left_out=left_out, removed=removed,
            )  # fmt: skip
            if not asked:
                return source
            if len(asked) > 1 or needs & set(card.samples.media):
                raise DataNotFoundError(f"{ref}: ask for the images of one source, not of several")
            return _resolve_alternative(source, asked[0], want, registry, missing)
    raise DataNotFoundError(
        f"no local copy of {ref} has all the files of {split!r} ({most} of {len(need)}). Obtain "
        f"the data ({card.acquire.source}), then run: {get}tysirai data scan FOLDER"
    )


def _resolve_rows(
    found: Found, split: str, registry: Registry, needs: frozenset[str]
) -> SplitSource:
    """A split of a card of the format 3 with parquet files, or a fold of a benchmark, whose rows
    can be in the files of several splits."""
    card = found.card
    assert card.listed is not None
    ref = f"{card.name}@{card.version}"
    chosen, base = None, [split]
    if split not in card.splits:
        try:
            known, codes = row_ids(card), fold_codes(found, split)
        except ProtocolFileError as exc:
            raise DataNotFoundError(str(exc)) from None
        chosen = frozenset(known[code] for code in codes)
        base = [s for s in card.splits if any(i.startswith(f"{s}/") for i in chosen)]
    want = frozenset().union(*(card.listed.splits[s] for s in base))
    for copy, have in _codes_of(registry, card, LISTED):
        if want <= have.keys():
            parts = {s: sorted(have[code][0] for code in card.listed.splits[s]) for s in base}
            files = {rel: sha for rel, sha in sorted(have[code] for code in want)}
            # a fold is read as one split of its files, with the ids of the splits they are of
            parts[split] = [rel for s in base for rel in parts[s]]
            source = SplitSource(
                card.with_copy(LISTED, files, parts), copy, split, files, needs, found,
                chosen=chosen, bases=tuple(base),
            )  # fmt: skip
            return source
    raise DataNotFoundError(
        f"no local copy of {ref} has all the files of {split!r}. Obtain the data "
        f"({card.acquire.source}), then run: tysirai data scan FOLDER"
    )


def _resolve_alternative(
    source: SplitSource,
    key: str,
    want: frozenset[str],
    registry: Registry,
    missing: Literal["error", "drop"],
) -> SplitSource:
    """The samples `want` of `source` with the images of the alternative `key`. The official files
    are needed too: their names give the ids and the labels. When the list of the card has the
    names, only the tables with labels are needed."""
    card, split = source.card, source.split
    ref, name = f"{card.name}@{card.version}", card.alternatives[key].field
    crops = {file: s for file, s in card.alternative_lists[key].samples.items() if s in want}
    left_out = len(want) - len(crops)
    if left_out and missing != "drop":
        raise DataNotFoundError(
            f"{left_out} of the {len(want)} samples of {ref} {split!r} have no {name!r}; to leave "
            "them out: missing='drop', in a protocol data: {missing: drop}"
        )
    most = 0
    for copy, have in _codes_of(registry, card, key):
        most = max(most, len(crops.keys() & have.keys()))
        if crops and crops.keys() <= have.keys():
            order = sorted((source.known[s], *have[file]) for file, s in crops.items())
            files = {rel: sha for _, rel, sha in order}
            return replace(
                source,
                card=card.with_copy(key, files, {split: list(files)}),
                copy=copy,
                files=files,
                samples={rel: sample for sample, rel, _ in order},
                beside={},
                tables=(),
                official=source,
                left_out=left_out,
            )
    raise DataNotFoundError(
        f"no local copy of the alternative {key!r} of {ref} has all the files of {split!r} "
        f"({most} of {len(crops)}). Run: tysirai data download {ref} --alternative {key} --to "
        f"FOLDER, tysirai data extract {ref} --alternative {key} --from FOLDER, then tysirai data "
        "scan FOLDER"
    )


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
    if source.removed and source.card.removed is not None:
        warnings.warn(
            f"{source.card.name}@{source.card.version} {source.split}: {len(source.removed):,} "
            f"samples are left out (removed.tsv, version {source.card.removed.version})",
            RemovedSamplesWarning,
            stacklevel=2,
        )
    data = _read_split(source, registry, rehash=rehash)
    if source.chosen is not None:
        data = _items(data, source.selection.each if source.selection else (), source.card)
        ids = read_column(data, "sample_id")
        data = data.select([i for i, sid in enumerate(ids) if str(sid) in source.chosen])
    data = _derived(data, source)  # after the selection: only its samples are made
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
    data = _read_files(source, registry, rehash=rehash)
    if (
        source.found is not None or not source.removed
    ):  # the files of the format 3 are chosen before
        return data
    ids = data["sample_id"]
    return data.select([i for i, sid in enumerate(ids) if str(sid) not in source.removed])


def _read_files(source: SplitSource, registry: Registry, *, rehash: bool) -> Any:
    card, copy, split = source.card, source.copy, source.split
    paths = verify_split(copy, card, split, registry, rehash=rehash)
    beside = [f for of in source.beside.values() for f in of.values()]
    verify_files(copy, card, [*source.tables, *beside], registry, rehash)
    if (first := source.official) is not None:
        verify_files(first.copy, first.card, [*first.tables], registry, rehash)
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
    if card.in_rows:
        data = class_names(data)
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
    sizes = {s: card.splits[s].size for s in source.bases} or {split: len(data)}
    if sum(sizes.values()) != len(data):
        raise DataNotFoundError(f"{card.name}: {len(data)} rows, the card says {sizes}")
    ids = [card.samples.id.format(split=s, row=row) for s, n in sizes.items() for row in range(n)]
    data = data.add_column("sample_id", ids)
    return data.select_columns(["sample_id", *variant.columns, *more])


def class_names(data: Any) -> Any:
    """The table with the names of its classes, which `datasets` stores as numbers."""
    import datasets
    import pyarrow as pa

    for name, kind in dict(data.features).items():
        if not isinstance(kind, datasets.ClassLabel):
            continue
        numbers = data.select_columns([name]).with_format("arrow")[:][name].to_pylist()
        texts = [None if n is None or n < 0 else kind.names[n] for n in numbers]  # -1: no label
        order, column = data.column_names, pa.array(texts, pa.string())
        data = data.remove_columns([name]).add_column(name, column).select_columns(order)
    return data


def _in_files(card: DatasetCard) -> set[str]:
    """The arrays, the scans and the labels per point: a text cell is the path of a file."""
    return {*card.samples.arrays, *(n for n, layer in card.layers.items() if layer.stored)}


def _read_images(source: SplitSource, paths: list[Path]) -> Any:
    """A folder of images: one row per file of the split, the fields from the label reader."""
    import datasets

    from tysirai.data.photos import HiddenPhoto, Photo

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
    elif card.listed is not None:
        try:
            labels = {rel: card.listed.labels(source.sample_of(rel), card.layers) for rel in rels}
            import tysirai.data.functions  # noqa: F401  (registers them)

            for name, of in source.beside.items():
                how = next(str(e.read) for e in card.listed.tree if e.read and e.field == name)
                for rel in labels.keys() & of.keys():
                    path = Path(copy.root) / of[rel]
                    second = how == "file"
                    labels[rel][name] = str(path) if second else function(how)(path.read_bytes())
            first = source.official or source
            if first.tables:
                samples = {rel: source.sample_of(rel) for rel in labels}
                tabled = card.listed.table_labels(
                    Path(first.copy.root), first.tables, samples.values(), card.layers
                )
                labels = {rel: of | tabled[samples[rel]] for rel, of in labels.items()}
        except (ValueError, csv.Error) as exc:
            raise DataNotFoundError(f"{card.name}: {exc}") from None
    columns: dict[str, list[Any]] = {
        "sample_id": [
            card.samples.id.format(split=split, row=i, path=source.sample_of(r))
            for i, r in enumerate(rels)
        ]
    }
    apart = {str(e.field) for e in card.listed.tree if e.read} if card.listed else set()
    read = set(source.beside)
    if card.listed is not None:
        apart |= {n for e in card.listed.tree if e.table for n in e.table.columns}
        tables = card.listed.tables((source.official or source).tables).values()
        read |= {n for e in tables if e.table for n in e.table.columns}
    names = [n for n in variant.columns if not source.needs or n not in apart or n in read]
    for name in names:
        column = variant.columns[name]
        if name in card.media:
            given = [labels.get(rel, {}).get(column) for rel in rels]
            if name in source.beside:
                columns[name] = given  # never the first image in place of a missing second one
                continue
            columns[name] = [str(p) if g is None else g for g, p in zip(given, paths, strict=True)]
        else:
            columns[name] = [labels.get(rel, {}).get(column) for rel in rels]
    data = datasets.Dataset.from_dict(columns)
    for name, kind in card.media.items():
        if kind == "image" and name in names:
            data = data.cast_column(name, HiddenPhoto() if hides_names(card) else Photo())
    return data.select_columns(["sample_id", *names])


def _read_records(source: SplitSource, paths: list[Path]) -> Any:
    """Rows from the records reader of the variant; image fields become images of the files
    of the split, checked like every other file, and so are the files of arrays and scans."""
    import datasets

    from tysirai.data.photos import HiddenPhoto, Photo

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
            data = data.cast_column(name, HiddenPhoto() if hides_names(card) else Photo())
    return data.select_columns(["sample_id", *variant.columns, *more])


def load_dataset(
    name: str | Sequence[str],
    split: str | Sequence[str],
    *,
    parts: Mapping[str, float] | None = None,
    seed: int = 0,
    each: Iterable[str] = (),
    mix: Iterable[str] = (),
    registry: Registry | None = None,
    catalogs: list[Path] | None = None,
    needs: Iterable[str] = (),
    missing: Literal["error", "drop"] = "error",
    rehash: bool = False,
    trust_code: bool = False,
) -> Any:
    """One split of a dataset as a `datasets.Dataset` with `sample_id` and the card fields that
    the copy has. With `needs`, a copy without one of these fields is passed over.

    In place of a dataset, `name` can be a protocol of a dataset (`org/dataset/age@v2`) or the YAML
    file of one (`my.yaml`): `split` is then one of its parts or test sets, and only the fields of
    its `inputs` and its `target` are given. A field that a function of a Python file makes needs
    `trust_code=True`: the code of the file then runs.

    `needs=["image_cropped"]` asks for the field of an alternative of the card, in place of the
    official images; `missing="drop"` leaves out the samples that it does not have.
    `needs=["face"]` asks for a field that the dataset makes from another one, after `tysirai data
    prepare`. A sample where no face was found has its full image; `missing="drop"` leaves it out.

    With a list of datasets, `split` is read from each and the samples come back as one table;
    when the names of the splits differ, `split` is a list too, one for each dataset. The table has
    the fields of `needs`, or those that all of them have, and `dataset`, the name of the dataset. A
    label with the same name but another type (real age, age group), or with other names for its
    values, is an error, unless `mix` names it. Files that are in several of the datasets are
    counted in a warning.

    `parts={"train": 0.8, "test": 0.2}` divides the samples at random, with `seed`, and gives a
    `datasets.DatasetDict` with these names. The part of a sample comes from a hash of its id, or
    of its patient or subject when the card has a cluster, which is never divided; so the sizes
    are close to the shares, not equal to them. Each dataset of a list is divided by itself. A
    sample whose image file is identical to one of an earlier part is left out, with a warning
    that counts them, so name `train` first. A part without a sample is an error.

    `each=["ages", "boxes"]` makes a sample of each item of these lists, which belong together, such
    as the persons of a photo. Its id is that of the photo and `#0`, `#1`, and so on; the persons of
    one photo are always in the same part.

    The files of the split are checked against the card first; `rehash=True` hashes every file
    instead of trusting the registry for files whose size and time did not change.

    Raises `CatalogError` for an unknown name, `DataNotFoundError` when no complete local copy
    of the split is registered, and `ScanError` when a file of the copy changed.
    """
    registry = registry if registry is not None else Registry()
    rule = None if parts is None else Selection.read({}, parts, seed)
    if rule is not None and not rule.parts:
        raise ValueError("parts: give each part a share, {'train': 0.8, 'test': 0.2}")
    items, needs = Selection.read({}, {}, 0, [*each]), [*needs]
    if items.each and needs:
        needs = [*dict.fromkeys([*needs, *items.each])]

    def load(one: str, part: str) -> tuple[Any, SplitSource]:
        part = f"{part}?{items}" if items.each else part
        return _load_one(one, part, needs, missing, registry, catalogs, rehash)

    if not isinstance(name, str):
        with trusting_code(trust_code):
            return _load_several(name, split, rule, catalogs, needs, frozenset(mix), load)
    if not isinstance(split, str):
        raise ValueError(f"{name}: a list of splits goes with a list of datasets")
    if frozenset(mix):
        raise ValueError(f"{name}: mix goes with a list of datasets")
    if is_file_name(name) or name.count("/") == 2:
        if parts is not None or items.each:
            raise ValueError(f"{name}: a protocol says itself how it is divided: no parts, no each")
        if needs or missing != "error":
            raise ValueError(f"{name}: a protocol says itself what it reads: no needs, no missing")
        with trusting_code(trust_code):
            return _load_protocol(name, split, registry, catalogs, rehash)
    with trusting_code(trust_code):
        loaded = load(name, split)
    if rule is None:
        return loaded[0]
    import datasets

    return datasets.DatasetDict(*_divide([loaded], rule))


def _load_one(
    name: str, split: str, needs: Iterable[str], missing: Literal["error", "drop"],
    registry: Registry, catalogs: list[Path] | None, rehash: bool,
) -> tuple[Any, SplitSource]:  # fmt: skip
    fields = set(needs)
    made: dict[str, MadeField] = {}
    derived: dict[str, Derived] = {}
    if fields and (found := find_card(name, catalogs)).card.files is not None:
        from tysirai.data.fields import known_fields  # needs torch

        made, derived = known_fields(found)
    return _load(name, split, fields, made, derived, missing, registry, catalogs, rehash, name)


def _divide(loaded: list[tuple[Any, SplitSource]], rule: Selection) -> list[dict[str, Any]]:
    """The parts of each table; a file that several tables have is in one part only."""
    groups, same = [], []
    for data, source in loaded:
        ids = (_whole(source.selection, str(i)) for i in read_column(data, "sample_id"))
        groups += [_group(source.card, i) for i in ids]
        same += contents(source, data)
    parts, lost = rule.divide(groups, same)
    names = ", ".join(source.card.name for _, source in loaded)
    if empty := [name for name in rule.parts if name not in parts]:
        raise ValueError(
            f"{names}: no sample is in {empty}: there are {len(set(groups))} samples or groups "
            "that stay together; try another seed or other shares"
        )
    _say_lost(lost, names)
    out, start = [], 0
    for data, _ in loaded:
        mine = parts[start : start + len(data)]
        start += len(data)
        out.append({n: data.select([i for i, p in enumerate(mine) if p == n]) for n in rule.parts})
    return out


def _load_several(
    names: Sequence[str], split: str | Sequence[str], rule: Selection | None,
    catalogs: list[Path] | None, needs: list[str], mix: frozenset[str], load: Callable[..., Any],
) -> Any:  # fmt: skip
    """The samples of several datasets as one table, or as one table per part."""
    import datasets

    if not names:
        raise ValueError("name one dataset or more")
    if wrong := [n for n in names if is_file_name(n) or n.count("/") == 2]:
        raise ValueError(f"{wrong}: a list takes datasets, not protocols")
    splits = [split] * len(names) if isinstance(split, str) else [*split]
    if len(splits) != len(names):
        raise ValueError(f"{len(names)} datasets and {len(splits)} splits: give one split for each")
    cards = [find_card(name, catalogs).card for name in names]
    if len({(card.name, part) for card, part in zip(cards, splits, strict=True)}) < len(cards):
        raise ValueError(f"a dataset is in the list twice: {[*names]}")
    loaded = [load(name, part) for name, part in zip(names, splits, strict=True)]
    types = [_types(find_card(name, catalogs), needs) for name in names]
    if rule is not None:
        tables = _divide(loaded, rule)
        return datasets.DatasetDict(
            {
                part: _join([t[part] for t in tables], cards, needs, types, mix)
                for part in rule.parts
            }
        )
    seen: set[str] = set()
    twice = 0
    for data, source in loaded:
        here = [c for c in contents(source, data) if c is not None]
        twice += sum(c in seen for c in here)
        seen.update(here)
    if twice:
        warnings.warn(
            f"{twice:,} samples have a file that is identical to one of an earlier dataset of "
            f"{[*names]}: these images count twice",
            IdenticalFilesWarning,
            stacklevel=3,
        )
    return _join([data for data, _ in loaded], cards, needs, types, mix)


def _types(found: Found, needs: Iterable[str]) -> dict[str, str]:
    """What each label is, such as `age.real`; of a made field, when its file says it."""
    types = {name: layer.type for name, layer in found.card.layers.items()}
    if found.card.files is not None and {*needs} - types.keys():
        from tysirai.data.fields import known_fields

        types |= {n: spec.type for n, spec in known_fields(found)[1].items() if spec.type}
    return types


def _join(
    tables: list[Any], cards: list[DatasetCard], needs: list[str], known: list[dict[str, str]],
    mix: frozenset[str],
) -> Any:  # fmt: skip
    import datasets

    from tysirai.data.photos import joined

    names = [f"{card.name}@{card.version}" for card in cards]
    fields = list(dict.fromkeys(needs)) or [
        c for c in tables[0].column_names
        if c != "sample_id" and all(c in t.column_names for t in tables)
    ]  # fmt: skip
    if not fields:
        raise DataNotFoundError(f"{names} have no field in common")
    for name, table in zip(names, tables, strict=True):
        if lost := [f for f in fields if f not in table.column_names]:
            raise DataNotFoundError(f"{name} has no {lost}; it has {table.column_names[1:]}")
    casts: dict[str, Any] = {}
    for key in fields:
        types = {n: of[key] for n, of in zip(names, known, strict=True) if key in of}
        if len(set(types.values())) > 1 and key not in mix:
            raise ValueError(
                f"{key!r} is not the same label in these datasets: {types}; to join them all the "
                f"same: mix=[{key!r}]"
            )
        named = {
            n: sorted({*layer.values.values()})
            for n, card in zip(names, cards, strict=True)
            if (layer := card.layers.get(key)) is not None and layer.values
        }
        if len({*map(tuple, named.values())}) > 1 and key not in mix:
            raise ValueError(
                f"{key!r} has other names for its values in these datasets: {named}; to join them "
                f"all the same: mix=[{key!r}]"
            )
        kinds = [table.features[key] for table in tables]
        if any(kind != kinds[0] for kind in kinds):
            numbers = all(
                isinstance(k, datasets.Value) and k.dtype.startswith(("int", "uint", "float"))
                for k in kinds
            )
            if not numbers:
                raise ValueError(f"{key!r} is stored in different ways: {kinds}")
            casts[key] = datasets.Value("float64")
    ready = []
    for name, table in zip(names, tables, strict=True):
        table = table.select_columns(["sample_id", *fields])
        for key, kind in casts.items():
            table = table.cast_column(key, kind)
        ready.append(table.add_column("dataset", [name] * len(table)))
    return joined(ready)


def _load(
    name: str, split: str, fields: set[str], known: dict[str, MadeField],
    derived: dict[str, Derived],
    missing: Literal["error", "drop"], registry: Registry, catalogs: list[Path] | None,
    rehash: bool, asked_as: str,
) -> tuple[Any, SplitSource]:  # fmt: skip
    late = {k: s for k, s in closure(fields, derived).items() if bases([k], derived) & known.keys()}
    needed = bases(fields, derived)
    asked = [field for key, field in known.items() if key in needed]
    if len(asked) > 1:
        names = [field.name for field in asked]
        raise DataNotFoundError(f"{name}: ask for one field made from another, not {names}")
    made = asked[0] if asked else None
    if made is not None and (items := split_name(split)[1]) is not None and items.each:
        raise ValueError(
            f"{name}: {made.name!r} is made once per image, not for each item; cut the items out "
            "with a field of apply: image.crop_box@1"
        )
    kept = made is not None and made.source in needed | fields
    source = resolve_split(
        name, split, registry=registry, catalogs=catalogs, missing=missing, stacklevel=3,
        needs={*needed, *(fields - known.keys() - late.keys())} - {made.name if made else ""}
        | ({made.source} if made else set()),
        fields={k: s for k, s in derived.items() if k not in late},
    )  # fmt: skip
    data = read_split(source, registry, rehash=rehash)
    if made is None:
        return data, source
    from tysirai.data.fields import attach

    data = attach(data, made, source, missing, kept, asked_as)
    if not late:
        return data, source
    from tysirai.data.derive import derive

    key = f"{source.copy.variant} {source.split} {made.prefix}"
    return derive(data, late, source.card, key), source


def _load_protocol(
    name: str, part: str, registry: Registry, catalogs: list[Path] | None, rehash: bool
) -> Any:
    """One set of samples of a protocol by name."""
    from tysirai.eval.protocol import find_source

    source = find_source(name, catalogs)
    if source is None:
        raise DataNotFoundError(f"protocol {name} not found")
    return load_set(source, part, registry, rehash, name)


def load_set(
    source: ProtocolSource, part: str, registry: Registry, rehash: bool = False, name: str = ""
) -> Any:
    """One set of samples of a protocol, with the fields that it names and no other."""
    import datasets

    from tysirai.eval.protocol import returned, split_fields

    name = name or source.name
    sets, fields = parts_of(source), returned(source)
    if part not in sets:
        raise DataNotFoundError(f"{name} has no {part!r}; it has {[*sets]}")
    card = source.found.card
    ref, where = f"{card.name}@{card.version}", [source.found.catalog]
    made, derived = split_fields(source)
    missing: Literal["error", "drop"] = (
        "drop" if source.entry["data"].get("missing") == "drop" else "error"
    )
    asked_as = ref if source.file is None else str(source.file)
    read = [
        _load(ref, split, set(fields), made, derived, missing, registry, where, rehash, asked_as)[0]
        for split in sets[part]
    ]
    if lost := [f for f in fields if f not in read[0].column_names]:
        raise DataNotFoundError(f"{name}: {ref} has no field {lost}")
    return datasets.concatenate_datasets(
        [data.select_columns(["sample_id", *fields]) for data in read]
    )
