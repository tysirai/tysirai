"""The protocols of one dataset: `protocols.yaml` beside a card of the format 3.

The file has one entry per protocol (`age@v2`), and the fields that all of them can use. An entry
can extend another one: groups are merged, `null` removes a value, and `old_names` is never
inherited. The data of an entry are splits of the card, or the test parts of a benchmark file
(`benchmark/2`), which divides the samples in a way that is not of the authors.

This module finds a protocol and the files that it needs; `tysirai.eval.protocol` makes the
protocol of an evaluation from it. The test part of a fold has a name that is used like that of a
split: `age/utkface-5splits@v2#0`. The other parts have their name after it: `...@v2#0-train`.

Built on: pydantic, PyYAML.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.folds import REST, FoldRule
from tysirai.catalog.listed import Line, NonEmpty, Sha256, read_table, row_code
from tysirai.catalog.selection import Selection, split_name
from tysirai.catalog.tiers import Found, find_card, imported_catalogs, own_root
from tysirai.core.schema import load_yaml
from tysirai.hosts.integrity import IntegrityError, check_relative

__all__ = [
    "PROTOCOLS_FILE",
    "ProtocolFileError",
    "ProtocolSource",
    "benchmarks_of",
    "dataset_entries",
    "find_protocol",
    "file_or_row_codes",
    "fold_codes",
    "fold_parts",
    "kept_codes",
    "imported",
    "joined_entry",
    "needed",
    "needed_samples",
    "label_sources",
    "own_protocol",
    "parts_of",
    "read_benchmark",
    "read_protocols",
    "row_ids",
    "test_sets",
    "version_codes",
]

PROTOCOLS_FILE = "protocols.yaml"


class ProtocolFileError(ValueError):
    """A protocol of a dataset, or its benchmark, that cannot be read."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Data(_Strict):
    """Where the samples of a protocol come from."""

    split: NonEmpty | list[NonEmpty] | None = None
    train: NonEmpty | list[NonEmpty] | None = None
    """The official split, or splits, for training, when `split` is the one that is scored. It
    changes no score; `where` applies to it too."""
    benchmark: NonEmpty | None = None
    fold: Literal["each"] | int | None = None
    missing: Literal["error", "drop", "none", "mask"] = "error"
    where: dict[NonEmpty, Any] = Field(default_factory=dict)
    """Only the samples with these values: `{age: [18, 90], gender: female}`."""
    parts: dict[NonEmpty, float] = Field(default_factory=dict)
    """A division of the samples by shares: `{train: 0.8, test: 0.2}`."""
    seed: int = 0
    each: list[NonEmpty] = Field(default_factory=list)
    """Layers with a list per sample, such as the ages of the persons of a photo: each item is a
    sample."""
    part: NonEmpty | None = None
    """The part that is scored; `test` when it is left out."""


class Parts(_Strict):
    """The file that says which sample is in which part: the columns `folder` and `code`."""

    file: NonEmpty
    sha256: Sha256
    sizes: dict[NonEmpty, int] = Field(min_length=1)


class Exclude(_Strict):
    """Test samples that are left out, per fold: the columns `fold` and `code`."""

    file: NonEmpty
    sha256: Sha256
    per_fold: list[int]


class PartsBenchmark(_Strict):
    """`benchmark/2`: a way to divide the samples of one dataset, by the codes of its list."""

    benchmark: Literal["benchmark/2"]
    name: NonEmpty
    version: NonEmpty
    title: Line
    dataset: NonEmpty
    defined_by: Line
    kind: Literal["official", "derived"]
    """`official`: as its authors describe it; `derived`: changed by TysirAI."""
    parts: Parts
    exclude: Exclude | None = None
    rule: FoldRule | None = None
    """How TysirAI made the folds; the lists of `parts` count, not this."""
    folds: list[dict[NonEmpty, list[NonEmpty] | Literal["rest"]]] = Field(min_length=1)
    """Of each fold, the parts `test`, `train` and `val`. `rest` is every sample that is in no
    other part of the fold."""
    notes: list[Line] = Field(default_factory=list)


@dataclass(frozen=True)
class ProtocolSource:
    """One entry of a `protocols.yaml`, with what it extends."""

    found: Found
    name: str
    """The full name, `org/dataset/age@v2`."""
    entry: dict[str, Any]
    fields: dict[str, Any]
    """The fields made from other fields, which every entry of the file can use."""
    file: Path | None = None
    """The file of a person that has the entry (`my.yaml`), in no catalog."""


def _yaml(path: Path) -> dict[str, Any]:
    try:
        data = load_yaml(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ProtocolFileError(f"cannot read {path}: {exc}") from None
    if not isinstance(data, dict):
        raise ProtocolFileError(f"{path}: expected a mapping")
    return data


def _merged(base: dict[str, Any], own: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in own.items():
        both = isinstance(value, dict) and isinstance(out.get(key), dict)
        out[key] = _merged(out[key], value) if both else value
    return {key: value for key, value in out.items() if value is not None}


def _entry(entries: dict[str, Any], name: str, path: Path, seen: tuple[str, ...]) -> dict[str, Any]:
    if name in seen:
        raise ProtocolFileError(f"{path}: {' extends '.join((*seen, name))}")
    own = entries.get(name)
    if not isinstance(own, dict):
        raise ProtocolFileError(f"{path}: no protocol {name!r}")
    base = own.get("extends")
    own = {key: value for key, value in own.items() if key != "extends"}
    if base is None:
        return _merged({}, own)
    inherited = _entry(entries, str(base), path, (*seen, name))
    inherited.pop("old_names", None)
    if isinstance(own.get("data"), dict) and isinstance(inherited.get("data"), dict):
        # one says which samples in place of the other
        gone = {"split": ("benchmark", "fold"), "benchmark": ("split", "train")}
        lost = {k for key, others in gone.items() if own["data"].get(key) for k in others}
        inherited["data"] = {k: v for k, v in inherited["data"].items() if k not in lost}
    return _merged(inherited, own)


def read_protocols(found: Found) -> tuple[dict[str, Any], dict[str, Any]]:
    """The entries of the `protocols.yaml` of a dataset as they are written, with one for each
    label of a target that has several, and its fields made from other fields; both are empty when
    the card has no such file."""
    card = found.card
    path = found.folder / PROTOCOLS_FILE
    if card.files is None or not path.is_file():
        return {}, {}
    data = _yaml(path)
    if data.get("protocols") != "protocols/1":
        raise ProtocolFileError(f"{path}: expected protocols: protocols/1")
    if data.get("dataset") != f"{card.name}@{card.version}":
        raise ProtocolFileError(
            f"{path} is of {data.get('dataset')}, not of {card.name}@{card.version}"
        )
    entries = {key: value for key, value in data.items() if "@" in key}
    return entries | _labels(entries, entries, path), data.get("fields") or {}


def imported(card: DatasetCard, any_version: bool = False) -> list[Found]:
    """The imported protocols of this version of a dataset (`tysirai protocol import`), each
    with its own copy of the card."""
    out = []
    for folder in imported_catalogs(card.name):
        path = folder / card.short_name
        if (path / PROTOCOLS_FILE).is_file():
            other = DatasetCard.load(path)
            if any_version or other.version == card.version:
                out.append(Found(other, folder, True))
    return out


def dataset_entries(found: Found) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """The protocols of a dataset, of its `protocols.yaml` and the imported ones, each with what
    it extends, and the fields made from other fields."""
    out: dict[str, dict[str, Any]] = {}
    made: dict[str, Any] = {}
    for each in (found, *imported(found.card)):
        path = each.folder / PROTOCOLS_FILE
        entries, fields = read_protocols(each)
        out = {name: _entry(entries, name, path, ()) for name in entries} | out
        made = fields | made
    return out, made


_FILE = re.compile(r"(.+\.ya?ml)(?:#(.+))?", re.IGNORECASE)
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*@v\d+")


def is_file_name(name: str) -> bool:
    """Whether a protocol is named by a file, `my.yaml` or `my.yaml#my-age@v1`."""
    return _FILE.fullmatch(name) is not None


def own_protocol(name: str, catalogs: list[Path] | None = None) -> ProtocolSource:
    """The protocol of a file that a person wrote, `my.yaml`, or `my.yaml#my-age@v1` when the file
    has several. It has the form of a `protocols.yaml`, for a dataset of any catalog; an entry can
    extend one of the dataset, and use its fields."""
    match = _FILE.fullmatch(name)
    if match is None:
        raise ProtocolFileError(f"{name!r} is not a YAML file")
    path, short = Path(match[1]), match[2]
    data = _yaml(path)
    if data.pop("protocols", None) != "protocols/1":
        raise ProtocolFileError(f"{path}: the first line must be protocols: protocols/1")
    found = find_card(str(data.pop("dataset", "")), catalogs)
    fields = data.pop("fields", None) or {}
    if wrong := [key for key in data if not _NAME.fullmatch(key)]:
        raise ProtocolFileError(
            f"{path}: {wrong}: a protocol has a name with a version, for example my-age@v1"
        )
    theirs: dict[str, Any] = {}
    made: dict[str, Any] = {}
    for each in (found, *imported(found.card)):
        entries, more = read_protocols(each)
        theirs, made = entries | theirs, more | made
    if twice := sorted((theirs.keys() & data.keys()) | (made.keys() & fields.keys())):
        raise ProtocolFileError(f"{path}: {found.card.name} has {twice} already: use another name")
    if short is None:
        if len(data) != 1:
            raise ProtocolFileError(f"{path} has {[*data]}: name one, {path.name}#NAME")
        (short,) = data
    entries = theirs | data
    if short not in data:
        entries |= _labels(entries, data, path)
    if short not in entries or short in theirs:
        raise ProtocolFileError(f"{path} has no protocol {short!r}; it has {[*data]}")
    entry = _entry(entries, short, path, ())
    return ProtocolSource(found, f"{found.card.name}/{short}", entry, made | fields, path)


def joined_entry(
    found: Found, short: str, own: dict[str, Any], fields: dict[str, Any]
) -> ProtocolSource:
    """A new protocol of a dataset, that can extend one that it has."""
    if not _NAME.fullmatch(short):
        raise ProtocolFileError(f"{short!r}: a name has a version, for example my-age@v1")
    if found.card.files is None:
        raise ProtocolFileError(f"{found.card.name}: a protocol needs a card of the format 3")
    theirs, made = dataset_entries(found)
    if twice := sorted(k for k in fields if k in made and made[k] != fields[k]):
        raise ProtocolFileError(f"{found.card.name} has other fields {twice}: use another name")
    path = found.folder / PROTOCOLS_FILE
    entry = _entry(theirs | {short: own}, short, path, ())
    if short in theirs and _entry(theirs, short, path, ()) != entry:
        raise ProtocolFileError(
            f"{found.card.name} has another protocol {short}, and a protocol does not change: "
            "use a new version"
        )
    if short not in theirs:
        _labels(theirs, {short: entry}, path)  # a label takes no name that is used
    return ProtocolSource(found, f"{found.card.name}/{short}", entry, made | fields)


def file_or_row_codes(found: Found, ids: list[str], known: dict[str, str]) -> list[str]:
    """The code of each sample id of a split; `known` are the codes of the files of the copy."""
    if found.card.in_rows:
        return [row_code(i) for i in ids]
    rule = found.card.samples.id
    names = {rule.format(path=path): code for code, path in known.items()}
    return [names[i] for i in ids]


def _labels(entries: dict[str, Any], own: dict[str, Any], path: Path) -> dict[str, Any]:
    """The protocols of the single labels of the entries whose `target` has several:
    `people@v1` with `target: {age: {metrics: [mae]}}` gives `people-age@v1`."""
    out: dict[str, Any] = {}
    for name in own:
        try:
            target = _entry(entries | own, name, path, ()).get("target")
        except ProtocolFileError:
            continue  # it is an error when somebody asks for this one
        if not isinstance(target, dict):
            continue
        base, _, version = name.rpartition("@")
        for label, how in target.items():
            if not isinstance(how, dict | None):
                raise ProtocolFileError(f"{path}: {name}: target.{label}: write its metrics")
            one = f"{base}-{label}@{version}"
            if one in entries or one in out:
                raise ProtocolFileError(f"{path}: {name}: the name {one} is used twice")
            out[one] = {"extends": name, "target": label, **(how or {})}
    return out


def label_sources(source: ProtocolSource) -> list[ProtocolSource]:
    """What an evaluation runs: one protocol per label when the target has several with their
    metrics, or the protocol itself."""
    if not isinstance(source.entry.get("target"), dict):
        return [source]
    dataset, _, short = source.name.rpartition("/")
    own, path = {short: source.entry}, source.file or source.found.folder / PROTOCOLS_FILE
    labels = _labels(own, own, path)
    return [
        replace(source, name=f"{dataset}/{one}", entry=_entry(own | labels, one, path, ()))
        for one in labels
    ]


def find_protocol(name: str, cards: dict[str, Found]) -> ProtocolSource | None:
    """The protocol `org/dataset/age@v2`, or of `age@v2` when one
    dataset has it. None when no `protocols.yaml` has the name."""
    dataset, _, short = name.rpartition("/")
    hits: list[ProtocolSource] = []
    known: list[str] = []
    for found in cards.values():
        card = found.card
        path = found.folder / PROTOCOLS_FILE
        if card.files is None or dataset not in ("", card.name) or not path.is_file():
            continue
        entries, fields = read_protocols(found)
        if short in entries:
            entry = _entry(entries, short, path, ())
            hits.append(ProtocolSource(found, f"{card.name}/{short}", entry, fields))
        elif dataset:
            known += entries
    if not hits:  # an imported protocol; the catalog can have another version of its card
        for card in (f.card for f in cards.values() if dataset in ("", f.card.name)):
            for other in imported(card, any_version=True):
                entries, fields = read_protocols(other)
                if short in entries:
                    path = other.folder / PROTOCOLS_FILE
                    entry = _entry(entries, short, path, ())
                    hits.append(ProtocolSource(other, f"{other.card.name}/{short}", entry, fields))
    if known and not hits:
        raise ProtocolFileError(f"{dataset} has no protocol {short!r}; it has {known}")
    if len(hits) > 1:
        raise ProtocolFileError(f"{name}: several datasets have it: {[h.name for h in hits]}")
    return hits[0] if hits else None


def _data(source: ProtocolSource) -> tuple[Data, Selection | None]:
    name, card = source.name, source.found.card
    try:
        data = Data.model_validate(source.entry.get("data"))
        rule = Selection.read(data.where, data.parts, data.seed, data.each)
    except ValidationError as exc:
        what = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
        raise ProtocolFileError(f"{name}: data: {what}") from None
    except ValueError as exc:
        raise ProtocolFileError(f"{name}: data: {exc}") from None
    if (data.split is None) == (data.benchmark is None):
        raise ProtocolFileError(f"{name}: data: give either split or benchmark")
    if data.train is not None:
        if data.benchmark is not None or data.parts:
            raise ProtocolFileError(f"{name}: data: train goes with split, without parts")
        if both := {*_listed(data.train)} & {*_listed(data.split)}:
            raise ProtocolFileError(f"{name}: data: {sorted(both)} is in train and in split")
    if data.part is not None and data.part not in data.parts:
        raise ProtocolFileError(f"{name}: data: part: {data.part!r} is not in {[*data.parts]}")
    if unknown := [n for n in data.where if n not in card.layers and n not in source.fields]:
        raise ProtocolFileError(
            f"{name}: data: where: {card.name} has no layer {unknown}; it has {[*card.layers]}"
        )
    if unknown := [name for name in data.each if name not in card.layers]:
        raise ProtocolFileError(
            f"{name}: data: each: {card.name} has no layer {unknown}; it has {[*card.layers]}"
        )
    return data, rule if rule.where or rule.parts or rule.each else None


def _listed(splits: str | list[str] | None) -> list[str]:
    return [splits] if isinstance(splits, str) else list(splits or [])


def _bases(source: ProtocolSource, data: Data) -> dict[str, list[str]]:
    """The test sets before anything is chosen of them."""
    name, card = source.name, source.found.card
    if data.benchmark is None:
        splits = _listed(data.split)
        if unknown := [s for s in [*splits, *_listed(data.train)] if s not in card.splits]:
            raise ProtocolFileError(
                f"{name}: {card.name} has no split {unknown}; it has {[*card.splits]}"
            )
        return {"-".join(splits): splits}
    if card.files is None:
        raise ProtocolFileError(f"{name}: data: a benchmark needs a card of the format 3")
    count = len(_folds(source.found, data.benchmark))
    if data.fold == "each":
        return {f"fold{i}": [f"{data.benchmark}#{i}"] for i in range(count)}
    if data.fold is None or not 0 <= data.fold < count:
        raise ProtocolFileError(f"{name}: data: fold is each, or 0 to {count - 1}")
    return {f"fold{data.fold}": [f"{data.benchmark}#{data.fold}"]}


def parts_of(source: ProtocolSource) -> dict[str, list[str]]:
    """Every set of samples of a protocol, each with the splits it reads: the parts, or the test
    sets when the data is not divided."""
    data, rule = _data(source)
    sets = _bases(source, data)
    if data.train is not None:
        if "train" in sets:
            raise ProtocolFileError(f"{source.name}: data: the scored split has the name train")
        sets["train"] = _listed(data.train)
    if data.benchmark is not None and not (rule and rule.parts):
        folds = fold_parts(source.found, data.benchmark)
        for name, (split,) in list(sets.items()):
            for part in folds[int(split.rpartition("#")[2])]:
                if part != "test":
                    sets[f"{name}-{part}"] = [f"{split}-{part}"]
    if rule is None:
        return sets
    out = {}
    for name, splits in sets.items():
        for one in rule.parts or (None,):
            key = name if one is None else one if len(sets) == 1 else f"{name}-{one}"
            out[key] = [f"{split}?{replace(rule, part=one)}" for split in splits]
    return out


def test_sets(source: ProtocolSource) -> dict[str, list[str]]:
    """The test sets of a protocol, each with the splits or the fold of a benchmark it reads."""
    data, _ = _data(source)
    sets = parts_of(source)
    if not data.parts:
        return {name: sets[name] for name in _bases(source, data)}
    part = data.part or "test"
    if part not in data.parts:
        raise ProtocolFileError(
            f"{source.name}: data: part: name the part that is scored, one of {[*data.parts]}"
        )
    return {k: v for k, v in sets.items() if k == part or k.endswith(f"-{part}")}


def needed(source: ProtocolSource) -> dict[str, frozenset[str]]:
    """The codes of the files of each test set of a protocol; those of the whole split when only
    some of its samples are chosen."""
    found = source.found

    def codes(split: str) -> frozenset[str]:
        if found.card.in_rows and "#" in split and found.card.listed is not None:
            return frozenset(found.card.listed.names)  # the rows of a fold can be in any file
        return fold_codes(found, split)

    return {
        name: frozenset().union(*(codes(split) for split in splits))
        for name, splits in test_sets(source).items()
    }


def needed_samples(source: ProtocolSource) -> dict[str, frozenset[str]]:
    """The codes of the samples of each test set of a protocol, of files or of rows."""
    return {
        name: frozenset().union(*(fold_codes(source.found, split) for split in splits))
        for name, splits in test_sets(source).items()
    }


def fold_codes(found: Found, split: str) -> frozenset[str]:
    """The codes of the files of a split of a card of the format 3, or of a part of a fold of a
    benchmark: `age/utkface-5splits@v2#0` is the test part, `...@v2#0-train` the training part. Of
    a dataset in parquet files, a fold has the codes of its rows (`row_code`)."""
    assert found.card.listed is not None
    split = split_name(split)[0]
    if split in found.card.listed.splits:
        return found.card.listed.splits[split]
    ref, _, rest = split.partition("#")
    fold, _, part = rest.partition("-")
    if "@" not in ref or not fold.isdigit():
        raise ProtocolFileError(
            f"{found.card.name}@{found.card.version} has no split {split!r}; it has "
            f"{sorted(found.card.splits)}"
        )
    folds = _folds(found, ref, part or "test")
    if int(fold) >= len(folds):
        raise ProtocolFileError(f"{ref} has no fold {fold}; it has {len(folds)}")
    return folds[int(fold)]


def kept_codes(found: Found, split: str) -> frozenset[str]:
    """The codes of `fold_codes` without the samples of `removed.tsv`."""
    removed = found.card.removed
    codes = fold_codes(found, split)
    return codes if removed is None else codes - removed.samples.keys()


def version_codes(found: Found, version: str, split: str) -> frozenset[str]:
    """The codes of `split` of the version `version` of a dataset: that of the card, or one that
    the card names in `same_samples`. Without a version, the first of them that has the split."""
    card, split = found.card, split_name(split)[0]
    versions = [version] if version else [card.version, *card.same_samples]
    for name in versions:
        if name == card.version:
            if version or split in card.splits or "#" in split:
                return fold_codes(found, split)
        elif name in card.same_samples:
            ref = card.same_samples[name].splits
            if ref is None:
                return fold_codes(found, split)
            parts = read_benchmark(found, ref)[1]
            if split in parts:
                return frozenset(parts[split])
    raise ProtocolFileError(f"{card.name}@{card.version} does not know split {split!r} of {version}")


def _folds(found: Found, ref: str, part: str = "test") -> list[frozenset[str]]:
    """The codes of one part of each fold of a benchmark."""
    spec, parts, path = read_benchmark(found, ref)
    everyone = frozenset().union(*parts.values())
    tests, out = [], []
    for i, fold in enumerate(spec.folds):
        named = {name: of for name, of in fold.items() if of != REST}
        if not named.get("test") or (
            unknown := sorted({n for of in named.values() for n in of} - set(parts))
        ):
            raise ProtocolFileError(f"{path}: fold {i} has no test part of {sorted(parts)}")
        if part not in fold:
            raise ProtocolFileError(f"{ref}: fold {i} has no part {part!r}; it has {[*fold]}")
        codes = {name: frozenset().union(*(parts[n] for n in of)) for name, of in named.items()}
        tests.append(codes["test"])
        out.append(codes[part] if part in codes else everyone.difference(*codes.values()))
    if spec.exclude is not None:
        gone = [set[str]() for _ in spec.folds]
        for fold_id, code in _table(path.parent, spec.exclude, ["fold", "code"]):
            if not fold_id.isdigit() or int(fold_id) >= len(gone):
                raise ProtocolFileError(f"{spec.exclude.file}: no fold {fold_id}")
            gone[int(fold_id)].add(code)
        if [len(g) for g in gone] != spec.exclude.per_fold or any(
            not g <= test for g, test in zip(gone, tests, strict=True)
        ):
            raise ProtocolFileError(f"{path}: exclude does not fit the folds")
        out = [codes - g for codes, g in zip(out, gone, strict=True)]
    if empty := [i for i, codes in enumerate(out) if not codes]:
        raise ProtocolFileError(f"{path}: the part {part!r} of the folds {empty} has no sample")
    return out


def fold_parts(found: Found, ref: str) -> list[list[str]]:
    """The names of the parts of each fold of a benchmark."""
    return [list(fold) for fold in read_benchmark(found, ref)[0].folds]


def read_benchmark(found: Found, ref: str) -> tuple[PartsBenchmark, dict[str, set[str]], Path]:
    """A benchmark of the dataset, the codes of its parts, and its file."""
    card, (base, _, version) = found.card, ref.partition("@")
    try:
        check_relative(f"{base}-{version}.yaml")
    except IntegrityError as exc:
        raise ProtocolFileError(f"benchmark {ref!r}: {exc}") from None
    # beside the cards of a private catalog, or beside `datasets/` as in tysirai/catalog
    places = [d / "benchmarks" / f"{base}-{version}.yaml" for d in (found.catalog, found.catalog.parent)]
    others = [*imported_catalogs(card.name), own_root(card.name)]
    places += [d / "benchmarks" / f"{base}-{version}.yaml" for d in others]
    path = next((p for p in places if p.is_file()), None)
    if path is None:
        raise ProtocolFileError(f"benchmark {ref} not found in {places[0].parent.parent}")
    try:
        spec = PartsBenchmark.model_validate(_yaml(path))
    except ValidationError as exc:
        raise ProtocolFileError(f"{path}: {exc}") from None
    if f"{spec.name}@{spec.version}" != ref or spec.dataset != f"{card.name}@{card.version}":
        raise ProtocolFileError(
            f"{path} describes {spec.name}@{spec.version} of {spec.dataset}, not {ref} of "
            f"{card.name}@{card.version}"
        )
    parts: dict[str, set[str]] = {name: set() for name in spec.parts.sizes}
    for part, code in _table(path.parent, spec.parts, ["folder", "code"]):
        parts.setdefault(part, set()).add(code)
    if (sizes := {name: len(codes) for name, codes in parts.items()}) != spec.parts.sizes:
        raise ProtocolFileError(f"{path}: the parts have the sizes {sizes}")
    _known(card, set().union(*parts.values()), path)
    return spec, parts, path


def benchmarks_of(found: Found) -> dict[str, tuple[PartsBenchmark, dict[str, set[str]]]]:
    """The benchmarks of this version of a dataset, with the codes of their parts."""
    ref, out = f"{found.card.name}@{found.card.version}", {}
    roots = dict.fromkeys((found.catalog, found.catalog.parent, own_root(found.card.name)))
    for folder in (root / "benchmarks" for root in roots):
        for path in sorted(folder.rglob("*.yaml")):
            data = _yaml(path)
            if data.get("benchmark") == "benchmark/2" and data.get("dataset") == ref:
                name = f"{data.get('name')}@{data.get('version')}"
                out[name] = read_benchmark(found, name)[:2]
    return out


def row_ids(card: DatasetCard) -> dict[str, str]:
    """Of a dataset in parquet files: the code of each row to its sample id."""
    ids = (
        card.samples.id.format(split=split, row=row)
        for split, about in card.splits.items()
        for row in range(about.size)
    )
    return {row_code(i): i for i in ids}


def sample_ids(found: Found, split: str) -> set[str] | None:
    """The ids of the samples of a split or of a fold, from the card alone, without a copy. None
    when the card hides the names of its files, or cannot tell."""
    card = found.card
    if card.listed is None or (card.listed.hidden and not card.in_rows):
        return None
    try:
        rule = card.samples.id
        known = row_ids(card) if card.in_rows else {
            code: rule.format(path=path) for code, path in card.listed.names.items()
        }  # fmt: skip
        return {known[code] for code in fold_codes(found, split)}
    except (ProtocolFileError, LookupError):  # LookupError: an id that needs more than a path
        return None


def _known(card: DatasetCard, codes: set[str], path: Path) -> None:
    assert card.listed is not None
    known = row_ids(card) if card.in_rows else card.listed.names
    if strange := codes - known.keys():
        raise ProtocolFileError(f"{path}: {len(strange)} samples are not in the list of the card")


def _table(folder: Path, spec: Parts | Exclude, columns: list[str]) -> list[list[str]]:
    try:
        check_relative(spec.file)
        path = folder / spec.file
        if hashlib.sha256(path.read_bytes()).hexdigest() != spec.sha256:
            raise ProtocolFileError(f"{path} does not match its SHA-256")
        header, lines = read_table(path)
    except (IntegrityError, OSError, EOFError, ValueError) as exc:
        raise ProtocolFileError(str(exc)) from None
    if header != columns:
        raise ProtocolFileError(f"{path}: expected the columns {columns}")
    return lines
