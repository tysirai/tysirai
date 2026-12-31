"""The protocols of one dataset: `protocols.yaml` beside a card of the format 3.

The file has one entry per protocol (`age@v2`), and the fields that all of them can use. An entry
can extend another one: groups are merged, `null` removes a value, and `old_names` is never
inherited. The data of an entry are splits of the card, or the test parts of a benchmark file
(`benchmark/2`), which divides the samples in a way that is not of the authors.

This module finds a protocol and the files that it needs; `tysirai.eval.protocol` makes the
protocol of an evaluation from it. The test part of a fold has a name that is used like that of a
split: `age/utkface-5splits@v2#0`.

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
from tysirai.catalog.listed import Line, NonEmpty, Sha256, read_table
from tysirai.catalog.selection import Selection, split_name
from tysirai.catalog.tiers import Found, find_card, imported_catalogs
from tysirai.core.schema import load_yaml
from tysirai.hosts.integrity import IntegrityError, check_relative

__all__ = [
    "PROTOCOLS_FILE",
    "ProtocolFileError",
    "ProtocolSource",
    "benchmarks_of",
    "dataset_entries",
    "find_protocol",
    "fold_codes",
    "kept_codes",
    "imported",
    "needed",
    "own_protocol",
    "parts_of",
    "read_benchmark",
    "read_protocols",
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
    folds: list[dict[NonEmpty, list[NonEmpty]]] = Field(min_length=1)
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
        gone = {"split": ("benchmark", "fold"), "benchmark": ("split",)}
        for key in (k for k, others in gone.items() if own["data"].get(k) for k in others):
            inherited["data"].pop(key, None)
    return _merged(inherited, own)


def read_protocols(found: Found) -> tuple[dict[str, Any], dict[str, Any]]:
    """The entries of the `protocols.yaml` of a dataset as they are written, and its fields made
    from other fields; both are empty when the card has no such file."""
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
    return {key: value for key, value in data.items() if "@" in key}, data.get("fields") or {}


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


def _labels(entries: dict[str, Any], own: dict[str, Any], path: Path) -> dict[str, Any]:
    """The protocols of the single labels of the entries whose `target` has several:
    `people@v1` with `target: {age: {metrics: [mae]}}` gives `people-age@v1`."""
    out: dict[str, Any] = {}
    for name in own:
        target = _entry(entries, name, path, ()).get("target")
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


def _bases(source: ProtocolSource, data: Data) -> dict[str, list[str]]:
    """The test sets before anything is chosen of them."""
    name, card = source.name, source.found.card
    if data.benchmark is None:
        splits = [data.split] if isinstance(data.split, str) else list(data.split or [])
        if unknown := [s for s in splits if s not in card.splits]:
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
    if rule is None:
        return sets
    out = {}
    for name, splits in sets.items():
        for part in rule.parts or (None,):
            key = name if part is None else part if len(sets) == 1 else f"{name}-{part}"
            out[key] = [f"{split}?{replace(rule, part=part)}" for split in splits]
    return out


def test_sets(source: ProtocolSource) -> dict[str, list[str]]:
    """The test sets of a protocol, each with the splits or the fold of a benchmark it reads."""
    data, _ = _data(source)
    sets = parts_of(source)
    if not data.parts:
        return sets
    part = data.part or "test"
    if part not in data.parts:
        raise ProtocolFileError(
            f"{source.name}: data: part: name the part that is scored, one of {[*data.parts]}"
        )
    return {k: v for k, v in sets.items() if k == part or k.endswith(f"-{part}")}


def needed(source: ProtocolSource) -> dict[str, frozenset[str]]:
    """The codes of the files of each test set of a protocol; those of the whole split when only
    some of its samples are chosen."""
    return {
        name: frozenset().union(*(fold_codes(source.found, split) for split in splits))
        for name, splits in test_sets(source).items()
    }


def fold_codes(found: Found, split: str) -> frozenset[str]:
    """The codes of the files of a split of a card of the format 3, or of the test part of a fold
    of a benchmark (`age/utkface-5splits@v2#0`)."""
    assert found.card.listed is not None
    split = split_name(split)[0]
    if split in found.card.listed.splits:
        return found.card.listed.splits[split]
    ref, _, fold = split.partition("#")
    if "@" not in ref or not fold.isdigit():
        raise ProtocolFileError(
            f"{found.card.name}@{found.card.version} has no split {split!r}; it has "
            f"{sorted(found.card.splits)}"
        )
    folds = _folds(found, ref)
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


def _folds(found: Found, ref: str) -> list[frozenset[str]]:
    """The codes of the test part of each fold of a benchmark."""
    spec, parts, path = read_benchmark(found, ref)
    out = [set[str]() for _ in spec.folds]
    for i, fold in enumerate(spec.folds):
        if not fold.get("test") or (unknown := sorted(set(fold["test"]) - set(parts))):
            raise ProtocolFileError(f"{path}: fold {i} has no test part of {sorted(parts)}")
        out[i] = set().union(*(parts[name] for name in fold["test"]))
    if spec.exclude is not None:
        gone = [set[str]() for _ in spec.folds]
        for fold_id, code in _table(path.parent, spec.exclude, ["fold", "code"]):
            if not fold_id.isdigit() or int(fold_id) >= len(gone):
                raise ProtocolFileError(f"{spec.exclude.file}: no fold {fold_id}")
            gone[int(fold_id)].add(code)
        if [len(g) for g in gone] != spec.exclude.per_fold or any(
            not g <= test for g, test in zip(gone, out, strict=True)
        ):
            raise ProtocolFileError(f"{path}: exclude does not fit the folds")
        out = [test - g for test, g in zip(out, gone, strict=True)]
    return [frozenset(test) for test in out]


def read_benchmark(found: Found, ref: str) -> tuple[PartsBenchmark, dict[str, set[str]], Path]:
    """A benchmark of the dataset, the codes of its parts, and its file."""
    card, (base, _, version) = found.card, ref.partition("@")
    try:
        check_relative(f"{base}-{version}.yaml")
    except IntegrityError as exc:
        raise ProtocolFileError(f"benchmark {ref!r}: {exc}") from None
    # beside the cards of a private catalog, or beside `datasets/` as in tysirai/catalog
    places = [d / "benchmarks" / f"{base}-{version}.yaml" for d in (found.catalog, found.catalog.parent)]
    places += [d / "benchmarks" / f"{base}-{version}.yaml" for d in imported_catalogs(card.name)]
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
    for folder in (found.catalog / "benchmarks", found.catalog.parent / "benchmarks"):
        for path in sorted(folder.rglob("*.yaml")):
            data = _yaml(path)
            if data.get("benchmark") == "benchmark/2" and data.get("dataset") == ref:
                name = f"{data.get('name')}@{data.get('version')}"
                out[name] = read_benchmark(found, name)[:2]
    return out


def _known(card: DatasetCard, codes: set[str], path: Path) -> None:
    assert card.listed is not None
    if strange := codes - set(card.listed.names):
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
