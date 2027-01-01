"""One protocol over several datasets (`protocol/3`): one name, one training set, one test set per
dataset, and one run.

    p = new_protocol(
        "face/gender@v1",
        datasets={
            "UTKFace": {"dataset": "tysirai/UTKFace@v2", "data": {"split": "all", "parts": ...}},
            "FairFace": {"dataset": "tysirai/FairFace@v1", "data": {"split": "val", ...}},
        },
        inputs={"images": "image"}, target="gender", prediction="gender:probs",
        classes=["male", "female"], metrics=["accuracy"],
    )
    p.check()        # what stops an evaluation, [] when nothing does
    p.overlaps()     # the photos that several of its sets have
    p.data("train")  # one table, without the photos of any test set
    p.save()         # now `open_protocol("face/gender@v1")` and `tysirai evaluate` know it

The file, `protocols/<pack>/<name>-<version>.yaml`, has the common part once. Each dataset has the
form of an entry of its `protocols.yaml` and gives only what differs; `lacks: {race: [Indian]}`
names the classes that it does not have. An evaluation gets an ordinary `Protocol`, one for each
label when `target` has several (`face/people-age@v1` of `face/people@v1`).

Every test set stays as its own dataset divides it, so a score does not depend on the other
datasets: a training sample whose image file is identical to a test sample is left out of
`data("train")`. A resized copy, or another photo of the same person, is not found.

Built on: datasets (Hugging Face), PyYAML, the protocols of one dataset.
"""

from __future__ import annotations

import os
import warnings
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import yaml

from tysirai.catalog.protocols import (
    ProtocolFileError,
    ProtocolSource,
    is_file_name,
    joined_entry,
    label_sources,
    parts_of,
    test_sets,
)
from tysirai.catalog.scanner import Registry
from tysirai.catalog.tiers import CatalogError, find_card, own_root
from tysirai.core.schema import load_yaml
from tysirai.eval.protocol import Protocol, ProtocolError, protocol_file, protocol_of, returned

__all__ = ["SCHEMA", "SeveralProtocol", "new_protocol", "open_protocol", "read"]

SCHEMA = "protocol/3"
_ABOUT = ("protocol", "name", "version", "title", "notes", "datasets")
"""The keys of the file that are not of the entry of a dataset."""
_OWN = {"name", "version", "title", "notes", "datasets", "groups"}
"""The fields of a `Protocol` that the datasets do not have to share."""


class SeveralProtocol:
    """A `protocol/3`. `spec` is the content of its file, `path` where it was read."""

    def __init__(
        self,
        spec: Mapping[str, Any],
        path: Path | None = None,
        *,
        catalogs: list[Path] | None = None,
        registry: Registry | None = None,
    ) -> None:
        self.spec, self.path, self.catalogs = dict(spec), path, catalogs
        self._registry = registry
        self._hashes: dict[tuple[str, str], dict[str, str | None]] = {}
        self._copies: dict[tuple[str, str], list[Any]] = {}
        where = str(path or self.spec.get("name"))
        if self.spec.get("protocol") != SCHEMA:
            raise ProtocolError([f"expected protocol: {SCHEMA}"], where)
        if lost := [k for k in ("name", "version", "datasets") if not self.spec.get(k)]:
            raise ProtocolError([f"{k}: Field required" for k in lost], where)
        blocks = self.spec["datasets"]
        if not isinstance(blocks, dict) or not all(isinstance(b, dict) for b in blocks.values()):
            raise ProtocolError(["datasets: write a name and a mapping for each dataset"], where)
        self.name = f"{self.spec['name']}@{self.spec['version']}"
        common = {k: v for k, v in self.spec.items() if k not in _ABOUT}
        self.members: dict[str, ProtocolSource] = {}
        """The dataset of each block, with its entry."""
        self.lacks: dict[str, dict[str, list[str]]] = {}
        """Of each dataset, by label, the classes that it does not have."""
        problems = []
        for key, block in blocks.items():
            try:
                self.members[key] = self._member(common, block)
                self.lacks[key] = _lacks(block, self.members[key].entry)
            except (CatalogError, ProtocolFileError, ValueError) as exc:
                problems.append(f"datasets.{key}: {exc}")
        refs = [s.found.card.name for s in self.members.values()]
        if twice := sorted({r for r in refs if refs.count(r) > 1}):
            problems.append(f"datasets: {twice} is named twice")
        if problems:
            raise ProtocolError(problems, where)

    def _member(self, common: dict[str, Any], block: dict[str, Any]) -> ProtocolSource:
        own = {k: v for k, v in block.items() if k not in ("dataset", "fields", "lacks")}
        entry = {**common, **own}
        for key in common.keys() & own.keys():  # a group of settings is completed, not replaced
            if isinstance(common[key], dict) and isinstance(own[key], dict):
                entry[key] = {**common[key], **own[key]}
        fields = {**(entry.pop("fields", None) or {}), **(block.get("fields") or {})}
        found = find_card(str(block.get("dataset", "")), self.catalogs)
        if not found.pinned:
            raise ValueError(f"dataset: write the version, for example {found.card.name}@v1")
        short = self.name.replace("/", "-")
        source = joined_entry(found, short, entry, fields)
        return source if self.path is None else replace(source, file=self.path)

    def __repr__(self) -> str:
        return f"SeveralProtocol({self.name}, {[*self.members]}, labels {self._targets})"

    # evaluate

    @property
    def _targets(self) -> list[str]:
        """The labels that have a protocol of their own; none when there is one label."""
        first = next(iter(self.members.values())).entry.get("target")
        return [*first] if isinstance(first, dict) else []

    @property
    def names(self) -> list[str]:
        """The names that an evaluation runs."""
        base, _, version = self.name.partition("@")
        return [f"{base}-{one}@{version}" for one in self._targets] or [self.name]

    @property
    def labels(self) -> list[Protocol]:
        """What an evaluation runs: one protocol per label."""
        return [self._protocol(one) for one in self._targets] or [self._protocol(None)]

    @property
    def protocol(self) -> Protocol:
        """What `tysirai.evaluate` runs, when there is one label."""
        if self._targets:
            raise ProtocolError([f"an evaluation scores one label: use {self.names}"], self.name)
        return self._protocol(None)

    def _protocol(self, label: str | None) -> Protocol:
        problems: list[str] = []
        each: dict[str, Protocol] = {}
        for key, source in self.members.items():
            sources = {str(s.entry.get("target")): s for s in label_sources(source)}
            if label is not None and label not in sources:
                problems.append(f"{key}: target: no label {label!r}")
                continue
            try:
                each[key] = one = protocol_of(
                    sources[label] if label is not None else next(iter(sources.values()))
                )
            except ProtocolError as exc:
                problems += [f"{key}: {e}" for e in exc.errors]
                continue
            if len(one.datasets) != 1:
                problems.append(f"{key}: data: name one fold; each fold needs its own training")
        if problems:
            raise ProtocolError(problems, self.name)
        (first, base), *others = each.items()
        shared = base.model_dump(mode="json", by_alias=True, exclude=_OWN)
        for key, one in others:
            other = one.model_dump(mode="json", by_alias=True, exclude=_OWN)
            if apart := [k for k in shared if shared[k] != other[k]]:
                problems.append(
                    f"{first} and {key} differ in {apart}, which one protocol shares; a suite "
                    "takes protocols that differ"
                )
            elif one.prefix_path() != base.prefix_path():
                problems.append(f"{first} and {key} have different files {base.prefix_path()}")
        if problems:
            raise ProtocolError(problems, self.name)
        name, _, version = self.name.partition("@")
        title = self.spec.get("title") or name
        protocol = Protocol.parse(
            {
                **shared,
                "name": name if label is None else f"{name}-{label}",
                "version": version,
                "title": title if label is None else f"{title}: {label}",
                "notes": self.spec.get("notes") or [],
                "groups": {"test": {"title": "Test sets"}},
                "datasets": [
                    one.datasets[0].model_dump(mode="json", by_alias=True)
                    | {"name": key, "lacks": self.lacks[key].get(one.target, [])}
                    for key, one in each.items()
                ],
            },
            self.name,
        )
        protocol._folder = base._folder
        protocol._catalog = "local folder" if self.path is None else "local file"
        return protocol

    # the samples

    @property
    def registry(self) -> Registry:
        return self._registry if self._registry is not None else Registry()

    @property
    def sets(self) -> list[str]:
        """The names for `data` that every dataset has."""
        each = [self._sets(key) for key in self.members]
        return [name for name in each[0] if all(name in one for one in each)]

    def _sets(self, key: str) -> dict[str, tuple[str, list[str]]]:
        """`test` and the other parts of a dataset: the name there, and the splits to read."""
        source = self.members[key]
        tests, every = test_sets(source), parts_of(source)
        if len(tests) != 1:
            raise ProtocolError([f"{key}: data: name one fold"], self.name)
        (test,) = tests
        rest = {n.removeprefix(f"{test}-"): (n, s) for n, s in every.items() if n != test}
        return {"test": (test, tests[test]), **rest}

    def _part(self, key: str, part: str) -> tuple[str, list[str]]:
        sets = self._sets(key)
        if part not in sets:
            raise ProtocolError([f"{key} has no {part!r}; it has {[*sets]}"], self.name)
        return sets[part]

    def data(self, part: str, dataset: str | None = None) -> Any:
        """The samples of `train` or `test` as one `datasets.Dataset`: `sample_id`, `dataset`, and
        the fields of the protocol. `dataset` names one of the datasets. Of `train`, the samples
        that are also in a test set, of any dataset, are left out, with a warning that counts
        them."""
        from tysirai.data.loaders import IdenticalFilesWarning, _join, _types, load_set

        keys = [*self.members] if dataset is None else [dataset]
        if unknown := [k for k in keys if k not in self.members]:
            raise ProtocolError([f"no dataset {unknown}; it has {[*self.members]}"], self.name)
        gone = {key: self._left_out(key, part) for key in keys}
        tables = []
        for key in keys:
            table = load_set(self.members[key], self._part(key, part)[0], self.registry)
            if gone[key]:
                kept = [i for i, s in enumerate(table["sample_id"]) if s not in gone[key]]
                table = table.select(kept)
            tables.append(table)
        if lost := {key: len(ids) for key, ids in gone.items() if ids}:
            warnings.warn(
                f"{self.name}: samples left out of {part!r}, since their file is identical to one "
                f"that is held out: {lost}",
                IdenticalFilesWarning,
                stacklevel=2,
            )
        sources = [self.members[key] for key in keys]
        fields = returned(sources[0])
        types = [_types(source.found, fields) for source in sources]
        cards = [source.found.card for source in sources]
        # the cards may name other values (`lacks`): the classes of the protocol decide
        declared = {k: c for k, c in _classes(sources[0].entry).items() if c}
        for label, classes in declared.items():
            named = {c.name: {*(c.layers[label].values or {}).values()}
                     for c in cards if label in c.layers}  # fmt: skip
            outside = {n: sorted(v - {*classes}) for n, v in named.items() if v - {*classes}}
            if outside and len({*map(frozenset, named.values())}) > 1:
                raise ProtocolError(
                    [f"{label}: not in classes {classes}: {outside}; translate them with `fields`"],
                    self.name,
                )
        same = frozenset(k for k in declared if len({of[k] for of in types if k in of}) < 2)
        return _join(tables, cards, fields, types, same)

    def _files(self, key: str, part: str) -> dict[str, str | None]:
        """The SHA-256 of the image of each sample of a set; None for a sample without one."""
        from tysirai.data.loaders import contents, read_split

        if (key, part) not in self._hashes:
            found: dict[str, str | None] = {}
            for source in self._resolved(key, part):
                data = read_split(source, self.registry)
                found |= dict(zip(map(str, data["sample_id"]), contents(source, data), strict=True))
            self._hashes[key, part] = found
        return self._hashes[key, part]

    def _resolved(self, key: str, part: str) -> list[Any]:
        """The local copies of the splits of a set."""
        from tysirai.data.loaders import resolve_split

        if (key, part) in self._copies:  # to choose samples reads the whole split
            return self._copies[key, part]
        plan = self.labels[0]
        entry = next(e for e in plan.datasets if e.name == key)
        self._copies[key, part] = [
            resolve_split(
                entry.dataset, split, registry=self.registry, needs=plan.media,
                catalogs=[self.members[key].found.catalog], missing=entry.missing or "error",
                fields=entry.fields,
            )
            for split in self._part(key, part)[1]
        ]  # fmt: skip
        return self._copies[key, part]

    def _held_out(self, part: str) -> set[str]:
        """The files that a part gives way to: those of the tests, and for `train` also those of
        the other parts, such as `val`."""
        held = {
            (key, name)
            for key in self.members
            for name in self._sets(key)
            if part != "test" and name != part and (name == "test" or part == "train")
        }
        return {sha for one in held for sha in self._files(*one).values() if sha is not None}

    def _left_out(self, key: str, part: str) -> set[str]:
        held = self._held_out(part)
        return {i for i, sha in self._files(key, part).items() if sha in held} if held else set()

    def overlaps(self) -> dict[str, Any]:
        """The identical files of its sets: `left_out`, the training samples of each dataset that
        `data("train")` leaves out; `in_other_tests`, the test samples that the test set of another
        dataset has too, and that a weighted mean counts twice; `copies_in_train`, the training
        samples that are there more than once."""
        tests = {key: self._files(key, "test") for key in self.members}
        shared = 0
        for key, files in tests.items():
            other = {sha for k, f in tests.items() if k != key for sha in f.values()} - {None}
            shared += sum(sha in other for sha in files.values())
        out: dict[str, Any] = {"in_other_tests": shared}
        if "train" in self.sets:
            gone = {key: self._left_out(key, "train") for key in self.members}
            kept = [
                sha for key in self.members for i, sha in self._files(key, "train").items()
                if i not in gone[key] and sha is not None
            ]  # fmt: skip
            out["left_out"] = {key: len(ids) for key, ids in gone.items()}
            out["copies_in_train"] = len(kept) - len(set(kept))
        return out

    # check and save

    def check(self) -> list[str]:
        """What stops an evaluation or the training set: a wrong field, class or metric, or files
        that are not here."""
        from tysirai.data.loaders import DataNotFoundError

        try:
            plans = self.labels
        except ProtocolError as exc:
            return exc.errors
        where = [source.found.catalog for source in self.members.values()]
        problems = [p for plan in plans for p in plan.check_datasets([*dict.fromkeys(where)])]
        for key in self.members:
            for part in self._sets(key):
                try:
                    self._resolved(key, part)
                except (CatalogError, DataNotFoundError, ProtocolFileError, ValueError) as exc:
                    problems.append(f"{key}: {part}: {exc}")
        return [*dict.fromkeys(problems)]

    def save(self) -> str:
        """Keep it in the folder of the user, so its name is known everywhere. A saved protocol does
        not change: another content needs a new version."""
        _ = self.labels  # a file that cannot be read back is not written
        for key, source in self.members.items():
            for name, about in source.fields.items():
                if isinstance(about, dict) and ".py:" in str(about.get("apply")):
                    raise ProtocolError(
                        [f"{key}: fields.{name}: a function of a Python file is not saved with "
                         "it; write the protocol file yourself, beside the Python file"],
                        self.name,
                    )  # fmt: skip
        path = protocol_file(self.name, own_root(self.name))
        if path.is_file():
            if load_yaml(path.read_text(encoding="utf-8")) == self.spec:
                return self.name
            raise ProtocolError(["it is saved with another content: use a new version"], self.name)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        text = yaml.safe_dump(self.spec, sort_keys=False, allow_unicode=True)
        part.write_text(text, encoding="utf-8", newline="\n")
        os.replace(part, path)
        return self.name


def _classes(entry: dict[str, Any]) -> dict[str, list[str]]:
    """The classes of each label; [] for a label without classes."""
    target = entry.get("target")
    known = target if isinstance(target, dict) else {str(target): entry}
    return {k: (own or {}).get("classes") or entry.get("classes") or [] for k, own in known.items()}


def _lacks(block: dict[str, Any], entry: dict[str, Any]) -> dict[str, list[str]]:
    given = block.get("lacks") or {}
    if not isinstance(given, dict) or not all(isinstance(v, list) for v in given.values()):
        raise ValueError("lacks: write the classes of a label, {race: [Indian]}")
    known = _classes(entry)
    for label, classes in given.items():
        if label not in known:
            raise ValueError(f"lacks: no label {label!r}; it has {[*known]}")
        has = known[label]
        if wrong := [c for c in classes if c not in has]:
            raise ValueError(f"lacks: {label}: {wrong} is not in classes {has}")
    return {label: list(classes) for label, classes in given.items()}


def new_protocol(
    name: str,
    *,
    datasets: Mapping[str, Mapping[str, Any]],
    title: str | None = None,
    notes: list[str] | None = None,
    catalogs: list[Path] | None = None,
    registry: Registry | None = None,
    **common: Any,
) -> SeveralProtocol:
    """A protocol over several datasets, `face/gender@v1`. `datasets` has a block for each, by the
    name of its column in the table; `common` is what they share: `inputs`, `target`, `prediction`,
    `metrics` and the other keys of an entry. Nothing is written before `save`."""
    protocol_file(name)  # the form of the name
    base, _, version = name.partition("@")
    spec = {
        "protocol": SCHEMA, "name": base, "version": version, "title": title or base,
        **common, "datasets": {k: dict(v) for k, v in datasets.items()},
        **({"notes": notes} if notes else {}),
    }  # fmt: skip
    try:  # as a file would give it, so that it is the same after `save`
        spec = load_yaml(yaml.safe_dump(spec, sort_keys=False, allow_unicode=True))
    except yaml.YAMLError as exc:
        raise ProtocolError([f"a value that a file cannot have: {exc}"], name) from None
    return SeveralProtocol(spec, catalogs=catalogs, registry=registry)


def read(path: Path, catalogs: list[Path] | None = None) -> SeveralProtocol:
    """The `protocol/3` of a file."""
    try:
        data = load_yaml(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ProtocolError([f"cannot read the protocol: {exc}"], str(path)) from None
    if not isinstance(data, dict):
        raise ProtocolError(["the protocol must be a mapping"], str(path))
    return SeveralProtocol(data, path, catalogs=catalogs)


def open_protocol(name: str, catalogs: list[Path] | None = None) -> SeveralProtocol:
    """The protocol `face/gender@v1` of a catalog or of the user, or that of a YAML file."""
    from tysirai.eval.protocol import find_file

    if is_file_name(name):
        return read(Path(name), catalogs)
    found = find_file(name, catalogs)
    if found is None:
        raise ProtocolError([f"protocol {name} not found"])
    made = read(found[0], catalogs)
    if made.name != name:
        raise ProtocolError([f"{found[0].name} describes {made.name}, not {name}"])
    return made
