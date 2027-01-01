"""What can make a result on a dataset wrong, found in the local copy: identical images in train
and test, one person in several splits, identical images with other labels, missing labels.

    report = audit("tysirai/MegaAge-Asian@v1")
    report["findings"]  # [{"check": "identical_across_splits", "level": "problem", ...}]

It only reports. Splits and labels stay as the authors of the dataset made them; what to do about
a finding is the choice of the user. Two images are identical when their files are, byte by byte:
the same image in another size or format is found by `tysirai data overlap`.

A finding of the level `problem` can change a score; a `note` is good to know. `examples` has
sample ids, which can have names of persons.

Built on: the dataset loader.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

from tysirai.catalog.groups import shared_groups
from tysirai.catalog.names import known_names
from tysirai.catalog.protocols import benchmarks_of, fold_codes, row_ids
from tysirai.catalog.scanner import Registry
from tysirai.catalog.selection import Selection
from tysirai.catalog.tiers import Found, find_card
from tysirai.data.loaders import (
    DataNotFoundError,
    SplitSource,
    _group,
    _load_one,
    contents,
    read_column,
)

__all__ = ["audit"]

EXAMPLES = 3
SHARES = {"train": 0.8, "test": 0.2}


@dataclass
class _Split:
    source: SplitSource
    ids: list[str]
    same: list[str | None]
    """What tells whether two images are identical."""
    groups: list[str]
    """The person, or another unit of the card; the id when the card has none."""
    labels: dict[str, list[Any]]


def audit(
    name: str,
    others: Iterable[str] = (),
    *,
    registry: Registry | None = None,
    catalogs: list[Path] | None = None,
) -> dict[str, Any]:
    """The findings on the splits of a dataset that are on this computer; `others` are datasets to
    search for the same files. Raises `DataNotFoundError` when no split is here."""
    registry = registry if registry is not None else Registry()
    found = find_card(name, catalogs)
    card, ref = found.card, f"{found.card.name}@{found.card.version}"
    splits, absent = _read(found, registry)
    unit = card.cluster.unit if card.cluster is not None else None
    findings: list[dict[str, Any]] = []

    def add(check: str, level: str, where: str, count: int, of: int, text: str, ids: Any) -> None:
        if count:
            findings.append(
                {
                    "check": check, "level": level, "where": where, "samples": count, "of": of,
                    "text": text, "examples": sorted(ids)[:EXAMPLES],
                }
            )  # fmt: skip

    for split, data in splits.items():
        for layer, values in data.labels.items():
            if card.layers[layer].level != "sample":
                continue
            none = [i for i, v in zip(data.ids, values, strict=True) if v is None]
            add("missing_label", "note", split, len(none), len(values), f"no {layer}", none)
        lists = {n for n in data.labels if card.layers[n].level == "instance"}
        lists = {n for n in lists if any(isinstance(v, list) for v in data.labels[n])}
        many = [
            i
            for k, i in enumerate(data.ids)
            if any(len(data.labels[n][k] or ()) > 1 for n in lists)
        ]
        add(
            "several_items", "note", split, len(many), len(data.ids),
            f"several items in one image; one sample for each: each={sorted(lists)}", many,
        )  # fmt: skip
        copies = _identical(data)
        inside = [i for group in copies for i in group]
        add(
            "identical_in_split", "note", split, len(inside), len(data.ids),
            f"{len(copies):,} groups of identical files", (data.ids[i] for i in inside),
        )  # fmt: skip
        if unit is not None:
            some = [g for g in copies if len({data.groups[i] for i in g}) > 1]
            rows = [i for g in some for i in g]
            add(
                "identical_other_group", "problem", split, len(rows), len(data.ids),
                f"{len(some):,} groups of identical files are listed under several units ({unit})",
                (data.ids[i] for i in rows),
            )  # fmt: skip
        differ: dict[tuple[int, ...], list[str]] = defaultdict(list)
        for layer, values in data.labels.items():
            some = [g for g in copies if len({repr(values[i]) for i in g} - {"None"}) > 1]
            differ[tuple(i for g in some for i in g)].append(layer)
        for rows_, layers in differ.items():  # one line for the labels that differ together
            add(
                "identical_other_label", "problem", split, len(rows_), len(data.ids),
                f"identical files have more than one {', '.join(layers)}",
                (data.ids[i] for i in rows_),
            )  # fmt: skip
        parts, lost = Selection.read({}, SHARES, 0).divide(data.groups, data.same)
        out = lost.get("test", 0)
        add(
            "random_division", "note", split, out, parts.count("test") + out,
            "test samples of a random 80/20 division have an identical file in train; "
            "`parts` of load_dataset leaves them out",
            (),
        )  # fmt: skip

    for (a, one), (b, two) in combinations(splits.items(), 2):
        shared = _in_both(one, two)
        add(
            "identical_across_splits", "problem", f"{a}, {b}", len(shared), len(two.ids),
            f"samples of {b} have a file that is identical to one of {a}", shared,
        )  # fmt: skip
        if unit is not None:
            (pair,) = shared_groups({a: one.groups, b: two.groups})
            add(
                "group_across_splits", "note", f"{a}, {b}", len(pair.rows), len(two.ids),
                f"samples of {b} are of {len(pair.groups):,} units ({unit}) that are also in {a}",
                (two.ids[i] for i in pair.rows),
            )  # fmt: skip
    _benchmarks(found, splits, add)

    names = known_names()
    for other in others:
        theirs = find_card(other, catalogs)
        label = f"{theirs.card.name}@{theirs.card.version}"
        if names.related(ref, label):
            findings.append(
                {
                    "check": "source_in_common", "level": "note", "where": label, "samples": 0,
                    "of": 0, "text": "one is made from the other, or both from a third dataset",
                    "examples": [],
                }
            )  # fmt: skip
        for (a, one), (b, two) in (
            (x, y) for x in _read(theirs, registry)[0].items() for y in splits.items()
        ):
            shared = _in_both(one, two)
            add(
                "identical_in_other_dataset", "problem", f"{label} {a}, {b}", len(shared),
                len(two.ids), f"samples of {b} have a file that is identical to one of {label}",
                shared,
            )  # fmt: skip
    return {
        "dataset": ref,
        "splits": {split: len(data.ids) for split, data in splits.items()},
        "absent": absent,
        "images": any(s is not None for data in splits.values() for s in data.same),
        "group": unit,
        "findings": sorted(findings, key=lambda f: f["level"] != "problem"),
    }


def _read(found: Found, registry: Registry) -> tuple[dict[str, _Split], dict[str, str]]:
    card, out, absent = found.card, {}, {}
    for split in card.splits:
        try:
            data, source = _load_one(
                f"{card.name}@{card.version}", split, (), "error", registry, [found.catalog], False
            )
        except DataNotFoundError as exc:
            absent[split] = str(exc)
            continue
        ids = [str(i) for i in read_column(data, "sample_id")]
        labels = {
            n: data[n][:]
            for n, layer in card.layers.items()
            if n in data.column_names and layer.stored is None
        }
        groups = [_group(card, i) for i in ids]
        out[split] = _Split(source, ids, contents(source, data), groups, labels)
    if not out:
        raise DataNotFoundError("; ".join(absent.values()))
    return out, absent


def _identical(data: _Split) -> list[list[int]]:
    """The rows of each group of two or more identical files."""
    rows = defaultdict(list)
    for i, content in enumerate(data.same):
        if content is not None:
            rows[content].append(i)
    return [group for group in rows.values() if len(group) > 1]


def _in_both(one: _Split, two: _Split) -> list[str]:
    """The samples of `two` whose file is in `one`."""
    known = {*one.same} - {None}
    return [i for i, s in zip(two.ids, two.same, strict=True) if s in known]


def _benchmarks(found: Found, splits: dict[str, _Split], add: Any) -> None:
    """Identical files in train and test of the folds of each benchmark of the dataset."""
    if found.card.listed is None:
        return
    same = {i: s for data in splits.values() for i, s in zip(data.ids, data.same, strict=True)}
    known = row_ids(found.card) if found.card.in_rows else {
        c: found.card.samples.id.format(path=p)
        for d in splits.values()
        for c, p in d.source.known.items()
    }  # fmt: skip
    for ref, (spec, parts) in benchmarks_of(found).items():
        rows, count = [], 0
        for i, fold in enumerate(spec.folds):
            if "train" in fold:
                train = {*fold_codes(found, f"{ref}#{i}-train")}
            else:  # published folds that name only their test parts: the rest is for training
                train = {c for name, of in parts.items() if name not in fold["test"] for c in of}
            seen = {same.get(known.get(c, "")) for c in train} - {None}
            test = [known[c] for c in fold_codes(found, f"{ref}#{i}") if known.get(c) in same]
            count += len(test)
            rows += [sample for sample in test if same.get(sample) in seen]
        add(
            "identical_across_folds", "problem", ref, len(rows), count,
            f"test samples of the {len(spec.folds)} folds have an identical file in train", rows,
        )  # fmt: skip
