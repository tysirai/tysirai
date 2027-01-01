"""Divide a dataset by a rule: k-fold cross-validation, holdout, or leave one group out.

    ref = tysirai.open_dataset("org/name@v1").make_folds("age/name-5fold@v1", kind="kfold", folds=5)

The rule runs once. The samples of each fold are saved in a benchmark file (`benchmark/2`), in the
folder of the user, so everybody who has the file has the same folds: a seed alone is not enough,
since a new version of a library can draw others. The samples of one group (a person, a patient)
are never in two parts of a fold, and neither are identical files.

Built on: scikit-learn (its splitters), numpy.
"""

from __future__ import annotations

import gzip
import hashlib
import os
import shutil
import tempfile
from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["REST", "Fold", "FoldRule", "divide", "one_group", "write_benchmark"]

REST = "rest"
"""Of a part of a fold: every sample of the benchmark that is in no other part of the fold."""
LARGE = 10_000
"""With more groups than this, the groups are divided and not the samples: each is a small share, so
the parts have the right size anyway."""
MANY = 20
"""A number with more values than this is stratified by tenths of its samples."""


class FoldRule(BaseModel):
    """How the folds were made (`rule` of a benchmark)."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["kfold", "holdout", "leave_one_out"]
    split: str
    """The split of the card that is divided."""
    folds: int | None = Field(default=None, ge=2)
    """Of `kfold`."""
    test: float | None = Field(default=None, gt=0, lt=1)
    """Of `holdout`: the share of the test part."""
    repeats: int = Field(default=1, ge=1)
    group: str | None = None
    """The layer whose samples with one value stay together; `cluster` is that of the card."""
    stratify: str | None = None
    """The layer whose values have similar shares in each fold."""
    val: float | None = Field(default=None, gt=0, lt=1)
    """The share of the training samples that is the part `val`."""
    seed: int = 0

    @model_validator(mode="after")
    def _check(self) -> FoldRule:
        if (self.kind == "kfold") != (self.folds is not None):
            raise ValueError("folds: the number of folds of kfold, and only of it")
        if (self.kind == "holdout") != (self.test is not None):
            raise ValueError("test: the share of the test part of holdout, and only of it")
        if self.kind == "leave_one_out" and (self.group is None or self.repeats > 1):
            raise ValueError("leave_one_out: name the group that is left out; it has no repeats")
        if self.kind == "leave_one_out" and self.stratify is not None:
            raise ValueError("leave_one_out: each group is a test part, so nothing is stratified")
        return self


class Fold(NamedTuple):
    """The rows of the test and the validation part of a round; the others are for training."""

    block: str
    test: list[int]
    val: list[int]


def one_group(*keys: Sequence[Hashable | None]) -> list[int]:
    """A number per row, the same for rows that have a value of one of `keys` in common."""
    parent = list(range(len(keys[0]))) if keys else []

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for key in keys:
        first: dict[Hashable, int] = {}
        for i, value in enumerate(key):
            if value is not None:
                a, b = root(first.setdefault(value, i)), root(i)
                parent[max(a, b)] = min(a, b)
    return [root(i) for i in range(len(parent))]


def _classes(values: Sequence[Any]) -> Any:
    """The classes that a layer is stratified by."""
    import numpy as np

    numbers = [v for v in values if isinstance(v, int | float) and not isinstance(v, bool)]
    if len(set(numbers)) > MANY:
        edges = np.quantile(numbers, np.linspace(0, 1, 11)[1:-1])
        known = [None if v is None else int(np.searchsorted(edges, v)) for v in values]
    else:
        known = list(values)
    names = {v: i for i, v in enumerate(sorted({str(v) for v in known}))}
    return np.array([names[str(v)] for v in known])


def _parts(n: int, share: float | int, groups: Any, classes: Any, seed: int) -> list[list[int]]:
    """The test rows of each of `share` folds, or of one part with the share `share`."""
    import numpy as np
    from sklearn import model_selection as ms

    rows, y = np.zeros(n), np.zeros(n) if classes is None else classes
    whole = isinstance(share, int)
    alone = groups is None or len(set(groups)) == n
    groups = None if alone else groups
    if groups is not None and len(set(groups)) > LARGE:  # the grouped splitters take minutes
        names, first, of = np.unique(groups, return_index=True, return_inverse=True)
        labels = None if classes is None else classes[first]
        drawn = _parts(len(names), share, None, labels, seed)
        return [np.flatnonzero(np.isin(of, part)).tolist() for part in drawn]
    if classes is not None and not whole:  # a class with one sample cannot be in both parts
        kinds, of, counts = np.unique(classes, return_inverse=True, return_counts=True)
        y = np.where(counts[of] < 2, kinds[int(np.argmax(counts))], classes)
    if whole or not (alone or classes is None):
        count = int(share) if whole else max(2, round(1 / share))
        kind = (
            (ms.KFold if classes is None else ms.StratifiedKFold) if alone
            else ms.StratifiedGroupKFold
        )  # fmt: skip
        drawn = kind(count, shuffle=True, random_state=seed).split(rows, y, groups)
        out = [test.tolist() for _, test in drawn]
        return out if whole else out[:1]
    if alone:
        kind = ms.ShuffleSplit if classes is None else ms.StratifiedShuffleSplit
    else:
        kind = ms.GroupShuffleSplit
    drawn = kind(1, test_size=share, random_state=seed).split(rows, y, groups)
    return [test.tolist() for _, test in drawn]


def divide(
    rule: FoldRule,
    together: Sequence[int],
    names: Sequence[Any] | None,
    classes: Sequence[Any] | None,
) -> list[Fold]:
    """The rounds of a rule. `together` is the group of each row (`one_group`), `names` the values
    of the layer `group`, for `leave_one_out`, and `classes` those of `stratify`."""
    n, y = len(together), None if classes is None else _classes(classes)
    rounds: list[tuple[str, list[int]]] = []
    if rule.kind == "leave_one_out":
        assert names is not None
        if any(v is None for v in names):
            raise ValueError(f"group: a sample has no {rule.group}")
        by: dict[str, list[int]] = {}
        for i, value in enumerate(names):
            by.setdefault(str(value), []).append(i)
        if len(by) < 2:
            raise ValueError(f"group: all samples have the same {rule.group}")
        rounds = [(f"g{k}", by[value]) for k, value in enumerate(sorted(by))]
        owner = {i: k for k, (_, rows) in enumerate(rounds) for i in rows}
        if any(owner[i] != owner[root] for i, root in enumerate(together)):
            raise ValueError(
                f"group: identical files have different values of {rule.group}, so they cannot "
                "be apart; `tysirai data audit` lists them"
            )
    for repeat in range(rule.repeats if rule.kind != "leave_one_out" else 0):
        share = rule.folds if rule.folds is not None else rule.test
        assert share is not None
        for k, test in enumerate(_parts(n, share, together, y, rule.seed + repeat)):
            rounds.append((f"r{repeat}f{k}", test))
    out = []
    for k, (block, test) in enumerate(rounds):
        val: list[int] = []
        if rule.val is not None:
            held = set(test)
            left = [i for i in range(n) if i not in held]
            kept = [together[i] for i in left]
            own = None if y is None else y[left]
            (found,) = _parts(len(left), rule.val, kept, own, rule.seed + k)
            val = [left[i] for i in found]
        if not test or len(test) + len(val) >= n:
            raise ValueError(f"fold {k} has {len(test)} test samples of {n}: use fewer folds")
        out.append(Fold(block, sorted(test), sorted(val)))
    return out


def write_benchmark(
    root: Path, ref: str, dataset: str, rule: FoldRule, codes: Sequence[str], folds: list[Fold]
) -> Path:
    """Save the folds as the benchmark `ref` under `root`; one that exists is never replaced."""
    base, _, version = ref.partition("@")
    path = root / "benchmarks" / f"{base}-{version}.yaml"
    if path.exists():
        raise ValueError(f"{ref} exists ({path}): give the new folds another name or version")
    lines, sizes, rounds = [], {}, []
    for k, fold in enumerate(folds):
        parts: dict[str, list[str] | str] = {"test": [fold.block]}
        if fold.val:
            parts["val"] = [f"v{k}"]
        for name, rows in ((fold.block, fold.test), (f"v{k}", fold.val)):
            if rows:
                sizes[name] = len(rows)
                lines += [f"{name}\t{codes[i]}" for i in rows]
        rounds.append({**parts, "train": REST})
    if rule.kind == "holdout":  # the samples that are never tested are named too
        seen = {i for fold in folds for i in (*fold.test, *fold.val)}
        if others := [c for i, c in enumerate(codes) if i not in seen]:
            sizes["others"] = len(others)
            lines += [f"others\t{c}" for c in others]
    raw = gzip.compress("\n".join(["folder\tcode", *lines, ""]).encode(), mtime=0)
    table = path.with_suffix(".tsv.gz")
    how = {"kfold": f"{rule.folds}-fold cross-validation", "holdout": "Holdout"}.get(
        rule.kind, f"Leave one {rule.group} out"
    )
    spec = {
        "benchmark": "benchmark/2",
        "name": base,
        "version": version,
        "title": how + (f", {rule.repeats} times" if rule.repeats > 1 else ""),
        "dataset": dataset,
        "defined_by": "made by the rule below with TysirAI",
        "kind": "derived",
        "rule": rule.model_dump(exclude_none=True),
        "parts": {"file": table.name, "sha256": hashlib.sha256(raw).hexdigest(), "sizes": sizes},
        "folds": rounds,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = Path(tempfile.mkdtemp(prefix=".folds-", dir=path.parent))
    try:  # the YAML file comes last: without it there is no benchmark
        (draft / "t").write_bytes(raw)
        (draft / "y").write_text(
            yaml.safe_dump(spec, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
            newline="\n",
        )
        os.replace(draft / "t", table)
        os.replace(draft / "y", path)
    finally:
        shutil.rmtree(draft, ignore_errors=True)
    return path
