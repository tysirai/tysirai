"""Benchmarks: named, versioned and cited ways of splitting one dataset.

A benchmark is a file of the catalog, `benchmarks/<domain>/<name>-<version>.yaml`, separate
from the dataset card, so anyone can add one without changing the card. It has one or more
folds, and each fold has named parts (`train`, `val`, `test`). A part is an official split of
the card (`official: test`) or a list of sample ids stored next to the benchmark
(`file: splits/train.txt`, one id per line, with its SHA-256).

```yaml
benchmark: benchmark/1
name: isic/isic2016-split80
version: v1
title: ISIC 2016, 80/20 split of the training images, official test set
dataset: tysirai/ISIC-2016@v1
defined_by: "[CITATION NEEDED]"
kind: file
folds:
  - parts:
      train: {file: splits/isic2016-split80/train.txt, sha256: ..., size: 720}
      val: {file: splits/isic2016-split80/val.txt, sha256: ..., size: 180}
      test: {official: test, size: 379}
```

`kind: official` takes only official parts; `kind: file` has at least one file part. Rules
(`leave_one_subject_out`, `subject_exclusive`) come with protocols that train per fold.

Built on: pydantic, PyYAML.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, model_validator

from tysirai.catalog.source import core_root
from tysirai.core.schema import load_yaml
from tysirai.hosts.names import LATEST, RefError, check_version, parse_ref

if TYPE_CHECKING:
    from tysirai.catalog.protocols import PartsBenchmark

__all__ = [
    "BENCHMARK_SCHEMA",
    "Benchmark",
    "BenchmarkError",
    "Part",
    "benchmark_path",
    "benchmarks_on",
    "find_benchmark",
    "load_benchmark",
    "split_of",
    "test_parts",
]

BENCHMARK_SCHEMA: Literal["benchmark/1"] = "benchmark/1"
NonEmpty = Annotated[str, Field(min_length=1)]
Line = Annotated[str, Field(pattern=r"^[^\r\n]*\S[^\r\n]*$")]
_NAME = re.compile(r"[a-z0-9_]+/[a-z0-9_-]+")


class BenchmarkError(ValueError):
    """A benchmark that cannot be read, or whose files do not match it."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Part(_Strict):
    """One part of a fold: an official split of the card, or a file of sample ids."""

    official: NonEmpty | None = None
    """A split of the dataset card, for example `test`."""
    file: NonEmpty | None = None
    """Relative to the folder of the benchmark file; one sample id per line."""
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")] | None = None
    size: int = Field(ge=1)

    @model_validator(mode="after")
    def _one_source(self) -> Part:
        if (self.official is None) == (self.file is None):
            raise ValueError("give either official or file")
        if (self.file is None) != (self.sha256 is None):
            raise ValueError("a file part needs its sha256, an official part has none")
        return self


class Fold(_Strict):
    parts: dict[NonEmpty, Part] = Field(min_length=1)


class Benchmark(_Strict):
    """A versioned way of splitting one dataset."""

    _folder: Path | None = PrivateAttr(default=None)

    benchmark: Literal["benchmark/1"] = BENCHMARK_SCHEMA
    name: NonEmpty
    """`<domain>/<name>`, for example `isic/isic2018-official`."""
    version: NonEmpty
    title: Line
    dataset: NonEmpty
    """Pinned card, for example `tysirai/ISIC-2016@v1`."""
    defined_by: Line
    """Who defined the split: a citation, or `[CITATION NEEDED]`."""
    kind: Literal["official", "file"]
    folds: list[Fold] = Field(min_length=1)
    notes: list[Line] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> Benchmark:
        if not _NAME.fullmatch(self.name):
            raise ValueError(f"name: expected '<domain>/<name>', got {self.name!r}")
        check_version(self.version)
        try:
            ref = parse_ref(self.dataset)
        except RefError as exc:
            raise ValueError(f"dataset: {exc}") from None
        if ref.kind != "logical" or ref.version in (None, LATEST):
            raise ValueError(f"dataset: pin a version, for example {self.dataset}@v1")
        parts = [p for fold in self.folds for p in fold.parts.values()]
        has_file = any(p.file is not None for p in parts)
        if self.kind == "official" and has_file:
            raise ValueError("kind official: every part must be official")
        if self.kind == "file" and not has_file:
            raise ValueError("kind file: at least one part must be a file")
        return self

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.version}"

    def part(self, name: str, fold: int = 0) -> Part:
        if not 0 <= fold < len(self.folds):
            raise BenchmarkError(f"{self.ref} has {len(self.folds)} folds, not fold {fold}")
        parts = self.folds[fold].parts
        if name not in parts:
            raise BenchmarkError(f"{self.ref} fold {fold} has no part {name!r}: {sorted(parts)}")
        return parts[name]

    def file_ids(self, part: Part) -> list[str]:
        """The sample ids of a file part, checked against its SHA-256 and size."""
        if part.file is None or part.sha256 is None:
            raise BenchmarkError("an official part has no file; read it from the card")
        if self._folder is None:
            raise BenchmarkError(f"{self.ref} was not read from a file")
        path = self._folder / part.file
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise BenchmarkError(f"{self.ref}: cannot read {part.file}: {exc}") from None
        if hashlib.sha256(data).hexdigest() != part.sha256:
            raise BenchmarkError(f"{self.ref}: {part.file} does not match its sha256")
        ids = [line for line in data.decode("utf-8").splitlines() if line.strip()]
        if len(ids) != part.size or len(set(ids)) != len(ids):
            raise BenchmarkError(
                f"{self.ref}: {part.file} has {len(ids)} ids ({len(set(ids))} distinct), "
                f"expected {part.size}"
            )
        return ids

    @classmethod
    def load(cls, path: str | Path) -> Benchmark:
        path = Path(path)
        try:
            data = load_yaml(path.read_text(encoding="utf-8"))
            benchmark = cls.model_validate(data)
        except (OSError, UnicodeDecodeError, yaml.YAMLError, ValidationError) as exc:
            raise BenchmarkError(f"{path}: {exc}") from None
        benchmark._folder = path.parent
        return benchmark


def benchmark_path(name: str, root: Path | None = None) -> Path:
    """The file of `<domain>/<name>@<version>` in the core catalog (or the catalog `root`)."""
    base, sep, version = name.partition("@")
    if not sep or not _NAME.fullmatch(base):
        raise BenchmarkError(f"expected '<domain>/<name>@v1', got {name!r}")
    try:
        check_version(version)
    except RefError as exc:
        raise BenchmarkError(str(exc)) from None
    domain, rest = base.split("/", 1)
    return (root or core_root()) / "benchmarks" / domain / f"{rest}-{version}.yaml"


def _of_parts(path: Path) -> bool:
    """Whether the file is a `benchmark/2`, which `tysirai.catalog.protocols` reads."""
    try:
        data = load_yaml(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise BenchmarkError(f"{path}: {exc}") from None
    return isinstance(data, dict) and data.get("benchmark") == "benchmark/2"


def test_parts(dataset: str, split: str, root: Path | None = None) -> list[str]:
    """The benchmarks of the catalog whose `test` part is the official split `split` of
    `dataset` (`name` or `name@version`), so that a recipe does not choose on it (#472). A broken
    benchmark file raises `BenchmarkError`: the check does not pass by skipping it. A `split` that
    is itself the test part of a fold (`age/utkface-5splits@v2#0`) names its benchmark.

    shortcut: official test parts only; a test part given as a file of ids or of codes
    (`benchmark/2`) is not compared with an official split, add it when a recipe chooses on such a
    split."""
    from tysirai.catalog.names import load_names
    from tysirai.catalog.selection import split_name

    base, chosen = split_name(split)
    ref, fold, part = base.partition("#")
    if fold:  # a part that is chosen of the test samples can be the validation: see `scored_by`
        is_test = part.partition("-")[2] in ("", "test")
        return [ref] if is_test and (chosen is None or chosen.part is None) else []
    names = load_names(root)
    version = dataset.partition("@")[2]
    found = []
    for path in sorted(((root or core_root()) / "benchmarks").glob("*/*.yaml")):
        if _of_parts(path):
            continue
        benchmark = Benchmark.load(path)
        if version in ("", LATEST):
            on_it = names.same(dataset, benchmark.dataset)
        else:
            on_it = names.same_version(dataset, benchmark.dataset)
        if not on_it:
            continue
        if any((p := f.parts.get("test")) and p.official == split for f in benchmark.folds):
            found.append(benchmark.ref)
    return found


def benchmarks_on(dataset: str, roots: list[Path]) -> dict[str, Benchmark]:
    """The benchmarks (`benchmark/1`) of the catalogs `roots` for `name@version`, by name."""
    from tysirai.catalog.names import load_names

    names = load_names()
    found: dict[str, Benchmark] = {}
    for path in (p for root in roots for p in sorted((root / "benchmarks").glob("*/*.yaml"))):
        if not _of_parts(path):
            benchmark = Benchmark.load(path)
            if names.same_card(dataset, benchmark.dataset):
                found.setdefault(benchmark.ref, benchmark)
    return found


def load_benchmark(name: str, root: Path | None = None) -> Benchmark:
    """Load `<domain>/<name>@<version>`, for example `isic/isic2018-official@v1`."""
    path = benchmark_path(name, root)
    if not path.is_file():
        raise BenchmarkError(f"benchmark {name} not found")
    benchmark = Benchmark.load(path)
    if benchmark.ref != name:
        raise BenchmarkError(f"{path.name} describes {benchmark.ref}, not {name}")
    return benchmark


def find_benchmark(name: str, dataset: str) -> Benchmark | PartsBenchmark:
    """The benchmark `<domain>/<name>@<version>` that a model card names for its training data
    `dataset`, in either format: of the core catalog, of the other catalogs, or of an imported
    protocol of the dataset. Raises `BenchmarkError`."""
    from tysirai.catalog.protocols import PartsBenchmark
    from tysirai.catalog.tiers import catalog_dirs, imported_catalogs

    path = benchmark_path(name)
    if not path.is_file():
        folders = [*catalog_dirs(core=False), *imported_catalogs(dataset.partition("@")[0])]
        # beside the cards, or beside `datasets/` as in tysirai/catalog
        places = (benchmark_path(name, root) for d in folders for root in (d, d.parent))
        path = next((p for p in places if p.is_file()), path)
    if not path.is_file():
        raise BenchmarkError(f"benchmark {name} not found")
    if not _of_parts(path):
        found: Benchmark | PartsBenchmark = Benchmark.load(path)
    else:
        try:
            found = PartsBenchmark.model_validate(load_yaml(path.read_text(encoding="utf-8")))
        except ValidationError as exc:
            raise BenchmarkError(f"{path}: {exc}") from None
    if (ref := f"{found.name}@{found.version}") != name:
        raise BenchmarkError(f"{path.name} describes {ref}, not {name}")
    return found


def split_of(
    benchmark: Benchmark | PartsBenchmark, name: str, fold: int = 0
) -> tuple[str | None, list[str] | None]:
    """The samples of a part of a fold: the split that has them, or their ids. Of a `benchmark/2`,
    the split is `age/utkface-5splits@v2#0-train`, as `tysirai.catalog.protocols.fold_codes`
    reads it. Raises `BenchmarkError`."""
    if isinstance(benchmark, Benchmark):
        part = benchmark.part(name, fold)
        return part.official, None if part.file is None else benchmark.file_ids(part)
    ref = f"{benchmark.name}@{benchmark.version}"
    if not 0 <= fold < len(benchmark.folds):
        raise BenchmarkError(f"{ref} has {len(benchmark.folds)} folds, not fold {fold}")
    if name not in (parts := benchmark.folds[fold]):
        raise BenchmarkError(f"{ref} fold {fold} has no part {name!r}: {sorted(parts)}")
    return f"{ref}#{fold}-{name}", None
