"""Data scanner: find local copies of datasets and check them against their cards.

The project hosts no data. A user obtains a dataset, puts it under a folder, and
`tysirai data scan FOLDER` recognizes it: every file of a card variant has a relative path
(`data/test-00000-of-00001.parquet`), and a folder that holds files at those paths is a copy of
that variant. Every file found is checked against its SHA-256. A copy is recorded in the local
data registry (`~/.tysirai/data.json`) with the splits whose files are all present and correct;
`load_dataset` reads only those.

Hashing large copies is slow, so the registry keeps the size, modification time and SHA-256 of
every file: a file whose size and time did not change is not hashed again.

A card of the format 3 has a folder tree and a list in place of variants. A folder with files at
the places of the tree is then a copy, and a file is recognized by its code, so the list can hide
the names (`tysirai.catalog.listed`).

The registry is local: it holds paths of this machine and is never published.

Built on: hashlib (through `tysirai.hosts.integrity`), os.walk.
"""

from __future__ import annotations

import json
import os
import uuid
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path, PurePosixPath
from stat import S_ISREG
from typing import Any

from filelock import FileLock

from tysirai.catalog.cards import DatasetCard, Variant
from tysirai.catalog.listed import Listed, card_name, disk_name, file_code
from tysirai.hosts.config import home
from tysirai.hosts.integrity import sha256_file

__all__ = [
    "REGISTRY_FILE",
    "Copy",
    "Registry",
    "ScanError",
    "damaged",
    "scan",
    "verify_split",
]

REGISTRY_FILE = "data.json"
LISTED = "files"
"""The variant name of a copy of a card of the format 3, which has no variants."""
REGISTRY_SCHEMA = "data-registry/1"
MANY_FILES = 1000
"""From this number of files, a copy is read by `READERS` threads: opening a small file costs more
than hashing it. A copy of a few large files is read one file at a time."""
READERS = 16


class ScanError(RuntimeError):
    """A copy cannot be used: a file is missing or does not match its card."""


@dataclass(slots=True)
class FileRecord:
    """What the registry knows about one file of a copy."""

    size: int
    mtime_ns: int
    sha256: str


@dataclass
class Copy:
    """One local copy of a card variant, as found by a scan."""

    name: str
    version: str
    variant: str
    root: str
    """Folder that holds the files of the variant at their relative paths."""
    splits_ok: list[str] = field(default_factory=list)
    """Splits whose files are all present and match their SHA-256."""
    missing: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    """Files present whose SHA-256 differs from the card. When the card hides the names, a file
    that it does not list is one of these if files of the card are missing: it can be one of them."""
    extra: list[str] = field(default_factory=list)
    """Files next to the files of the variant, with the same suffix, that the card does not list."""
    files: dict[str, FileRecord] = field(default_factory=dict)
    scanned: str = ""

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.name, self.version, self.variant, self.root)

    @property
    def complete(self) -> bool:
        return not self.missing and not self.changed

    def summary(self) -> dict[str, Any]:
        """The copy without its file records, for reports."""
        data = asdict(self)
        del data["files"]
        return data


@lru_cache(maxsize=1)
def _read_copies(
    path: Path, mtime_ns: int, size: int, inode: int
) -> dict[tuple[str, str, str, str], Copy]:
    """The copies of a registry file, parsed again only when the file changed (100 MB take about
    2 s). `Registry.save` replaces the file, so the inode differs even within one clock tick.
    Every `Registry` of the same file shares these copies: replace a copy, never edit it."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != REGISTRY_SCHEMA:
        raise ScanError(f"{path}: unknown registry schema {data.get('schema')!r}")
    copies = {}
    for item in data["copies"]:
        files = {k: FileRecord(**v) for k, v in item.pop("files").items()}
        copy = Copy(**item, files=files)
        copies[copy.key] = copy
    return copies


class Registry:
    """The local data registry: copies found by scans, in `<home>/data.json`."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path if path is not None else home() / REGISTRY_FILE
        self.copies: dict[tuple[str, str, str, str], Copy] = {}
        self._files: dict[str, FileRecord] | None = None
        if self.path.is_file():
            stat = self.path.stat()
            self.copies = dict(
                _read_copies(self.path, stat.st_mtime_ns, stat.st_size, stat.st_ino)
            )

    def known(self, path: Path) -> FileRecord | None:
        """The record of a file of any copy, if its size and time did not change."""
        try:
            record = self._index().get(os.path.normcase(path.resolve()))
            stat = path.stat()
        except OSError:
            return None
        if record is not None and (record.size, record.mtime_ns) == (
            stat.st_size,
            stat.st_mtime_ns,
        ):
            return record
        return None

    def _index(self) -> dict[str, FileRecord]:
        """Resolved file path to its record, built once per state of the copies."""
        if self._files is None:  # one resolve per copy root: per file it took 30 s on 100k files
            self._files = {}
            for copy in self.copies.values():
                root = str(Path(copy.root).resolve())
                # a file that is itself a link is keyed by its path, not its target, so
                # `known` misses it and the scan hashes it again: the safe side
                # normcase: on Windows a card path and the file may differ in case only
                self._files.update(
                    {os.path.normcase(os.path.join(root, rel)): r for rel, r in copy.files.items()}
                )
        return self._files

    @classmethod
    @contextmanager
    def locked(cls, path: Path | None = None) -> Iterator[Registry]:
        """The registry, read, updated and saved under an exclusive lock of its file.

        Two scans that run at the same time then do not lose each other's copies.
        """
        file = path if path is not None else home() / REGISTRY_FILE
        file.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(file.with_name(file.name + ".lock"))):
            yield cls(file)

    def update(self, copies: list[Copy], roots: list[Path]) -> list[Copy]:
        """Replace the copies under the scanned roots by the copies found.

        Returns the copies that were registered under those roots and were not found again
        (files removed, or none of them matching the card any more), so they can be reported.
        """
        scanned = [r.resolve() for r in roots]
        found = {c.key for c in copies}
        lost = []
        for key, copy in list(self.copies.items()):
            here = Path(copy.root).resolve()
            if any(here == r or r in here.parents for r in scanned):
                del self.copies[key]
                if key not in found:
                    lost.append(copy)
        for copy in copies:
            self.copies[copy.key] = copy
        self._files = None
        return lost

    def find(self, name: str, version: str, split: str) -> list[Copy]:
        """Copies of `name@version` where `split` is complete and whose folder is there now (the
        record of another one is kept: its disk may only be disconnected). A copy scanned under
        an old name of the dataset is found when there is no other."""
        from tysirai.catalog.names import load_names
        from tysirai.catalog.source import CatalogUnavailableError

        def named(names: list[str]) -> list[Copy]:
            return [
                c
                for c in self.copies.values()
                if c.name in names
                and c.version == version
                and split in c.splits_ok
                and Path(c.root).is_dir()
            ]

        if found := named([name]):
            return found
        try:
            return named(load_names().all(name))
        except CatalogUnavailableError:  # offline, with private catalogs only: no other names
            return []

    def save(self) -> Path:
        """Write the registry through a temporary file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "schema": REGISTRY_SCHEMA,
            "copies": [asdict(c) for c in sorted(self.copies.values(), key=lambda c: c.key)],
        }
        tmp = self.path.with_name(f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8", newline="\n")
            os.replace(tmp, self.path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return self.path


def _record(path: Path, registry: Registry | None) -> FileRecord:
    """Size, time and SHA-256 of a file; the registry record if size and time did not change."""
    known = registry.known(path) if registry is not None else None
    if known is not None:
        return known
    stat = path.stat()
    return FileRecord(stat.st_size, stat.st_mtime_ns, sha256_file(path))


def check_copy(
    card: DatasetCard, key: str, variant: Variant, root: Path, registry: Registry | None = None
) -> Copy:
    """Check the files of one variant under `root`: missing, changed, extra, complete splits."""
    copy = Copy(card.name, card.version, key, str(root))
    if registry is not None:
        registry._index()  # built once, before the threads read it

    def read(rel: str) -> FileRecord | None:
        path = root / rel
        return _record(path, registry) if path.is_file() else None

    with ThreadPoolExecutor(READERS if len(variant.files) >= MANY_FILES else 1) as pool:
        records = pool.map(read, variant.files)
        for (rel, sha), record in zip(variant.files.items(), records, strict=True):
            if record is None:
                copy.missing.append(rel)
                continue
            copy.files[rel] = record
            if record.sha256 != sha:
                copy.changed.append(rel)
    bad = set(copy.missing) | set(copy.changed)
    of_splits = {rel for rels in variant.splits.values() for rel in rels}
    if set(copy.changed) <= of_splits:  # any split can use another file, such as a table of labels
        copy.splits_ok = [s for s, names in variant.splits.items() if not set(names) & bad]
    listed = set(variant.files)
    folders = {PurePosixPath(rel).parent for rel in variant.files}
    suffixes = {PurePosixPath(rel).suffix for rel in variant.files}
    for folder in sorted(folders):
        here = root / folder
        if not here.is_dir():
            continue
        for path in sorted(here.iterdir()):
            rel = (folder / path.name).as_posix()
            if path.is_file() and path.suffix in suffixes and rel not in listed:
                copy.extra.append(rel)
    copy.scanned = datetime.now(UTC).isoformat(timespec="seconds")
    return copy


def check_listed(
    card: DatasetCard,
    listed: Listed,
    root: Path,
    registry: Registry | None = None,
    only: frozenset[str] | None = None,
) -> tuple[Copy, set[str]]:
    """Check the files under `root` against `listed`, the list of a card of the format 3 or of one
    of its alternatives; `only` are the codes of the files that are needed. Also returns the codes
    found."""
    hidden = listed.hidden
    want = frozenset(listed.names) if only is None else only
    copy = Copy(card.name, card.version, listed.key, str(root))
    paths = list(listed.found(root))
    if not hidden:
        names = {code: disk_name(rel) for code, rel in listed.names.items()}
        known = set(names.values())
        copy.extra = [rel for rel in paths if rel not in known]
        here = set(paths)
        paths = [rel for code, rel in names.items() if code in want and rel in here]
    elif only is not None:  # a hidden name is known after hashing: leave out what cannot be needed
        sizes = {listed.sizes[code] for code in only}
        paths = [rel for rel in paths if (root / rel).stat().st_size in sizes]
    if registry is not None:
        registry._index()  # built once, before the threads read it
    with ThreadPoolExecutor(READERS if len(paths) >= MANY_FILES else 1) as pool:
        records = list(pool.map(lambda rel: _record(root / rel, registry), paths))
    copy.files = dict(zip(paths, records, strict=True))
    codes = {rel: file_code(card_name(rel), record.sha256) for rel, record in copy.files.items()}
    found = {code for code in codes.values() if code in listed.names}
    strange = [rel for rel, code in codes.items() if code not in listed.names]
    if hidden and want <= found:
        copy.extra = strange
    else:
        copy.changed = strange
    gone = [listed.names[code] for code in listed.names if code in want and code not in found]
    copy.missing = [name for name in gone if hidden or disk_name(name) not in copy.files]
    copy.splits_ok = [name for name, codes_ in listed.splits.items() if codes_ and codes_ <= found]
    copy.scanned = datetime.now(UTC).isoformat(timespec="seconds")
    return copy, found


def scan(
    roots: list[Path],
    cards: list[DatasetCard],
    registry: Registry | None = None,
    *,
    verify: bool = False,
) -> list[Copy]:
    """Find and check every copy of a card variant under `roots`.

    A file whose size and time are those of its record in `registry` is not hashed again;
    `verify=True` hashes every file, for a content that changed with the same size and time.

    A folder is a candidate copy of a variant when it holds at least one file of the variant at
    its relative path. Each candidate is checked file by file, and is kept only if at least one
    file matches its SHA-256: file names such as `data/test-00000-of-00001.parquet` are shared
    by many datasets, so a name alone does not identify a copy.
    """
    trees = [
        (card, listed)
        for card in cards
        if card.listed is not None
        for listed in (card.listed, *card.alternative_lists.values())
    ]
    by_name: dict[str, list[tuple[DatasetCard, str, Variant, str]]] = defaultdict(list)
    for card in cards:
        for key, variant in card.variants.items():
            for rel in variant.files:
                by_name[PurePosixPath(rel).name].append((card, key, variant, rel))
    candidates: dict[tuple[str, str, str, str], tuple[DatasetCard, str, Variant, Path]] = {}
    for root in [Path(r).resolve() for r in roots]:  # absolute: copy roots do not depend on cwd
        for folder, _dirs, names in os.walk(root, onerror=_raise):
            for name in names:
                path = Path(folder) / name
                for card, key, variant, rel in by_name.get(name, []):
                    parts = PurePosixPath(rel).parts
                    if len(path.parts) <= len(parts) or path.parts[-len(parts) :] != parts:
                        continue
                    base = Path(*path.parts[: -len(parts)])
                    candidates[(card.name, card.version, key, str(base))] = (
                        card,
                        key,
                        variant,
                        base,
                    )
    copies = []
    for card, listed, base in listed_folders(roots, trees):
        copy, found = check_listed(card, listed, base, None if verify else registry)
        if found:
            copies.append(copy)
    for card, key, variant, base in candidates.values():
        copy = check_copy(card, key, variant, base, None if verify else registry)
        if len(copy.files) > len(copy.changed):  # at least one file matches its SHA-256
            copies.append(copy)
    return copies


def listed_folders(
    roots: list[Path], trees: list[tuple[DatasetCard, Listed]]
) -> list[tuple[DatasetCard, Listed, Path]]:
    """The folders under `roots` with files at the places of one of the `trees`."""
    if not trees:
        return []
    out: dict[tuple[str, str, str, Path], tuple[DatasetCard, Listed, Path]] = {}
    for root in [Path(r).resolve() for r in roots]:
        for folder, _dirs, names in os.walk(root, onerror=_raise):
            for path in (Path(folder) / name for name in names):
                for card, listed in trees:
                    if (base := listed.folder_of(path)) is not None:
                        out[(card.name, card.version, listed.key, base)] = (card, listed, base)
    return list(out.values())


def damaged(copies: list[Copy]) -> list[Copy]:
    """Copies with changed files, except where the folder is a complete copy of another version
    of the same dataset that holds exactly those files.

    Versions of one dataset can share file paths: a folder that holds v2 also matches some files
    of v1. Such a v1 copy is kept (its matching splits can be loaded) but is not damage.
    """
    complete = [c for c in copies if c.complete]

    def covered(copy: Copy) -> bool:  # every changed file is a correct file of the sibling
        return any(
            (o.name, o.root) == (copy.name, copy.root)
            and o.version != copy.version
            and all(
                rel in o.files and o.files[rel].sha256 == copy.files[rel].sha256
                for rel in copy.changed
            )
            for o in complete
        )

    return [c for c in copies if c.changed and not covered(c)]


def _raise(error: OSError) -> None:
    """Stop a scan on a folder that cannot be read: a partial scan would drop copies."""
    raise error


def verify_split(
    copy: Copy, card: DatasetCard, split: str, registry: Registry, *, rehash: bool = False
) -> list[Path]:
    """The files of `split` in `copy`, checked again.

    By default a file is hashed again only if its size or time changed, which detects ordinary
    changes of a copy. `rehash=True` hashes every file. Neither binds the later read to the
    checked bytes: the checks protect against accidental changes of the user's own data, not
    against another party that can write the files while they are read.

    A file of no split, such as a table of labels, is checked too when it is there: its reader
    says when one that it needs is missing. Of a card with a list, the caller checks the tables.
    """
    variant = card.variants[copy.variant]
    paths = verify_files(copy, card, variant.splits[split], registry, rehash)
    if card.listed is None:
        of_splits = {rel for rels in variant.splits.values() for rel in rels}
        shared = [r for r in variant.files if r not in of_splits and Path(copy.root, r).is_file()]
        verify_files(copy, card, shared, registry, rehash)
    return paths


def verify_files(
    copy: Copy, card: DatasetCard, rels: list[str], registry: Registry, rehash: bool = False
) -> list[Path]:
    """The files `rels` of `copy`, each checked against the SHA-256 the card gives it."""
    variant = card.variants[copy.variant]
    paths = []
    for rel in rels:
        if rel not in variant.files:
            raise ScanError(f"{card.name}@{card.version}: {rel} is not a file of the card")
        path = Path(copy.root, rel)
        try:
            stat = path.stat()
        except OSError:
            stat = None
        if stat is None or not S_ISREG(stat.st_mode):
            raise ScanError(f"{card.name}@{card.version}: {path} is missing; scan again")
        record = None if rehash else copy.files.get(rel)  # no search in the registry: 5 x faster
        if record is None or (record.size, record.mtime_ns) != (stat.st_size, stat.st_mtime_ns):
            record = _record(path, None if rehash else registry)
        if record.sha256 != variant.files[rel]:
            raise ScanError(f"{card.name}@{card.version}: {path} does not match its SHA-256")
        paths.append(path)
    return paths
