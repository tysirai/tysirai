"""Download the archives of a dataset and extract them into the folder tree of its card.

    tysirai data download org/name@v2 --to downloads
    tysirai data extract org/name@v2 --from downloads --to data/name

Both show a plan first and change nothing without `--yes`. Two files of the card folder drive
them, so a dataset needs no code of its own:

- `card.yaml`, section `files.archives`: the address, size and SHA-256 of each archive;
- `files.yaml`, section `archives`: which archives are extracted and where their files go.

The section `alternatives` of the card names data from somebody other than the authors. It is only
downloaded when it is asked for by name.

No file of the user is ever replaced or deleted. A file gets its name only when it is complete:
a download when its SHA-256 is that of the card, an extracted file when it is written.

Built on: gdown (Google Drive and plain addresses, continues after a stop), zipfile, tarfile.
"""

from __future__ import annotations

import fnmatch
import lzma
import re
import shutil
import tarfile
import zipfile
import zlib
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import IO, Annotated, Any, Literal
from urllib.parse import unquote

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tysirai.catalog.cards import CARD_FILE, card_folder
from tysirai.catalog.listed import (
    Alternative,
    Archive,
    disk_name,
    name_pattern,
    read_table,
    read_tree,
)
from tysirai.catalog.tiers import CatalogError, catalog_dirs, imported_catalogs
from tysirai.core.schema import load_yaml
from tysirai.hosts.base import HostError
from tysirai.hosts.integrity import IntegrityError, check_relative, sha256_file
from tysirai.hosts.names import LATEST, parse_ref

__all__ = ["ArchiveError", "Plan", "download", "extract", "plan_download", "plan_extract", "read"]

ENDINGS = (".zip", ".tar", ".tar.gz", ".tgz", ".tar.xz")
JUNK = {".DS_Store", "Thumbs.db", "desktop.ini"}
WORKERS = 4
"""Archives extracted at once."""
_BROKEN = (
    zipfile.BadZipFile,
    tarfile.TarError,
    zlib.error,
    lzma.LZMAError,
    EOFError,
    NotImplementedError,
)

_PlainName = Annotated[str, Field(pattern=r"^[^/\\:*?\"<>|\x00-\x1f]*[^/\\:*?\"<>|\x00-\x1f. ]$")]


_HUB = re.compile(
    r"https://huggingface\.co/datasets/(?P<repo>[^/]+/[^/]+)/resolve/(?P<commit>[^/]+)/(?P<path>[^?]+)"
)
NO_RULE = "files.yaml does not say what to do with it"
"""Why an archive of the card is left alone when no entry of `archives` fits its name."""


class ArchiveError(RuntimeError):
    """The archives of a dataset cannot be downloaded or extracted."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Entry(_Strict):
    """What to do with the archives of one name pattern (`archives` of `files.yaml`)."""

    name: str = Field(min_length=1)
    """The file name; a `{part}` is made of digits, `_` and `-`, and `*` is anything."""
    use: Literal["extract", "copy", "keep"]
    """`copy` is for a single file, such as a table of labels, that is not packed."""
    into: str = ""
    """Folder for the content; it can use the `{part}`s of the name."""
    strip: str = ""
    """First folder inside the archive that is left out."""
    flat: bool = False
    """Only the file names count; the folders inside the archive are left out."""
    only: Literal["listed", "tree"] | None = None
    """`listed`: only the files of the list of the card, whose names must be readable. `tree`: only
    the files that have a place in the folder tree, so not those that a computer added."""

    @model_validator(mode="after")
    def _check(self) -> Entry:
        parts = set(re.findall(r"\{(\w+)\}", self.name))
        if unknown := sorted(set(re.findall(r"\{(.*?)\}", self.into)) - parts):
            raise ValueError(f"into: {unknown} are not parts of the name {self.name!r}")
        if self.flat and self.strip:
            raise ValueError("flat and strip are not used together")
        if self.use != "extract" and (self.strip or self.flat or self.only):
            raise ValueError("strip, flat and only are for use: extract")
        return self

    def match(self, name: str) -> dict[str, str] | None:
        """The parts of an archive name, or None when it is not of this entry."""
        found = name_pattern(self.name).fullmatch(name)
        return None if found is None else found.groupdict()


@dataclass(frozen=True)
class Release:
    """What the card folder of a dataset says about its archives."""

    name: str
    license: str
    source: str
    """The official page."""
    archives: dict[str, Archive]
    entries: list[Entry]
    alternatives: dict[str, Alternative] = field(default_factory=dict)
    listed: frozenset[str] = frozenset()
    """The paths of the list of the card, when an entry has `only: listed`."""
    places: tuple[re.Pattern[str], ...] = ()
    """The places of the folder tree."""
    chosen: bool = False
    """Only some archives of the release are asked for (`only`)."""

    def takes(self, entry: Entry, path: str) -> bool:
        """Whether a file of an archive of `entry` is extracted."""
        if entry.only == "tree":
            return any(place.fullmatch(path) for place in self.places)
        return entry.only is None or path in self.listed

    def only(self, names: Sequence[str]) -> Release:
        """The release with only the archives of these names, where `*` is anything."""
        if lost := [n for n in names if not fnmatch.filter(self.archives, n)]:
            raise ArchiveError(f"{self.name} has no archive {lost}; it has {[*self.archives]}")
        kept = {
            k: a for k, a in self.archives.items() if any(fnmatch.fnmatchcase(k, n) for n in names)
        }
        return replace(self, archives=kept, chosen=True)

    def alternative(self, name: str) -> Release:
        """The release with the archives of an alternative in place of the official ones."""
        if name not in self.alternatives:
            known = ", ".join(self.alternatives) or "none"
            raise ArchiveError(f"{self.name} has no alternative {name!r}; it has: {known}")
        item = self.alternatives[name]
        rules = {entry.name: entry for entry in self.entries}  # only by the exact name
        entries = [rules.get(key, Entry(name=key, use="extract")) for key in item.archives]
        return replace(self, source=item.url, archives=item.archives, entries=entries)


@dataclass
class Plan:
    """What a download or an extraction would do. `todo` is empty when all is there."""

    release: Release
    folder: Path
    todo: dict[str, Any] = field(default_factory=dict)
    ready: list[str] = field(default_factory=list)
    """Archives that need nothing."""
    skipped: dict[str, str] = field(default_factory=dict)
    """Archives left alone, and why."""
    missing: list[str] = field(default_factory=list)
    """Archives of the card that are not in the folder; of a download, those without an address."""
    size: int = 0
    """Bytes to write."""

    def check_space(self) -> None:
        here = next(p for p in (self.folder, *self.folder.absolute().parents) if p.is_dir())
        if (free := shutil.disk_usage(here).free) < self.size:
            raise ArchiveError(
                f"{self.folder} needs {self.size / 1e9:.1f} GB of free space, "
                f"the disk has {free / 1e9:.1f} GB"
            )


# --- the card folder ----------------------------------------------------------------------


def read(name: str) -> Release:
    """The archives of `org/name@v2` in the catalogs, or of a card folder (`file://` and its
    path). Only the sections named above are read, so a card in the format to come works too."""
    folder, card = _card(name)
    label = f"{card.get('name')}@{card.get('version')}"
    try:
        listed = (card.get("files") or {}).get("archives") or {}
        archives = {
            _name(key): Archive.model_validate(value) for key, value in dict(listed).items()
        }
        others = {
            str(key): Alternative.model_validate(value)
            for key, value in (card.get("alternatives") or {}).items()
        }
        for other in others.values():
            for key in other.archives:
                _name(key)
        files = read_tree(folder, label)
        entries = [Entry.model_validate(e) for e in files.get("archives") or []]
        tree = [str(e["path"]) for e in files.get("tree") or []]
        terms, acquire = card.get("license") or {}, card.get("acquire") or {}
        paths: frozenset[str] = frozenset()
        if any(e.only == "listed" for e in entries):
            header, lines = read_table(folder / str((card.get("files") or {}).get("list")))
            if "path" not in header:
                raise ValueError("only: listed needs a list with readable names")
            paths = frozenset(line[header.index("path")] for line in lines)
        return Release(
            label, str(terms.get("name")), str(acquire.get("source")), archives, entries, others,
            paths, tuple(name_pattern(p, re.findall(r"\{(\w+)", p)) for p in tree),
        )  # fmt: skip
    except (
        AttributeError,
        EOFError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        yaml.YAMLError,
    ) as exc:
        raise ArchiveError(f"{label}: cannot read the archives in {folder}: {exc}") from exc


def _name(name: str) -> str:
    """An archive name of the card: a plain file name, so nothing is written elsewhere."""
    return _Name(name=name).name


class _Name(_Strict):
    name: _PlainName


def _card(name: str) -> tuple[Path, dict[str, Any]]:
    ref = parse_ref(name)
    if ref.kind not in ("logical", "file"):
        raise CatalogError(f"{name!r}: expected 'org/name@v1' or a card folder (file://PATH)")
    known = []
    folders = [Path(ref.path or "")] if ref.kind == "file" else _folders(ref.repo)
    for folder in folders:
        folder = card_folder(folder, ref.version)
        path = folder / CARD_FILE
        if not path.is_file():
            continue
        try:
            card = load_yaml(path.read_text("utf-8"))
        except (UnicodeDecodeError, yaml.YAMLError) as exc:
            raise ArchiveError(f"cannot read {path}: {exc}") from exc
        if not isinstance(card, dict):
            raise ArchiveError(f"{path}: the card must be a mapping")
        if ref.kind == "file":
            return folder, card
        if card.get("name") == ref.repo:
            known.append(card.get("version"))
            if ref.version in (None, LATEST, card.get("version")):
                return folder, card
    if known:
        raise CatalogError(f"{name} not found; the catalogs have {known}")
    raise CatalogError(f"{name}: no card found")


def _folders(repo: str) -> Iterator[Path]:
    """The folders that can hold the card; the core catalog is fetched only when it is needed."""
    short = repo.split("/", 1)[1]
    private = catalog_dirs(core=False)
    yield from (d / short for d in private)
    yield from (d / short for d in catalog_dirs()[len(private) :])
    yield from (d / short for d in imported_catalogs(repo))


# --- download -----------------------------------------------------------------------------


def plan_download(release: Release, folder: Path) -> Plan:
    """The archives that are not in `folder` yet. A file with another content stops it."""
    if not release.archives:
        raise ArchiveError(
            f"{release.name}: the card has no addresses of archives. "
            f"Get the files from the page: {release.source}"
        )
    plan = Plan(release, folder)
    for name, archive in release.archives.items():
        path = folder / name
        if not path.exists() and archive.url is None:
            plan.missing.append(name)
        elif not path.exists():
            plan.todo[name] = archive
            plan.size += archive.size * (2 if isinstance(archive.url, tuple) else 1)
        if not path.exists():
            continue
        _check(path, archive, "Move it away, it is never replaced")
        plan.ready.append(name)
    return plan


def download(plan: Plan) -> None:
    """Get the archives of the plan. After a stop, a new plan continues where it was."""
    if not plan.todo:
        return
    try:
        import gdown
    except ImportError as exc:
        raise ArchiveError("a download needs the data extra: pip install tysirai[data]") from exc
    plan.check_space()
    plan.folder.mkdir(parents=True, exist_ok=True)
    for name, archive in plan.todo.items():
        path = plan.folder / name
        waiting = path.with_name(f"{name}.unchecked")
        # a file of this name is complete: gdown keeps an unfinished one under another name
        if not waiting.exists():
            cut = isinstance(archive.url, tuple)
            urls = archive.url if isinstance(archive.url, tuple) else (archive.url,)
            pieces = [
                path.with_name(f"{name}.piece-{i:03}") if cut else waiting
                for i in range(1, len(urls) + 1)
            ]
            try:
                for url, piece in zip(urls, pieces, strict=True):
                    if not piece.exists() and (hub := _HUB.fullmatch(url)):
                        _from_hub(hub, piece)
                    elif not piece.exists():
                        gdown.download(
                            url,
                            str(piece),
                            resume=True,
                            retries=3,
                            timeout=60,
                            use_cookies=False,
                        )
                if cut:
                    _join(pieces, waiting)
            except (gdown.exceptions.DownloadError, HostError, OSError) as exc:
                raise ArchiveError(
                    f"{name} was not downloaded; run the command again to continue, or get it "
                    f"from {plan.release.source}: {exc}"
                ) from exc
        _check(waiting, archive, "The website gave another file; look at it, then delete it")
        waiting.rename(path)


def _from_hub(url: re.Match[str], target: Path) -> None:
    """A file of a dataset of Hugging Face, with the login of the user, for one behind terms."""
    from tysirai.data.share import HuggingFaceDatasets

    folder = target.with_name(f"{target.name}.hub")  # kept after a stop, to go on from there
    path = HuggingFaceDatasets().get(url["repo"], url["commit"], unquote(url["path"]), folder)
    path.rename(target)
    shutil.rmtree(folder, ignore_errors=True)


def _join(pieces: list[Path], path: Path) -> None:
    """One file from its pieces, which are deleted when it is complete."""
    joining = path.with_name(f"{path.name}.joining")
    with joining.open("wb") as out:
        for piece in pieces:
            with piece.open("rb") as content:
                shutil.copyfileobj(content, out, 1 << 20)
    joining.rename(path)
    for piece in pieces:
        piece.unlink()


def _check(path: Path, archive: Archive, advice: str) -> None:
    if path.stat().st_size != archive.size or sha256_file(path) != archive.sha256:
        raise ArchiveError(f"{path} is not the file of the card. {advice}.")


# --- extraction ---------------------------------------------------------------------------


def plan_extract(release: Release, source: Path, target: Path) -> Plan:
    """The files to write, by archive: `(name inside, path in the target, size)`."""
    if not release.entries:
        raise ArchiveError(f"{release.name}: the card names no archives to extract")
    if not source.is_dir():
        raise ArchiveError(f"not a folder: {source}")
    plan = Plan(release, target)
    plan.missing = [n for n in release.archives if not (source / n).is_file()]
    others = {n: key for key, item in release.alternatives.items() for n in item.archives}
    owner: dict[str, str] = {}
    single = [e for e in release.entries if e.use == "copy"]
    for archive in sorted(source.iterdir()):
        # a file of the card without an entry is named in the plan
        named = archive.name in release.archives or any(
            e.match(archive.name) is not None for e in single
        )
        if not named and not archive.name.endswith(ENDINGS):
            continue
        if release.chosen and archive.name not in release.archives:
            continue
        found = (
            (e, parts) for e in release.entries if (parts := e.match(archive.name)) is not None
        )
        entry, parts = next(found, (None, {}))
        if entry is None or entry.use == "keep":
            plan.skipped[archive.name] = (
                "stays packed"
                if entry is not None
                else NO_RULE
                if archive.name in release.archives
                else "not one of these archives"
            )
            continue
        known = release.archives.get(archive.name)
        if known is None and archive.name in others:
            plan.skipped[archive.name] = f"of --alternative {others[archive.name]}"
            continue
        if known is not None and archive.stat().st_size != known.size:
            raise ArchiveError(f"{archive} does not have the size of the card; is it complete?")
        todo = []
        inside = (
            _members(archive)
            if entry.use == "extract"
            else [(archive.name, archive.stat().st_size)]
        )
        for name, size in inside:
            path = _path(name, entry, parts, archive.name)
            if path is None or not release.takes(entry, path):
                continue
            path = disk_name(path)
            if (other := owner.setdefault(path.lower(), archive.name)) != archive.name:
                raise ArchiveError(f"{archive.name} and {other} both have {path}")
            there = target / path
            if not there.exists():
                todo.append((name, path, size))
                plan.size += size
            elif not there.is_file() or there.stat().st_size != size:
                raise ArchiveError(
                    f"{there} is not the file in {archive.name}. "
                    "Move it away, it is never replaced."
                )
        if todo:
            plan.todo[str(archive)] = todo
        else:
            plan.ready.append(archive.name)
    if not (plan.todo or plan.ready or plan.skipped):
        names = ", ".join(release.archives or [e.name for e in release.entries])
        raise ArchiveError(f"no archive in {source}; expected {names}")
    return plan


def extract(plan: Plan) -> None:
    """Write the files of the plan. After a stop, a new plan has only the files left."""
    plan.check_space()
    for path in map(Path, plan.todo):
        if (known := plan.release.archives.get(path.name)) is not None:
            _check(path, known, "Download it again")
    with ThreadPoolExecutor(WORKERS) as pool:
        for job in [pool.submit(_one, Path(a), f, plan.folder) for a, f in plan.todo.items()]:
            job.result()


def _one(archive: Path, files: list[tuple[str, str, int]], target: Path) -> None:
    paths = {name: path for name, path, _ in files}
    try:
        single = [*paths] == [archive.name]  # `use: copy`
        inside = [(archive.name, archive.open("rb"))] if single else _contents(archive, set(paths))
        for name, content in inside:
            path = target / paths[name]
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(f"{path.name}.part")
            try:
                with content, part.open("wb") as out:
                    shutil.copyfileobj(content, out, 1 << 20)
                part.rename(path)
            except BaseException:
                part.unlink(missing_ok=True)
                raise
    except (*_BROKEN, RuntimeError) as exc:  # RuntimeError: a zip file with a password
        raise ArchiveError(f"{archive.name} is damaged or cannot be read: {exc}") from exc


def _contents(archive: Path, names: set[str]) -> Iterator[tuple[str, IO[bytes]]]:
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if (name := _zip_name(info)) in names:
                    yield name, z.open(info)
        return
    with tarfile.open(archive) as t:
        for member in t:
            if member.name in names and (content := t.extractfile(member)) is not None:
                yield member.name, content


def _zip_name(info: zipfile.ZipInfo) -> str:
    """The name of a file. Many tools write UTF-8 and do not set the flag 0x800 that says so;
    `zipfile` then reads the letters with accents as others (AgeDB.zip has 131 such names)."""
    try:
        if not info.flag_bits & 0x800:
            return info.filename.encode("cp437").decode("utf-8")
    except UnicodeError:
        pass
    return info.filename


def _members(archive: Path) -> list[tuple[str, int]]:
    try:
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as z:
                return [(_zip_name(i), i.file_size) for i in z.infolist() if not i.is_dir()]
        with tarfile.open(archive) as t:
            members = [m for m in t if not m.isdir()]
    except _BROKEN as exc:
        raise ArchiveError(f"{archive.name} is damaged or cannot be read: {exc}") from exc
    if odd := [m.name for m in members if not m.isfile()]:
        raise ArchiveError(f"{archive.name} has links or devices, for example {odd[0]}")
    return [(m.name, m.size) for m in members]


def _path(name: str, entry: Entry, parts: dict[str, str], archive: str) -> str | None:
    """The place of a file in the target, or None for the junk of an operating system."""
    inner = PurePosixPath(name)
    if inner.name in JUNK or inner.name.startswith("._") or "__MACOSX" in inner.parts:
        return None
    try:
        check_relative(name.removeprefix("./"))
        if entry.flat:
            inner = PurePosixPath(inner.name)
        elif entry.strip:
            inner = inner.relative_to(entry.strip)
        path = (PurePosixPath(entry.into.format(**parts)) / inner).as_posix()
        check_relative(path)
    except (IntegrityError, ValueError) as exc:
        raise ArchiveError(f"{archive}: unsafe or unexpected path {name!r}: {exc}") from exc
    return path
