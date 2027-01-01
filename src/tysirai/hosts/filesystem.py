"""Filesystem host: a `Store` and `Publisher` on any `fsspec` file system.

Local folders, a shared folder of a lab server, and (with the matching fsspec plugin) S3, GCS
or SSH all use this backend. Layout under the root:

    <org>/<name>/<version>/...                 the files of one frozen version
    <org>/<name>/<version>/manifest.json       written last: the commit marker

There is no shared index: the published versions are the version folders that contain a
`manifest.json`, so publishing two different versions never touches the same file. On a
local file system a version is prepared in a temporary folder and committed by one atomic
rename. On other file systems (object stores have no atomic folder rename) the files are
written into the version folder first, then the manifest in one write (object stores make an
object visible only when it is complete). A version folder without a valid manifest is an
unfinished publish: it is ignored, and publishing that version replaces it. A committed
version is never overwritten.

Concurrent publishes of the same version: on a local file system an exclusive lock file per
version makes the second publisher fail. Object stores have no portable atomic create, so a
remote host assumes one publisher per version (the release process); publishing different
versions concurrently is always safe.

Built on: fsspec.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import uuid
from collections.abc import Collection, Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import fsspec
from fsspec import AbstractFileSystem
from fsspec.implementations.local import LocalFileSystem

from tysirai.files import replace, retried
from tysirai.hosts.base import HostError, NotFoundError, Resolved, VersionExistsError
from tysirai.hosts.config import cache_dir
from tysirai.hosts.integrity import (
    HOST_MANIFEST,
    IntegrityError,
    absent_files,
    check_bytes,
    check_files,
    check_relative,
    chosen,
    commit_folder,
    manifest,
    refuse_draft,
    remove_damaged,
)
from tysirai.hosts.names import LATEST, check_version, version_number
from tysirai.hosts.pinned import refuse_offline

MANIFEST = HOST_MANIFEST
logger = logging.getLogger(__name__)

_VERSION_DIR = re.compile(r"v[1-9][0-9]*")


class FilesystemHost:
    """A host on an fsspec file system, rooted at `root` (a path or a URL)."""

    def __init__(self, name: str, root: str, cache: Path | None = None) -> None:
        self.name = name
        fs, path = fsspec.core.url_to_fs(root)
        self.fs: AbstractFileSystem = fs
        self.root = path.rstrip("/")
        self.cache = cache if cache is not None else cache_dir() / "hosts" / name

    def serves(self, org: str) -> bool:
        """Whether the host has a folder of `org`, so its names belong to this host."""
        return bool(self.fs.isdir(f"{self.root}/{org}"))

    def _repo_dir(self, repo: str) -> str:
        org, name = _split_repo(repo)
        return f"{self.root}/{org}/{name}"

    def _manifest(self, repo: str, version: str) -> dict[str, Any] | None:
        path = f"{self._repo_dir(repo)}/{version}/{MANIFEST}"
        if not self.fs.exists(path):
            return None
        with self.fs.open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        files = data.get("files") if isinstance(data, dict) else None
        if not isinstance(files, dict) or data.get("version") != version:
            raise IntegrityError(f"{repo}@{version}: invalid {MANIFEST} on {self.name!r}")
        return data

    def versions(self, repo: str) -> list[str]:
        """Committed versions of `org/name`, oldest first."""
        base = self._repo_dir(repo)
        if not self.fs.isdir(base):
            return []
        names = [PurePosixPath(p).name for p in self.fs.ls(base, detail=False)]
        found = [n for n in names if _VERSION_DIR.fullmatch(n) and self._committed(repo, n)]
        return sorted(found, key=version_number)

    def _committed(self, repo: str, version: str) -> bool:
        """True if the version has a complete, valid manifest."""
        try:
            return self._manifest(repo, version) is not None
        except (IntegrityError, ValueError, UnicodeDecodeError):
            return False  # an unfinished or damaged commit marker

    def resolve(self, repo: str, version: str | None = None) -> Resolved:
        """Resolve `v1`, `latest` or `None` (latest) to a committed version."""
        known = self.versions(repo)
        if not known:
            raise NotFoundError(f"{repo} is not published on host {self.name!r}")
        if version is None or version == LATEST:
            version = known[-1]
        else:
            check_version(version)
            if version not in known:
                raise NotFoundError(f"{repo}@{version} not found on {self.name!r}; has {known}")
        data = self._manifest(repo, version)
        assert data is not None  # listed versions have a manifest
        return Resolved(repo, version, self.name, None, dict(data["files"]))

    def fetch(self, resolved: Resolved, files: Collection[str] | None = None) -> Path:
        """Copy a version, or only its `files`, into the local cache (once) and check every
        checksum.

        Every path of the manifest is checked before anything is written: absolute paths,
        `..` and paths that leave the cache folder are rejected.
        """
        for rel in resolved.files:
            check_relative(rel)
        target = self.cache / resolved.repo / resolved.version
        wanted = chosen(resolved.files, files)
        if target.is_dir():
            try:
                absent = absent_files(target, wanted)
            except IntegrityError:
                self._copies(resolved)
                remove_damaged(target, wanted)  # fetched again
                absent = absent_files(target, wanted)
            if not absent:
                return target
            wanted = absent
        self._copies(resolved)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".tmp-{uuid.uuid4().hex}"
        tmp.mkdir()
        try:
            root = tmp.resolve()
            src = f"{self._repo_dir(resolved.repo)}/{resolved.version}"
            for rel in wanted:
                dest = (tmp / rel).resolve()
                if root not in dest.parents:
                    raise IntegrityError(f"{rel!r} leaves the cache folder")
                dest.parent.mkdir(parents=True, exist_ok=True)
                self.fs.get_file(f"{src}/{rel}", str(dest))
            check_files(tmp, wanted)
            commit_folder(tmp, target, wanted)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return target

    def _copies(self, resolved: Resolved) -> None:
        """Refuse to copy from a remote host while nothing may be downloaded."""
        if not isinstance(self.fs, LocalFileSystem):
            refuse_offline(f"{resolved.repo}@{resolved.version} of {self.name!r}")

    def read_file(self, resolved: Resolved, rel: str) -> bytes:
        """One file of a version, read from the host and checked against its checksum."""
        check_relative(rel)
        if rel not in resolved.files:
            raise IntegrityError(f"{rel} is not a file of the version")
        try:
            self._copies(resolved)
        except HostError:
            cached = self.cache / resolved.repo / resolved.version / rel
            if not cached.is_file():
                raise
            return check_bytes(rel, cached.read_bytes(), resolved.files)
        src = f"{self._repo_dir(resolved.repo)}/{resolved.version}/{rel}"
        return check_bytes(rel, self.fs.cat_file(src), resolved.files)

    def publish(self, folder: Path, repo: str, version: str) -> Resolved:
        """Publish the files of `folder` as `repo@version`; fails if the version exists."""
        check_version(version)
        folder = Path(folder)
        if not folder.is_dir():
            raise NotFoundError(f"{folder} is not a folder")
        files = manifest(folder)
        refuse_draft(files)
        if not files:
            raise ValueError(f"{folder} has no files to publish")
        if MANIFEST in files:
            raise ValueError(f"{MANIFEST} is reserved for the host; rename that file")
        for rel in files:
            check_relative(rel)  # a name that cannot be fetched must not be frozen
        final = f"{self._repo_dir(repo)}/{version}"
        record = {
            "version": version,
            "files": files,
            "published": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        if isinstance(self.fs, LocalFileSystem):
            with _local_lock(f"{final}.lock", f"{repo}@{version}"):
                if self._committed(repo, version):
                    raise VersionExistsError(f"{repo}@{version} already exists on {self.name!r}")
                self._publish_local(folder, files, record, final, repo, version)
        else:
            if self._committed(repo, version):
                raise VersionExistsError(f"{repo}@{version} already exists on {self.name!r}")
            self._publish_remote(folder, files, record, final)
        return Resolved(repo, version, self.name, None, files)

    def _upload(self, folder: Path, files: dict[str, str], dest: str) -> None:
        for rel, digest in files.items():
            self.fs.makedirs(f"{dest}/{rel}".rsplit("/", 1)[0], exist_ok=True)
            self.fs.put_file(str(folder / rel), f"{dest}/{rel}")
            with self.fs.open(f"{dest}/{rel}", "rb") as f:
                if _sha256_stream(f) != digest:
                    raise IntegrityError(f"{rel} changed while it was uploaded")

    def _write_manifest(self, dest: str, record: dict[str, Any]) -> None:
        # One write of the complete content: object stores expose the object only when done.
        data = json.dumps(record, indent=2).encode("utf-8")
        self.fs.pipe_file(f"{dest}/{MANIFEST}", data)

    def _publish_local(
        self,
        folder: Path,
        files: dict[str, str],
        record: dict[str, Any],
        final: str,
        repo: str,
        version: str,
    ) -> None:
        tmp = f"{final.rsplit('/', 1)[0]}/.tmp-{uuid.uuid4().hex}"
        try:
            self._upload(folder, files, tmp)
            self._write_manifest(tmp, record)
            if self.fs.exists(final):  # an unfinished publish of this version: replace it
                self.fs.rm(final, recursive=True)
            try:
                replace(tmp, final)  # atomic; fails if another publisher committed first
            except OSError as exc:
                if self.fs.exists(final):
                    raise VersionExistsError(
                        f"{repo}@{version} was published concurrently on {self.name!r}"
                    ) from exc
                if isinstance(exc, PermissionError):
                    raise HostError(
                        f"cannot move the files of {repo}@{version} into place on {self.name!r}: "
                        "another program, for example a virus scanner, has one of them open, or "
                        "the folder is not writable"
                    ) from exc
                raise
        except BaseException:
            try:  # must not hide the error of the publish
                if self.fs.exists(tmp):
                    retried(lambda: self.fs.rm(tmp, recursive=True), 3.0)
            except OSError:
                logger.warning("could not remove the unfinished copy %s", tmp)
            raise

    def _publish_remote(
        self, folder: Path, files: dict[str, str], record: dict[str, Any], final: str
    ) -> None:
        if self.fs.exists(final):  # an unfinished publish of this version: replace it
            self.fs.rm(final, recursive=True)
        self._upload(folder, files, final)
        self._write_manifest(final, record)  # last: the commit marker


@contextmanager
def _local_lock(path: str, what: str) -> Iterator[None]:
    """Exclusive lock file on a local file system; fails at once if it is held."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise HostError(
            f"{what} is being published by another process (lock {Path(path).name}); "
            "if no publish is running, remove the stale lock file"
        ) from None
    try:
        os.write(fd, f"{os.getpid()}\n".encode())
        os.close(fd)
        yield
    finally:
        with suppress(FileNotFoundError):
            os.remove(path)


def _split_repo(repo: str) -> tuple[str, str]:
    org, sep, name = repo.partition("/")
    if not sep or not org or not name or "/" in name or org in (".", "..") or name in (".", ".."):
        raise ValueError(f"expected 'org/name', got {repo!r}")
    return org, name


def _sha256_stream(f: Any) -> str:
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()
