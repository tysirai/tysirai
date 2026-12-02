"""Filesystem host: a `Store` and `Publisher` on any `fsspec` file system.

Local folders, a shared folder of a lab server, and (with the matching fsspec plugin) S3, GCS
or SSH all use this backend. Layout under the root:

    <org>/<name>/<version>/...                 the files of one frozen version
    <org>/<name>/<version>/manifest.json       written last: the commit marker

There is no shared index: the published versions are the version folders that contain a
`manifest.json`, so publishing two different versions never touches the same file. On a
local file system a version is prepared in a temporary folder and committed by one atomic
rename. On other file systems (object stores have no atomic folder rename) the files are
written into the version folder first and the manifest last. A version folder without a
manifest is an unfinished publish: it is ignored, and publishing that version replaces it.
A committed version is never overwritten.

Built on: fsspec.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

import fsspec
from fsspec import AbstractFileSystem
from fsspec.implementations.local import LocalFileSystem

from tysirai.hosts.base import NotFoundError, Resolved, VersionExistsError
from tysirai.hosts.config import cache_dir
from tysirai.hosts.integrity import IntegrityError, check_files, manifest
from tysirai.hosts.names import LATEST, check_version, version_number

MANIFEST = "manifest.json"
_VERSION_DIR = re.compile(r"v[1-9][0-9]*")


class FilesystemHost:
    """A host on an fsspec file system, rooted at `root` (a path or a URL)."""

    def __init__(self, name: str, root: str, cache: Path | None = None) -> None:
        self.name = name
        fs, path = fsspec.core.url_to_fs(root)
        self.fs: AbstractFileSystem = fs
        self.root = path.rstrip("/")
        self.cache = cache if cache is not None else cache_dir() / "hosts" / name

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
        found = [
            n
            for n in names
            if _VERSION_DIR.fullmatch(n) and self.fs.exists(f"{base}/{n}/{MANIFEST}")
        ]
        return sorted(found, key=version_number)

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

    def fetch(self, resolved: Resolved) -> Path:
        """Copy a version into the local cache (once) and check every checksum.

        Every path of the manifest is checked before anything is written: absolute paths,
        `..` and paths that leave the cache folder are rejected.
        """
        for rel in resolved.files:
            _check_relative(rel)
        target = self.cache / resolved.repo / resolved.version
        if target.is_dir():
            try:
                check_files(target, resolved.files)
                return target
            except IntegrityError:
                shutil.rmtree(target)  # a damaged cache entry is fetched again
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".tmp-{uuid.uuid4().hex}"
        tmp.mkdir()
        try:
            root = tmp.resolve()
            src = f"{self._repo_dir(resolved.repo)}/{resolved.version}"
            for rel in resolved.files:
                dest = (tmp / rel).resolve()
                if root not in dest.parents:
                    raise IntegrityError(f"{rel!r} leaves the cache folder")
                dest.parent.mkdir(parents=True, exist_ok=True)
                self.fs.get_file(f"{src}/{rel}", str(dest))
            check_files(tmp, resolved.files)
            os.replace(tmp, target)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return target

    def publish(self, folder: Path, repo: str, version: str) -> Resolved:
        """Publish the files of `folder` as `repo@version`; fails if the version exists."""
        check_version(version)
        folder = Path(folder)
        if not folder.is_dir():
            raise NotFoundError(f"{folder} is not a folder")
        files = manifest(folder)
        if not files:
            raise ValueError(f"{folder} has no files to publish")
        if MANIFEST in files:
            raise ValueError(f"{MANIFEST} is reserved for the host; rename that file")
        final = f"{self._repo_dir(repo)}/{version}"
        if self.fs.exists(f"{final}/{MANIFEST}"):
            raise VersionExistsError(f"{repo}@{version} already exists on {self.name!r}")
        record = {
            "version": version,
            "files": files,
            "published": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        if isinstance(self.fs, LocalFileSystem):
            self._publish_local(folder, files, record, final, repo, version)
        else:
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
        with self.fs.open(f"{dest}/{MANIFEST}", "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)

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
                os.rename(tmp, final)  # atomic; fails if another publisher committed first
            except OSError as exc:
                raise VersionExistsError(
                    f"{repo}@{version} was published concurrently on {self.name!r}"
                ) from exc
        except BaseException:
            if self.fs.exists(tmp):
                self.fs.rm(tmp, recursive=True)
            raise

    def _publish_remote(
        self, folder: Path, files: dict[str, str], record: dict[str, Any], final: str
    ) -> None:
        if self.fs.exists(final):  # an unfinished publish of this version: replace it
            self.fs.rm(final, recursive=True)
        self._upload(folder, files, final)
        self._write_manifest(final, record)  # last: the commit marker


def _split_repo(repo: str) -> tuple[str, str]:
    org, sep, name = repo.partition("/")
    if not sep or not org or not name or "/" in name or org in (".", "..") or name in (".", ".."):
        raise ValueError(f"expected 'org/name', got {repo!r}")
    return org, name


def _check_relative(rel: str) -> None:
    path = PurePosixPath(rel)
    if (
        not rel
        or "\\" in rel
        or path.is_absolute()
        or ":" in path.parts[0]
        or any(p in ("", ".", "..") for p in path.parts)
    ):
        raise IntegrityError(f"invalid file path {rel!r} in the manifest")


def _sha256_stream(f: Any) -> str:
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()
