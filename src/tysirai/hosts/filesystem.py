"""Filesystem host: a `Store` and `Publisher` on any `fsspec` file system.

Local folders, a shared folder of a lab server, and (with the matching fsspec plugin) S3, GCS
or SSH all use this backend. Layout under the root:

    <org>/<name>/versions.json         index: versions in order, with the SHA-256 of each file
    <org>/<name>/<version>/...         the files of one frozen version

Publishing writes the files to a temporary folder, checks them, moves the folder to its
version, then rewrites the index. A version that exists is never overwritten. On local
folders the move is atomic; on object stores a move is a copy then a delete.

Built on: fsspec.
"""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import fsspec
from fsspec import AbstractFileSystem

from tysirai.hosts.base import NotFoundError, Resolved, VersionExistsError
from tysirai.hosts.config import cache_dir
from tysirai.hosts.integrity import IntegrityError, check_files, manifest
from tysirai.hosts.names import LATEST, check_version, version_number

INDEX = "versions.json"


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

    def _index(self, repo: str) -> list[dict[str, Any]]:
        path = f"{self._repo_dir(repo)}/{INDEX}"
        if not self.fs.exists(path):
            return []
        with self.fs.open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        entries = data.get("versions", []) if isinstance(data, dict) else []
        return sorted(entries, key=lambda e: version_number(e["version"]))

    def versions(self, repo: str) -> list[str]:
        """Published versions of `org/name`, oldest first."""
        return [e["version"] for e in self._index(repo)]

    def resolve(self, repo: str, version: str | None = None) -> Resolved:
        """Resolve `v1`, `latest` or `None` (latest) to a published version."""
        entries = self._index(repo)
        if not entries:
            raise NotFoundError(f"{repo} is not published on host {self.name!r}")
        if version is None or version == LATEST:
            entry = entries[-1]
        else:
            check_version(version)
            found = [e for e in entries if e["version"] == version]
            if not found:
                known = [e["version"] for e in entries]
                raise NotFoundError(f"{repo}@{version} not found on {self.name!r}; has {known}")
            entry = found[0]
        return Resolved(repo, entry["version"], self.name, None, dict(entry["files"]))

    def fetch(self, resolved: Resolved) -> Path:
        """Copy a version into the local cache (once) and check every checksum."""
        target = self.cache / resolved.repo / resolved.version
        if target.is_dir():
            try:
                check_files(target, resolved.files)
                return target
            except IntegrityError:
                shutil.rmtree(target)  # a damaged cache entry is fetched again
        tmp = target.parent / f".tmp-{uuid.uuid4().hex}"
        tmp.mkdir(parents=True)
        try:
            src = f"{self._repo_dir(resolved.repo)}/{resolved.version}"
            for rel in resolved.files:
                dest = tmp / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                self.fs.get_file(f"{src}/{rel}", str(dest))
            check_files(tmp, resolved.files)
            tmp.rename(target)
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
        entries = self._index(repo)
        if any(e["version"] == version for e in entries):
            raise VersionExistsError(f"{repo}@{version} already exists on {self.name!r}")
        files = manifest(folder)
        if not files:
            raise ValueError(f"{folder} has no files to publish")
        base = self._repo_dir(repo)
        final = f"{base}/{version}"
        if self.fs.exists(final):
            raise VersionExistsError(f"{repo}@{version} already has files on {self.name!r}")
        tmp = f"{base}/.tmp-{uuid.uuid4().hex}"
        try:
            for rel in files:
                self.fs.makedirs(f"{tmp}/{rel}".rsplit("/", 1)[0], exist_ok=True)
                self.fs.put_file(str(folder / rel), f"{tmp}/{rel}")
            for rel, digest in files.items():
                with self.fs.open(f"{tmp}/{rel}", "rb") as f:
                    if _sha256_stream(f) != digest:
                        raise IntegrityError(f"{rel} changed while it was uploaded")
            self.fs.mv(tmp, final, recursive=True)
        except BaseException:
            if self.fs.exists(tmp):
                self.fs.rm(tmp, recursive=True)
            raise
        entries.append(
            {
                "version": version,
                "files": files,
                "published": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        )
        self._write_index(repo, entries)
        return Resolved(repo, version, self.name, None, files)

    def _write_index(self, repo: str, entries: list[dict[str, Any]]) -> None:
        base = self._repo_dir(repo)
        tmp = f"{base}/.{INDEX}.{uuid.uuid4().hex}"
        with self.fs.open(tmp, "w", encoding="utf-8") as f:
            json.dump({"versions": entries}, f, indent=2)
        self.fs.mv(tmp, f"{base}/{INDEX}")


def _split_repo(repo: str) -> tuple[str, str]:
    org, sep, name = repo.partition("/")
    if not sep or not org or not name or "/" in name:
        raise ValueError(f"expected 'org/name', got {repo!r}")
    return org, name


def _sha256_stream(f: Any) -> str:
    import hashlib

    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()
