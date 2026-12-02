"""Hugging Face host: a `Store` and `Publisher` on Hugging Face Hub repositories.

A logical name `org/name` maps to the Hub repository `org/name`; a host serves one namespace
(organization). Our versions are git tags of the repository (`v1`, `v2`, ...), and each
tagged commit contains `manifest.json` with the SHA-256 of every file of that version, as on
the filesystem host. The commit is the host revision, kept as extra information.

- `publish`: one commit with every file and the manifest (a Hub commit is atomic), removing
  files of earlier versions from the head, then the tag. If the tag already exists the
  version is frozen and publishing fails; an untagged commit left by a failed publish is
  harmless, because only tags are versions.
- `fetch`: downloads exactly the files of the manifest at the tagged commit into our cache
  (real files, not links into the Hub cache), then checks every checksum.
- Offline (`HF_HUB_OFFLINE=1`): versions and resolution use the versions already in our cache.
- A folder with a model card (`tysirai_card.yaml`) gets its `README.md` generated from the card
  at every publish; a `README.md` of the folder is ignored. The README is host metadata, not a
  file of the version, so it is not in the manifest.

The token is the one of `huggingface_hub` (login or `HF_TOKEN`), or the environment variable
named by `token_env` in the host configuration.

Built on: huggingface_hub.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi
from huggingface_hub import constants as hf_constants
from huggingface_hub.utils import (
    EntryNotFoundError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from tysirai.hosts.base import HostError, NotFoundError, Resolved, VersionExistsError
from tysirai.hosts.config import cache_dir
from tysirai.hosts.exporters.huggingface import README_NAME
from tysirai.hosts.integrity import (
    HOST_MANIFEST,
    IntegrityError,
    check_files,
    check_relative,
    manifest,
)
from tysirai.hosts.names import LATEST, check_version, version_number

MANIFEST = HOST_MANIFEST
logger = logging.getLogger(__name__)
KEEP = frozenset({".gitattributes", "README.md"})
"""Files of the repository head that publishing never removes (README.md is exported)."""
_TAG = re.compile(r"v[1-9][0-9]*")


class HuggingFaceHost:
    """A host on the Hugging Face Hub, serving the repositories of one namespace."""

    def __init__(
        self,
        name: str,
        namespace: str,
        *,
        token_env: str | None = None,
        cache: Path | None = None,
        api: Any | None = None,
        private: bool = True,
    ) -> None:
        self.name = name
        self.namespace = namespace
        token = os.environ.get(token_env) if token_env else None
        self.api = api if api is not None else HfApi(token=token)
        self.cache = cache if cache is not None else cache_dir() / "hosts" / name
        self.private = private

    def _check_repo(self, repo: str) -> None:
        org, sep, name = repo.partition("/")
        if not sep or not name or "/" in name:
            raise ValueError(f"expected 'org/name', got {repo!r}")
        if org != self.namespace:
            raise NotFoundError(f"host {self.name!r} serves {self.namespace!r}, not {org!r}")

    @staticmethod
    def _offline() -> bool:
        return bool(hf_constants.HF_HUB_OFFLINE)

    def versions(self, repo: str) -> list[str]:
        """Version tags of the repository, oldest first (cached versions when offline)."""
        self._check_repo(repo)
        if self._offline():
            base = self.cache / repo
            found = [p.name for p in base.glob("v*") if (p / MANIFEST).is_file()]
            return sorted((v for v in found if _TAG.fullmatch(v)), key=version_number)
        try:
            refs = self.api.list_repo_refs(repo)
        except RepositoryNotFoundError:
            return []
        tags = [t.name for t in refs.tags if _TAG.fullmatch(t.name)]
        return sorted(tags, key=version_number)

    def _tag_commit(self, repo: str, version: str) -> str | None:
        refs = self.api.list_repo_refs(repo)
        for tag in refs.tags:
            if tag.name == version:
                return str(tag.target_commit)
        return None

    def resolve(self, repo: str, version: str | None = None) -> Resolved:
        """Resolve `v1`, `latest` or `None` (latest) to a tagged commit and its files."""
        known = self.versions(repo)
        if not known:
            raise NotFoundError(f"{repo} is not published on host {self.name!r}")
        if version is None or version == LATEST:
            version = known[-1]
        else:
            check_version(version)
            if version not in known:
                raise NotFoundError(f"{repo}@{version} not found on {self.name!r}; has {known}")
        if self._offline():
            record = _read_manifest(self.cache / repo / version / MANIFEST, version)
            return Resolved(repo, version, self.name, record.get("revision"), record["files"])
        commit = self._tag_commit(repo, version)
        if commit is None:
            raise NotFoundError(f"{repo}@{version} not found on {self.name!r}")
        try:
            path = self.api.hf_hub_download(repo, MANIFEST, revision=commit)
        except (EntryNotFoundError, RevisionNotFoundError) as exc:
            raise IntegrityError(f"{repo}@{version} has no {MANIFEST}") from exc
        record = _read_manifest(Path(path), version)
        return Resolved(repo, version, self.name, commit, record["files"])

    def fetch(self, resolved: Resolved) -> Path:
        """Download the files of a version into our cache (once) and check their checksums."""
        self._check_repo(resolved.repo)
        for rel in resolved.files:
            check_relative(rel)
        target = self.cache / resolved.repo / resolved.version
        if target.is_dir():
            try:
                check_files(target, resolved.files)
                return target
            except IntegrityError:
                if self._offline():
                    raise
                shutil.rmtree(target)
        if self._offline():
            raise HostError(f"{resolved.repo}@{resolved.version} is not cached and HF is offline")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".tmp-{uuid.uuid4().hex}"
        try:
            self.api.snapshot_download(
                resolved.repo,
                revision=resolved.revision,
                allow_patterns=[_literal(p) for p in (*resolved.files, MANIFEST)],
                local_dir=str(tmp),
            )
            for extra in tmp.rglob("*"):  # keep only the manifest's files
                if extra.is_dir() or extra.name == MANIFEST:
                    continue
                rel = extra.relative_to(tmp).as_posix()
                if rel not in resolved.files:
                    extra.unlink()
            check_files(tmp, resolved.files)
            _write_manifest(tmp / MANIFEST, resolved.version, resolved.files, resolved.revision)
            for leftover in tmp.glob(".cache"):
                shutil.rmtree(leftover, ignore_errors=True)
            os.replace(tmp, target)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return target

    def publish(self, folder: Path, repo: str, version: str) -> Resolved:
        """Publish the files of `folder` as `repo@version` (one commit, then the tag)."""
        check_version(version)
        self._check_repo(repo)
        folder = Path(folder)
        if not folder.is_dir():
            raise NotFoundError(f"{folder} is not a folder")
        files = manifest(folder)
        readme = _readme(folder)
        if readme is not None and files.pop(README_NAME, None) is not None:
            logger.warning("%s: README.md is ignored; it is generated from the card", folder)
        if not files:
            raise ValueError(f"{folder} has no files to publish")
        if MANIFEST in files:
            raise ValueError(f"{MANIFEST} is reserved for the host; rename that file")
        for rel in files:
            check_relative(rel)
        if version in self.versions(repo):
            raise VersionExistsError(f"{repo}@{version} already exists on {self.name!r}")
        self.api.create_repo(repo, private=self.private, exist_ok=True)
        record = {
            "version": version,
            "files": files,
            "published": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        ops: list[Any] = [CommitOperationAdd(rel, str(folder / rel)) for rel in files]
        ops.append(CommitOperationAdd(MANIFEST, json.dumps(record, indent=2).encode("utf-8")))
        if readme is not None:
            ops.append(CommitOperationAdd(README_NAME, readme.encode("utf-8")))
        try:
            head = set(self.api.list_repo_files(repo))
        except RevisionNotFoundError:
            head = set()
        ops += [
            CommitOperationDelete(path) for path in sorted(head - set(files) - KEEP - {MANIFEST})
        ]
        info = self.api.create_commit(repo, ops, commit_message=f"Publish {version}")
        commit = str(info.oid)
        try:
            self.api.create_tag(repo, tag=version, revision=commit)
        except HfHubHTTPError as exc:
            if version in self.versions(repo):
                raise VersionExistsError(
                    f"{repo}@{version} was published concurrently on {self.name!r}"
                ) from exc
            raise
        return Resolved(repo, version, self.name, commit, files)


def _readme(folder: Path) -> str | None:
    """The README generated from the model card of `folder`, or `None` without a card."""
    from tysirai.hosts.exporters.huggingface import export_readme
    from tysirai.models.cards import CARD_NAME, ModelCard

    if not (folder / CARD_NAME).is_file():
        return None
    return export_readme(ModelCard.load(folder))


def _literal(path: str) -> str:
    """An `fnmatch` pattern that matches `path` literally: `[`, `]`, `*` and `?` escaped."""
    return re.sub(r"([\[\]*?])", r"[\1]", path)


def _read_manifest(path: Path, version: str) -> dict[str, Any]:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IntegrityError(f"{MANIFEST} of {version} cannot be read: {exc}") from None
    files = record.get("files") if isinstance(record, dict) else None
    if not isinstance(files, dict) or record.get("version") != version:
        raise IntegrityError(f"invalid {MANIFEST} for {version}")
    return record


def _write_manifest(path: Path, version: str, files: dict[str, str], revision: str | None) -> None:
    record = {"version": version, "files": files, "revision": revision}
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")
