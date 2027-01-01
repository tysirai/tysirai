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
- A version named by its tag (`v1`) that is in our cache is resolved from there, without a
  request: a published version does not change. The latest version always asks the Hub.
- Offline (`HF_HUB_OFFLINE=1`): versions and resolution use the versions already in our cache.
- A folder with a model card (`tysirai_card.yaml`) gets its `README.md` generated from the card
  at every publish; a `README.md` of the folder is ignored. The README is host metadata, not a
  file of the version, so it is not in the manifest.

The token is the one of `huggingface_hub` (login or `HF_TOKEN`), or the environment variable
named by `token_env` in the host configuration.

Built on: huggingface_hub.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable, Collection, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeVar

import yaml
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, get_token
from huggingface_hub import constants as hf_constants
from huggingface_hub.utils import (
    EntryNotFoundError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from tysirai.core.schema import load_yaml
from tysirai.files import replace
from tysirai.hosts.base import HostError, NotFoundError, Resolved, VersionExistsError
from tysirai.hosts.config import cache_dir
from tysirai.hosts.exporters.huggingface import README_NAME, export_readme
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
from tysirai.hosts.pinned import offline_note
from tysirai.models.cards import (
    CARD_NAME,
    NOT_MODEL_FILES,
    CardError,
    ModelCard,
    check_card,
)

T = TypeVar("T")

MANIFEST = HOST_MANIFEST
logger = logging.getLogger(__name__)
GITATTRIBUTES = ".gitattributes"
KEEP = frozenset({GITATTRIBUTES, "README.md"})
"""Files of the repository head that publishing never removes (README.md is exported)."""
_TAG = re.compile(r"v[1-9][0-9]*")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_LISTINGS = threading.Semaphore(8)
"""The listings that run at once: one that never ends keeps its thread, and its place for
`_GIVEN_UP` seconds."""
_GIVEN_UP = 300.0  # seconds until a listing that never ends gives its place back
_RETRY_WAIT = 1.0  # seconds before the second lookup of a repository reported missing
# the base error of the HTTP library of huggingface_hub (httpx, or httpx2 in 2.x): its
# transport errors (connection, timeout) are not an OSError, unlike the HTTP errors of the Hub
_MAX_LISTED = 2000  # models of a namespace read for the close names of a miss
_MAX_CHECKED = 10  # close names whose versions are read, for at most 3 suggestions
_HTTP_ERROR: type[Exception] = next(
    (
        c
        for c in HfHubHTTPError.__mro__
        if c.__name__ == "HTTPError" and c.__module__ != "requests.exceptions"
    ),
    OSError,
)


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
        repo_type: str = "model",
    ) -> None:
        self.name = name
        self.namespace = namespace
        token = os.environ.get(token_env) if token_env else None
        self.api = api if api is not None else HfApi(token=token)
        self.cache = cache if cache is not None else cache_dir() / "hosts" / name
        self.private = private
        self._type: dict[str, Any] = {} if repo_type == "model" else {"repo_type": repo_type}
        """For the reads of dataset repositories (the literature tables); `publish` makes models."""
        self._models: list[str] | None = None  # the public models of the namespace, on a miss
        self._models_lock = threading.Lock()

    def serves(self, org: str) -> bool:
        """Whether the names of `org` belong to this host."""
        return org.casefold() == self.namespace.casefold()  # the Hub takes any case

    def _check_repo(self, repo: str) -> None:
        org, sep, name = repo.partition("/")
        if not sep or not name or "/" in name:
            raise ValueError(f"expected 'org/name', got {repo!r}")
        if org != self.namespace:
            miss = NotFoundError(f"host {self.name!r} serves {self.namespace!r}, not {org!r}")
            miss.note = (
                f"; {self.name!r} serves only the TysirAI models of {self.namespace!r}, and a "
                f"model of another library has no versions: write {repo} or {repo}@<full commit>"
            )
            raise miss

    @staticmethod
    def _offline() -> bool:
        return bool(hf_constants.HF_HUB_OFFLINE)

    @staticmethod
    @contextmanager
    def _reached(repo: str) -> Iterator[None]:
        """A failure to reach the Hub (connection, timeout) or a busy Hub (HTTP 429 or 5xx) as a
        `HostError`; its other HTTP errors (`HfHubHTTPError`, an `OSError`) pass unchanged."""
        try:
            yield
        # a download reports a Hub that failed as a file missing from its own cache
        except (_HTTP_ERROR, TimeoutError, LocalEntryNotFoundError) as exc:
            if isinstance(exc, HfHubHTTPError):
                status = getattr(getattr(exc, "response", None), "status_code", 0)
                if status == 429 or status >= 500:
                    raise HostError(
                        f"{repo}: the Hugging Face Hub is busy or failing (HTTP {status}); "
                        "try again later"
                    ) from exc
                raise
            raise HostError(
                f"{repo}: the Hugging Face Hub cannot be reached; "
                "set HF_HUB_OFFLINE=1 to use the cached versions"
            ) from exc

    def versions(self, repo: str) -> list[str]:
        """Version tags of the repository, oldest first (cached versions when offline)."""
        self._check_repo(repo)
        repo = self._cached_case(repo)
        return (
            self._cached(repo) if self._offline() else sorted(self._tags(repo), key=version_number)
        )

    def _cached(self, repo: str) -> list[str]:
        """The versions of the repository in our cache, oldest first."""
        found = [p.name for p in (self.cache / repo).glob("v*") if (p / MANIFEST).is_file()]
        return sorted((v for v in found if _TAG.fullmatch(v)), key=version_number)

    def _cached_hint(self, repo: str) -> str:
        """For an error of the latest version: the newest one that needs no answer of the Hub."""
        for version in reversed(self._cached(repo)):
            try:
                files = self._pinned(repo, version).files
            except IntegrityError:  # a damaged record needs the Hub
                continue
            if all((self.cache / repo / version / rel).is_file() for rel in files):
                return f"; {repo}@{version} is in the cache and loads without the Hub"
        return ""

    def _tags(self, repo: str) -> dict[str, str]:
        """The version tags of the repository and their commits, in one call of the API (its
        requests are rate limited per address)."""
        for attempt in range(2):
            try:
                with self._reached(repo):
                    refs = _within_limit(lambda: self.api.list_repo_refs(repo, **self._type))
                break
            except RepositoryNotFoundError:
                # the Hub also answers a refused request this way (no token, rate limit), and a
                # second request has passed where the first did not: ask once more
                if attempt:
                    return {}
                time.sleep(_RETRY_WAIT)
        return {t.name: str(t.target_commit) for t in refs.tags if _TAG.fullmatch(t.name)}

    def _refused(self) -> str:
        """A hint for a miss without a token: the Hub may have refused the request."""
        if getattr(self.api, "token", None) or get_token():
            return ""
        return (
            "; no Hugging Face token is set, and the Hub can answer a refused request like a "
            "missing repository: retry, or set HF_TOKEN"
        )

    def _cached_case(self, repo: str) -> str:
        """`repo` in the case of the one cached folder whose name differs from it only in case.

        The Hub matches names in any case; without this, `tysirai/crnn-str` would be cached
        apart from `tysirai/CRNN-STR`."""
        # shortcut: the first spelling cached is kept, not the Hub's; ask model_info for the
        # canonical id if a run record ever needs it (one more request per load)
        org, _, name = repo.partition("/")
        try:
            names = [p.name for p in (self.cache / org).iterdir() if p.is_dir()]
        except OSError:  # no cache yet, or one that cannot be read: a miss
            return repo
        if name in names:
            return repo
        same = sorted(n for n in names if n.casefold() == name.casefold())
        return f"{org}/{same[0]}" if same else repo

    def _close_names(self, repo: str) -> str:
        """`; did you mean ...` with the published models close to `repo`, or nothing.

        Called only when `repo` is not found; reads the models of the namespace once."""
        if self._offline() or self._type:  # the names are those of models
            return ""
        try:
            with self._models_lock, self._reached(repo):
                if self._models is None:  # public only: an error text may reach a client
                    found = _within_limit(
                        lambda: list(self.api.list_models(author=self.namespace, limit=_MAX_LISTED))
                    )
                    self._models = [str(m.id) for m in found if not getattr(m, "private", False)]
                models = self._models
            # without the organization, which all of them share and which raises every ratio
            by_fold = {m.rpartition("/")[2].casefold(): m for m in models}
            short = repo.rpartition("/")[2].casefold()
            close = difflib.get_close_matches(short, list(by_fold), n=_MAX_CHECKED)
            published: list[str] = []
            for name in (by_fold[c] for c in close):  # at most _MAX_CHECKED version lookups
                if len(published) < 3 and self.versions(name):
                    published.append(name)
        except Exception:  # an optional hint never replaces the error of a missing model
            return ""
        return f"; did you mean {', '.join(published)}?" if published else ""

    def resolve(self, repo: str, version: str | None = None) -> Resolved:
        """Resolve `v1`, `latest` or `None` (latest) to a tagged commit and its files."""
        self._check_repo(repo)
        repo = self._cached_case(repo)
        latest = version is None or version == LATEST
        if not latest and not self._offline() and version in self._cached(repo):
            try:
                return self._pinned(repo, version)
            except IntegrityError:  # a damaged record gives way to the one of the Hub
                pass
        try:
            tags = {} if self._offline() else self._tags(repo)
        except HostError as exc:
            raise HostError(f"{exc}{self._cached_hint(repo) if latest else ''}") from exc
        known = self.versions(repo) if self._offline() else sorted(tags, key=version_number)
        if not known:
            miss = NotFoundError(
                f"{repo} is not published on host {self.name!r}{self._close_names(repo)}"
            )
            miss.note = (
                offline_note() if self._offline() else self._refused() + self._cached_hint(repo)
            )
            raise miss
        if version is None or version == LATEST:
            version = known[-1]
        else:
            check_version(version)
            if version not in known:
                raise NotFoundError(f"{repo}@{version} not found on {self.name!r}; has {known}")
        if self._offline():
            return self._from_cache(repo, version)
        commit = tags[version]
        try:
            with self._reached(repo):
                path = self.api.hf_hub_download(repo, MANIFEST, revision=commit, **self._type)
        except (EntryNotFoundError, RevisionNotFoundError) as exc:
            raise IntegrityError(f"{repo}@{version} has no {MANIFEST}") from exc
        record = _read_manifest(Path(path), version)
        return Resolved(repo, version, self.name, commit, record["files"])

    def _from_cache(self, repo: str, version: str) -> Resolved:
        record = _read_manifest(self.cache / repo / version / MANIFEST, version)
        return Resolved(repo, version, self.name, record.get("revision"), record["files"])

    def _pinned(self, repo: str, version: str) -> Resolved:
        """A cached version whose record can replace the one of the Hub: with the commit, for the
        repair of a file, and a SHA-256 for every file."""
        found = self._from_cache(repo, version)
        for rel, digest in found.files.items():
            check_relative(rel)
            if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
                raise IntegrityError(f"{repo}@{version}: the cached record has no SHA-256 of {rel}")
        if not isinstance(found.revision, str) or not found.revision or not found.files:
            raise IntegrityError(f"{repo}@{version}: the cached record is not complete")
        return found

    def fetch(self, resolved: Resolved, files: Collection[str] | None = None) -> Path:
        """Download the files of a version, or only `files`, into our cache (once) and check
        their checksums."""
        self._check_repo(resolved.repo)
        for rel in resolved.files:
            check_relative(rel)
        target = self.cache / resolved.repo / resolved.version
        wanted = chosen(resolved.files, files)
        if target.is_dir():
            try:
                absent = absent_files(target, wanted)
            except IntegrityError:
                if self._offline():
                    raise
                remove_damaged(target, wanted)  # fetched again
                absent = absent_files(target, wanted)
            if not absent:
                self._keep_record(target, resolved)
                return target
            if self._offline():
                raise IntegrityError(
                    f"{resolved.repo}@{resolved.version}: {min(absent)} is missing in the "
                    "cache and HF is offline"
                )
            wanted = absent
        if self._offline():
            raise HostError(f"{resolved.repo}@{resolved.version} is not cached and HF is offline")
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f".tmp-{uuid.uuid4().hex}"
        try:
            with self._reached(resolved.repo):
                self.api.snapshot_download(
                    resolved.repo,
                    revision=resolved.revision,
                    allow_patterns=[_literal(p) for p in (*wanted, MANIFEST)],
                    local_dir=str(tmp),
                    **self._type,
                )
            for extra in tmp.rglob("*"):  # keep only the manifest's files
                if extra.is_dir() or extra.name == MANIFEST:
                    continue
                rel = extra.relative_to(tmp).as_posix()
                if rel not in wanted:
                    extra.unlink()
            check_files(tmp, wanted)
            _write_manifest(tmp / MANIFEST, resolved.version, resolved.files, resolved.revision)
            for leftover in tmp.glob(".cache"):
                shutil.rmtree(leftover, ignore_errors=True)
            commit_folder(tmp, target, wanted)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        self._keep_record(target, resolved)
        return target

    def _keep_record(self, target: Path, resolved: Resolved) -> None:
        """Write the record of a cached version again when it is missing or damaged: without it, the
        version cannot be used offline."""
        if self._offline():  # the version was resolved from the record
            return
        try:
            self._pinned(resolved.repo, resolved.version)
        except IntegrityError:
            tmp = target / f".{MANIFEST}.{uuid.uuid4().hex}.tmp"
            try:
                _write_manifest(tmp, resolved.version, resolved.files, resolved.revision)
                replace(tmp, target / MANIFEST)
            finally:
                tmp.unlink(missing_ok=True)

    def read_file(self, resolved: Resolved, rel: str) -> bytes:
        """One file of a version: from the cached version if there is one, else downloaded
        alone at the tagged commit; checked against its checksum."""
        self._check_repo(resolved.repo)
        check_relative(rel)
        cached = self.cache / resolved.repo / resolved.version / rel
        if cached.is_file():
            try:
                return check_bytes(rel, cached.read_bytes(), resolved.files)
            except IntegrityError:
                if self._offline():
                    raise  # online, a damaged cache entry gives way to the file of the host
        if self._offline():
            raise HostError(f"{resolved.repo}@{resolved.version} is not cached and HF is offline")
        if rel not in resolved.files:  # before a download of a file that is not ours
            raise IntegrityError(f"{rel} is not a file of the version")
        with self._reached(resolved.repo):
            path = self.api.hf_hub_download(
                resolved.repo, rel, revision=resolved.revision, **self._type
            )
        return check_bytes(rel, Path(path).read_bytes(), resolved.files)

    def read_note(self, repo: str, rel: str) -> bytes | None:
        """A file beside the latest version that no manifest lists, such as the training record;
        None when the repository has none, or offline."""
        self._check_repo(repo)
        check_relative(rel)
        if self._offline():
            return None
        with self._reached(repo):
            try:
                path = self.api.hf_hub_download(repo, rel, revision="main", **self._type)
            except LocalEntryNotFoundError:  # no connection, not an absent file
                raise
            except EntryNotFoundError:
                return None
        return Path(path).read_bytes()

    def publish(self, folder: Path, repo: str, version: str) -> Resolved:
        """Publish the files of `folder` as `repo@version` (one commit, then the tag)."""
        check_version(version)
        self._check_repo(repo)
        if self._type:
            raise ValueError("a dataset repository is only read, not published to")
        folder = Path(folder)
        if not folder.is_dir():
            raise NotFoundError(f"{folder} is not a folder")
        files = manifest(folder)
        refuse_draft(files)
        # The Hub adds LFS lines to its .gitattributes for large files after the commit, so a
        # hashed copy would not match: the file belongs to the host and is not published.
        if files.pop(GITATTRIBUTES, None) is not None:
            logger.info("%s: .gitattributes is left to the host", folder)
        card = _card(folder, files, repo, version)
        readme = export_readme(card[1]) if card is not None else None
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
        ops: list[Any] = [
            CommitOperationAdd(rel, card[0] if card and rel == CARD_NAME else str(folder / rel))
            for rel in files
        ]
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


def _card(
    folder: Path, files: dict[str, str], repo: str, version: str
) -> tuple[bytes, ModelCard] | None:
    """The model card of `folder` (its bytes and its content), or `None` without a card.

    The card is read once: its bytes must match the hashed manifest, are parsed for the README,
    and are the bytes uploaded. The card must describe `repo@version` and list exactly the
    files of the folder with their SHA-256, and pass `check_card` (task and interface against
    the graph; only registered node types and plain `torch.nn` classes, as for loading).
    """
    if CARD_NAME not in files:
        return None
    data = (folder / CARD_NAME).read_bytes()
    if hashlib.sha256(data).hexdigest() != files[CARD_NAME]:
        raise IntegrityError(f"{CARD_NAME} changed while it was published")
    try:
        content = load_yaml(data.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise CardError([f"cannot read the card: {exc}"], str(folder / CARD_NAME)) from None
    card = ModelCard.parse(content, source=str(folder / CARD_NAME))
    if (card.name, card.version) != (repo, version):
        raise ValueError(f"{CARD_NAME} describes {card.name}@{card.version}, not {repo}@{version}")
    model_files = {k: v for k, v in files.items() if k not in NOT_MODEL_FILES}
    if card.all_files() != model_files:
        changed = sorted(set(card.all_files().items()) ^ set(model_files.items()))
        raise CardError(
            [f"files: the card does not match the folder for {sorted({k for k, _ in changed})}"],
            str(folder / CARD_NAME),
        )
    checked = check_card(folder)  # task, interface and record against the graph, trust rule
    # a card without a record (model-card/2) is checked with the record derived from its graph;
    # a card with a record must carry the record that was checked
    if card.taxonomy is None:
        checked = checked.model_copy(update={"taxonomy": None})
    if checked != card:
        raise IntegrityError(f"{CARD_NAME} changed while it was published")
    return data, card


def _within_limit(call: Callable[[], T]) -> T:
    """The result of `call`, or a `TimeoutError` after `HF_HUB_ETAG_TIMEOUT` seconds (10): the
    listings of `HfApi` take no timeout, and its HTTP client has none."""
    done: Future[T] = Future()
    end = time.monotonic() + hf_constants.HF_HUB_ETAG_TIMEOUT
    if not _LISTINGS.acquire(timeout=hf_constants.HF_HUB_ETAG_TIMEOUT):
        raise TimeoutError("earlier requests still wait for an answer of the Hub")

    places, held = _LISTINGS, threading.Lock()

    def leave() -> None:  # once: when the request ends, or some time after nobody waits for it
        if held.acquire(blocking=False):
            places.release()

    def run() -> None:
        try:
            done.set_result(call())
        except BaseException as exc:
            done.set_exception(exc)
        finally:
            leave()

    # a daemon: a request that never ends must not keep the program from ending
    threading.Thread(target=run, daemon=True).start()
    try:
        return done.result(max(0.0, end - time.monotonic()))
    except TimeoutError:
        timer = threading.Timer(_GIVEN_UP, leave)
        timer.daemon = True
        timer.start()
        raise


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
    path.write_text(json.dumps(record, indent=2), encoding="utf-8", newline="\n")
