"""Hugging Face host backend, on an in-memory fake of the Hub API (and optionally the real Hub)."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import threading
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from huggingface_hub import CommitOperationAdd, CommitOperationDelete
from huggingface_hub.utils import (
    EntryNotFoundError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
)

from tysirai.hosts import (
    FileReader,
    HostConfig,
    HostError,
    IntegrityError,
    NotFoundError,
    Publisher,
    Resolved,
    Store,
    UserConfig,
    VersionExistsError,
)
from tysirai.hosts.huggingface import _HTTP_ERROR, HuggingFaceHost
from tysirai.hosts.resolver import open_hosts, resolve


def _err(cls: type[Exception], message: str, status: int = 404) -> Exception:
    """A huggingface_hub error without its version-specific constructor (no HTTP response)."""
    exc = cls.__new__(cls)
    Exception.__init__(exc, message)
    return exc


@dataclass
class _Tag:
    name: str
    target_commit: str


@dataclass
class _Refs:
    tags: list[_Tag]


@dataclass
class _Model:
    id: str
    private: bool = False


@dataclass
class _CommitInfo:
    oid: str


@dataclass
class FakeHub:
    """Repositories as commits (path -> bytes) and tags, enough for the host backend."""

    repos: dict[str, list[tuple[str, dict[str, bytes]]]] = field(default_factory=dict)
    tags: dict[str, dict[str, str]] = field(default_factory=dict)
    downloads: int = 0
    listings: int = 0
    private: set[str] = field(default_factory=set)
    ref_calls: int = 0

    def _need(self, repo: str) -> None:
        if repo not in self.repos:
            raise _err(RepositoryNotFoundError, f"{repo} not found")

    def _tree(self, repo: str, revision: str | None) -> dict[str, bytes]:
        self._need(repo)
        commits = self.repos[repo]
        if revision is None:
            return commits[-1][1] if commits else {}
        for oid, tree in commits:
            if oid == revision:
                return tree
        raise _err(RepositoryNotFoundError, f"revision {revision}")

    def create_repo(self, repo: str, private: bool = True, exist_ok: bool = False) -> str:
        self.repos.setdefault(repo, [])
        self.tags.setdefault(repo, {})
        return f"https://huggingface.co/{repo}"

    def list_repo_refs(self, repo: str) -> _Refs:
        self.ref_calls += 1
        self._need(repo)
        return _Refs([_Tag(n, c) for n, c in self.tags[repo].items()])

    def list_models(self, author: str, limit: int) -> list[Any]:
        self.listings += 1
        found = [_Model(r, r in self.private) for r in self.repos if r.startswith(f"{author}/")]
        return found[:limit]

    def list_repo_files(self, repo: str) -> list[str]:
        return sorted(self._tree(repo, None))

    def create_commit(self, repo: str, ops: list[Any], commit_message: str) -> _CommitInfo:
        tree = dict(self._tree(repo, None))
        for op in ops:
            if isinstance(op, CommitOperationAdd):
                src = op.path_or_fileobj
                tree[op.path_in_repo] = (
                    src if isinstance(src, bytes) else Path(str(src)).read_bytes()
                )
            elif isinstance(op, CommitOperationDelete):
                tree.pop(op.path_in_repo, None)
        oid = uuid.uuid4().hex
        self.repos[repo].append((oid, tree))
        return _CommitInfo(oid)

    def create_tag(self, repo: str, tag: str, revision: str) -> None:
        if tag in self.tags[repo]:
            raise _err(HfHubHTTPError, f"tag {tag} exists", 409)
        self.tags[repo][tag] = revision

    def hf_hub_download(self, repo: str, filename: str, revision: str) -> str:
        data = self._tree(repo, revision)[filename]
        path = Path(os.environ["FAKE_HUB_DIR"]) / uuid.uuid4().hex
        path.write_bytes(data)
        return str(path)

    def snapshot_download(
        self, repo: str, revision: str, allow_patterns: list[str], local_dir: str
    ) -> str:
        self.downloads += 1
        for rel, data in self._tree(repo, revision).items():
            if any(fnmatch.fnmatchcase(rel, p) for p in allow_patterns):  # as the Hub does
                dest = Path(local_dir) / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
        (Path(local_dir) / ".cache").mkdir(exist_ok=True)
        return local_dir


def make_folder(path: Path, text: str = "weights") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text('{"a": 1}', encoding="utf-8")
    (path / "sub").mkdir(exist_ok=True)
    (path / "sub" / "model.bin").write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    (tmp_path / "dl").mkdir()
    monkeypatch.setenv("FAKE_HUB_DIR", str(tmp_path / "dl"))
    return FakeHub()


@pytest.fixture
def host(hub: FakeHub, tmp_path: Path) -> HuggingFaceHost:
    return HuggingFaceHost("hf", "tysirai", cache=tmp_path / "cache", api=hub)


def test_is_a_store_and_publisher(host: HuggingFaceHost) -> None:
    assert isinstance(host, Store) and isinstance(host, Publisher)


def test_publish_resolve_fetch(host: HuggingFaceHost, hub: FakeHub, tmp_path: Path) -> None:
    published = host.publish(make_folder(tmp_path / "a"), "tysirai/toy", "v1")
    assert published.revision and set(published.files) == {"config.json", "sub/model.bin"}
    host.publish(make_folder(tmp_path / "b", "other"), "tysirai/toy", "v2")
    assert host.versions("tysirai/toy") == ["v1", "v2"]
    calls = hub.ref_calls
    v1 = host.resolve("tysirai/toy", "v1")
    assert hub.ref_calls == calls + 1  # one call of the rate-limited refs API per resolve
    assert v1.files == published.files and v1.revision == published.revision
    assert host.resolve("tysirai/toy").version == "v2"
    folder = host.fetch(v1)
    assert (folder / "sub" / "model.bin").read_text(encoding="utf-8") == "weights"
    assert not (folder / ".cache").exists()
    host.fetch(v1)
    assert hub.downloads == 1  # the second fetch uses the cache


def test_head_keeps_only_the_latest_version_files(
    host: HuggingFaceHost, hub: FakeHub, tmp_path: Path
) -> None:
    host.publish(make_folder(tmp_path / "a"), "tysirai/toy", "v1")
    other = tmp_path / "b"
    other.mkdir()
    (other / "weights.safetensors").write_bytes(b"\x00")
    host.publish(other, "tysirai/toy", "v2")
    assert hub.list_repo_files("tysirai/toy") == ["manifest.json", "weights.safetensors"]
    old = host.fetch(host.resolve("tysirai/toy", "v1"))  # v1 is still reachable by its tag
    assert (old / "config.json").is_file()


def test_gitattributes_is_left_to_the_host(
    host: HuggingFaceHost, hub: FakeHub, tmp_path: Path
) -> None:
    folder = make_folder(tmp_path / "a")
    (folder / ".gitattributes").write_text("* text=auto\n", encoding="utf-8")
    published = host.publish(folder, "tysirai/toy", "v1")
    assert ".gitattributes" not in published.files
    assert ".gitattributes" not in hub.list_repo_files("tysirai/toy")


def test_versions_are_frozen(host: HuggingFaceHost, tmp_path: Path) -> None:
    host.publish(make_folder(tmp_path / "a"), "tysirai/toy", "v1")
    with pytest.raises(VersionExistsError):
        host.publish(make_folder(tmp_path / "a"), "tysirai/toy", "v1")


def test_concurrent_tag_is_reported(
    host: HuggingFaceHost, hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = hub.create_tag

    def race(repo: str, tag: str, revision: str) -> None:
        real(repo, tag, "someone-else")  # another publisher tags first
        real(repo, tag, revision)

    monkeypatch.setattr(hub, "create_tag", race)
    with pytest.raises(VersionExistsError, match="concurrently"):
        host.publish(make_folder(tmp_path / "a"), "tysirai/toy", "v1")


def test_not_found_and_namespace(host: HuggingFaceHost, tmp_path: Path) -> None:
    assert host.versions("tysirai/none") == []
    with pytest.raises(NotFoundError):
        host.resolve("tysirai/none")
    with pytest.raises(NotFoundError, match="serves 'tysirai'"):
        host.resolve("other/toy")
    with pytest.raises(NotFoundError, match=r"hosts \['hf'\]; 'hf' serves only .*@<full commit>"):
        resolve("microsoft/resnet-18", None, [host])  # the reason survives the resolver (#625)
    host.publish(make_folder(tmp_path / "a"), "tysirai/toy", "v1")
    with pytest.raises(NotFoundError, match=r"has \['v1'\]"):
        host.resolve("tysirai/toy", "v9")


def test_tampered_download_is_rejected(host: HuggingFaceHost, hub: FakeHub, tmp_path: Path) -> None:
    host.publish(make_folder(tmp_path / "a"), "tysirai/toy", "v1")
    resolved = host.resolve("tysirai/toy", "v1")
    _oid, tree = hub.repos["tysirai/toy"][-1]
    tree["config.json"] = b"tampered"
    with pytest.raises(IntegrityError):
        host.fetch(resolved)
    assert not any((tmp_path / "cache").rglob(".tmp-*"))


def test_unsafe_manifest_paths_are_rejected(host: HuggingFaceHost) -> None:
    evil = Resolved("tysirai/toy", "v1", "hf", "abc", {"../escape": "0" * 64})
    with pytest.raises(IntegrityError, match="invalid file path"):
        host.fetch(evil)


def test_offline_uses_the_cache(
    host: HuggingFaceHost, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tysirai.hosts.huggingface as hfmod

    host.publish(make_folder(tmp_path / "a"), "tysirai/toy", "v1")
    folder = host.fetch(host.resolve("tysirai/toy", "v1"))
    monkeypatch.setattr(hfmod.hf_constants, "HF_HUB_OFFLINE", True)
    assert host.versions("tysirai/toy") == ["v1"]
    resolved = host.resolve("tysirai/toy")
    assert resolved.version == "v1" and resolved.revision
    assert host.fetch(resolved) == folder


def test_only_the_wanted_files_are_downloaded_and_others_added_later(
    host: HuggingFaceHost, hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tysirai.hosts.huggingface as hfmod

    host.publish(make_folder(tmp_path / "a"), "tysirai/toy", "v1")
    resolved = host.resolve("tysirai/toy", "v1")
    folder = host.fetch(resolved, ["config.json"])
    assert not (folder / "sub").exists()
    monkeypatch.setattr(hfmod.hf_constants, "HF_HUB_OFFLINE", True)
    assert host.resolve("tysirai/toy").files == resolved.files
    assert host.fetch(resolved, ["config.json"]) == folder
    with pytest.raises(IntegrityError, match=r"sub/model.bin is missing in the cache"):
        host.fetch(resolved)
    assert (folder / "config.json").is_file()  # the failed fetch leaves the cache as it was
    monkeypatch.setattr(hfmod.hf_constants, "HF_HUB_OFFLINE", False)
    kept, downloads = (folder / "config.json").stat().st_ino, hub.downloads
    assert host.fetch(resolved) == folder and hub.downloads == downloads + 1
    assert (folder / "sub/model.bin").read_text(encoding="utf-8") == "weights"
    assert (folder / "config.json").stat().st_ino == kept  # not downloaded again
    (folder / "config.json").write_text("damaged", encoding="utf-8")
    host.fetch(resolved, ["config.json"])
    assert (folder / "config.json").read_text(encoding="utf-8") == '{"a": 1}'
    with pytest.raises(IntegrityError, match="no files of the version"):
        host.fetch(resolved, ["other.bin"])


def _broken(author: str, limit: int) -> list[Any]:
    raise ValueError("the listing cannot be parsed")


def test_a_misspelled_model_gets_close_names(
    host: HuggingFaceHost, hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tysirai.hosts.huggingface as hfmod

    host.publish(make_folder(tmp_path / "a"), "tysirai/CRNN-STR", "v1")
    assert host.resolve("tysirai/CRNN-STR").version == "v1"
    assert hub.listings == 0  # no listing on the way of a model that exists
    for wrong in ("tysirai/CRNN-SRT", "tysirai/crnn-sr"):
        with pytest.raises(NotFoundError, match=r"did you mean tysirai/CRNN-STR\?"):
            host.resolve(wrong)
    assert hub.listings == 1  # the models of the namespace are read once
    with pytest.raises(NotFoundError) as caught:
        host.resolve("tysirai/zzzzzz")
    assert "did you mean" not in str(caught.value)
    host.publish(make_folder(tmp_path / "b"), "tysirai/Virchow", "v1")
    fresh = HuggingFaceHost("hf", "tysirai", cache=tmp_path / "far", api=hub)
    with pytest.raises(NotFoundError) as caught:  # the organization does not count as close
        fresh.resolve("tysirai/NoSuchModel")
    assert "did you mean" not in str(caught.value)
    hub.private.add("tysirai/CRNN-STR")  # a private model is never named in an error
    hub.create_repo("tysirai/CRNN-ST")  # nor a repository without a version
    fresh = HuggingFaceHost("hf", "tysirai", cache=tmp_path / "fresh", api=hub)
    with pytest.raises(NotFoundError) as caught:
        fresh.resolve("tysirai/CRNN-SRT")
    assert "did you mean" not in str(caught.value)
    hub.private.clear()
    for n in ("A", "B", "C"):  # closer names without a version do not take the places
        hub.create_repo(f"tysirai/CRNN-SR{n}")
    again = HuggingFaceHost("hf", "tysirai", cache=tmp_path / "again", api=hub)
    with pytest.raises(NotFoundError, match="did you mean tysirai/CRNN-STR"):
        again.resolve("tysirai/CRNN-SRT")
    hub.list_models = _broken  # type: ignore[method-assign]
    broken = HuggingFaceHost("hf", "tysirai", cache=tmp_path / "broken", api=hub)
    with pytest.raises(NotFoundError, match="not published"):
        broken.resolve("tysirai/CRNN-SRT")  # a failed listing leaves the error as it was
    hub.listings = 1
    with pytest.raises(NotFoundError, match=r"hosts \['hf'\]; did you mean tysirai/CRNN-STR\?"):
        resolve("tysirai/CRNN-SRT", None, [host])  # the hint survives the resolver
    assert hub.listings == 1
    monkeypatch.setattr(hfmod.hf_constants, "HF_HUB_OFFLINE", True)
    offline = HuggingFaceHost("hf", "tysirai", cache=tmp_path / "other", api=hub)
    with pytest.raises(NotFoundError) as caught:
        offline.resolve("tysirai/CRNN-SRT")
    assert "did you mean" not in str(caught.value) and hub.listings == 1
    # why nothing is found: in the error of the host (an `hf://` address) and of the resolver
    assert str(caught.value).count("HF_HUB_OFFLINE=1 is set") == 1
    with pytest.raises(NotFoundError) as caught:
        resolve("tysirai/CRNN-SRT", None, [offline])
    assert str(caught.value).count("HF_HUB_OFFLINE=1 is set") == 1


def test_a_name_in_another_case_uses_the_cached_folder(
    host: HuggingFaceHost, hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tysirai.hosts.huggingface as hfmod

    host.publish(make_folder(tmp_path / "a"), "tysirai/CRNN-STR", "v1")
    folder = host.fetch(host.resolve("tysirai/CRNN-STR"))
    # the fake Hub knows only the published case; the cached folder gives it
    resolved = host.resolve("tysirai/crnn-str")
    assert resolved.repo == "tysirai/CRNN-STR"
    assert host.fetch(resolved) == folder and hub.downloads == 1
    monkeypatch.setattr(hfmod.hf_constants, "HF_HUB_OFFLINE", True)
    assert host.versions("tysirai/crnn-str") == ["v1"]  # offline too


def test_backend_is_registered() -> None:
    config = UserConfig(hosts=[HostConfig(name="hf", kind="huggingface", namespace="tysirai")])
    (store,) = open_hosts(config)
    assert isinstance(store, HuggingFaceHost) and store.namespace == "tysirai"


@pytest.mark.network
@pytest.mark.skipif(os.environ.get("TYSIRAI_HF_TEST") != "1", reason="set TYSIRAI_HF_TEST=1")
def test_round_trip_on_the_hub(tmp_path: Path) -> None:
    host = HuggingFaceHost("hf", "tysirai", cache=tmp_path / "cache")
    repo = "tysirai/test-store"
    version = f"v{len(host.versions(repo)) + 1}"
    src = make_folder(tmp_path / "src", hashlib.sha256(uuid.uuid4().bytes).hexdigest())
    published = host.publish(src, repo, version)
    resolved = host.resolve(repo, version)
    assert resolved.files == published.files and resolved.revision == published.revision
    folder = host.fetch(resolved)
    assert (folder / "sub" / "model.bin").read_text(encoding="utf-8") == (
        src / "sub" / "model.bin"
    ).read_text(encoding="utf-8")
    with pytest.raises(VersionExistsError):
        host.publish(src, repo, version)


def test_file_names_with_wildcards(host: HuggingFaceHost, tmp_path: Path) -> None:
    src = tmp_path / "src"
    src.mkdir()
    (src / "weights[1].bin").write_bytes(b"\x01")
    (src / "weights1.bin").write_bytes(b"\x02")  # would match the unescaped pattern
    host.publish(src, "tysirai/toy", "v1")
    folder = host.fetch(host.resolve("tysirai/toy", "v1"))
    assert (folder / "weights[1].bin").read_bytes() == b"\x01"


def test_read_one_file_without_the_others(
    host: HuggingFaceHost, hub: FakeHub, tmp_path: Path
) -> None:
    assert isinstance(host, FileReader)
    v1 = host.publish(make_folder(tmp_path / "a"), "tysirai/toy", "v1")
    assert host.read_file(v1, "config.json") == b'{"a": 1}'
    assert hub.downloads == 0  # one file, not a snapshot
    with pytest.raises(IntegrityError, match="not a file of the version"):
        host.read_file(v1, "README.md")
    damaged = Resolved(v1.repo, v1.version, v1.host, v1.revision, {**v1.files, "config.json": "0"})
    with pytest.raises(IntegrityError, match="SHA-256"):
        host.read_file(damaged, "config.json")


def test_a_damaged_cached_file_is_read_from_the_host(
    host: HuggingFaceHost, hub: FakeHub, tmp_path: Path
) -> None:
    v1 = host.publish(make_folder(tmp_path / "a"), "tysirai/toy", "v1")
    folder = host.fetch(v1)
    (folder / "config.json").write_text("damaged", encoding="utf-8")
    assert host.read_file(v1, "config.json") == b'{"a": 1}'


def test_a_refused_lookup_is_asked_once_more(
    host: HuggingFaceHost, hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.hosts import huggingface

    monkeypatch.setattr(huggingface, "_RETRY_WAIT", 0)
    host.publish(make_folder(tmp_path / "a"), "tysirai/toy", "v1")
    listed, refused = hub.list_repo_refs, [True]

    def refs(repo: str) -> Any:  # the Hub answers a refused request like a missing repository
        if refused.pop() if refused else False:
            raise _err(RepositoryNotFoundError, f"{repo} not found")
        return listed(repo)

    monkeypatch.setattr(hub, "list_repo_refs", refs)
    assert host.resolve("tysirai/toy").version == "v1"


def _status(status: int) -> Exception:
    exc = _err(HfHubHTTPError, f"status {status}")
    exc.response = SimpleNamespace(status_code=status)  # type: ignore[attr-defined]
    return exc


@pytest.mark.parametrize(
    ("error", "says"),
    [
        (_err(RepositoryNotFoundError, "refused"), "not (published|found)"),
        (_status(429), "HTTP 429"),
        (_status(503), "HTTP 503"),
        (_HTTP_ERROR("no route"), "cannot be reached"),
        (None, "cannot be reached"),  # a Hub that never answers
    ],
)
def test_a_cached_version_needs_no_hub(
    host: HuggingFaceHost,
    hub: FakeHub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception | None,
    says: str,
) -> None:
    from tysirai.hosts import huggingface

    monkeypatch.setattr(huggingface, "_RETRY_WAIT", 0)
    host.publish(make_folder(tmp_path / "a"), "tysirai/toy", "v1")
    first = host.resolve("tysirai/toy", "v1")
    folder = host.fetch(first)
    calls: list[str] = []
    release = threading.Event()

    def failing(*args: Any, **_: Any) -> Any:
        calls.append(args[0])
        if error is None:
            release.wait(10)
        raise error or OSError("released")

    if error is None:  # only here: a busy computer needs longer for the calls that answer
        monkeypatch.setattr(huggingface.hf_constants, "HF_HUB_ETAG_TIMEOUT", 0.05)
    for name in ("list_repo_refs", "hf_hub_download", "snapshot_download"):
        monkeypatch.setattr(hub, name, failing)
    try:
        again = host.resolve("tysirai/toy", "v1")
        assert again == first and host.fetch(again) == folder and not calls
        for latest in (None, "latest"):  # not chosen silently, but named
            with pytest.raises(HostError, match=says) as caught:
                resolve("tysirai/toy", latest, [host])
            assert "tysirai/toy@v1 is in the cache" in str(caught.value)
        with pytest.raises(HostError, match=says) as caught:
            host.resolve("tysirai/toy", "v2")
        if error is not None and "refused" not in str(error):
            with pytest.raises(HostError, match=says):  # the download of the files too
                host.fetch(replace(first, version="v3"))
    finally:
        release.set()


def test_a_damaged_cache_is_repaired_from_the_hub(
    host: HuggingFaceHost, hub: FakeHub, tmp_path: Path
) -> None:
    host.publish(make_folder(tmp_path / "a"), "tysirai/toy", "v1")
    first = host.resolve("tysirai/toy", "v1")
    folder = host.fetch(first)
    (folder / "config.json").write_text("damaged", encoding="utf-8")
    host.fetch(host.resolve("tysirai/toy", "v1"))
    assert (folder / "config.json").read_text(encoding="utf-8") == '{"a": 1}'
    assert hub.downloads == 2
    record = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    for damaged in (
        "{",
        json.dumps({**record, "revision": None}),
        json.dumps({**record, "files": {"config.json": None}}),
        json.dumps({**record, "files": {}}),
    ):
        (folder / "manifest.json").write_text(damaged, encoding="utf-8")
        assert host.resolve("tysirai/toy", "v1") == first


def test_the_cached_version_of_an_error_can_be_loaded(
    host: HuggingFaceHost, hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for version in ("v1", "v2", "v3"):
        host.publish(make_folder(tmp_path / version, version), "tysirai/toy", version)
        folder = host.fetch(host.resolve("tysirai/toy", version))
        if version == "v2":
            (folder / "config.json").unlink()
        if version == "v3":
            (folder / "manifest.json").write_text("{", encoding="utf-8")

    def failing(repo: str) -> Any:
        raise _status(503)

    monkeypatch.setattr(hub, "list_repo_refs", failing)
    with pytest.raises(HostError, match="toy@v1 is in the cache"):
        host.resolve("tysirai/toy")


def test_requests_without_an_answer_do_not_pile_up(monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai.hosts import huggingface

    monkeypatch.setattr(huggingface.hf_constants, "HF_HUB_ETAG_TIMEOUT", 0.02)
    monkeypatch.setattr(huggingface, "_LISTINGS", threading.Semaphore(2))
    release, started = threading.Event(), []

    def silent() -> None:
        started.append(1)
        release.wait(10)

    try:
        for _ in range(5):
            with pytest.raises(TimeoutError):
                huggingface._within_limit(silent)
        assert len(started) == 2
    finally:
        release.set()
    monkeypatch.setattr(huggingface.hf_constants, "HF_HUB_ETAG_TIMEOUT", 5)
    assert huggingface._within_limit(lambda: 3) == 3  # the places are free again


def test_a_manifest_the_hub_fails_to_send_is_not_reported_missing(
    host: HuggingFaceHost, hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host.publish(make_folder(tmp_path / "a"), "tysirai/toy", "v1")

    def failing(*_: Any, **__: Any) -> Any:
        raise LocalEntryNotFoundError("cannot locate the file on the Hub")

    monkeypatch.setattr(hub, "hf_hub_download", failing)
    with pytest.raises(HostError, match="cannot be reached"):
        host.resolve("tysirai/toy", "v1")


def test_a_miss_without_a_token_names_the_token(
    host: HuggingFaceHost, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.hosts import huggingface

    monkeypatch.setattr(huggingface, "_RETRY_WAIT", 0)
    monkeypatch.setattr(huggingface, "get_token", lambda: None)
    with pytest.raises(NotFoundError, match="HF_TOKEN"):
        resolve("tysirai/absent", None, [host])
    monkeypatch.setattr(huggingface, "get_token", lambda: "a-token")
    with pytest.raises(NotFoundError) as miss:
        resolve("tysirai/absent", None, [host])
    assert "HF_TOKEN" not in str(miss.value)


def test_a_note_is_read_beside_the_versions(
    host: HuggingFaceHost, hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host.publish(make_folder(tmp_path / "m"), "tysirai/m", "v1")

    def absent(*args: Any, **kwargs: Any) -> str:
        raise _err(EntryNotFoundError, "no such file")

    monkeypatch.setattr(hub, "hf_hub_download", absent)
    assert host.read_note("tysirai/m", "training.json") is None
    note = tmp_path / "training.json"
    note.write_bytes(b"{}")
    monkeypatch.setattr(hub, "hf_hub_download", lambda *a, **k: str(note))
    assert host.read_note("tysirai/m", "training.json") == b"{}"

    def lost(*args: Any, **kwargs: Any) -> str:
        raise LocalEntryNotFoundError("no connection")

    monkeypatch.setattr(hub, "hf_hub_download", lost)
    with pytest.raises(HostError, match="cannot be reached"):  # not taken for an absent file
        host.read_note("tysirai/m", "training.json")


@pytest.mark.parametrize("damage", ["missing", "cut off"])
def test_a_cached_version_gets_its_record_again(
    host: HuggingFaceHost,
    hub: FakeHub,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    damage: str,
) -> None:
    host.publish(make_folder(tmp_path / "a"), "tysirai/toy", "v1")
    folder = host.fetch(host.resolve("tysirai/toy", "v1"))
    record = folder / "manifest.json"
    whole = record.read_bytes()
    if damage == "missing":
        record.unlink()
    else:
        record.write_bytes(whole[:20])
    assert host.fetch(host.resolve("tysirai/toy", "v1")) == folder
    assert record.read_bytes() == whole
    monkeypatch.setattr(HuggingFaceHost, "_offline", staticmethod(lambda: True))
    assert host.fetch(host.resolve("tysirai/toy", "v1")) == folder


def test_requests_that_never_return_give_their_places_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tysirai.hosts import huggingface

    monkeypatch.setattr(huggingface.hf_constants, "HF_HUB_ETAG_TIMEOUT", 0.05)
    monkeypatch.setattr(huggingface, "_LISTINGS", threading.BoundedSemaphore(1))
    monkeypatch.setattr(huggingface, "_GIVEN_UP", 0.1)
    release = threading.Event()
    try:
        with pytest.raises(TimeoutError):
            huggingface._within_limit(lambda: release.wait(20))
        monkeypatch.setattr(huggingface.hf_constants, "HF_HUB_ETAG_TIMEOUT", 5)
        assert huggingface._within_limit(lambda: 3) == 3  # the first one still waits
    finally:
        release.set()
