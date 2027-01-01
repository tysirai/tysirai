"""Filesystem host backend and resolution order."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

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
from tysirai.hosts.filesystem import FilesystemHost
from tysirai.hosts.resolver import open_hosts, resolve


def make_folder(path: Path, text: str = "weights") -> Path:
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text('{"a": 1}', encoding="utf-8")
    (path / "sub").mkdir(exist_ok=True)
    (path / "sub" / "model.bin").write_text(text, encoding="utf-8")
    return path


@pytest.fixture(params=["local", "memory"])
def host(request: pytest.FixtureRequest, tmp_path: Path) -> FilesystemHost:
    root = str(tmp_path / "store") if request.param == "local" else f"memory://{uuid.uuid4().hex}"
    return FilesystemHost("test", root, cache=tmp_path / "cache")


def test_is_a_store_and_publisher(host: FilesystemHost) -> None:
    assert isinstance(host, Store) and isinstance(host, Publisher)


def test_publish_resolve_fetch(host: FilesystemHost, tmp_path: Path) -> None:
    src = make_folder(tmp_path / "src")
    published = host.publish(src, "tysirai/toy", "v1")
    assert set(published.files) == {"config.json", "sub/model.bin"}
    host.publish(make_folder(tmp_path / "src2", "other"), "tysirai/toy", "v2")
    assert host.versions("tysirai/toy") == ["v1", "v2"]
    assert host.resolve("tysirai/toy", "v1").files == published.files
    assert host.resolve("tysirai/toy", "latest").version == "v2"
    assert host.resolve("tysirai/toy").version == "v2"
    folder = host.fetch(host.resolve("tysirai/toy", "v1"))
    assert (folder / "sub" / "model.bin").read_text(encoding="utf-8") == "weights"
    assert host.fetch(host.resolve("tysirai/toy", "v1")) == folder  # cached


def test_versions_are_frozen(host: FilesystemHost, tmp_path: Path) -> None:
    src = make_folder(tmp_path / "src")
    host.publish(src, "tysirai/toy", "v1")
    with pytest.raises(VersionExistsError):
        host.publish(src, "tysirai/toy", "v1")


def test_versions_are_ordered_by_number(host: FilesystemHost, tmp_path: Path) -> None:
    src = make_folder(tmp_path / "src")
    for v in ("v2", "v10", "v1"):
        host.publish(src, "tysirai/toy", v)
    assert host.versions("tysirai/toy") == ["v1", "v2", "v10"]
    assert host.resolve("tysirai/toy").version == "v10"


def test_not_found(host: FilesystemHost, tmp_path: Path) -> None:
    with pytest.raises(NotFoundError):
        host.resolve("tysirai/none")
    host.publish(make_folder(tmp_path / "src"), "tysirai/toy", "v1")
    with pytest.raises(NotFoundError, match=r"has \['v1'\]"):
        host.resolve("tysirai/toy", "v3")
    assert host.versions("tysirai/none") == []


def test_bad_versions_and_names(host: FilesystemHost, tmp_path: Path) -> None:
    src = make_folder(tmp_path / "src")
    with pytest.raises(ValueError):
        host.publish(src, "tysirai/toy", "1.0")
    with pytest.raises(ValueError):
        host.publish(src, "toy", "v1")


def test_damaged_cache_is_fetched_again(host: FilesystemHost, tmp_path: Path) -> None:
    host.publish(make_folder(tmp_path / "src"), "tysirai/toy", "v1")
    resolved = host.resolve("tysirai/toy", "v1")
    folder = host.fetch(resolved)
    (folder / "config.json").write_text("tampered", encoding="utf-8")
    again = host.fetch(resolved)
    assert (again / "config.json").read_text(encoding="utf-8") == '{"a": 1}'


def test_changed_store_file_is_rejected(tmp_path: Path) -> None:
    host = FilesystemHost("test", str(tmp_path / "store"), cache=tmp_path / "cache")
    host.publish(make_folder(tmp_path / "src"), "tysirai/toy", "v1")
    stored = tmp_path / "store" / "tysirai" / "toy" / "v1" / "config.json"
    stored.write_text("changed on the host", encoding="utf-8")
    with pytest.raises(IntegrityError):
        host.fetch(host.resolve("tysirai/toy", "v1"))
    assert not any((tmp_path / "cache").rglob(".tmp-*"))


def test_manifest_is_the_commit_marker(tmp_path: Path) -> None:
    host = FilesystemHost("test", str(tmp_path / "store"), cache=tmp_path / "cache")
    host.publish(make_folder(tmp_path / "src"), "tysirai/toy", "v1")
    base = tmp_path / "store" / "tysirai" / "toy"
    record = json.loads((base / "v1" / "manifest.json").read_text(encoding="utf-8"))
    assert record["version"] == "v1" and len(record["files"]["config.json"]) == 64
    assert not list(base.glob(".tmp-*"))
    (base / "v2").mkdir()  # an unfinished publish: no manifest
    assert host.versions("tysirai/toy") == ["v1"]
    host.publish(make_folder(tmp_path / "src"), "tysirai/toy", "v2")  # replaces it
    assert host.versions("tysirai/toy") == ["v1", "v2"]


@pytest.mark.parametrize("bad", ["/abs/file", "../escape.txt", "a/../../b", "C:/x", r"a\b", ""])
def test_fetch_rejects_unsafe_paths(host: FilesystemHost, tmp_path: Path, bad: str) -> None:
    host.publish(make_folder(tmp_path / "src"), "tysirai/toy", "v1")
    resolved = host.resolve("tysirai/toy", "v1")
    evil = Resolved(resolved.repo, "v1", resolved.host, None, {bad: "0" * 64})
    with pytest.raises(IntegrityError, match="invalid file path"):
        host.fetch(evil)
    assert not (tmp_path / "escape.txt").exists()


def test_manifest_name_is_reserved(host: FilesystemHost, tmp_path: Path) -> None:
    src = make_folder(tmp_path / "src")
    (src / "manifest.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="reserved"):
        host.publish(src, "tysirai/toy", "v1")


def test_hosts_are_resolved_in_order(tmp_path: Path) -> None:
    config = UserConfig(
        hosts=[
            HostConfig(name="first", kind="filesystem", root=str(tmp_path / "a")),
            HostConfig(name="second", kind="filesystem", root=str(tmp_path / "b")),
        ]
    )
    stores = open_hosts(config)
    assert [s.name for s in stores] == ["first", "second"]
    first, second = stores
    assert isinstance(second, FilesystemHost)
    second.publish(make_folder(tmp_path / "src"), "tysirai/toy", "v1")
    store, resolved = resolve("tysirai/toy", "v1", stores)
    assert store.name == "second" and resolved.host == "second"
    assert isinstance(first, FilesystemHost)
    first.publish(make_folder(tmp_path / "src"), "tysirai/toy", "v1")
    assert resolve("tysirai/toy", "v1", stores)[0].name == "first"
    with pytest.raises(NotFoundError, match=r"\['first', 'second'\]"):
        resolve("tysirai/none", None, stores)


def test_unfetchable_names_are_rejected_at_publish(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tysirai.hosts.filesystem as fsmod

    host = FilesystemHost("test", str(tmp_path / "store"), cache=tmp_path / "cache")
    monkeypatch.setattr(fsmod, "manifest", lambda folder: {"a:b": "0" * 64})
    with pytest.raises(IntegrityError, match="invalid file path"):
        host.publish(make_folder(tmp_path / "src"), "tysirai/toy", "v1")
    assert host.versions("tysirai/toy") == []


def test_damaged_manifest_counts_as_unfinished(host: FilesystemHost, tmp_path: Path) -> None:
    host.publish(make_folder(tmp_path / "src"), "tysirai/toy", "v1")
    host.fs.makedirs(f"{host.root}/tysirai/toy/v2", exist_ok=True)
    host.fs.pipe_file(f"{host.root}/tysirai/toy/v2/manifest.json", b'{"version": "v2", "fil')
    assert host.versions("tysirai/toy") == ["v1"]
    host.publish(make_folder(tmp_path / "src"), "tysirai/toy", "v2")
    assert host.versions("tysirai/toy") == ["v1", "v2"]


def test_lock_blocks_a_second_publisher(tmp_path: Path) -> None:
    host = FilesystemHost("test", str(tmp_path / "store"), cache=tmp_path / "cache")
    lock = tmp_path / "store" / "tysirai" / "toy" / "v1.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text("1234\n", encoding="utf-8")
    with pytest.raises(HostError, match="being published"):
        host.publish(make_folder(tmp_path / "src"), "tysirai/toy", "v1")
    lock.unlink()
    host.publish(make_folder(tmp_path / "src"), "tysirai/toy", "v1")
    assert not lock.exists() and host.versions("tysirai/toy") == ["v1"]


def test_read_one_file(host: FilesystemHost, tmp_path: Path) -> None:
    assert isinstance(host, FileReader)
    v1 = host.publish(make_folder(tmp_path / "src"), "tysirai/toy", "v1")
    assert host.read_file(v1, "sub/model.bin") == b"weights"
    assert not (tmp_path / "cache" / "tysirai").exists()  # nothing else fetched
    with pytest.raises(IntegrityError, match="not a file of the version"):
        host.read_file(v1, "other.bin")


def test_two_processes_fetch_the_same_version(tmp_path: Path) -> None:
    """A second fetch that finishes while the first still downloads: the first keeps the
    finished copy, after checking it, instead of failing on the rename."""
    host = FilesystemHost("test", str(tmp_path / "store"), cache=tmp_path / "cache")
    host.publish(make_folder(tmp_path / "src"), "tysirai/toy", "v1")
    resolved = host.resolve("tysirai/toy", "v1")
    other = FilesystemHost("test", str(tmp_path / "store"), cache=tmp_path / "cache")
    get_file = host.fs.get_file
    raced: list[Path | None] = []

    def slow_get_file(src: str, dest: str) -> None:
        if not raced:  # the first call only; both hosts share one fsspec filesystem
            raced.append(None)
            raced[0] = other.fetch(resolved)  # finishes first
        get_file(src, dest)

    host.fs.get_file = slow_get_file
    folder = host.fetch(resolved)
    assert raced[0] is not None
    first = raced[0].stat().st_ino  # the copy of the other process, not replaced after it
    assert folder == raced[0] and folder.stat().st_ino == first
    assert (folder / "sub" / "model.bin").read_text(encoding="utf-8") == "weights"
    assert not any((tmp_path / "cache").rglob(".tmp-*"))


def test_a_repair_keeps_the_other_files(tmp_path: Path) -> None:
    host = FilesystemHost("test", str(tmp_path / "store"), cache=tmp_path / "cache")
    host.publish(make_folder(tmp_path / "src"), "tysirai/toy", "v1")
    resolved = host.resolve("tysirai/toy", "v1")
    folder = host.fetch(resolved)
    kept = (folder / "config.json").stat().st_ino
    binary = folder / "sub" / "model.bin"
    binary.write_text("damaged", encoding="utf-8")
    host.fetch(resolved, ["sub/model.bin"])
    assert binary.read_text(encoding="utf-8") == "weights"
    binary.unlink()
    (binary / "inner").mkdir(parents=True)  # a folder in the place of the file
    host.fetch(resolved)
    assert binary.read_text(encoding="utf-8") == "weights"
    binary.unlink()
    binary.parent.rmdir()
    binary.parent.write_text("a file in the place of the folder", encoding="utf-8")
    host.fetch(resolved)
    assert binary.read_text(encoding="utf-8") == "weights"
    assert (folder / "config.json").stat().st_ino == kept


def test_no_file_is_added_through_a_link_that_leads_outside(tmp_path: Path) -> None:
    from tysirai.hosts.integrity import absent_files, commit_folder, remove_damaged, sha256_file

    tmp, target, outside = tmp_path / ".tmp-x", tmp_path / "v1", tmp_path / "outside"
    make_folder(tmp)
    target.mkdir()
    outside.mkdir()
    try:
        (target / "sub").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("links need a permission on this computer")
    expected = {"sub/model.bin": sha256_file(tmp / "sub" / "model.bin")}
    with pytest.raises(IntegrityError):
        commit_folder(tmp, target, expected)
    assert not list(outside.iterdir())
    remove_damaged(target, expected)  # the link, not what it leads to
    assert outside.is_dir() and absent_files(target, expected) == expected


def test_a_damaged_copy_of_another_process_is_refused(tmp_path: Path) -> None:
    from tysirai.hosts.integrity import commit_folder, sha256_file

    tmp, target = tmp_path / ".tmp-x", tmp_path / "v1"
    make_folder(tmp)
    make_folder(target, "damaged")
    expected = {"sub/model.bin": sha256_file(tmp / "sub" / "model.bin")}  # right for tmp only
    with pytest.raises(IntegrityError):
        commit_folder(tmp, target, expected)


def test_a_copy_removed_meanwhile_is_replaced_by_the_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rename fails on another copy, which another process removes before it is checked:
    the checked download is moved in place instead of failing the fetch."""
    import os
    import shutil

    from tysirai.hosts import integrity

    tmp, target = tmp_path / ".tmp-x", tmp_path / "v1"
    make_folder(tmp)
    make_folder(target, "damaged")
    replace = os.replace
    calls: list[Path] = []

    def raced_replace(src: Path, dest: Path) -> None:
        calls.append(dest)
        if len(calls) == 1:
            shutil.rmtree(dest)  # the other process removes its damaged copy
            raise OSError(39, "Directory not empty")
        replace(src, dest)

    monkeypatch.setattr(integrity.os, "replace", raced_replace)
    integrity.commit_folder(tmp, target, {})
    assert len(calls) == 2 and not tmp.exists()
    assert (target / "sub" / "model.bin").read_text(encoding="utf-8") == "weights"


@pytest.mark.parametrize("failures", [2, 99])
def test_a_folder_held_for_a_moment_is_renamed_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failures: int
) -> None:
    """A virus scanner on Windows holds the new files (#779); a lasting refusal still raises."""
    from tysirai import files
    from tysirai.hosts import integrity

    tmp, target = tmp_path / "tmp", tmp_path / "v1"
    tmp.mkdir()
    real, calls, waits = os.replace, [], []

    def held(src: Path, dst: Path) -> None:
        calls.append(src)
        if len(calls) <= failures:
            raise PermissionError(13, "held")
        real(src, dst)

    monkeypatch.setattr(integrity.os, "replace", held)
    clock = SimpleNamespace(sleep=waits.append, monotonic=lambda: sum(waits))
    monkeypatch.setattr(files, "time", clock)
    if failures == 2:
        integrity.commit_folder(tmp, target, {})
        assert target.is_dir() and waits == [0.02, 0.04]
    else:
        with pytest.raises(PermissionError):
            integrity.commit_folder(tmp, target, {})
        assert sum(waits) < 4


@pytest.mark.parametrize("failures", [2, 99])
def test_a_publish_waits_for_a_file_that_is_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failures: int
) -> None:
    """Only another publisher is "published concurrently" (#954)."""
    from tysirai import files

    model = tmp_path / "model"
    make_folder(model)
    host = FilesystemHost("local", str(tmp_path / "store"), cache=tmp_path / "cache")
    real, calls = os.replace, []
    waits: list[float] = []

    def held(src: str, dst: str) -> None:
        calls.append(src)
        if len(calls) <= failures:
            raise PermissionError(13, "held")
        real(src, dst)

    monkeypatch.setattr(files.os, "replace", held)
    clock = SimpleNamespace(sleep=waits.append, monotonic=lambda: sum(waits))
    monkeypatch.setattr(files, "time", clock)
    if failures == 2:
        host.publish(model, "lab/Net", "v1")
        assert host.versions("lab/Net") == ["v1"]
    else:
        with pytest.raises(HostError, match="another program") as caught:
            host.publish(model, "lab/Net", "v1")
        assert not isinstance(caught.value, VersionExistsError)
        assert isinstance(caught.value.__cause__, PermissionError)
    assert not list((tmp_path / "store").rglob(".tmp-*"))


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to rename a folder in use")
def test_a_publish_waits_for_a_program_that_reads_a_new_file(tmp_path: Path) -> None:
    import threading

    model = tmp_path / "model"
    make_folder(model)
    host = FilesystemHost("local", str(tmp_path / "store"), cache=tmp_path / "cache")
    write = host._write_manifest

    def read_by_another(dest: str, record: dict[str, Any]) -> None:
        write(dest, record)
        handle = open(Path(dest) / "sub" / "model.bin", "rb")  # noqa: SIM115
        threading.Timer(0.3, handle.close).start()

    host._write_manifest = read_by_another  # type: ignore[method-assign]
    host.publish(model, "lab/Net", "v1")
    assert host.versions("lab/Net") == ["v1"]


def test_a_check_copies_nothing_from_a_remote_host(tmp_path: Path) -> None:
    from tysirai.hosts.pinned import no_downloads

    host = FilesystemHost("far", f"memory://far-{uuid.uuid4().hex}", cache=tmp_path / "cache")
    host.publish(make_folder(tmp_path / "a"), "lab/toy", "v1")
    with no_downloads():
        resolved = host.resolve("lab/toy")
        rel = next(iter(resolved.files))
        for read in (lambda: host.fetch(resolved), lambda: host.read_file(resolved, rel)):
            with pytest.raises(HostError, match="this check downloads nothing"):
                read()
    folder = host.fetch(resolved)
    with no_downloads():  # what is in the cache is read
        assert host.fetch(resolved) == folder
        assert host.read_file(resolved, rel) == (folder / rel).read_bytes()
        (folder / rel).write_bytes(b"damaged")
        with pytest.raises(HostError, match="this check downloads nothing"):
            host.fetch(resolved)
        assert (folder / rel).read_bytes() == b"damaged"  # nothing is removed
