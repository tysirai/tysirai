"""Filesystem host backend and resolution order."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest

from tysirai.hosts import (
    HostConfig,
    IntegrityError,
    NotFoundError,
    Publisher,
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


def test_index_records_files(tmp_path: Path) -> None:
    host = FilesystemHost("test", str(tmp_path / "store"), cache=tmp_path / "cache")
    host.publish(make_folder(tmp_path / "src"), "tysirai/toy", "v1")
    index = json.loads((tmp_path / "store" / "tysirai" / "toy" / "versions.json").read_text())
    assert index["versions"][0]["version"] == "v1"
    assert len(index["versions"][0]["files"]["config.json"]) == 64


def test_hosts_are_resolved_in_order(tmp_path: Path) -> None:
    config = UserConfig(
        hosts=[
            HostConfig(name="first", kind="filesystem", root=str(tmp_path / "a")),
            HostConfig(name="second", kind="filesystem", root=str(tmp_path / "b")),
            HostConfig(name="hf", kind="huggingface", namespace="tysirai"),
        ]
    )
    stores = open_hosts(config)
    assert [s.name for s in stores] == ["first", "second"]  # no backend for hf yet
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
