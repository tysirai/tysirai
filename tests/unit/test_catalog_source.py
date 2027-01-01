"""The core catalog source: a local folder, or a published item fetched, cached and refreshed."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from tysirai.catalog import source
from tysirai.catalog.source import DEFAULT_CATALOG as RELEASE_CATALOG
from tysirai.catalog.source import CatalogUnavailableError, core_root, in_use, status
from tysirai.cli.main import app
from tysirai.hosts.base import Resolved
from tysirai.hosts.filesystem import FilesystemHost
from tysirai.hosts.names import parse_ref

runner = CliRunner()


def _catalog(path: Path, marker: str = "schema: catalog/1\n") -> Path:
    (path / "protocols").mkdir(parents=True)
    (path / "catalog.yaml").write_text(marker, encoding="utf-8")
    return path


@pytest.fixture
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FilesystemHost:
    """A host holding `tysirai/catalog@v1`, the only host of the user configuration."""
    home = tmp_path / "home"
    home.mkdir()
    root = (tmp_path / "store").as_posix()
    (home / "config.yaml").write_text(
        f"hosts:\n  - {{name: lab, kind: filesystem, root: '{root}'}}\n", encoding="utf-8"
    )
    monkeypatch.setenv("TYSIRAI_HOME", str(home))
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("TYSIRAI_CATALOG")
    monkeypatch.setattr(source, "DEFAULT_CATALOG", "tysirai/catalog")  # the unpinned setting
    host = FilesystemHost("lab", root, cache=tmp_path / "host-cache")
    host.publish(_catalog(tmp_path / "v1"), "tysirai/catalog", "v1")
    return host


def test_a_local_folder_is_used_as_it_is(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    folder = _catalog(tmp_path / "mine")
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + folder.as_posix())
    assert core_root() == folder
    assert in_use() == "local folder"  # never a path in a run record


def test_a_folder_without_the_marker_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + tmp_path.as_posix())
    with pytest.raises(CatalogUnavailableError, match=r"catalog\.yaml"):
        core_root()
    bad = _catalog(tmp_path / "bad", marker="schema: other/1\n")
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + bad.as_posix())
    with pytest.raises(CatalogUnavailableError, match="catalog/1"):
        core_root()


def test_fetch_cache_refresh_and_pin(
    lab: FilesystemHost, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = core_root()
    assert (first / "catalog.yaml").is_file()
    state = json.loads((tmp_path / "home" / "catalog.json").read_text(encoding="utf-8"))
    assert (state["ref"], state["name"]) == ("tysirai/catalog", "tysirai/catalog@v1")
    assert in_use() == "tysirai/catalog@v1"

    lab.publish(_catalog(tmp_path / "v2"), "tysirai/catalog", "v2")
    assert core_root() == first  # kept until a refresh, without asking the host
    assert status()["latest"] == "tysirai/catalog@v2"
    core_root(refresh=True)
    assert in_use() == "tysirai/catalog@v2"

    shutil.rmtree(tmp_path / "store")  # offline: the cached copy is still used
    assert (core_root() / "catalog.yaml").is_file()
    assert "latest_error" in status()

    monkeypatch.setenv("TYSIRAI_CATALOG", "tysirai/catalog@v1")  # a pin is a new setting
    with pytest.raises(CatalogUnavailableError, match="tysirai catalog refresh"):
        core_root()


def test_a_changed_cached_copy_is_fetched_again_or_refused(
    lab: FilesystemHost, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: Any
) -> None:
    """#761: an edited protocol of the cached catalog is not used."""
    lab.publish(_catalog(tmp_path / "v2"), "tysirai/catalog", "v2")
    marker = core_root() / "catalog.yaml"  # unpinned: the state holds v2
    good = marker.read_bytes()
    lab.publish(_catalog(tmp_path / "v3"), "tysirai/catalog", "v3")

    marker.write_bytes(good + b"# edited\n")
    monkeypatch.setattr(source, "_VERIFIED", set())  # a new process
    assert (core_root() / "catalog.yaml").read_bytes() == good
    assert in_use() == "tysirai/catalog@v2"  # the same version, not the latest
    assert "does not match its recorded SHA-256" in caplog.text

    marker.write_bytes(good + b"# edited\n")
    monkeypatch.setattr(source, "_VERIFIED", set())
    shutil.rmtree(tmp_path / "store")
    with pytest.raises(CatalogUnavailableError, match="tysirai catalog refresh"):
        core_root()


def test_the_revision_is_the_one_of_the_named_catalog(lab: FilesystemHost, tmp_path: Path) -> None:
    core_root()
    state = tmp_path / "home" / "catalog.json"
    data = json.loads(state.read_text(encoding="utf-8")) | {"revision": "abc"}
    state.write_text(json.dumps(data), encoding="utf-8")
    assert source.revision("tysirai/catalog@v1") == "abc"
    assert source.revision("tysirai/catalog@v2") is None and source.revision(None) is None


def test_pinned_version(
    lab: FilesystemHost, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab.publish(_catalog(tmp_path / "v2"), "tysirai/catalog", "v2")
    monkeypatch.setenv("TYSIRAI_CATALOG", "tysirai/catalog@v1")
    core_root()
    assert in_use() == "tysirai/catalog@v1"
    assert status(latest=False) == {"setting": "tysirai/catalog@v1", "in_use": "tysirai/catalog@v1"}


def test_the_default_is_pinned_and_stays_on_its_version(
    lab: FilesystemHost, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert parse_ref(RELEASE_CATALOG).version is not None  # read before the fixture unpins it
    monkeypatch.setattr(source, "DEFAULT_CATALOG", "tysirai/catalog@v1")
    lab.publish(_catalog(tmp_path / "v2"), "tysirai/catalog", "v2")
    core_root(refresh=True)  # a newer catalog does not reach a release pinned to v1
    assert in_use() == "tysirai/catalog@v1"


def test_cli_status_and_refresh(lab: FilesystemHost) -> None:
    result = runner.invoke(app, ["catalog", "status", "--offline", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"setting": "tysirai/catalog", "in_use": None}
    result = runner.invoke(app, ["catalog", "refresh"])
    assert result.exit_code == 0, result.output
    assert "tysirai/catalog@v1" in result.output
    assert source.in_use() == "tysirai/catalog@v1"


def test_a_folder_does_not_shadow_a_board_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.service import board_file as _board_file

    folder = _catalog(tmp_path / "mine")
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + folder.as_posix())
    monkeypatch.chdir(tmp_path)
    (tmp_path / "str").mkdir()
    assert _board_file("str") == folder / "boards" / "str.yaml"


def test_a_protocol_records_the_catalog_that_gave_it(lab: FilesystemHost, tmp_path: Path) -> None:
    from tysirai.eval.protocol import load_protocol

    v2 = _catalog(tmp_path / "v2")
    shutil.copytree(
        Path(__file__).parents[2] / "catalog" / "protocols", v2 / "protocols", dirs_exist_ok=True
    )
    lab.publish(v2, "tysirai/catalog", "v2")
    core_root(refresh=True)
    state = tmp_path / "home" / "catalog.json"  # the host of the test has no revisions
    data = json.loads(state.read_text(encoding="utf-8"))
    state.write_text(json.dumps(data | {"revision": "abc"}), encoding="utf-8")
    protocol = load_protocol("str/benchmark@v1")
    state.write_text(json.dumps(data | {"revision": "def"}), encoding="utf-8")  # a refresh later
    assert (protocol.catalog, protocol.catalog_revision) == ("tysirai/catalog@v2", "abc")


def test_a_protocol_file_records_a_local_file(tmp_path: Path) -> None:
    from tysirai.eval.protocol import Protocol

    path = Path(__file__).parents[2] / "catalog" / "protocols" / "str" / "benchmark-v1.yaml"
    assert Protocol.load(path).catalog == "local file"


def test_the_status_of_an_address_asks_for_an_allowed_publisher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.hosts import huggingface

    asked: list[Path] = []

    def resolve(self: Any, repo: str, version: str | None = None) -> Resolved:
        asked.append(self.cache)
        return Resolved(repo, "v2", self.name, "c" * 40, {})

    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path))
    monkeypatch.setattr(huggingface.HuggingFaceHost, "resolve", resolve)
    monkeypatch.setenv("TYSIRAI_CATALOG", "hf://somebody/catalog@v1")
    monkeypatch.setenv("TYSIRAI_PUBLISHERS", "tysirai")
    assert "somebody" in source.status()["latest_error"] and not asked
    monkeypatch.setenv("TYSIRAI_PUBLISHERS", "tysirai, somebody")
    assert source.status()["latest"] == "hf://somebody/catalog@v2"
    assert not any(":" in part for part in asked[0].parts[1:])  # Windows allows no colon


def test_an_interrupted_write_keeps_the_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path))
    source._write_state({"ref": "a"})

    def stop(*_: Any) -> None:
        raise OSError("stopped")

    monkeypatch.setattr(source, "replace", stop)
    with pytest.raises(OSError, match="stopped"):
        source._write_state({"ref": "b"})
    assert source._read_state() == {"ref": "a"}
    assert [p.name for p in tmp_path.iterdir()] == ["catalog.json"]
