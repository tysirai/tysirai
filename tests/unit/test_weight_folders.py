"""`weights` of config.yaml (#1148): folders of the user as a source of pinned files."""

from __future__ import annotations

import hashlib
import os
import warnings
from pathlib import Path
from typing import Any

import huggingface_hub
import pytest

from tysirai.hosts import pinned
from tysirai.hosts.base import HostError, NotFoundError
from tysirai.runs.provenance import environment

GOOD = hashlib.sha256(b"right").hexdigest()
COMMIT = "0" * 40
URL = "https://example.org/files/w.pth"


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Two folders of the setting, and no network."""
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path))
    monkeypatch.delenv("TYSIRAI_WEIGHTS", raising=False)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: None)
    monkeypatch.setattr(pinned, "from_folders", set())

    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise ConnectionError("no network")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refuse)
    monkeypatch.setattr(pinned, "_open", refuse)
    made = [tmp_path / "one", tmp_path / "two"]
    lines = "".join(f"  - {f.as_posix()}\n" for f in made)
    (tmp_path / "config.yaml").write_text(f"weights:\n{lines}", encoding="utf-8")
    return made


def _put(file: Path, content: bytes) -> Path:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(content)
    return file


@pytest.mark.parametrize(
    ("rel", "fetch"),
    [
        ("org/name/sub/w.bin", lambda: pinned.fetch_hub("org/name", COMMIT, "sub/w.bin", GOOD)),
        ("org/name/sub/w.bin", lambda: pinned.fetch_pinned("org/name", COMMIT, "sub/w.bin", GOOD)),
        ("w.pth", lambda: pinned.fetch_url(URL, GOOD)),
    ],
)
def test_a_file_comes_from_the_first_folder_with_its_sha256(
    folders: list[Path], rel: str, fetch: Any
) -> None:
    with pytest.raises(HostError, match=f"no network\n.*the cache, .*one.*two.*{GOOD}.*as {rel}"):
        fetch()
    _put(folders[0] / rel, b"changed")
    right = _put(folders[1] / rel, b"right")
    with pytest.warns(UserWarning, match="is not used: it does not have the SHA-256"):
        assert fetch() == right  # read in its place
    _put(folders[0] / rel, b"right")
    with warnings.catch_warnings(), pinned.no_downloads():
        warnings.simplefilter("error")
        assert fetch() == folders[0] / rel


def test_the_variable_replaces_the_setting(
    folders: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _put(folders[0] / "w.pth", b"right")
    monkeypatch.setenv("TYSIRAI_WEIGHTS", os.pathsep.join([str(tmp_path / "x"), str(folders[1])]))
    with pytest.raises(HostError, match="no network"):
        pinned.fetch_url(URL, GOOD)
    right = _put(folders[1] / "w.pth", b"right")
    assert pinned.fetch_url(URL, GOOD) == right


def test_a_path_outside_the_folder_is_refused(folders: list[Path]) -> None:
    _put(folders[0].parent / "w.bin", b"right")
    with pytest.raises(ValueError, match=r"\.\."):
        pinned.fetch_hub("org/name", COMMIT, "../../../w.bin", GOOD)


def test_an_address_without_the_file_is_not_a_network_fault(
    folders: list[Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    import urllib.error

    def gone(url: str) -> Any:
        raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(pinned, "_open", gone)
    with pytest.raises(NotFoundError, match=r"404: Not Found[\s\S]*Looked for in"):
        pinned.fetch_url(URL, GOOD)


def test_without_the_setting_nothing_else_is_asked(
    folders: list[Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "config.yaml").unlink()
    file, calls = _put(tmp_path / "hub.bin", b"right"), []

    def download(*args: Any, **kwargs: Any) -> str:
        calls.append((args, kwargs))
        return str(file)

    def unexpected(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the cache is asked only by huggingface_hub")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", unexpected)
    assert pinned.fetch_hub("org/name", COMMIT, "w.bin", GOOD) == file
    assert calls == [(("org/name", "w.bin"), {"revision": COMMIT})]


def test_a_run_says_which_files_came_from_a_folder_and_not_from_which(
    folders: list[Path],
) -> None:
    before = environment("cpu")
    assert "weights_from_folders" not in before
    _put(folders[0] / "org/name/w.bin", b"right")
    _put(folders[1] / "w.pth", b"right")
    pinned.fetch_hub("org/name", COMMIT, "w.bin", GOOD)
    pinned.fetch_url(URL, GOOD)
    after = environment("cpu")
    assert after.pop("weights_from_folders") == [URL, f"org/name@{COMMIT}/w.bin"]
    assert after == before  # so no path of a folder, and no user name in it, is in the run
