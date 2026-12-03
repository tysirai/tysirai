"""scripts/publish_space.py with a fake Hub API (no network)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "publish_space.py"
_spec = importlib.util.spec_from_file_location("publish_space", SCRIPT)
assert _spec is not None and _spec.loader is not None
publish = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(publish)


class FakeApi:
    def __init__(self, remote: list[str] | None) -> None:
        self.remote = remote
        self.created: list[dict[str, Any]] = []
        self.commits: list[list[Any]] = []
        self.parents: list[str | None] = []

    def space_info(self, repo: str) -> Any:
        if self.remote is None:
            error = publish.RepositoryNotFoundError
            raise error.__new__(error)  # its constructor needs an HTTP response
        siblings = [type("Sibling", (), {"rfilename": name})() for name in self.remote]
        return type("Info", (), {"sha": "parent1", "siblings": siblings})()

    def create_repo(self, repo: str, **kwargs: Any) -> None:
        self.created.append(kwargs)

    def create_commit(self, **kwargs: Any) -> Any:
        self.commits.append(kwargs["operations"])
        self.parents.append(kwargs["parent_commit"])
        return type("Info", (), {"oid": "abc"})()


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    for name in ("README.md", "app.py", "board_data.py"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "app.cpython-312.pyc").write_bytes(b"x")
    return tmp_path


def run(monkeypatch: pytest.MonkeyPatch, api: FakeApi, folder: Path, *flags: str) -> None:
    monkeypatch.setattr(publish, "HfApi", lambda: api)
    monkeypatch.setattr(publish, "tracked", lambda f: {"README.md", "app.py", "board_data.py"})
    monkeypatch.setattr(sys, "argv", ["publish_space", "--folder", str(folder), *flags])
    publish.main()


def test_a_new_space_is_created_public(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    api = FakeApi(None)
    run(monkeypatch, api, folder)
    assert api.created == [{"repo_type": "space", "space_sdk": "gradio", "private": False}]
    (operations,) = api.commits
    assert sorted(op.path_in_repo for op in operations) == ["README.md", "app.py", "board_data.py"]


def test_other_files_stop_the_publication(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    api = FakeApi([".gitattributes", "README.md", "old.py"])
    with pytest.raises(SystemExit, match="--prune"):
        run(monkeypatch, api, folder)
    assert api.commits == []


def test_prune_deletes_only_files_not_in_the_folder(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    api = FakeApi([".gitattributes", "README.md", "old.py"])
    run(monkeypatch, api, folder, "--prune")
    (operations,) = api.commits
    deleted = [op.path_in_repo for op in operations if type(op).__name__ == "CommitOperationDelete"]
    assert deleted == ["old.py"] and api.created == []
    assert api.parents == ["parent1"]  # bound to the listed revision


def test_dry_run_changes_nothing(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    api = FakeApi([".gitattributes", "old.py"])
    run(monkeypatch, api, folder, "--dry-run")
    assert api.commits == [] and api.created == []


def test_only_tracked_regular_files_are_published(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    (folder / "secret.txt").write_text("not tracked", encoding="utf-8")
    api = FakeApi(None)
    run(monkeypatch, api, folder)
    (operations,) = api.commits
    assert "secret.txt" not in {op.path_in_repo for op in operations}


def test_the_space_folder_is_tracked_by_git() -> None:
    names = publish.tracked(Path(__file__).parents[2] / "boards" / "spaces" / "str")
    assert {"README.md", "app.py", "board_data.py", "requirements.txt"} <= names
