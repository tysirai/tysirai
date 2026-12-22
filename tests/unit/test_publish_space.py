"""scripts/publish_space.py with a fake Hub API (no network)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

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
        if self.remote is None and not self.created:
            error = publish.RepositoryNotFoundError
            raise error.__new__(error)  # its constructor needs an HTTP response
        names = self.remote if self.remote is not None else [".gitattributes"]
        siblings = [type("Sibling", (), {"rfilename": name})() for name in names]
        sha = "parent1" if self.remote is not None else "created1"
        return type("Info", (), {"sha": sha, "siblings": siblings})()

    def create_repo(self, repo: str, **kwargs: Any) -> None:
        self.created.append(kwargs)

    def create_commit(self, **kwargs: Any) -> Any:
        self.commits.append(kwargs["operations"])
        self.parents.append(kwargs["parent_commit"])
        return type("Info", (), {"oid": "abc"})()


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    for name in ("README.md", "index.html", "board_data.py"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "app.cpython-312.pyc").write_bytes(b"x")
    return tmp_path


def run(
    monkeypatch: pytest.MonkeyPatch, api: FakeApi, folder: Path, *flags: str, **patches: Any
) -> None:
    monkeypatch.setattr(publish, "HfApi", lambda: api)
    monkeypatch.setattr(publish, "tracked", lambda f: {"README.md", "index.html", "board_data.py"})
    monkeypatch.setattr(publish, "changed", lambda f: [])
    monkeypatch.setattr(publish, "head", lambda f: "c0ffee" * 7)
    monkeypatch.setattr(publish, "committed", lambda f, rev, name: f"{rev[:6]}:{name}".encode())
    monkeypatch.setattr(publish, "toplevel", lambda f: "repo")
    argv = ["publish_space", "--folder", str(folder), "--space", "lab/Board", *flags]
    monkeypatch.setattr(sys, "argv", argv)
    for name, value in patches.items():
        monkeypatch.setattr(publish, name, value)
    publish.main()


def test_a_new_space_is_created_public(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    api = FakeApi(None)
    run(monkeypatch, api, folder)
    assert api.created == [{"repo_type": "space", "space_sdk": "static", "private": False}]
    assert api.parents == ["created1"]  # bound to the revision just created
    (operations,) = api.commits
    assert sorted(op.path_in_repo for op in operations) == [
        "README.md",
        "board_data.py",
        "index.html",
    ]
    contents = {op.path_in_repo: op.path_or_fileobj for op in operations}
    assert (
        contents["index.html"] == b"c0ffee:index.html"
    )  # read from the commit, not the working tree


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


def test_the_space_folders_are_tracked_by_git() -> None:
    spaces = Path(__file__).parents[2] / "boards" / "spaces"
    for space in ("str", "face-detection"):
        assert {"README.md", "index.html", "config.js"} <= publish.tracked(spaces / space)
    assert {"board.js", "app.js", "style.css"} <= publish.tracked(spaces / "common")


def test_shared_files_are_published_and_the_folder_replaces_them(
    monkeypatch: pytest.MonkeyPatch, folder: Path, tmp_path: Path
) -> None:
    shared = tmp_path / "common"
    shared.mkdir()
    api = FakeApi(None)
    monkeypatch.setattr(publish, "HfApi", lambda: api)
    own = {"README.md", "index.html", "style.css"}
    monkeypatch.setattr(
        publish, "tracked", lambda f: {"board.js", "style.css"} if f == shared else own
    )
    for name in ("README.md", "index.html", "style.css", "board.js"):
        (shared if name == "board.js" else folder).joinpath(name).write_text("x", encoding="utf-8")
    (shared / "style.css").write_text("x", encoding="utf-8")
    monkeypatch.setattr(publish, "changed", lambda f: [])
    monkeypatch.setattr(publish, "head", lambda f: "c0ffee" * 7)
    monkeypatch.setattr(publish, "committed", lambda f, rev, name: f"{f.name}:{name}".encode())
    monkeypatch.setattr(publish, "toplevel", lambda f: "repo")
    argv = [
        "publish_space",
        "--folder",
        str(folder),
        "--space",
        "lab/Board",
        "--shared",
        str(shared),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    publish.main()
    (operations,) = api.commits
    sent = {op.path_in_repo: op.path_or_fileobj for op in operations}
    assert sent["board.js"] == b"common:board.js"
    assert sent["style.css"] == f"{folder.name}:style.css".encode()  # the folder wins


def test_git_variables_of_the_caller_are_ignored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GIT_INDEX_FILE", str(tmp_path / "other-index"))
    names = publish.tracked(Path(__file__).parents[2] / "boards" / "spaces" / "common")
    assert "board.js" in names


def test_required_files_must_be_published(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    api = FakeApi(["README.md", "index.html"])
    monkeypatch.setattr(publish, "HfApi", lambda: api)
    monkeypatch.setattr(publish, "tracked", lambda f: {"README.md", "board_data.py"})
    monkeypatch.setattr(publish, "toplevel", lambda f: "repo")
    argv = ["publish_space", "--folder", str(folder), "--space", "lab/Board", "--prune"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        publish.main()
    assert api.commits == []


def test_local_changes_stop_the_publication(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    api = FakeApi(None)
    monkeypatch.setattr(publish, "HfApi", lambda: api)
    monkeypatch.setattr(publish, "tracked", lambda f: {"README.md", "index.html"})
    monkeypatch.setattr(publish, "changed", lambda f: ["index.html"])
    monkeypatch.setattr(publish, "head", lambda f: "c0ffee" * 7)
    monkeypatch.setattr(publish, "toplevel", lambda f: "repo")
    argv = ["publish_space", "--folder", str(folder), "--space", "lab/Board"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="differ from the last commit"):
        publish.main()
    assert api.commits == [] and api.created == []


def test_committed_reads_a_file_at_a_commit() -> None:
    folder = Path(__file__).parents[2] / "boards" / "spaces" / "str"
    revision = publish.head(folder)
    readme = publish.committed(folder, revision, "README.md")
    assert b"title: Scene Text Recognition Leaderboard" in readme


def test_another_folder_must_name_its_space(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    monkeypatch.setattr(sys, "argv", ["publish_space", "--folder", str(folder)])
    with pytest.raises(SystemExit):
        publish.main()


def test_shared_files_of_another_repository_are_refused(
    monkeypatch: pytest.MonkeyPatch, folder: Path, tmp_path: Path
) -> None:
    monkeypatch.setattr(publish, "toplevel", lambda f: str(f))
    argv = ["publish_space", "--folder", str(folder), "--space", "lab/Board"]
    monkeypatch.setattr(sys, "argv", [*argv, "--shared", str(tmp_path / "other")])
    with pytest.raises(SystemExit):
        publish.main()


def test_a_page_that_loads_an_unpublished_file_is_refused(
    monkeypatch: pytest.MonkeyPatch, folder: Path
) -> None:
    api = FakeApi(None)
    page = b'<link href="style.css"><script src="app.js"></script><a href="https://x.org">'
    with pytest.raises(SystemExit, match=r"app\.js, style\.css"):
        run(monkeypatch, api, folder, committed=lambda f, rev, name: page)
    assert not api.commits


def test_page_files() -> None:
    page = (
        b'<script src="config.js"></script><a href="#top"></a><a href="//cdn.x/a.js"></a>'
        b'<a href="mailto:a@b.c"></a><!-- <script src="old.js"></script> -->'
        b'<script src="./app.js?v=1"></script><link href="style.css#x">'
    )
    assert publish.page_files(page) == {"config.js", "app.js", "style.css"}


def test_a_failed_read_creates_no_space(monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    api = FakeApi(None)

    def broken(f: Path, rev: str, name: str) -> bytes:
        if name == "index.html":
            return b"<p>page</p>"
        raise OSError("read failed")

    with pytest.raises(OSError):
        run(monkeypatch, api, folder, committed=broken)
    assert not api.created and not api.commits


@pytest.mark.parametrize(
    "readme", sorted((SCRIPT.parents[1] / "boards" / "spaces").glob("*/README.md"))
)
def test_space_card_fits_the_hub_limits(readme: Path) -> None:
    # The Hub refuses the commit of a Space whose short_description is over 60 characters.
    lines = readme.read_text(encoding="utf-8").splitlines()
    end = lines.index("---", 1)  # the front matter is between the first two delimiter lines
    meta = yaml.safe_load("\n".join(lines[1:end]))
    assert isinstance(meta["short_description"], str) and len(meta["short_description"]) <= 60


SPACES = Path(__file__).parents[2] / "boards" / "spaces"


@pytest.mark.parametrize("name", ["str", "age", "cxr", "face-detection", "histo", "medvqa"])
def test_space_pages_show_the_logo(name: str) -> None:
    """Every page loads the shared logo, and every local file it loads is published."""
    shared = {path.name for path in (SPACES / "common").iterdir()}
    own = {path.name for path in (SPACES / name).iterdir()}
    loaded = publish.page_files((SPACES / name / "index.html").read_bytes())
    assert "logo.svg" in loaded
    assert loaded <= shared | own
