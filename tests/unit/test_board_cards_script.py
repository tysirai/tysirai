"""The check of `scripts/board_cards.py` that a model head holds the files of its version tag."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("huggingface_hub")
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "board_cards.py"
_spec = importlib.util.spec_from_file_location("board_cards", SCRIPT)
assert _spec is not None and _spec.loader is not None
board_cards = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(board_cards)


def test_an_invalid_tagged_manifest_skips_only_its_model(monkeypatch: pytest.MonkeyPatch) -> None:
    record = {"version": "v1", "files": {"model.safetensors": "a" * 64}}

    def fake_text(repo: str, filename: str, revision: str, repo_type: str | None = None) -> str:
        if repo == "org/bad":
            return bytes([0xFF, 0xFE]).decode("utf-8")  # what reading a non-UTF-8 file raises
        if repo == "org/broken":
            return "{not json"
        return json.dumps(record, indent=2)  # other formatting, same manifest

    monkeypatch.setattr(board_cards, "_text", fake_text)
    assert not board_cards._tagged_matches("org/bad", "c1", record, "c1")
    assert not board_cards._tagged_matches("org/broken", "c1", record, "c1")
    assert not board_cards._tagged_matches("org/good", None, record, "c1")  # no version tag
    assert board_cards._tagged_matches("org/good", "c1", record, "c1")
    # the board evaluated another revision (another host with the same name and version)
    assert not board_cards._tagged_matches("org/good", "c1", record, "c2")
    assert not board_cards._tagged_matches("org/good", "c1", {**record, "version": "v2"}, "c1")


def test_the_head_files_must_have_their_manifest_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from huggingface_hub import RepoFile

    small = tmp_path / "config.json"
    small.write_text("{}", encoding="utf-8")
    files = {"model.safetensors": "a" * 64, "config.json": board_cards.sha256_file(small)}

    class FakeApi:
        def __init__(self, lfs: str, paths: list[str]) -> None:
            self.lfs, self.paths = lfs, paths

        def get_paths_info(self, model: str, paths: list[str], **_: object) -> list[RepoFile]:
            out = []
            for p in self.paths:
                lfs = {"size": 1, "oid": self.lfs, "pointerSize": 1} if p.endswith("s") else None
                out.append(RepoFile(path=p, size=1, oid="x", lfs=lfs))
            return out

    monkeypatch.setattr(board_cards, "hf_hub_download", lambda *a, **k: str(small))
    both = list(files)
    assert board_cards._head_holds(FakeApi("a" * 64, both), "org/m", "h", files)
    assert not board_cards._head_holds(FakeApi("b" * 64, both), "org/m", "h", files)  # weights
    assert not board_cards._head_holds(FakeApi("a" * 64, both[:1]), "org/m", "h", files)  # gone
    small.write_text("{ }", encoding="utf-8")  # a small file changed at the head
    assert not board_cards._head_holds(FakeApi("a" * 64, both), "org/m", "h", files)
    assert not board_cards._head_holds(FakeApi("a" * 64, both), "org/m", "h", {})


@pytest.mark.parametrize("error", ["http", "network"])
def test_a_hub_error_stops_only_its_model(
    error: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from types import SimpleNamespace

    class FakeApi:
        def list_repo_refs(self, repo: str, **_: object) -> SimpleNamespace:
            return SimpleNamespace(tags=[SimpleNamespace(name="s1", target_commit="c")])

        def model_info(self, model: str) -> None:
            if error == "http":
                raise OSError("503 Service Unavailable")  # HfHubHTTPError is an OSError
            raise board_cards._http.ConnectError("503 connection refused")  # not an OSError

    rows = [
        {"model": "org/a", "version": "v1", "revision": "r1"},  # its Hub lookup fails
        {"model": "org/b", "version": "v1"},  # still processed: skipped, no revision
    ]
    board = {"spec": {"name": "toy"}, "protocol": {"ref": "toy/p@v1", "sha256": "h"}}
    monkeypatch.setattr(board_cards, "HfApi", FakeApi)
    monkeypatch.setattr(board_cards, "_board", lambda repo, snapshot: (board, rows))
    monkeypatch.setattr(board_cards, "load_protocol", lambda ref: SimpleNamespace(identity=dict))
    monkeypatch.setattr(board_cards, "canonical_hash", lambda doc: "h")
    monkeypatch.setattr("sys.argv", ["board_cards.py", "org/results", "--snapshot", "s1"])
    with pytest.raises(SystemExit, match="1 models failed"):
        board_cards.main()
    out = capsys.readouterr().out
    assert "failed org/a: 503" in out and "skip org/b: the row has no host revision" in out
    assert "2 models: 0 changed, 1 skipped, 1 failed" in out


def test_a_model_on_two_boards_gets_both_in_one_readme(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from types import SimpleNamespace

    uploads: list[dict[str, object]] = []

    class FakeApi:
        def list_repo_refs(self, repo: str, **_: object) -> SimpleNamespace:
            return SimpleNamespace(tags=[SimpleNamespace(name="s1", target_commit="c")])

        def model_info(self, model: str) -> SimpleNamespace:
            return SimpleNamespace(sha="head")

        def upload_file(self, **kwargs: object) -> None:
            uploads.append(kwargs)

    rows = {
        "org/rad": [
            {"model": "org/a", "version": "v1", "revision": "r1", "score": 1},
            {"model": "org/b", "version": "v1", "revision": "r1"},
        ],
        "org/slake": [
            {"model": "org/a", "version": "v1", "revision": "r1", "score": 2},
            {"model": "org/b", "version": "v2", "revision": "r2"},
        ],  # another version
    }

    def fake_board(repo: str, snapshot: str) -> tuple[dict[str, object], list[dict[str, str]]]:
        board = {"spec": {"name": repo[4:]}, "protocol": {"ref": f"{repo}/p@v1", "sha256": "h"}}
        return board, rows[repo]

    def fake_text(
        repo: str, filename: str, revision: str, repo_type: str | None = None
    ) -> str | None:
        texts = {"manifest.json": '{"version": "v1"}', "card.yaml": "{}", "README.md": "old"}
        return texts.get(filename)  # no training record

    card = SimpleNamespace(name="org/a", version="v1")
    monkeypatch.setattr(board_cards, "HfApi", FakeApi)
    monkeypatch.setattr(board_cards, "HOST_MANIFEST", "manifest.json")
    monkeypatch.setattr(board_cards, "CARD_NAME", "card.yaml")
    monkeypatch.setattr(board_cards, "README_NAME", "README.md")
    monkeypatch.setattr(board_cards, "_board", fake_board)
    monkeypatch.setattr(board_cards, "_text", fake_text)
    monkeypatch.setattr(board_cards, "_tagged_matches", lambda *a: True)
    monkeypatch.setattr(board_cards, "_head_holds", lambda *a: True)
    monkeypatch.setattr(board_cards, "load_protocol", lambda ref: SimpleNamespace(identity=dict))
    monkeypatch.setattr(board_cards, "canonical_hash", lambda doc: "h")
    monkeypatch.setattr(board_cards.ModelCard, "parse", lambda *a, **k: card)
    monkeypatch.setattr(
        board_cards, "board_results", lambda row, p, **k: [f"{k['repo']}={row['score']}"]
    )
    monkeypatch.setattr(board_cards, "export_readme", lambda c, results, t: " ".join(results))
    monkeypatch.setattr(board_cards, "HubCard", lambda text: SimpleNamespace(validate=dict))
    argv = ["board_cards.py", "org/rad", "org/slake", "org/rad", "--snapshot", "s1", "--apply"]
    monkeypatch.setattr("sys.argv", argv)
    board_cards.main()
    out = capsys.readouterr().out
    assert "skip org/b: the boards evaluated other versions or revisions of it" in out
    assert "2 models: 1 changed, 1 skipped, 0 failed" in out
    [upload] = uploads
    assert upload["repo_id"] == "org/a" and upload["path_or_fileobj"] == b"org/rad=1 org/slake=2"
    assert upload["commit_message"] == "Results of the rad and slake boards s1"
