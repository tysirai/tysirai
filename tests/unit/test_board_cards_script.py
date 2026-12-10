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
