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
