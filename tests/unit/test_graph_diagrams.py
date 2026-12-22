"""The Mermaid diagrams in the docs match their graph files."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts" / "graph_diagrams.py"
_spec = importlib.util.spec_from_file_location("graph_diagrams", SCRIPT)
assert _spec is not None and _spec.loader is not None
diagrams = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(diagrams)


def test_diagrams_match_the_graph_files() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_a_block_is_written_and_a_file_outside_the_repository_is_refused() -> None:
    page = "a\n<!-- graph: examples/classifier.json -->\nold\n<!-- /graph -->\nb\n"
    out = diagrams.render(page)
    assert out.startswith("a\n<!-- graph: examples/classifier.json -->\n```mermaid\nflowchart")
    assert out.endswith("```\n<!-- /graph -->\nb\n") and "old" not in out
    assert diagrams.render(out) == out
    with pytest.raises(SystemExit, match="is not closed"):
        diagrams.render("<!-- graph: examples/classifier.json -->\nold\n")


def test_check_finds_a_stale_diagram_and_an_outside_file_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    (root / "g.json").write_bytes((ROOT / "examples" / "classifier.json").read_bytes())
    shutil.copy(root / "g.json", tmp_path / "outside.json")  # exists, but not in the repository
    page = root / "docs" / "p.md"
    page.write_text("<!-- graph: g.json -->\nold\n<!-- /graph -->\n", encoding="utf-8")
    monkeypatch.setattr(diagrams, "ROOT", root)
    monkeypatch.setattr(sys, "argv", ["graph_diagrams.py", "--check"])
    assert diagrams.main() == 1  # stale
    monkeypatch.setattr(sys, "argv", ["graph_diagrams.py"])
    assert diagrams.main() == 0 and "flowchart" in page.read_text(encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["graph_diagrams.py", "--check"])
    assert diagrams.main() == 0
    with pytest.raises(SystemExit, match="not a file of the repository"):
        diagrams.render("<!-- graph: ../outside.json -->\n<!-- /graph -->")


def test_the_quickstart_graph_file_is_the_one_shown() -> None:
    page = (ROOT / "docs" / "start" / "quickstart.md").read_text(encoding="utf-8")
    shown = json.loads(re.search(r"```json\n(.*?)```", page, re.S)[1])
    assert shown == json.loads((ROOT / "examples" / "quickstart.json").read_text(encoding="utf-8"))
