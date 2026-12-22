"""The Mermaid diagrams in the docs match their graph files."""

from __future__ import annotations

import importlib.util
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
    with pytest.raises(SystemExit, match="not a file of the repository"):
        diagrams.render("<!-- graph: ../outside.json -->\n<!-- /graph -->")
