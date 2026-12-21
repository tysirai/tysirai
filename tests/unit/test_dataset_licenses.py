"""The dataset-licenses pages written from the catalog cards match the cards."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts" / "dataset_licenses.py"
_spec = importlib.util.spec_from_file_location("dataset_licenses", SCRIPT)
assert _spec is not None and _spec.loader is not None
licenses = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(licenses)


def test_pages_match_the_cards() -> None:
    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--check"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_card_text_stays_text(tmp_path: Path) -> None:
    folder = tmp_path / "datasets" / "X"
    folder.mkdir(parents=True)
    card = {
        "name": "org/X",
        "title": "<script>x</script> | two",
        "license": {"name": "Terms", "redistribution": "unstated", "commercial": "forbidden"},
    }
    card["license"]["checked"] = "2026-12-21"  # no url: the name is not a link
    (folder / "card.yaml").write_text(yaml.safe_dump(card), encoding="utf-8")
    row = licenses.render("Toy", ["X"], tmp_path).splitlines()[-3]
    assert "<script>" not in row and "&lt;script&gt;" in row and "\\| two" in row
    assert "| Terms |" in row and "](" not in row
