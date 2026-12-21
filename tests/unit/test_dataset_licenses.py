"""The dataset-licenses pages written from the catalog cards match the cards."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]


@pytest.mark.skipif(not (ROOT / "catalog" / "datasets").is_dir(), reason="no catalog checkout")
def test_pages_match_the_cards() -> None:
    script = ROOT / "scripts" / "dataset_licenses.py"
    result = subprocess.run(
        [sys.executable, str(script), "--check"], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
