"""Public files do not send readers to the design documents, which are not published."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = re.compile(r"\b(TYSIR|TAXONOMY|PLAN)\.md\b")


@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="needs the git checkout, not an archive")
def test_no_reference_to_unpublished_documents() -> None:
    names = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "ls-files",
            "-z",
            "--",
            "src",
            "scripts",
            "docs",
            "tests",
            "README.md",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.split("\0")
    found = [
        f"{name}:{i}"
        for name in names
        if name and not name.startswith("docs/changelog/") and (ROOT / name).is_file()
        for i, line in enumerate(
            (ROOT / name).read_text(encoding="utf-8", errors="ignore").splitlines(), 1
        )
        if PRIVATE.search(line)
    ]
    assert not found, f"link the docs page that holds the rule instead: {found}"
