"""The release test of the catalog (scripts/catalog_check.py)."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "catalog_check", ROOT / "scripts" / "catalog_check.py"
)
assert _spec and _spec.loader
catalog_check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(catalog_check)


def test_compare_names_each_difference() -> None:
    local = {"a.yaml": "1", "b.yaml": "2", "c.yaml": "3"}
    published = {"a.yaml": "1", "b.yaml": "9", "d.yaml": "4"}
    assert catalog_check.compare(local, published) == [
        "not published: c.yaml",
        "published only: d.yaml",
        "differs: b.yaml",
    ]


def test_local_files_leave_out_what_is_never_published(tmp_path: Path) -> None:
    for name in ("card.yaml", ".gitattributes", ".github/workflows/check.yml"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    assert list(catalog_check.local_files(tmp_path)) == ["card.yaml"]
