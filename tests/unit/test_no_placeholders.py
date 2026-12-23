"""No placeholders ship: every module holds code, and every extra installs something (#484)."""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _only_docstring(path: Path) -> bool:
    body = ast.parse(path.read_text(encoding="utf-8")).body
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    return all(isinstance(b, ast.ImportFrom) and b.module == "__future__" for b in body)


def test_no_module_holds_only_a_docstring() -> None:
    empty = [
        p.relative_to(ROOT).as_posix()
        for p in sorted((ROOT / "src" / "tysirai").rglob("*.py"))
        if p.name != "__init__.py" and _only_docstring(p)
    ]
    assert empty == [], "add a module with its code, not before it"


def test_no_extra_is_empty() -> None:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    empty = [name for name, deps in project["optional-dependencies"].items() if not deps]
    assert empty == [], "add an extra with the code that needs it"
