"""Code outside `hosts/` reaches Hugging Face through `hosts/` only (#1147, decision 159)."""

from __future__ import annotations

import ast
from pathlib import Path

import tysirai

PACKAGE = Path(tysirai.__file__).parent
ALLOWED = {"data/share.py"}
"""`data/share.py` is the Hugging Face backend of publishing and opening datasets."""


def _imports(source: str) -> set[str]:
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {name.name for name in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            found |= {f"{node.module}.{name.name}" for name in node.names}
    return {
        name for name in found
        if name.split(".")[0] == "huggingface_hub" or name.startswith("tysirai.hosts.huggingface")
    }  # fmt: skip


def test_only_the_hosts_call_hugging_face() -> None:
    direct = {}
    for file in PACKAGE.rglob("*.py"):
        rel = file.relative_to(PACKAGE).as_posix()
        if not rel.startswith("hosts/") and (names := _imports(file.read_text(encoding="utf-8"))):
            direct[rel] = names
    assert set(direct) == ALLOWED, f"use a function of tysirai.hosts instead: {direct}"
    assert _imports("def f():\n    from tysirai.hosts.huggingface import HuggingFaceHost")
