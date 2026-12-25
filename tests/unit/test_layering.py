"""The framework does not import the packs, and a pack does not use the private names of another
pack: a pack can then be archived or changed without breaking the rest."""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "tysirai"
PACKS = SRC / "packs"


def _imports(file: Path) -> list[tuple[str, list[str]]]:
    """The absolute modules a file imports from, with the names it takes from each."""
    found = []
    for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.append((node.module, [a.name for a in node.names]))
        elif isinstance(node, ast.Import):
            found += [(a.name, []) for a in node.names]
    return found


def test_the_framework_does_not_import_a_pack() -> None:
    wrong = [
        f"{file.relative_to(SRC)}: {module}"
        for file in SRC.rglob("*.py")
        if not file.is_relative_to(PACKS)
        for module, _ in _imports(file)
        if module.startswith("tysirai.packs.")
    ]
    assert not wrong


def test_a_pack_takes_no_private_name_of_another_pack() -> None:
    wrong = []
    for file in PACKS.rglob("*.py"):
        own = file.relative_to(PACKS).parts[0]
        for module, names in _imports(file):
            parts = module.split(".")
            if parts[:2] == ["tysirai", "packs"] and len(parts) > 2 and parts[2] != own:
                wrong += [
                    f"{file.relative_to(SRC)}: {module}.{n}"
                    for n in names
                    if n.startswith("_") and not n.endswith("__")
                ]
    assert not wrong
