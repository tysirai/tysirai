"""docs/reference/cli.md lists every command of the command line."""

from __future__ import annotations

from pathlib import Path

import typer

from tysirai.cli.main import app

DOC = Path(__file__).resolve().parents[2] / "docs" / "reference" / "cli.md"


def _commands(command: object, prefix: str = "") -> list[str]:
    children = getattr(command, "commands", {})
    if not children:
        return [prefix.strip()]
    found: list[str] = []
    for name, child in children.items():
        found += _commands(child, f"{prefix}{name} ")
    return found


def test_every_command_is_in_the_cli_page() -> None:
    text = DOC.read_text(encoding="utf-8")
    commands = _commands(typer.main.get_command(app))
    assert {"validate", "describe", "render", "models get"} <= set(commands)
    missing = [c for c in commands if f"`tysirai {c}" not in text]
    assert not missing, f"docs/reference/cli.md does not list {missing}"
