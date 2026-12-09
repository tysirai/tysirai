"""docs/cli.md lists every command of the command line."""

from __future__ import annotations

from pathlib import Path

import typer

from tysirai.cli.main import app

DOC = Path(__file__).resolve().parents[2] / "docs" / "cli.md"


def _commands(group: typer.Typer, prefix: str = "") -> list[str]:
    found = [f"{prefix}{c.name}" for c in group.registered_commands if c.name]
    for sub in group.registered_groups:
        found += _commands(sub.typer_instance, f"{prefix}{sub.name} ")
    return found


def test_every_command_is_in_the_cli_page() -> None:
    text = DOC.read_text(encoding="utf-8")
    commands = _commands(app)
    assert len(commands) > 10
    missing = [c for c in commands if f"`tysirai {c}" not in text]
    assert not missing, f"docs/cli.md does not list {missing}"
