"""The public API of docs/reference/stability.md: removing or renaming a name, argument, command,
option or HTTP endpoint fails here. Additions are allowed.

The names are kept in `stability.json`, next to this file. After an addition, write it again:

    TYSIRAI_STABILITY_UPDATE=1 pytest tests/unit/test_stability.py
"""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from typing import Any

import pytest
import typer

SNAPSHOT = Path(__file__).with_name("stability.json")
HOW = "for an addition: TYSIRAI_STABILITY_UPDATE=1 pytest tests/unit/test_stability.py"


def _args(function: Any) -> list[str]:
    return list(inspect.signature(function).parameters)


def _python() -> dict[str, list[str]]:
    import tysirai
    from tysirai.api import rebuild_model

    names = {
        n: _args(getattr(tysirai, n)) for n in tysirai.__all__ if callable(getattr(tysirai, n))
    }
    return {**names, "api.rebuild_model": _args(rebuild_model)}


def _service() -> dict[str, list[str]]:
    from tysirai import service

    return {
        name: _args(f)
        for name, f in inspect.getmembers(service, inspect.isfunction)
        if not name.startswith("_") and f.__module__ == service.__name__
    }


def _commands() -> dict[str, list[str]]:
    from tysirai.cli.main import app

    found: dict[str, list[str]] = {}

    def walk(command: Any, prefix: str) -> None:
        # the root and the groups have options too (tysirai --version)
        found[prefix.strip()] = sorted(
            o for p in command.params for o in p.opts if o.startswith("--")
        )
        for name, child in getattr(command, "commands", {}).items():
            walk(child, f"{prefix}{name} ")

    walk(typer.main.get_command(app), "")
    return found


def _endpoints() -> dict[str, list[str]]:
    from fastapi.routing import APIRoute

    from tysirai.http_api import create_app

    return {
        f"{sorted(r.methods or ())[0]} {r.path}": sorted(_args(r.endpoint))
        for r in create_app("token").routes
        if isinstance(r, APIRoute) and r.path.startswith("/api/")
    }


def _now() -> dict[str, dict[str, list[str]]]:
    return {
        "python": _python(),
        "service": _service(),
        "commands": _commands(),
        "endpoints": _endpoints(),
    }


def _removed(kept: dict[str, list[str]], now: dict[str, list[str]]) -> list[str]:
    out = []
    for name, args in kept.items():
        if name not in now:
            out.append(f"{name or '(root)'}: removed")
        elif missing := [a for a in args if a not in now[name]]:
            out.append(f"{name or '(root)'}: {missing} removed")
    return out


def test_the_public_api_stays() -> None:
    pytest.importorskip("fastapi")
    now = _now()
    if os.environ.get("TYSIRAI_STABILITY_UPDATE") == "1":
        SNAPSHOT.write_text(
            json.dumps(now, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
    kept = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    removed = [f"{part} {line}" for part in kept for line in _removed(kept[part], now[part])]
    assert not removed, f"removed or renamed: {removed}; {HOW}"


def test_the_first_argument_keeps_its_place() -> None:
    kept = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    now = {"python": _python(), "service": _service()}
    moved = [
        f"{part} {name}"
        for part in now
        for name, args in kept[part].items()
        if args and name in now[part] and now[part][name][:1] != args[:1]
    ]
    assert not moved, f"the first argument changed: {moved}"


def test_a_removal_is_reported() -> None:
    assert _removed({"a": ["x", "y"], "b": []}, {"a": ["x"]}) == ["a: ['y'] removed", "b: removed"]
    assert _removed({"a": ["x"]}, {"a": ["x", "z"], "c": []}) == []  # additions are allowed


def test_the_service_errors_stay() -> None:
    from tysirai import service

    assert issubclass(service.NotFoundError, service.UsageError)
    assert issubclass(service.UsageError, service.ServiceError)
