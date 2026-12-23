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

import typer

SNAPSHOT = Path(__file__).with_name("stability.json")
HOW = "for an addition: TYSIRAI_STABILITY_UPDATE=1 pytest tests/unit/test_stability.py"


def _args(function: Any) -> list[str]:
    """The parameters in order; a keyword-only one (or `*args`, `**kwargs`) starts with `*`."""
    positional = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    return [
        name if p.kind in positional else f"*{name}"
        for name, p in inspect.signature(function).parameters.items()
    ]


def _python() -> dict[str, list[str]]:
    import tysirai
    from tysirai.api import rebuild_model

    names = {n: _args(f) if callable(f := getattr(tysirai, n)) else [] for n in tysirai.__all__}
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
        found[prefix.strip()] = sorted(o for p in command.params for o in p.opts)
        for name, child in getattr(command, "commands", {}).items():
            walk(child, f"{prefix}{name} ")

    walk(typer.main.get_command(app), "")
    return found


def _endpoints() -> dict[str, list[str]]:
    from fastapi.routing import APIRoute

    from tysirai.http_api import create_app

    # shortcut: names and arguments only, not the fields of the answers; add the response
    # schemas when an endpoint has a documented response model
    return {
        f"{method} {r.path}": sorted(inspect.signature(r.endpoint).parameters)
        for r in create_app("token").routes
        if isinstance(r, APIRoute) and r.path.startswith("/api/")
        for method in sorted(r.methods or ())
    }


def _now() -> dict[str, dict[str, list[str]]]:
    import importlib.util

    now = {"python": _python(), "service": _service(), "commands": _commands()}
    if importlib.util.find_spec("fastapi") is not None:  # the api extra
        now["endpoints"] = _endpoints()
    return now


def _removed(kept: dict[str, list[str]], now: dict[str, list[str]]) -> list[str]:
    out = []
    for name, args in kept.items():
        if name not in now:
            out.append(f"{name or '(root)'}: removed")
        elif missing := [a for a in args if a not in now[name]]:
            out.append(f"{name or '(root)'}: {missing} removed")
    return out


def _moved(kept: dict[str, list[str]], now: dict[str, list[str]]) -> list[str]:
    """Functions whose positional arguments are no longer the first ones, in the same order."""
    out = []
    for name, args in kept.items():
        before = [a for a in args if not a.startswith("*")]
        after = [a for a in now.get(name, []) if not a.startswith("*")]
        if name in now and after[: len(before)] != before:
            out.append(f"{name}: {before} -> {after}")
    return out


def test_the_public_api_stays() -> None:
    now = _now()
    kept = json.loads(SNAPSHOT.read_text(encoding="utf-8"))  # checked before an update
    removed = [f"{part} {line}" for part in now for line in _removed(kept[part], now[part])]
    assert not removed, f"removed or renamed: {removed}; {HOW}"
    # options and HTTP arguments are sorted names: only function signatures have an order
    moved = [
        f"{part} {line}" for part in ("python", "service") for line in _moved(kept[part], now[part])
    ]
    assert not moved, f"positional arguments moved: {moved}"
    if os.environ.get("TYSIRAI_STABILITY_UPDATE") == "1":
        assert "endpoints" in now, "install the api extra to write the endpoints"
        SNAPSHOT.write_text(
            json.dumps(now, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )


def test_a_removal_is_reported() -> None:
    assert _removed({"a": ["x", "y"], "b": []}, {"a": ["x"]}) == ["a: ['y'] removed", "b: removed"]
    assert _removed({"a": ["x"]}, {"a": ["x", "z"], "c": []}) == []  # additions are allowed
    assert _moved({"f": ["a", "b", "*c"]}, {"f": ["a", "b", "x", "*d", "*c"]}) == []
    assert _moved({"f": ["a", "b"]}, {"f": ["b", "a"]}) == ["f: ['a', 'b'] -> ['b', 'a']"]
    assert _moved({"f": ["a", "b"]}, {"f": ["a", "x", "b"]}) != []  # inserted before b


def test_the_service_errors_stay() -> None:
    from tysirai import service

    assert issubclass(service.NotFoundError, service.UsageError)
    assert issubclass(service.UsageError, service.ServiceError)
