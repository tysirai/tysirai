# ruff: noqa: E501
"""The public API of docs/reference/stability.md: removing or renaming a name, argument, command or option
fails here. Additions are allowed."""

from __future__ import annotations

import inspect

import typer

import tysirai
from tysirai.api import rebuild_model
from tysirai.cli.main import app

PYTHON = {
    "load": ["name", "hosts", "strict", "trust_code", "overrides"],
    "fetch": ["name", "hosts"],
    "evaluate": [
        "model", "protocol", "device", "batch_size", "limit", "store", "registry",
        "catalogs", "trust_code", "progress", "datasets", "overrides",
    ],
    "load_dataset": ["name", "split", "registry", "catalogs", "rehash"],
}  # fmt: skip

COMMANDS = {
    "": ["--version"],
    "benchmark-latency": ["--dataset", "--device", "--protocol", "--repeats", "--trust-code", "--warmup"],
    "catalog refresh": [],
    "catalog status": ["--json", "--offline"],
    "data list": ["--json"],
    "data scan": ["--json"],
    "describe": ["--json"],
    "evaluate": ["--batch-size", "--datasets", "--device", "--json", "--limit", "--protocol", "--set", "--trust-code"],
    "leaderboard build": ["--json", "--out", "--runs"],
    "mcp": ["--expose", "--http", "--port", "--root"],
    "models check": ["--json", "--trust-code", "--weights"],
    "models get": ["--json"],
    "models rebuild": ["--original", "--trust-code"],
    "render": ["--format", "--output"],
    "runs list": ["--json"],
    "runs merge": ["--json"],
    "validate": ["--json", "--migrate"],
}  # fmt: skip


def _keeps(function: object, names: list[str]) -> None:
    params = list(inspect.signature(function).parameters)  # type: ignore[arg-type]
    assert params[0] == names[0], f"{function}: the first argument is now {params[0]}"
    missing = [n for n in names if n not in params]
    assert not missing, f"{function}: arguments removed {missing}"


SERVICE = {
    "validate": ["file"],
    "describe": ["path"],
    "search": ["query", "kind", "license"],
    "catalog_item": ["name"],
    "literature": ["topic", "dataset", "metric", "year", "status", "query", "limit"],
    "run_details": ["run_id"],
    "board": ["spec"],
    "evaluate": ["name", "protocol", "device", "batch_size", "limit", "trust_code", "datasets"],
    "export": ["name", "out", "to"],
    "train": ["recipe", "out"],
}


def test_the_service_functions_stay() -> None:
    from tysirai import service

    for name, args in SERVICE.items():
        _keeps(getattr(service, name), args)
    assert issubclass(service.NotFoundError, service.UsageError)
    assert issubclass(service.UsageError, service.ServiceError)


def test_the_python_api_stays() -> None:
    assert {"__version__", *PYTHON} <= set(tysirai.__all__)
    for name, args in PYTHON.items():
        _keeps(getattr(tysirai, name), args)
    _keeps(rebuild_model, ["name", "originals", "hosts", "trust_code"])


def test_the_commands_and_options_stay() -> None:
    found: dict[str, set[str]] = {}

    def walk(command: object, prefix: str) -> None:
        # the root and the groups have options too (tysirai --version)
        opts = {o for p in command.params for o in p.opts if o.startswith("--")}  # type: ignore[attr-defined]
        found[prefix.strip()] = opts
        for name, child in getattr(command, "commands", {}).items():
            walk(child, f"{prefix}{name} ")

    walk(typer.main.get_command(app), "")
    for command, options in COMMANDS.items():
        assert command in found, f"command removed: tysirai {command}".rstrip()
        missing = set(options) - found[command]
        assert not missing, f"tysirai {command}: options removed {sorted(missing)}"
