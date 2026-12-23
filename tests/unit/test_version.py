"""The version recorded by runs is the one of the code that runs (#418)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

import tysirai

PYPROJECT = Path(__file__).parents[2] / "pyproject.toml"


def test_the_version_of_a_checkout_is_its_pyproject() -> None:
    assert tysirai.__version__ == tomllib.loads(PYPROJECT.read_text("utf-8"))["project"]["version"]


def test_an_old_editable_install_does_not_change_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tysirai, "version", lambda name: "0.0.5")  # metadata of an old install
    assert tysirai._version() == tysirai.__version__ != "0.0.5"


def test_records_use_the_same_version(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.metadata

    from tysirai.core.model import _framework_version
    from tysirai.models.export import _versions
    from tysirai.runs.provenance import _version

    real = importlib.metadata.version
    monkeypatch.setattr(
        importlib.metadata, "version", lambda n: "0.0.5" if n == "tysirai" else real(n)
    )
    assert _framework_version() == _version("tysirai") == _versions()["tysirai"]
    assert _framework_version() == tysirai.__version__


def test_the_environment_records_every_installed_direct_dependency() -> None:
    from importlib.metadata import version

    from tysirai.runs.provenance import dependencies, environment

    deps = dependencies()
    assert deps["torch"] == version("torch") and deps["typer"] == version("typer")
    assert all(isinstance(v, str) for v in deps.values())
    assert environment("cpu")["dependencies"] == deps
