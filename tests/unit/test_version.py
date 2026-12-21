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
