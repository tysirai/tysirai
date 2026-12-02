"""Packaging checks: version, command line entry point, extras declared by packs."""

import tomllib
from pathlib import Path

import yaml
from typer.testing import CliRunner

import tysirai
from tysirai.cli.main import app

ROOT = Path(__file__).resolve().parents[2]


def test_version_is_set() -> None:
    assert tysirai.__version__
    assert tysirai.__version__ != "0.0.0+unknown"


def test_cli_version() -> None:
    result = CliRunner().invoke(app, ["--version"])
    assert result.exit_code == 0
    assert result.output.strip() == f"tysirai {tysirai.__version__}"


def test_packs_require_declared_extras() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = set(pyproject["project"]["optional-dependencies"])
    packs = sorted((ROOT / "src" / "tysirai" / "packs").glob("*/pack.yaml"))
    assert packs, "no pack.yaml found"
    for pack in packs:
        meta = yaml.safe_load(pack.read_text(encoding="utf-8"))
        assert meta["name"] not in extras, f"extra named after pack {meta['name']}"
        missing = set(meta.get("requires", [])) - extras
        assert not missing, f"{pack}: unknown extras {sorted(missing)}"
