"""Packaging checks: version, command line entry point, extras declared by packs."""

import ast
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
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


def test_the_exit_waits_for_the_gpu_that_was_used(monkeypatch: pytest.MonkeyPatch) -> None:
    waited, used = [], False

    def synchronize(device: int) -> None:
        waited.append(device)
        if device == 0:
            raise RuntimeError("a device in error")

    cuda = SimpleNamespace(
        is_initialized=lambda: used, device_count=lambda: 2, synchronize=synchronize
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    tysirai._wait_for_gpu()
    assert waited == []  # a process that did not use the GPU does not start it at the exit
    used = True
    tysirai._wait_for_gpu()
    assert waited == [0, 1]
    monkeypatch.delitem(sys.modules, "torch")
    tysirai._wait_for_gpu()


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


def test_the_lock_keeps_the_face_extra_on_opencv_5() -> None:
    # The age board crops faces with cv2.warpAffine, which gives other pixels on OpenCV 4 (#545)
    if not (ROOT / "uv.lock").exists():
        pytest.skip("no uv.lock (source distribution)")
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    locked = [p["version"] for p in lock["package"] if p["name"] == "opencv-python-headless"]
    (package,) = [p for p in lock["package"] if p["name"] == "tysirai"]
    versions = [
        # uv leaves out the version when only one is locked
        d.get("version") or locked[0]
        for d in package["optional-dependencies"]["face"]
        if d["name"] == "opencv-python-headless"
    ]
    # only OpenCV 5 was checked against the published results; a new major needs a new check
    assert versions and all(v.split(".")[0] == "5" for v in versions), versions


def test_the_data_part_uses_no_private_name_of_the_evaluation() -> None:  # #1044
    root = Path(tysirai.__file__).parent / "data"
    private = [
        f"{path.name}: {node.module}.{alias.name}"
        for path in root.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ImportFrom)
        and (node.module or "").startswith(("tysirai.eval", "eval"))  # `from ..eval` too
        for alias in node.names
        if alias.name.startswith("_")
    ]
    assert private == []
