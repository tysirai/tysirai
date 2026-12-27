"""The version recorded by runs is the one of the code that runs (#418)."""

from __future__ import annotations

import contextlib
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


def test_the_dtype_of_a_node_that_loads_its_own_weights() -> None:
    import torch

    from tysirai.runs.provenance import precision

    class Own(torch.nn.Module):  # as the VLM nodes: the weights are no parameters of the graph
        dtype = "bfloat16"

        def external_size(self) -> dict[str, int]:
            return {}

    assert precision(Own(), "cpu") == {"dtype": ["bfloat16"], "autocast": None}
    onnx = torch.nn.Identity()
    onnx.external_size = dict
    assert precision(onnx, "cpu")["dtype"] == []
    both = torch.nn.Sequential(Own(), onnx, torch.nn.Linear(1, 1))
    assert precision(both, "cpu")["dtype"] == ["bfloat16", "float32"]


def test_the_environment_records_every_installed_direct_dependency() -> None:
    from importlib.metadata import PackageNotFoundError, requires, version

    from packaging.requirements import Requirement

    from tysirai.runs.provenance import dependencies, environment

    try:
        names = {Requirement(r).name for r in requires("tysirai") or ()}
    except PackageNotFoundError:
        pytest.skip("tysirai is not installed: no metadata to read")
    expected = {}
    for name in names:
        with contextlib.suppress(PackageNotFoundError):  # an extra that is not installed
            expected[name] = version(name)
    deps = dependencies()
    assert deps == expected and "torch" in deps
    assert environment("cpu")["dependencies"] == deps


def test_packages_are_those_that_tysirai_depends_on(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.metadata
    from types import SimpleNamespace

    from tysirai.runs import provenance

    def dist(name: str, version: str, *requires: str) -> SimpleNamespace:
        return SimpleNamespace(metadata={"Name": name}, version=version, requires=list(requires))

    fake = [
        dist("tysirai", "0.1.7", "torch>=2", 'timm; extra == "vision"', 'onnx; extra == "onnx"'),
        dist("torch", "2.9.1", "filelock", "sympy"),
        dist("timm", "1.0", "torch"),
        dist("Filelock", "3.0"),
        dist("sympy", "1.13", "mpmath"),
        dist("my-private-lab-tools", "0.0.1", "torch"),  # installed, but tysirai does not need it
    ]  # onnx and mpmath are not installed
    monkeypatch.setattr(importlib.metadata, "distributions", lambda: iter(fake))
    provenance._closure.cache_clear()
    try:
        found = provenance.packages()
    finally:
        provenance._closure.cache_clear()
    assert found == {"filelock": "3.0", "sympy": "1.13", "timm": "1.0", "torch": "2.9.1"}
