"""`tysirai doctor` on a small CPU stack (no download): the checks, the fixes and the exit code."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch
from typer.testing import CliRunner

from tysirai import doctor
from tysirai.cli.main import app
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor


@register_node("doctortest.Brightness@1")
class Brightness(Node):
    """The mean value of each image."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H", "W", semantic="image")}
    outputs: ClassVar[dict[str, Port]] = {"mean": Tensor("B", "D", semantic="features")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"mean": inputs["images"].float().mean(dim=(1, 2, 3))[:, None]}


@register_node("doctortest.Tracker@1")
class Tracker(Node):
    """A node whose package is not installed."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H", "W", semantic="image")}
    outputs: ClassVar[dict[str, Port]] = {"mean": Tensor("B", "D", semantic="features")}

    def __init__(self) -> None:
        super().__init__()
        raise ModuleNotFoundError("No module named 'supervision'", name="supervision")


def stack(node: str = "doctortest.Brightness@1") -> dict[str, Any]:
    return {
        "schema": "graph/1",
        "inputs": {"images": "image", "frames": "frame_index"},
        "nodes": {"light": {"type": node, "inputs": {"images": "images"}}},
        "outputs": {"mean": "light:mean"},
    }


def test_a_small_stack_passes_with_the_time_per_node() -> None:
    checks = doctor.diagnose(stack(), device="cpu", repeats=1)
    assert not [c for c in checks if c.status == "fail"]
    areas = [c.area for c in checks]
    assert areas[:1] == ["machine"] and "packages" in areas and "resources" in areas
    run = next(c for c in checks if c.area == "dry run")
    assert "frames per second" in run.detail and "light" in run.detail
    slow = doctor.diagnose(stack(), device="cpu", fps=1e9, repeats=1)[-2]  # before the output
    assert slow.status == "warn" and slow.fix is not None and "--every" in slow.fix


def test_a_missing_device_and_package_are_both_reported_with_their_fix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_device(device: str) -> None:
        raise RuntimeError("no such device")

    monkeypatch.setattr(doctor, "_probe", no_device)
    checks = doctor.diagnose(stack("doctortest.Tracker@1"), device="cpu")
    failed = {c.area: c for c in checks if c.status == "fail"}
    assert set(failed) == {"machine", "packages"}
    assert "--device cpu" in (failed["machine"].fix or "")
    assert failed["packages"].fix == 'pip install "tysirai[tracking]"'
    assert checks[-1].area == "packages"  # nothing runs on a device that is not there


def test_a_stack_with_components_is_checked_by_its_build() -> None:
    from tysirai.doctor import _graph

    doc = stack()
    doc["nodes"]["det"] = {"type": "graph", "source": "tysirai/Nothing@v1"}  # not loaded here
    checks = _graph(doc, trust_code=False)
    assert [c.status for c in checks] == ["ok"]


def test_an_invalid_stack_fails_before_the_build() -> None:
    bad = stack()
    bad["nodes"]["light"]["inputs"] = {"images": "nope:out"}
    checks = doctor.diagnose(bad, device="cpu")
    assert checks[-1].area == "graph" and checks[-1].status == "fail"


def test_the_command_exits_with_an_error_when_a_check_fails(tmp_path: Path) -> None:
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(stack()), encoding="utf-8")
    bad.write_text(json.dumps(stack("doctortest.Tracker@1")), encoding="utf-8")
    runner = CliRunner()
    ok = runner.invoke(app, ["doctor", str(good), "--device", "cpu", "--json"])
    assert ok.exit_code == 0, ok.output
    assert {c["status"] for c in json.loads(ok.output)} <= {"ok", "warn"}
    failed = runner.invoke(app, ["doctor", str(bad), "--device", "cpu"])
    assert failed.exit_code == 1 and 'pip install "tysirai[tracking]"' in failed.output


def test_a_tensor_input_kind_without_a_synthetic_value_asks_for_an_input() -> None:
    inputs, check = doctor._inputs({"x": "features"}, None)
    assert inputs is None and check.status == "warn" and "--input" in (check.fix or "")
    assert torch.equal(doctor._inputs({"f": "frame_index"}, None)[0]["f"], torch.zeros(1).long())


@register_node("doctortest.External@1")
class External(Brightness):
    """A node that loads its own weights, out of its state dict."""

    def external_size(self) -> dict[str, int]:
        return {"parameters": 2**28, "weights_bytes": 2**30}


def test_the_weights_a_node_loads_itself_are_counted() -> None:
    checks = doctor.diagnose(stack("doctortest.External@1"), device="cpu", repeats=1)
    assert next(c for c in checks if c.area == "resources").detail == "1.00 GB of weights"
