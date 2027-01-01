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


def test_untrusted_code_is_refused_before_any_type_is_resolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tysirai.core import graph as graph_module

    def never(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a node type was resolved")

    monkeypatch.setattr(graph_module.Graph, "build", never)
    checks = doctor._graph(stack("mypkg.mod.Thing@1"), trust_code=False)
    assert [c.status for c in checks] == ["fail"] and "--trust-code" in (checks[0].fix or "")


def test_a_video_frame_goes_to_the_declared_input_names(monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai.runtime import sources

    class OneFrame:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def __iter__(self) -> Any:
            yield {"images": torch.zeros(1, 3, 4, 6, dtype=torch.uint8), "frames": torch.zeros(1)}

    monkeypatch.setattr(sources, "Video1", OneFrame)
    inputs, check = doctor._inputs({"photo": "image"}, "rtsp://user:secret@camera/live?token=t")
    assert inputs is not None and set(inputs) == {"photo"} and check.status == "ok"
    assert "secret" not in check.detail and "token" not in check.detail


def test_an_unknown_device_type_is_a_failed_check() -> None:
    checks = doctor.diagnose(stack(), device="nodevice:0")
    assert checks[0].status == "fail" and checks[-1].area == "packages"


def test_the_placement_of_the_stack_is_applied() -> None:
    placed = stack()
    placed["runtime"] = {"placement": {"nope": "cpu"}}
    checks = doctor.diagnose(placed, device="cpu", repeats=1)  # a wrong name in the graph
    assert checks[-1].area == "graph" and "no node or component" in checks[-1].detail
    checks = doctor.diagnose(stack(), device="cpu", repeats=1, place={"nope": "cpu"})
    assert checks[-1].area == "resources" and "no node or component" in checks[-1].detail


def test_the_weights_are_checked_on_the_device_of_each_placed_node(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tysirai import devices

    free = {"cuda:1": 2**29}  # 0.5 GB free on the placed GPU
    monkeypatch.setattr(devices, "as_device", lambda d: torch.device(d))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (free[str(d)], 2**34))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)  # the GPUs of this machine
    placed = stack("doctortest.External@1")
    placed["runtime"] = {"placement": {"light": "cuda:1"}}
    resource = next(c for c in doctor.diagnose(placed, device="cpu") if c.area == "resources")
    assert resource.status == "fail" and "on cuda:1" in resource.detail
    free["cuda:1"] = 2**31  # 2 GB: fits, although nothing is on the default device
    resource = next(c for c in doctor.diagnose(placed, device="cpu") if c.area == "resources")
    assert resource.status == "ok" and resource.detail == "1.00 GB of weights"


def test_place_and_a_cuda_alias_count_on_one_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai import devices

    monkeypatch.setattr(devices, "as_device", lambda d: torch.device(d))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(doctor, "_machine", lambda device: [doctor.Check("machine", "ok", "")])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (3 * 2**29, 2**34))  # 1.5 GB
    two = stack("doctortest.External@1")
    two["nodes"]["dark"] = {"type": "doctortest.External@1", "inputs": {"images": "images"}}
    two["outputs"]["other"] = "dark:mean"
    checks = doctor.diagnose(two, device="cuda", place={"dark": "cuda:0"})
    resource = next(c for c in checks if c.area == "resources")
    assert (
        resource.status == "fail"
        and "2.00 GB of weights, 1.50 GB free on cuda:0" in resource.detail
    )


class _Held:  # a tensor of 1 GB held on a GPU, for a fake device map
    def __init__(self, device: str) -> None:
        self.device = device

    def numel(self) -> int:
        return 2**30

    def element_size(self) -> int:
        return 1


@register_node("doctortest.Mapped@1")
class Mapped(Brightness):
    """A node whose loader spreads 2 GB over two GPUs (`device_map`)."""

    device_map = "auto"

    def external_size(self) -> dict[str, int]:
        self.load()  # as vlm.External does
        return {"weights_bytes": 2**31}

    def load(self) -> tuple[Any, None]:
        held = [_Held("cuda:0"), _Held("cuda:1")]
        model = type("M", (), {"parameters": lambda s: iter(held), "buffers": lambda s: iter([])})
        return model(), None


def test_weights_spread_by_a_device_map_are_charged_where_they_are(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tysirai import devices

    monkeypatch.setattr(devices, "as_device", lambda d: torch.device(d))
    monkeypatch.setattr(doctor, "_machine", lambda device: [doctor.Check("machine", "ok", "")])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (3 * 2**29, 2**34))  # 1.5 GB each
    checks = doctor.diagnose(stack("doctortest.Mapped@1"), device="cuda:0")
    resource = next(c for c in checks if c.area == "resources")
    assert resource.status == "ok" and resource.detail == "2.00 GB of weights"


def test_a_device_map_is_not_loaded_without_an_input(monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai import devices

    def refused(self: Mapped) -> None:
        raise AssertionError("loaded with no frame to run")

    warned = doctor.Check("input", "warn", "no synthetic value", "give --input")
    monkeypatch.setattr(devices, "as_device", lambda d: torch.device(d))
    monkeypatch.setattr(doctor, "_machine", lambda device: [doctor.Check("machine", "ok", "")])
    monkeypatch.setattr(doctor, "_inputs", lambda kinds, source: (None, warned))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda d: (3 * 2**29, 2**34))
    monkeypatch.setattr(Mapped, "load", refused)
    checks = doctor.diagnose(stack("doctortest.Mapped@1"), device="cuda:0")
    resource = next(c for c in checks if c.area == "resources")
    assert resource.status == "warn" and "not sized" in resource.detail


def test_a_missing_stack_and_bad_repeats(tmp_path: Path) -> None:
    checks = doctor.diagnose(tmp_path / "none.json", device="cpu")
    assert checks[-1].area == "graph" and checks[-1].status == "fail" and checks[-1].fix
    with pytest.raises(ValueError, match="repeats"):
        doctor.diagnose(stack(), device="cpu", repeats=0)


def test_every_problem_comes_with_a_fix() -> None:
    for checks in (
        doctor.diagnose(stack("doctortest.Tracker@1"), device="cpu", repeats=1),
        doctor.diagnose(stack(), device="cpu", fps=1e9, repeats=1),
        doctor.diagnose(stack("mypkg.mod.Thing@1"), device="cpu"),
    ):
        assert all(c.fix for c in checks if c.status != "ok"), checks


def test_a_placed_device_of_another_backend_is_probed_before_any_load() -> None:
    if torch.backends.mps.is_available():
        pytest.skip("this machine has the MPS backend")
    checks = doctor.diagnose(stack(), device="cpu", place={"light": "mps"})
    assert checks[-1].status == "fail" and checks[-1].detail.startswith("placement:")
