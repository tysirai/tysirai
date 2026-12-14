"""tysirai.devices: one set of functions for every accelerator, checked with fake devices."""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest
import torch

from tysirai import devices


class FakeDevice:
    """The functions TysirAI calls on `torch.cuda`, `torch.npu`, `torch.xpu` and `torch.mps`."""

    def __init__(self, available: bool = True) -> None:
        self.available, self.calls = available, []
        self.state = [torch.tensor([1, 2], dtype=torch.uint8)]

    def is_available(self) -> bool:
        return self.available

    def synchronize(self, device: Any = None) -> None:
        self.calls.append(("synchronize", device))

    def reset_peak_memory_stats(self, device: Any) -> None:
        self.calls.append(("reset", device))

    def max_memory_allocated(self, device: Any) -> int:
        return 3 * 2**30

    def get_device_name(self, index: int | None) -> str:
        return f"Fake {index}"

    def current_device(self) -> int:
        return 1

    def get_rng_state_all(self) -> list[torch.Tensor]:
        return self.state

    def set_rng_state_all(self, state: list[torch.Tensor]) -> None:
        self.state = state


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> dict[str, FakeDevice]:
    """Only an Ascend NPU is available; CUDA, XPU and MPS exist but have no device."""
    found = {"cuda": FakeDevice(False), "npu": FakeDevice(), "xpu": FakeDevice(False),
             "mps": FakeDevice(False)}  # fmt: skip
    npu = types.ModuleType("torch_npu")
    npu.__version__ = "2.6.0"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch_npu", npu)
    monkeypatch.setattr(torch, "get_device_module", lambda kind: found[kind])
    # devices.py asks torch.backends.mps, so a Mac would otherwise find its real GPU
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: found["mps"].available)
    monkeypatch.setattr(devices, "_PHYSICAL", {})  # the xpustat devices found by energy_j
    return found


def fake_xpustat(stats, counters, asked):
    """An xpustat whose `query_all` gives `stats` and whose `read` gives `counters[device]`."""

    def query_all(vendors=None):
        asked.append(vendors)
        return stats

    def read(device, fields=("energy_j", "power_w")):
        assert fields == ("energy_j",)
        return {"t": 0.0, "energy_j": counters[device]}

    return types.SimpleNamespace(query_all=query_all, read=read)


def test_the_default_device_is_the_first_available_accelerator(fake) -> None:
    assert devices.default_device() == "npu"
    fake["cuda"].available = True
    assert devices.default_device() == "cuda"
    fake["cuda"].available = fake["npu"].available = False
    assert devices.default_device() == "cpu"


def test_timing_memory_and_name_go_to_the_module_of_the_device(fake) -> None:
    # torch.device parses "npu" only once the real torch_npu is loaded, so XPU stands in here
    xpu = fake["xpu"]
    xpu.available = True
    devices.synchronize("xpu:1")
    devices.reset_peak_memory("xpu:1")
    assert xpu.calls == [("synchronize", torch.device("xpu:1")), ("reset", torch.device("xpu:1"))]
    assert devices.peak_memory_gb("xpu:1") == 3.0
    assert devices.device_name("xpu:1") == "Fake 1"
    assert devices.device_name("xpu") == "Fake None"  # no index: the current device
    devices.synchronize("cuda")  # not available: nothing is called
    assert fake["cuda"].calls == [] and devices.peak_memory_gb("cuda") is None


def test_the_run_record_names_any_accelerator(fake, monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai.runs.provenance import environment

    fake["xpu"].available = True
    monkeypatch.setattr(torch.version, "xpu", "20250101", raising=False)
    record = environment("xpu:0")
    assert record["gpu"] == "Fake 0" and record["xpu"] == "20250101"
    assert "gpu" not in environment("cpu")


def test_the_cpu_needs_no_accelerator() -> None:
    devices.synchronize("cpu")
    devices.reset_peak_memory("cpu")
    assert devices.peak_memory_gb("cpu") is None
    assert devices.device_name("cpu") == "cpu" and devices.runtime("cpu") == {}


def test_random_states_round_trip_and_old_checkpoints_still_load(fake) -> None:
    states = devices.get_rng_states()
    assert list(states) == ["npu"]  # only the available types
    fake["npu"].state = []
    devices.set_rng_states(states)
    assert fake["npu"].state[0].tolist() == [1, 2]
    devices.set_rng_states({"cuda": [torch.zeros(2)]})  # an old cuda_rng, no CUDA here: ignored
    assert fake["cuda"].state[0].tolist() == [1, 2]


def test_states_of_devices_not_here_are_dropped_with_a_warning(fake) -> None:
    fake["npu"].device_count = lambda: 1  # type: ignore[attr-defined]
    two = [torch.tensor([3], dtype=torch.uint8), torch.tensor([4], dtype=torch.uint8)]
    with pytest.warns(UserWarning, match="2 npu random states saved, 1 devices here"):
        devices.set_rng_states({"npu": two})
    assert [t.tolist() for t in fake["npu"].state] == [[3]]


def test_mps_is_found_without_is_available(fake, monkeypatch: pytest.MonkeyPatch) -> None:
    fake["npu"].available = False
    del FakeDevice.is_available  # torch.mps of PyTorch 2.4
    try:
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        assert devices.default_device() == "mps"
    finally:
        FakeDevice.is_available = lambda self: self.available  # type: ignore[method-assign]


def test_an_npu_string_registers_torch_npu_first(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(devices, "_module", lambda kind: seen.append(f"register {kind}"))
    monkeypatch.setattr(torch, "device", lambda name: seen.append(f"parse {name}") or name)
    devices.as_device("cuda:1")
    assert seen == ["parse cuda:1"]  # no registration for another type
    seen.clear()
    devices.as_device("npu:0")
    assert seen == ["register npu", "parse npu:0"]


def test_a_torch_npu_that_refuses_the_host_counts_as_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(name: str) -> None:
        raise RuntimeError("torch_npu cannot run next to CUDA")

    monkeypatch.setattr(devices.importlib, "import_module", refuse)
    assert devices._module("npu") is None and not devices._available("npu")


def test_a_failing_random_state_skips_that_device(fake) -> None:
    def broken() -> list[torch.Tensor]:
        raise RuntimeError("the driver refused")

    fake["xpu"].available = True
    fake["xpu"].get_rng_state_all = broken  # type: ignore[method-assign]
    assert list(devices.get_rng_states("cpu")) == ["npu"]  # xpu is not used by the run
    with pytest.raises(RuntimeError, match="driver"):
        devices.get_rng_states("xpu:0")  # the device of the run: no checkpoint without it


def test_energy_is_read_from_the_xpustat_device_of_the_torch_device(
    fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake["cuda"].available, fake["npu"].available = True, False
    stats = [
        types.SimpleNamespace(torch_device=f"cuda:{i}", vendor="nvidia", index_label=str(i))
        for i in range(3)
    ]
    counters = {"nvidia:0": 12, "nvidia:1": 99.5, "nvidia:2": None}  # nvidia:2: no counter
    asked: list = []
    monkeypatch.setitem(sys.modules, "xpustat", fake_xpustat(stats, counters, asked))
    assert devices.energy_j("cuda:0") == 12.0
    assert devices.energy_j("cuda") == 99.5  # the current device
    assert devices.energy_j("cuda:2") is None and devices.energy_j("cuda:3") is None
    counters["nvidia:0"] = 15
    assert devices.energy_j("cuda:0") == 15.0  # a new reading, the device found once
    assert asked == [["nvidia", "amd", "hygon"]] * 4  # one query per torch device
    assert devices.energy_j("cpu") is None and devices.energy_j("xpu:0") is None  # no device

    def broken(vendors=None):
        raise RuntimeError("tool failed")

    monkeypatch.setattr(devices, "_PHYSICAL", {})
    monkeypatch.setitem(sys.modules, "xpustat", types.SimpleNamespace(query_all=broken))
    with pytest.warns(UserWarning, match="energy of cuda:0 not read: tool failed"):
        assert devices.energy_j("cuda:0") is None
    assert devices._PHYSICAL == {}  # a failed query is tried again next time
    late: list = []  # a backend that fails gives no device, then recovers
    asked = []
    monkeypatch.setitem(sys.modules, "xpustat", fake_xpustat(late, counters, asked))
    assert devices.energy_j("cuda:0") is None and devices._PHYSICAL == {}
    late.extend(stats)
    assert devices.energy_j("cuda:0") == 15.0 and len(asked) == 2
    monkeypatch.setitem(sys.modules, "xpustat", None)  # not installed
    assert devices.energy_j("cuda:0") is None


def test_energy_follows_the_uuid_when_nvml_and_cuda_orders_differ(
    fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake["cuda"].available, fake["npu"].available = True, False
    uuids = {0: "aaaa-0000", 1: "bbbb-1111"}
    fake["cuda"].get_device_properties = lambda i: types.SimpleNamespace(uuid=uuids[i])  # type: ignore[attr-defined]
    stats = [  # the NVML order: the GPU that CUDA calls 1 comes first
        types.SimpleNamespace(
            torch_device="cuda:0", uuid="GPU-BBBB-1111", vendor="nvidia", index_label="0"
        ),
        types.SimpleNamespace(
            torch_device="cuda:1", uuid="GPU-AAAA-0000", vendor="nvidia", index_label="1"
        ),
    ]
    counters = {"nvidia:0": 7.0, "nvidia:1": 3.0}
    monkeypatch.setitem(sys.modules, "xpustat", fake_xpustat(stats, counters, []))
    assert devices.energy_j("cuda:0") == 3.0 and devices.energy_j("cuda:1") == 7.0
    monkeypatch.setattr(devices, "_PHYSICAL", {})
    uuids[0] = "cccc-2222"  # no xpustat device with this UUID: no reading, not another GPU's
    assert devices.energy_j("cuda:0") is None
