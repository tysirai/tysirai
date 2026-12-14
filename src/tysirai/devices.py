"""Devices of every vendor behind one set of functions (issue #243).

PyTorch gives each accelerator a module with the same functions: `torch.cuda` (NVIDIA, and AMD
with a ROCm build, which uses the `cuda` device type), `torch.npu` (Huawei Ascend, once
`torch_npu` is imported), `torch.xpu` (Intel) and `torch.mps` (Apple). This module finds the
module of a device type and gives the default device, synchronization before a timing, peak
memory, the device name and runtime, and the random state, so the rest of TysirAI names no
vendor. A device is a string, as everywhere in TysirAI (`cuda:0`, `npu:0`, `cpu`).

`energy_j` reads the energy counter of an accelerator with xpustat (the extra `monitor`), which
finds the device of a torch device string for every vendor it reads.

Built on: torch (`torch.get_device_module`), torch_npu when installed, xpustat when installed.
"""

from __future__ import annotations

import importlib
import warnings
from typing import Any

import torch

__all__ = [
    "ACCELERATORS",
    "as_device",
    "default_device",
    "device_name",
    "energy_j",
    "get_rng_states",
    "peak_memory_gb",
    "reset_peak_memory",
    "runtime",
    "set_rng_states",
    "synchronize",
]

ACCELERATORS = ("cuda", "npu", "xpu", "mps")
"""Device types tried by `default_device`, in this order."""
VENDORS = {
    "cuda": ["nvidia", "amd", "hygon"],
    "npu": ["huawei"],
    "xpu": ["intel"],
    "mps": ["apple"],
}
"""The xpustat vendors of each device type (`cuda` is also the type of ROCm builds)."""


def _module(kind: str) -> Any:
    """The torch module of a device type, or None when this PyTorch has no such device."""
    if kind == "cpu":
        return None
    if kind == "npu":
        try:
            importlib.import_module("torch_npu")  # registers torch.npu
        except Exception:  # not installed, or it refuses this host (e.g. a CUDA machine)
            return None
    try:
        return torch.get_device_module(kind)
    except (AttributeError, RuntimeError, ValueError):
        return None


def _available(kind: str) -> bool:
    module = _module(kind)
    try:
        if kind == "mps":  # torch.mps of PyTorch 2.4 has no is_available
            return module is not None and torch.backends.mps.is_available()
        return bool(module is not None and module.is_available())
    except (AttributeError, RuntimeError):
        return False


def as_device(device: str | torch.device) -> torch.device:
    """`torch.device(device)`, after registering `torch_npu` for an `npu` string: PyTorch knows
    the `npu` type only once `torch_npu` is imported. Call it before a model is moved to a
    device given by the user."""
    if isinstance(device, str) and device.split(":", 1)[0] == "npu":
        _module("npu")
    return torch.device(device)


def default_device() -> str:
    """The first available accelerator of `ACCELERATORS`, else `cpu`."""
    return next((kind for kind in ACCELERATORS if _available(kind)), "cpu")


def synchronize(device: str | torch.device) -> None:
    """Wait for the work queued on `device`; nothing on the CPU."""
    kind = as_device(device).type
    if kind == "cpu" or not _available(kind):
        return
    module = _module(kind)
    if kind == "mps":
        module.synchronize()  # one device, no argument
    else:
        module.synchronize(as_device(device))


def reset_peak_memory(device: str | torch.device) -> None:
    """Start a new peak of allocated memory on `device`, when the device reports one."""
    kind = as_device(device).type
    function = getattr(_module(kind), "reset_peak_memory_stats", None)
    if function is not None and _available(kind):
        function(as_device(device))


def peak_memory_gb(device: str | torch.device) -> float | None:
    """The peak of memory allocated by PyTorch on `device` since `reset_peak_memory`, in GiB;
    None on the CPU or a device that does not report it."""
    kind = as_device(device).type
    function = getattr(_module(kind), "max_memory_allocated", None)
    if function is None or not _available(kind):
        return None
    return float(function(as_device(device))) / 2**30


def device_name(device: str | torch.device) -> str:
    """The name of the device (`NVIDIA L4`, `AMD Radeon RX 7900 XTX`), or its type when the
    device gives no name (`cpu`, `mps`)."""
    torch_device = as_device(device)
    function = getattr(_module(torch_device.type), "get_device_name", None)
    if function is None or not _available(torch_device.type):
        return torch_device.type
    return str(function(torch_device.index))  # None: the current device


_PHYSICAL: dict[str, str] = {}
"""The xpustat device (`vendor:index`) of each torch device found so far in this process."""


def energy_j(device: str | torch.device) -> float | None:
    """The energy counter of the accelerator `device`, in joules: the difference of two readings
    is the energy used in between. None on the CPU, without xpustat, or for a device without a
    counter (xpustat reads one for NVIDIA, AMD, Intel and Apple GPUs).

    The xpustat device is found once, by the UUID of the torch device when both report one (the
    NVML order of NVIDIA GPUs may differ from the CUDA order), else by the torch device string.
    Each reading is then `xpustat.read`, which keeps NVML open on NVIDIA.
    """
    torch_device = as_device(device)
    kind = torch_device.type
    if kind not in VENDORS or not _available(kind):
        return None
    try:
        import xpustat
    except ImportError:
        return None
    index = torch_device.index
    if index is None and kind != "mps":
        index = int(_module(kind).current_device())
    wanted = "mps" if kind == "mps" else f"{kind}:{index}"
    try:
        physical = _PHYSICAL.get(wanted)
        if physical is None:  # not found yet: a backend that failed may answer next time
            physical = _physical(xpustat, kind, wanted, _uuid(kind, index))
            if physical is not None:
                _PHYSICAL[wanted] = physical
        value = xpustat.read(physical, fields=("energy_j",))["energy_j"] if physical else None
    except Exception as exc:  # a vendor tool that fails: no energy, not a failed benchmark
        warnings.warn(f"energy of {wanted} not read: {exc}", stacklevel=2)
        return None
    return None if value is None else float(value)


def _physical(xpustat: Any, kind: str, wanted: str, uuid: str | None) -> str | None:
    """The `vendor:index` of the xpustat device of the torch device `wanted`, or None."""
    stats = list(xpustat.query_all(vendors=VENDORS[kind]))
    if uuid is not None and any(_uuid_of(d) for d in stats):
        found = [d for d in stats if _uuid_of(d) == uuid]
    else:
        found = [d for d in stats if d.torch_device == wanted]
    return f"{found[0].vendor}:{found[0].index_label}" if found else None


def _uuid(kind: str, index: int | None) -> str | None:
    """The UUID of a torch device, lower case without a `GPU-` prefix; None when not known."""
    properties = getattr(_module(kind), "get_device_properties", None)
    try:
        uuid = (
            getattr(properties(index), "uuid", None) if properties and index is not None else None
        )
    except (AssertionError, RuntimeError):  # a device the runtime cannot describe
        return None
    return str(uuid).lower().removeprefix("gpu-") if uuid else None


def _uuid_of(stat: Any) -> str | None:
    uuid = getattr(stat, "uuid", None)
    return str(uuid).lower().removeprefix("gpu-") if uuid else None


def runtime(device: str | torch.device) -> dict[str, str]:
    """The runtime of the device: `cuda` or `hip` (a ROCm build) for the `cuda` type, `xpu`,
    or the `torch_npu` version for Ascend; empty on the CPU."""
    kind = as_device(device).type
    found: dict[str, Any] = {}
    if kind == "cuda":
        found = {"cuda": torch.version.cuda, "hip": getattr(torch.version, "hip", None)}
    elif kind == "xpu":
        found = {"xpu": getattr(torch.version, "xpu", None)}
    elif kind == "npu":
        found = {"torch_npu": getattr(importlib.import_module("torch_npu"), "__version__", None)}
    return {key: str(value) for key, value in found.items() if value}


def get_rng_states(used: str | torch.device | None = None) -> dict[str, Any]:
    """The random state of every available accelerator type, for an exact resume. A failure is
    raised for the type of `used`, the device of the run, and skipped for any other type."""
    needed = as_device(used).type if used is not None else None
    states = {}
    for kind in ACCELERATORS:
        if not _available(kind):
            continue
        module = _module(kind)
        get_all = getattr(module, "get_rng_state_all", None)
        try:
            states[kind] = get_all() if get_all is not None else [module.get_rng_state()]
        except Exception:
            if kind == needed:  # without it the resume would not be exact
                raise
            continue  # a backend the run does not use must not stop a checkpoint
    return states


def set_rng_states(states: dict[str, Any]) -> None:
    """Restore the states of `get_rng_states` for the accelerator types available here."""
    for kind, state in states.items():
        if not state or not _available(kind):
            continue
        module = _module(kind)
        count = getattr(module, "device_count", None)
        if callable(count) and len(state) > (seen := count()):  # saved with more devices
            warnings.warn(
                f"{len(state)} {kind} random states saved, {seen} devices here: the states of "
                "the other devices are not restored",
                stacklevel=2,
            )
            state = state[:seen]  # torch restores by device index and fails on a missing one
        set_all = getattr(module, "set_rng_state_all", None)
        if set_all is not None:
            set_all(state)
        else:
            module.set_rng_state(state[0])
