"""The environment of a run: library versions and hardware, without any local path or name.

Built on: importlib.metadata, platform, torch.
"""

from __future__ import annotations

import platform
from importlib.metadata import PackageNotFoundError, version
from typing import Any

__all__ = ["environment"]

LIBRARIES = ("tysirai", "torch", "torchvision", "pillow", "timm", "datasets", "rapidfuzz", "numpy")


def _version(name: str) -> str | None:
    if name == "tysirai":  # the code that runs, not an old editable install (#418)
        from tysirai import __version__

        return __version__
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def environment(device: str) -> dict[str, Any]:
    """Python, library versions, operating system, CPU and the device used."""
    import torch

    record: dict[str, Any] = {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "libraries": {name: _version(name) for name in LIBRARIES},
        "device": device,
    }
    if torch.device(device).type != "cpu":
        from tysirai.devices import device_name, runtime

        record["gpu"] = device_name(device)  # any accelerator: NVIDIA, AMD, Ascend, ...
        record.update(runtime(device))  # cuda, hip, xpu or torch_npu
    return record
