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
    if device.startswith("cuda") and torch.cuda.is_available():
        index = torch.device(device).index or 0
        record["gpu"] = torch.cuda.get_device_name(index)
        record["cuda"] = torch.version.cuda
        record["hip"] = getattr(torch.version, "hip", None)
    return record
