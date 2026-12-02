"""Safe loading of original checkpoints and conversion to safetensors.

A pickle checkpoint (`.pt`, `.pth`, `.bin`, `.ckpt`) can run code when it is loaded. It is
therefore read in two barriers, and never with plain `pickle`:

The file is read once into memory, and both barriers read those bytes, so the file cannot
change between the scan and the load. Pickle checkpoints are refused with torch below 2.6, whose
`weights_only` loader can be bypassed (CVE-2025-32434).

1. `scan_checkpoint` lists the imports of the pickle with picklescan, without running it, and
   refuses any import that is not on its list of innocuous ones (tensor rebuilders, storages,
   `OrderedDict`);
2. `torch.load(weights_only=True)` then loads it with the restricted unpickler of torch.

A `.safetensors` checkpoint holds no code and is read directly. `convert` writes the tensors of
a checkpoint to a `.safetensors` file, unchanged.

Built on: picklescan, torch, safetensors.
"""

from __future__ import annotations

import io
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from packaging.version import Version
from picklescan.scanner import SafetyLevel, scan_bytes
from safetensors.torch import load_file, save_file

__all__ = ["UnsafeCheckpointError", "convert", "load_checkpoint", "scan_checkpoint"]

SAFETENSORS = ".safetensors"
SAFE_TORCH = Version("2.6")
"""First torch release whose `weights_only` loader is not affected by CVE-2025-32434."""
MAX_PICKLE_BYTES = 4 << 30
"""Default size limit of a pickle checkpoint, which is read whole into memory (4 GiB)."""


class UnsafeCheckpointError(Exception):
    """A checkpoint that cannot be loaded without the risk of running its code."""


def scan_checkpoint(path: str | Path, *, max_bytes: int = MAX_PICKLE_BYTES) -> None:
    """Raise `UnsafeCheckpointError` unless picklescan reads every pickle of `path` and finds
    only innocuous imports. The file is read, never unpickled."""
    path = Path(path)
    _scan(_read(path, max_bytes), path)


def _read(path: Path, max_bytes: int) -> bytes:
    """The bytes of `path`; refused when longer than `max_bytes`, without reading the rest."""
    with path.open("rb") as f:
        data = f.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise UnsafeCheckpointError(
            f"{path.name}: larger than {max_bytes} bytes; raise `max_bytes` if it is expected"
        )
    return data


def _scan(data: bytes, path: Path) -> None:
    result = scan_bytes(io.BytesIO(data), path.name, path.suffix)
    if result.scan_err or result.scanned_files == 0:
        raise UnsafeCheckpointError(f"{path.name}: cannot be scanned as a pickle checkpoint")
    unsafe = sorted(
        {f"{g.module}.{g.name}" for g in result.globals if g.safety is not SafetyLevel.Innocuous}
    )
    if unsafe:
        raise UnsafeCheckpointError(f"{path.name}: imports that are not innocuous: {unsafe}")


def load_checkpoint(
    path: str | Path, *, key: str | None = None, max_bytes: int = MAX_PICKLE_BYTES
) -> dict[str, torch.Tensor]:
    """The tensors of a checkpoint, on the CPU.

    `key` selects a nested state dict, with dots for several levels (for example `state_dict`
    or `model.ema`). The selected mapping must hold only tensors. A pickle checkpoint is read
    whole into memory and refused when larger than `max_bytes`.
    """
    path = Path(path)
    if path.suffix == SAFETENSORS:
        data: Any = load_file(path)
    else:
        if Version(torch.__version__).release < SAFE_TORCH.release:
            raise UnsafeCheckpointError(
                f"{path.name}: pickle checkpoints need torch {SAFE_TORCH} or later "
                f"(CVE-2025-32434); installed: {torch.__version__}"
            )
        raw = _read(path, max_bytes)  # one read: the scan and the load see the same bytes
        _scan(raw, path)
        try:
            data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
        except Exception as exc:  # the restricted unpickler raises several types
            raise UnsafeCheckpointError(
                f"{path.name}: refused by torch.load(weights_only=True) ({type(exc).__name__})"
            ) from exc
    for part in key.split(".") if key else ():
        if not isinstance(data, Mapping) or part not in data:
            raise KeyError(f"{path.name}: no {key!r} in the checkpoint")
        data = data[part]
    if not isinstance(data, Mapping):
        raise ValueError(f"{path.name}: the checkpoint is not a mapping of tensors")
    names = sorted(repr(k) for k in data if not isinstance(k, str))
    if names:
        raise ValueError(f"{path.name}: tensor names that are not strings: {names}")
    others = sorted(k for k, v in data.items() if not isinstance(v, torch.Tensor))
    if others:
        hint = "" if key else "; select a state dict with `key`"
        raise ValueError(f"{path.name}: entries that are not tensors: {others}{hint}")
    return dict(data)


def convert(
    src: str | Path,
    dst: str | Path,
    *,
    key: str | None = None,
    max_bytes: int = MAX_PICKLE_BYTES,
) -> dict[str, torch.Tensor]:
    """Write the tensors of checkpoint `src` to the safetensors file `dst`; return them.

    Tensors that share memory are written as separate copies, so that names, dtypes, shapes and
    values stay identical. `dst` is replaced atomically, from a staging file of its own.
    """
    dst = Path(dst)
    if dst.suffix != SAFETENSORS:
        raise ValueError(f"{dst.name}: the output must be a {SAFETENSORS} file")
    tensors = load_checkpoint(src, key=key, max_bytes=max_bytes)
    out = {name: t.detach().clone().contiguous() for name, t in tensors.items()}
    fd, name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=dst.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        save_file(out, tmp, metadata={"format": "pt", "source": Path(src).name})
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return out
