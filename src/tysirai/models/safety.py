"""Safe loading of original checkpoints and conversion to safetensors.

A pickle checkpoint (`.pt`, `.pth`, `.bin`, `.ckpt`) can run code when it is loaded. It is
therefore read in two barriers, and never with plain `pickle`:

1. `scan_checkpoint` lists the imports of the pickle with picklescan, without running it, and
   refuses any import that is not on its list of innocuous ones (tensor rebuilders, storages,
   `OrderedDict`);
2. `torch.load(weights_only=True)` then loads it with the restricted unpickler of torch.

A `.safetensors` checkpoint holds no code and is read directly. `convert` writes the tensors of
a checkpoint to a `.safetensors` file, unchanged.

Built on: picklescan, torch, safetensors.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from picklescan.scanner import SafetyLevel, scan_file_path
from safetensors.torch import load_file, save_file

__all__ = ["UnsafeCheckpointError", "convert", "load_checkpoint", "scan_checkpoint"]

SAFETENSORS = ".safetensors"


class UnsafeCheckpointError(Exception):
    """A checkpoint that cannot be loaded without the risk of running its code."""


def scan_checkpoint(path: str | Path) -> None:
    """Raise `UnsafeCheckpointError` unless picklescan reads every pickle of `path` and finds
    only innocuous imports. The file is read, never unpickled."""
    path = Path(path)
    result = scan_file_path(str(path))
    if result.scan_err or result.scanned_files == 0:
        raise UnsafeCheckpointError(f"{path.name}: cannot be scanned as a pickle checkpoint")
    unsafe = sorted(
        {f"{g.module}.{g.name}" for g in result.globals if g.safety is not SafetyLevel.Innocuous}
    )
    if unsafe:
        raise UnsafeCheckpointError(f"{path.name}: imports that are not innocuous: {unsafe}")


def load_checkpoint(path: str | Path, *, key: str | None = None) -> dict[str, torch.Tensor]:
    """The tensors of a checkpoint, on the CPU.

    `key` selects a nested state dict, with dots for several levels (for example `state_dict`
    or `model.ema`). The selected mapping must hold only tensors.
    """
    path = Path(path)
    if path.suffix == SAFETENSORS:
        data: Any = load_file(path)
    else:
        scan_checkpoint(path)
        try:
            data = torch.load(path, map_location="cpu", weights_only=True)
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
    others = sorted(str(k) for k, v in data.items() if not isinstance(v, torch.Tensor))
    if others:
        hint = "" if key else "; select a state dict with `key`"
        raise ValueError(f"{path.name}: entries that are not tensors: {others}{hint}")
    return {str(k): v for k, v in data.items()}


def convert(src: str | Path, dst: str | Path, *, key: str | None = None) -> dict[str, torch.Tensor]:
    """Write the tensors of checkpoint `src` to the safetensors file `dst`; return them.

    Tensors that share memory are written as separate copies, so that names, dtypes, shapes and
    values stay identical. `dst` is replaced atomically.
    """
    dst = Path(dst)
    if dst.suffix != SAFETENSORS:
        raise ValueError(f"{dst.name}: the output must be a {SAFETENSORS} file")
    tensors = load_checkpoint(src, key=key)
    out = {name: t.detach().clone().contiguous() for name, t in tensors.items()}
    tmp = dst.with_name(f".{dst.name}.tmp")
    try:
        save_file(out, tmp, metadata={"format": "pt", "source": Path(src).name})
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return out
