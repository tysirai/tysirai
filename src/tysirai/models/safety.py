"""Safe loading of original checkpoints and conversion to safetensors.

A pickle checkpoint (`.pt`, `.pth`, `.bin`, `.ckpt`) can run code when it is loaded. It is
therefore read in two barriers, and never with plain `pickle`:

The file is read once into memory, and both barriers read those bytes, so the file cannot
change between the scan and the load. Pickle checkpoints are refused with torch below 2.6, whose
`weights_only` loader can be bypassed (CVE-2025-32434).

1. `scan_checkpoint` lists the imports of the pickle with picklescan, without running it, and
   refuses any import that is not on its list of innocuous ones (tensor rebuilders, storages,
   `OrderedDict`) or a numpy scalar;
2. `torch.load(weights_only=True)` then loads it with the restricted unpickler of torch.

Numpy scalars are the one addition to both lists: training checkpoints often hold them in
their optimizer state or logs (the ABINet release). A numpy scalar is pickled as
`numpy.core.multiarray.scalar(dtype, bytes)` with the bytes through `_codecs.encode`; it builds
a number of a numeric dtype and runs no other code. Torch's documentation gives these globals
as the ones to allow for such files.

The tensor rebuilder of torch before 0.4, `torch._utils._rebuild_tensor`, is the other
addition to the scan: old checkpoints use it in place of `_rebuild_tensor_v2` (the CheXNet
release). It only builds a tensor on a storage, and the restricted unpickler of torch allows it.

A `.safetensors` checkpoint holds no code and is read directly. `convert` writes the tensors of
a checkpoint to a `.safetensors` file, unchanged.

Built on: picklescan, torch, safetensors.
"""

from __future__ import annotations

import io
import os
import tempfile
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from packaging.version import Version
from picklescan.scanner import SafetyLevel, scan_bytes
from safetensors.torch import load, load_file, save_file

__all__ = [
    "UnsafeCheckpointError",
    "convert",
    "load_checkpoint",
    "load_checkpoint_bytes",
    "read_limited",
    "scan_checkpoint",
]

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
    _scan(read_limited(path, max_bytes), path.name)


def read_limited(path: str | Path, max_bytes: int = MAX_PICKLE_BYTES) -> bytes:
    """The bytes of `path`; refused when longer than `max_bytes`, without reading the rest."""
    path = Path(path)
    with path.open("rb") as f:
        data = f.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise UnsafeCheckpointError(
            f"{path.name}: larger than {max_bytes} bytes; raise `max_bytes` if it is expected"
        )
    return data


NUMPY_SCALAR = frozenset(
    {"_codecs.encode", "numpy.core.multiarray.scalar", "numpy._core.multiarray.scalar"}
)
"""The imports of a pickled numpy scalar that picklescan does not list as innocuous."""
LEGACY_TENSOR = frozenset({"torch._utils._rebuild_tensor"})
"""The tensor rebuilder of torch before 0.4, not listed as innocuous by picklescan."""
NUMERIC_DTYPES: tuple[str, ...] = (
    *("Bool", "Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64"),
    *("Float16", "Float32", "Float64"),
)


_SAFE_GLOBALS_LOCK = threading.Lock()


def _numpy_scalar_globals() -> list[Any]:
    """What `torch.load(weights_only=True)` needs to rebuild a numpy scalar of a numeric
    dtype: the scalar function under both of its module names, `numpy.dtype`, and the numeric
    dtype classes."""
    import numpy as np

    core = getattr(np, "_core", None) or np.core
    scalar = core.multiarray.scalar
    found: list[Any] = [(scalar, name) for name in sorted(NUMPY_SCALAR - {"_codecs.encode"})]
    found.append(np.dtype)
    dtypes = getattr(np, "dtypes", None)  # numpy 1.25 and later
    found += [getattr(dtypes, f"{n}DType") for n in NUMERIC_DTYPES if hasattr(dtypes, f"{n}DType")]
    return found


def _scan(data: bytes, name: str) -> None:
    # `.pth.tar` (the PyTorch ImageNet example) is a plain torch file, not a tar archive
    suffix = ".pth" if name.endswith(".pth.tar") else Path(name).suffix
    result = scan_bytes(io.BytesIO(data), name, suffix)
    if result.scan_err or result.scanned_files == 0:
        raise UnsafeCheckpointError(f"{name}: cannot be scanned as a pickle checkpoint")
    unsafe = sorted(
        {
            f"{g.module}.{g.name}"
            for g in result.globals
            if g.safety is not SafetyLevel.Innocuous
            and f"{g.module}.{g.name}" not in NUMPY_SCALAR | LEGACY_TENSOR
        }
    )
    if unsafe:
        raise UnsafeCheckpointError(f"{name}: imports that are not innocuous: {unsafe}")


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
        return _select(load_file(path), key, path.name)
    _check_torch(path.name)
    return load_checkpoint_bytes(read_limited(path, max_bytes), path.name, key=key)


def load_checkpoint_bytes(
    raw: bytes, name: str, *, key: str | None = None
) -> dict[str, torch.Tensor]:
    """The tensors of a checkpoint read into memory; `name` is its file name, whose suffix
    tells the format. Pickle checkpoints are scanned and loaded from these same bytes."""
    if Path(name).suffix == SAFETENSORS:
        return _select(load(raw), key, name)
    _check_torch(name)
    _scan(raw, name)
    try:
        # only what the caller has not registered: leaving the context removes these again,
        # for the whole process, so overlapping loads take turns
        with _SAFE_GLOBALS_LOCK:
            present = torch.serialization.get_safe_globals()
            added = [g for g in _numpy_scalar_globals() if g not in present]
            with torch.serialization.safe_globals(added):
                data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    except Exception as exc:  # the restricted unpickler raises several types
        raise UnsafeCheckpointError(
            f"{name}: refused by torch.load(weights_only=True) ({type(exc).__name__})"
        ) from exc
    return _select(data, key, name)


def _check_torch(name: str) -> None:
    if Version(torch.__version__).release < SAFE_TORCH.release:
        raise UnsafeCheckpointError(
            f"{name}: pickle checkpoints need torch {SAFE_TORCH} or later "
            f"(CVE-2025-32434); installed: {torch.__version__}"
        )


def _select(data: Any, key: str | None, name: str) -> dict[str, torch.Tensor]:
    """The mapping of tensors at `key` (dotted) in a loaded checkpoint."""
    for part in key.split(".") if key else ():
        if not isinstance(data, Mapping) or part not in data:
            raise KeyError(f"{name}: no {key!r} in the checkpoint")
        data = data[part]
    if not isinstance(data, Mapping):
        raise ValueError(f"{name}: the checkpoint is not a mapping of tensors")
    names = sorted(repr(k) for k in data if not isinstance(k, str))
    if names:
        raise ValueError(f"{name}: tensor names that are not strings: {names}")
    others = sorted(k for k, v in data.items() if not isinstance(v, torch.Tensor))
    if others:
        hint = "" if key else "; select a state dict with `key`"
        raise ValueError(f"{name}: entries that are not tensors: {others}{hint}")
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
