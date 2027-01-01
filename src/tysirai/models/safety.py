"""Safe loading of original checkpoints and conversion to safetensors.

A pickle checkpoint (`.pt`, `.pth`, `.bin`, `.ckpt`) can run code when it is loaded. It is
therefore read in two barriers, and never with plain `pickle`:

The file is read once into memory, and both barriers read those bytes, so the file cannot
change between the scan and the load. Pickle checkpoints are refused with torch below 2.6, whose
`weights_only` loader can be bypassed (CVE-2025-32434).

1. `scan_checkpoint` lists the imports of the pickle with picklescan, without running it, and
   refuses any import that is not on its list of innocuous ones (tensor rebuilders, storages,
   `OrderedDict`) or a numpy scalar;
2. `torch.load(weights_only=True)` then loads it with the restricted unpickler of torch. A
   file in the format before torch 1.6 (not a zip file), which torch 2.16 refuses in this mode,
   is loaded with the same restricted unpickler, given to `torch.load` as its `pickle_module`.

Numpy scalars are the one addition to both lists: training checkpoints often hold them in
their optimizer state or logs (the ABINet release). A numpy scalar is pickled as
`numpy.core.multiarray.scalar(dtype, bytes)` with the bytes through `_codecs.encode`; it builds
a number of a numeric dtype and runs no other code. Torch's documentation gives these globals
as the ones to allow for such files.

The tensor rebuilder of torch before 0.4, `torch._utils._rebuild_tensor`, is the other
addition to the scan: old checkpoints use it in place of `_rebuild_tensor_v2` (the CheXNet
release). It only builds a tensor on a storage, and the restricted unpickler of torch allows it.

Some releases pickle the whole `torch.nn.Module`, not its state dict (the DenseNets of
TorchXRayVision): the pickle imports the classes of the network, and the old format of torch
stores their source code, which `weights_only=True` refuses. With `module=True`, the scan
accepts imports that picklescan calls suspicious (refusing the dangerous ones), and torch loads
the file with a restricted unpickler of ours (`pickle_module`): its `find_class` returns what
the restricted unpickler of torch allows (tensor rebuilders, storages, `OrderedDict`), maps the
suspicious imports of the scan to `_Module`, an empty class, and refuses any other import.
Unpickling only creates `_Module` instances and fills their `__dict__`, so no code of the
classes runs, and they need not be installed. The parameters and persistent buffers are then
read from the tree of `_modules`, with the names `state_dict` gives them. A TorchScript archive
is refused in this mode: `torch.load` would pass it to `torch.jit.load`, not to our unpickler.

A `.safetensors` checkpoint holds no code and is read directly. `convert` writes the tensors of
a checkpoint to a `.safetensors` file, unchanged.

Built on: picklescan, torch, safetensors.
"""

from __future__ import annotations

import _compat_pickle
import io
import os
import pickle
import tempfile
import threading
import types
import warnings
import zipfile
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
ADVISED_TORCH = Version("2.10")
"""First torch release whose `weights_only` loader is not affected by CVE-2026-24747; below
it, pickle checkpoints load with a warning (some GPU builds of torch are not at 2.10 yet)."""
MAX_PICKLE_BYTES = 4 << 30
"""Default size limit of a pickle checkpoint, which is read whole into memory (4 GiB)."""


class UnsafeCheckpointError(Exception):
    """A checkpoint that cannot be loaded without the risk of running its code."""


class _Module:
    """Stands for every class of a pickled module (`module=True`); runs none of their code."""

    dump_patches = False  # read by torch when the saved source of a class differs

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # pickles of protocol below 2
        pass


def _is_zip(raw: bytes) -> bool:
    """Whether `torch.load` reads `raw` as a zip file: the test of torch, its first four bytes.
    `zipfile.is_zipfile` also accepts a file with an archive at its end."""
    return raw[:4] == b"PK\x03\x04"


def _is_torchscript(raw: bytes) -> bool:
    """Whether `raw` is a TorchScript archive, which `torch.load` gives to `torch.jit.load`
    (the test of torch: a `constants.pkl` record in the zip file)."""
    if not _is_zip(raw):
        return False
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        return any(n.rsplit("/", 1)[-1] == "constants.pkl" for n in archive.namelist())


def _module_pickle(stubs: set[str]) -> types.SimpleNamespace:
    """A `pickle_module` for `torch.load` whose unpickler resolves only the globals allowed by
    the restricted unpickler of torch, and `stubs` to `_Module`."""
    from torch._weights_only_unpickler import _get_allowed_globals

    allowed = {**_get_allowed_globals(), "builtins.set": set}

    class Unpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            full = f"{module}.{name}"
            # the names of Python 2 that protocol 2 writes (`__builtin__.set`), as pickle maps them
            fixed = _compat_pickle.NAME_MAPPING.get((module, name))
            if fixed is None:
                fixed = (_compat_pickle.IMPORT_MAPPING.get(module, module), name)
            if ".".join(fixed) in allowed:  # first: picklescan calls some of them suspicious
                return allowed[".".join(fixed)]
            if full in stubs:
                return _Module
            raise pickle.UnpicklingError(f"{full} is not allowed")

    def load(file: Any, **kwargs: Any) -> Any:
        return Unpickler(file, **kwargs).load()

    return types.SimpleNamespace(__name__=__name__, Unpickler=Unpickler, load=load)


def _torch_restricted() -> types.SimpleNamespace:
    """The restricted unpickler of torch as a `pickle_module`, for a file in the format before
    torch 1.6: `torch.load` refuses that format when given the module itself (torch 2.16)."""
    from torch import _weights_only_unpickler as restricted

    return types.SimpleNamespace(
        __name__=__name__, Unpickler=restricted.Unpickler, load=restricted.load
    )


def _module_state(obj: _Module, prefix: str = "") -> dict[str, Any]:
    """The parameters and persistent buffers of a pickled module, named as `state_dict`."""
    found = vars(obj)
    if "_modules" not in found:
        raise ValueError(f"{prefix or 'the checkpoint'}: not a pickled torch.nn.Module")
    skip = found.get("_non_persistent_buffers_set") or set()
    out = {
        prefix + name: tensor
        for group in ("_parameters", "_buffers")
        for name, tensor in (found.get(group) or {}).items()
        if tensor is not None and name not in skip
    }
    for name, child in found["_modules"].items():
        if child is not None:
            out.update(_module_state(child, f"{prefix}{name}."))
    return out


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


def _scan(data: bytes, name: str, module: bool = False) -> list[str]:
    """Refuse the checkpoint unless its imports are innocuous; with `module`, suspicious
    imports are accepted too, and returned (those not of `torch._utils`) to be replaced."""
    # `.pth.tar` (the PyTorch ImageNet example) is a plain torch file, not a tar archive
    suffix = ".pth" if name.endswith(".pth.tar") else Path(name).suffix
    try:
        result = scan_bytes(io.BytesIO(data), name, suffix)
    except zipfile.BadZipFile as exc:
        raise UnsafeCheckpointError(f"{name}: a damaged zip file ({exc})") from exc
    if result.scan_err or result.scanned_files == 0:
        raise UnsafeCheckpointError(f"{name}: cannot be scanned as a pickle checkpoint")
    allowed = {SafetyLevel.Innocuous, SafetyLevel.Suspicious} if module else {SafetyLevel.Innocuous}
    known = NUMPY_SCALAR | LEGACY_TENSOR
    unsafe = sorted(
        {
            f"{g.module}.{g.name}"
            for g in result.globals
            if g.safety not in allowed and f"{g.module}.{g.name}" not in known
        }
    )
    if unsafe:
        kind = "dangerous imports" if module else "imports that are not innocuous"
        raise UnsafeCheckpointError(f"{name}: {kind}: {unsafe}")
    return sorted(
        {
            f"{g.module}.{g.name}"
            for g in result.globals
            if g.safety is SafetyLevel.Suspicious and g.module != "torch._utils"
        }
        - known
    )


def load_checkpoint(
    path: str | Path,
    *,
    key: str | None = None,
    module: bool = False,
    max_bytes: int = MAX_PICKLE_BYTES,
) -> dict[str, torch.Tensor]:
    """The tensors of a checkpoint, on the CPU.

    `key` selects a nested state dict, with dots for several levels (for example `state_dict`
    or `model.ema`). The selected mapping must hold only tensors; with `module`, it may also be
    a pickled `torch.nn.Module`, whose state dict is read without running its classes. A
    pickle checkpoint is read whole into memory and refused when larger than `max_bytes`.
    """
    path = Path(path)
    if path.suffix == SAFETENSORS:
        return _select(load_file(path), key, path.name)
    _check_torch(path.name, warn=False)  # refused before reading; the bytes load warns
    return load_checkpoint_bytes(read_limited(path, max_bytes), path.name, key=key, module=module)


def load_checkpoint_bytes(
    raw: bytes, name: str, *, key: str | None = None, module: bool = False
) -> dict[str, torch.Tensor]:
    """The tensors of a checkpoint read into memory; `name` is its file name, whose suffix
    tells the format. Pickle checkpoints are scanned and loaded from these same bytes."""
    if Path(name).suffix == SAFETENSORS:
        return _select(load(raw), key, name)
    _check_torch(name)
    stubs = _scan(raw, name, module)
    if module and _is_torchscript(raw):
        raise UnsafeCheckpointError(f"{name}: a TorchScript archive, not a pickled network")
    try:
        if module:
            with warnings.catch_warnings():  # the saved source of the classes is not checked
                warnings.simplefilter("ignore")
                data = torch.load(
                    io.BytesIO(raw),
                    map_location="cpu",
                    weights_only=False,  # the unpickler is ours: `_module_pickle`
                    pickle_module=_module_pickle(set(stubs)),
                )
        else:
            # only what the caller has not registered: leaving the context removes these again,
            # for the whole process, so overlapping loads take turns
            with _SAFE_GLOBALS_LOCK:
                present = torch.serialization.get_safe_globals()
                added = [g for g in _numpy_scalar_globals() if g not in present]
                with torch.serialization.safe_globals(added):
                    if _is_zip(raw):
                        data = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
                    else:  # the same restricted unpickler; torch 2.16 refuses this format
                        data = torch.load(
                            io.BytesIO(raw),
                            map_location="cpu",
                            weights_only=False,
                            pickle_module=_torch_restricted(),
                        )
    except Exception as exc:  # the restricted unpicklers raise several types
        raise UnsafeCheckpointError(
            f"{name}: refused by the restricted unpickler ({type(exc).__name__}: {exc})"
            if module
            else f"{name}: refused by torch.load(weights_only=True) ({type(exc).__name__})"
        ) from exc
    return _select(data, key, name, module)


def _check_torch(name: str, *, warn: bool = True) -> None:
    if Version(torch.__version__).release < SAFE_TORCH.release:
        raise UnsafeCheckpointError(
            f"{name}: pickle checkpoints need torch {SAFE_TORCH} or later "
            f"(CVE-2025-32434); installed: {torch.__version__}"
        )
    if warn and Version(torch.__version__) < ADVISED_TORCH:  # 2.10.0rc1 is below 2.10
        warnings.warn(
            f"{name}: torch {torch.__version__} has a flaw in its weights_only loader "
            f"(CVE-2026-24747); load pickle checkpoints only from sources you trust, or install "
            f"torch {ADVISED_TORCH} or later",
            stacklevel=3,
        )


def _select(data: Any, key: str | None, name: str, module: bool = False) -> dict[str, torch.Tensor]:
    """The mapping of tensors at `key` (dotted) in a loaded checkpoint."""
    for part in key.split(".") if key else ():
        if not isinstance(data, Mapping) or part not in data:
            raise KeyError(f"{name}: no {key!r} in the checkpoint")
        data = data[part]
    if module and isinstance(data, _Module):
        data = _module_state(data, "")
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
