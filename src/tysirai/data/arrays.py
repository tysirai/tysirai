"""Numeric arrays of a dataset (depth maps, spectrograms, latents, lidar scans) as float32
tensors (#879, #885).

A card gives a medium the type `array` or `point-cloud` and describes it in `samples.arrays`: the
shape, the stored type, and optionally the scale, the unit, the value that means "missing" and
the names of the last axis. A cell of the column is the path of an `.npy` file, opened
memory-mapped, the path of a file of values without a header (`.bin`, `.label`, little endian),
or the nested list of a parquet column. Training and evaluation read it with `read_array`, so both
see the same values.

Built on: numpy, torch.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tysirai.catalog.cards import ArraySpec

__all__ = ["ArrayError", "read_array", "read_point_labels"]

RAW = (".bin", ".label")
"""Suffixes of the files that hold the values only, without a header."""


class ArrayError(ValueError):
    """A stored array is not what its card says."""


def read_array(value: Any, spec: ArraySpec, name: str = "array") -> torch.Tensor:
    """The array as float32, times `scale`; a missing cell keeps its stored value. `name` is the
    sample, for the errors. No array is resized, converted to another type or filled."""
    raw = _stored(value, spec, name)
    if spec.missing is None:
        gone = np.zeros((), dtype=bool)
    else:
        gone = np.isnan(raw) if spec.missing == "nan" else np.asarray(raw == spec.missing)
    if not (np.isfinite(raw) | gone).all():
        raise ArrayError(f"{name}: a value is not finite and the card does not call it missing")
    scaled = raw.astype(np.float64) * spec.scale
    with np.errstate(over="ignore"):
        found = np.where(gone, raw, scaled).astype(np.float32)
    if not (np.isfinite(found) | gone).all():
        raise ArrayError(f"{name}: a value times the scale {spec.scale} is too large for float32")
    return torch.from_numpy(found)


def read_point_labels(
    labels: Any,
    stored: str,
    scan: Any,
    spec: ArraySpec,
    name: str = "scan",
    bits: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The points of a scan `(N, F)` as `read_array` gives them, and their labels `(N,)` as int64.
    `stored` is the type of the labels in the card (`layers.<name>.stored`), and `bits` the first
    and the last bit of the label in it (`layers.<name>.bits`; all of them by default)."""
    points = read_array(scan, spec, name)
    kind = ArraySpec.model_validate({"shape": [None], "stored": stored})
    found = _stored(labels, kind, name)
    if len(found) != len(points):
        files = [f" in {Path(v).name}" if isinstance(v, str) else "" for v in (labels, scan)]
        raise ArrayError(
            f"{name}: {len(found)} labels{files[0]} for {len(points)} points{files[1]}"
        )
    values = found.astype(np.int64)
    if bits is not None:
        values = values >> bits[0] & (1 << bits[1] - bits[0] + 1) - 1
    return points, torch.from_numpy(values)


def _stored(value: Any, spec: ArraySpec, name: str) -> np.ndarray:
    """The stored values, of the type and the shape of the card."""
    if isinstance(value, str) and value.endswith(RAW):
        raw = _from_raw(value, spec, name)
    elif isinstance(value, str):
        try:
            raw = np.load(value, mmap_mode="r", allow_pickle=False)
        except (OSError, ValueError, EOFError) as exc:
            raise ArrayError(f"{name}: not a readable .npy file ({exc})") from exc
        if not isinstance(raw, np.ndarray):
            raise ArrayError(f"{name}: expected one array in an .npy file")
        if raw.dtype != np.dtype(spec.stored):
            raise ArrayError(f"{name}: stored as {raw.dtype}, the card says {spec.stored}")
    else:
        raw = _from_lists(value, spec, name)
    if raw.ndim != len(spec.shape) or any(
        want is not None and want != got for want, got in zip(spec.shape, raw.shape, strict=True)
    ):
        shape = [want if want is not None else "any" for want in spec.shape]
        raise ArrayError(f"{name}: shape {list(raw.shape)}, the card says {shape}")
    return raw


def _from_raw(path: str, spec: ArraySpec, name: str) -> np.ndarray:
    """A file of values only: its size must fit the shape, since it has no header."""
    file = Path(path).name
    if spec.shape.count(None) > 1:
        raise ArrayError(f"{name}: {file} has no header, so only one axis of `shape` can be null")
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise ArrayError(f"{name}: {file} cannot be read ({exc.strerror})") from exc
    kind = np.dtype(spec.stored).newbyteorder("<")
    item = kind.itemsize * math.prod(n for n in spec.shape if n is not None)
    if not data or len(data) % item or (None not in spec.shape and len(data) != item):
        raise ArrayError(
            f"{name}: {file} has {len(data)} bytes, which is not a number of items of {item} bytes "
            "(the shape and the type of the card)"
        )
    return np.frombuffer(data, kind).reshape([-1 if n is None else n for n in spec.shape])


def _from_lists(value: Any, spec: ArraySpec, name: str) -> np.ndarray:
    try:
        found = np.asarray(value)
        if found.dtype.kind not in "iuf":  # text, null cells, lists of several lengths
            raise ValueError(f"values of type {found.dtype}")
        with np.errstate(over="ignore", invalid="ignore"):
            raw = found.astype(spec.stored)
    except (TypeError, ValueError) as exc:
        raise ArrayError(f"{name}: not a numeric array ({exc})") from exc
    if raw.dtype.kind in "iu" and not np.array_equal(raw, found):
        raise ArrayError(f"{name}: values that {spec.stored}, the type in the card, cannot hold")
    return raw
