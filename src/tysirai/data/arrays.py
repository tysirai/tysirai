"""Numeric arrays of a dataset (depth maps, spectrograms, latents) as float32 tensors (#879).

A card gives a medium the type `array` and describes it in `samples.arrays`: the shape, the
stored type, and optionally the scale, the unit and the value that means "missing". A cell of
the column is the path of an `.npy` file, opened memory-mapped, or the nested list of a parquet
column. Training and evaluation read it with `read_array`, so both see the same values.

Built on: numpy, torch.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from tysirai.catalog.cards import ArraySpec

__all__ = ["ArrayError", "read_array"]


class ArrayError(ValueError):
    """A stored array is not what its card says."""


def read_array(value: Any, spec: ArraySpec, name: str = "array") -> torch.Tensor:
    """The array as float32, times `scale`; a missing cell keeps its stored value. `name` is the
    sample, for the errors. No array is resized, converted to another type or filled."""
    if isinstance(value, str):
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
