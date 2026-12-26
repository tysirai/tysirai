"""Handcrafted texture features: histograms of local binary codes over blocks of the image.

Built on: torch.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib.resources import files
from typing import Any, ClassVar

import numpy as np
import torch
from torch.nn import functional as F

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor

__all__ = ["TextureHistograms", "pyramid"]

BINS = 256
MARGIN = 1e-6


def _lbp() -> np.ndarray:
    """Local binary patterns: each of the 8 neighbours minus the centre."""
    bank = np.zeros((8, 3, 3))
    for i, (y, x) in enumerate(((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))):
        bank[i, y, x], bank[i, 1, 1] = 1, -1
    return bank


def _lpq(size: int = 7, rho: float = 0.9) -> np.ndarray:
    """Local phase quantization (Ojansivu and Heikkila, 2008): the real and imaginary parts of
    4 low frequencies in a `size` window, decorrelated for a pixel correlation `rho`."""
    t = np.arange(size) - size // 2
    flat, wave = np.ones(size), np.exp(-2j * np.pi * t / size)
    pairs = ((flat, wave), (wave, flat), (wave, wave), (wave, wave.conj()))
    basis = np.stack([part(np.outer(a, b)) for a, b in pairs for part in (np.real, np.imag)])
    m = basis.reshape(8, -1)
    at = np.stack(np.meshgrid(t, t, indexing="ij"), -1).reshape(-1, 2)
    distance = np.sqrt(((at[:, None] - at[None]) ** 2).sum(-1))
    _, vectors = np.linalg.eigh(m @ rho**distance @ m.T)
    vectors *= np.sign(vectors[np.abs(vectors).argmax(0), np.arange(8)])
    return (vectors.T @ m).reshape(8, size, size)


def _bsif() -> np.ndarray:
    """Binarized statistical image features (Kannala and Rahtu, 2012): 8 filters of 9 x 9 pixels
    learned with ICA by `scripts/texture_bsif_filters.py`, not those of the authors."""
    with (files("tysirai.nodes") / "bsif_9x9_8.npy").open("rb") as stream:
        return np.asarray(np.load(stream, allow_pickle=False))


BANKS = {"lbp": _lbp, "lpq": _lpq, "bsif": _bsif}


def pyramid(levels: int, cell: int = 32) -> list[list[int]]:
    """The `grids` of a pyramid multi-level representation: level `l` is the image resized to
    `l * cell` pixels, in `l` x `l` blocks."""
    return [[cell * n, cell * n, n, n] for n in range(1, levels + 1)]


@register_node("texture.Histograms@1", roles={"backbone": "handcrafted"})
class TextureHistograms(Node):
    """Texture features `(B, D)` of images: for each grid `[height, width, rows, columns]`, the
    gray image is resized to `height` x `width`, each pixel gets the 8-bit code of the signs of 8
    filters, and each of the `rows` x `columns` blocks gives the histogram of its codes (256 bins
    that sum to 1). `D` is 256 x the blocks of all grids x the number of descriptors.

    `descriptors` are `lbp`, `lpq` and `bsif`. `box` (left, top, right, bottom, as fractions)
    crops the image first, for example to the inner face of an aligned crop. The filters are
    saved with the model. Nothing is trained here: a head is fitted on the features
    (`probe/1` recipes)."""

    bits: torch.Tensor
    luma: torch.Tensor
    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "D", semantic="features")}

    def __init__(
        self,
        descriptors: Sequence[str],
        grids: Sequence[Sequence[int]],
        box: Sequence[float] = (0.0, 0.0, 1.0, 1.0),
    ) -> None:
        super().__init__()
        if (
            not descriptors
            or len(set(descriptors)) < len(descriptors)
            or not set(descriptors) <= set(BANKS)
        ):
            raise ValueError(f"descriptors: different names of {sorted(BANKS)}, got {descriptors}")
        if not grids or any(
            len(g) != 4 or min(g) < 1 or g[0] < 9 * g[2] or g[1] < 9 * g[3] for g in grids
        ):
            raise ValueError(
                "grids: lists [height, width, rows, columns], blocks of 9 pixels or more"
            )
        if len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
            raise ValueError("box: left, top, right, bottom, as fractions of the image")
        self.descriptors, self.grids, self.box = list(descriptors), [list(g) for g in grids], box
        for name in self.descriptors:
            bank = torch.from_numpy(BANKS[name]()).float()[:, None]
            self.register_buffer(name, bank)
        self.register_buffer("bits", 2 ** torch.arange(8), persistent=False)
        self.register_buffer("luma", torch.tensor([0.299, 0.587, 0.114]), persistent=False)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        home = self.luma.device
        device = torch.device("cpu") if home.type == "mps" else home  # MPS has no float64
        images, luma, bits = (t.to(device) for t in (inputs["images"], self.luma, self.bits))
        height, width = images.shape[-2:]
        left, right = round(self.box[0] * width), round(self.box[2] * width)
        top, bottom = round(self.box[1] * height), round(self.box[3] * height)
        # Double precision and a margin at 0: on a flat area the response is 0 plus the rounding
        # of the device, and its sign would make the features those of the device.
        face = images[:, :, top:bottom, left:right].double()
        gray = (face * luma[:, None, None]).sum(1, keepdim=True)
        found: dict[str, list[torch.Tensor]] = {name: [] for name in self.descriptors}
        with torch.autocast(gray.device.type, enabled=False):  # a code is the sign of a response
            for h, w, rows, columns in self.grids:
                x = F.interpolate(gray, (h, w), mode="bicubic", antialias=True)
                x = (x + 0.5 + MARGIN).floor().clamp(0, 255)
                for name in self.descriptors:
                    bank = getattr(self, name).to(device).double()
                    bank = bank - bank.mean((-2, -1), keepdim=True)
                    pad = bank.shape[-1] // 2
                    z = F.conv2d(F.pad(x, (pad,) * 4, mode="reflect"), bank)
                    codes = ((z >= -MARGIN).long() * bits[:, None, None]).sum(1)
                    found[name].append(_histograms(codes, rows, columns))
        features = torch.cat([h for name in self.descriptors for h in found[name]], 1)
        return {"features": features.to(home)}


def _histograms(codes: torch.Tensor, rows: int, columns: int) -> torch.Tensor:
    """`(B, rows * columns * 256)`: the share of each code in each block of `codes` `(B, H, W)`;
    the pixels left over at the bottom and the right are not read."""
    b, height, width = codes.shape
    h, w = height // rows, width // columns
    codes = codes[:, : h * rows, : w * columns].reshape(b, rows, h, columns, w)
    codes = codes.permute(0, 1, 3, 2, 4).reshape(b, rows * columns, h * w)
    counts = torch.zeros(b, rows * columns, BINS, device=codes.device)
    counts.scatter_add_(2, codes, torch.ones_like(codes, dtype=counts.dtype))
    return (counts / (h * w)).flatten(1)
