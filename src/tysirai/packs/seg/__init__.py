"""Segmentation pack: skin lesion segmentation on ISIC 2016, 2017 and 2018.

The label reader `seg.isic` gives, for each image of a copy of an ISIC lesion segmentation
release, the path of its ground-truth mask, `<image name>_segmentation.png`, found anywhere in
the copy (the official archives keep the images and the masks in separate folders). The suffix
is matched without case: ISIC 2016 names its masks `_Segmentation.png`. The evaluator checks
each mask against the SHA-256 the card gives it, as the loader checks the images.

Built on: the standard library.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from tysirai.data.loaders import register_labels

__all__ = ["MASK_SUFFIX", "read_isic"]

MASK_SUFFIX = "_segmentation.png"


def read_isic(root: Path, rels: list[str]) -> dict[str, dict[str, Any]]:
    """The label reader `seg.isic`: the mask file of each image of the copy, by image name."""
    masks = {
        p.name[: -len(MASK_SUFFIX)]: p
        for p in root.rglob("*")
        if p.name.lower().endswith(MASK_SUFFIX) and p.is_file()
    }
    out = {}
    for rel in rels:
        mask = masks.get(Path(rel).stem)
        if mask is not None:
            out[rel] = {"mask": str(mask)}
    return out


register_labels("seg.isic", read_isic)
