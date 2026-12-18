"""Histopathology pack: classification of H&E tissue patches (#362).

The encoders of the patches are in `tysirai.packs.histo.nodes`.

The label reader `histo.nct_crc` gives, for each image of a copy of NCT-CRC-HE-100K or
CRC-VAL-HE-7K (Kather et al., 2019), its tissue class as an index into `NCT_CRC_CLASSES`: the
name of the folder that holds the image (`ADI/ADI-AAAFLCLY.tif` is class 0). An image outside
the nine class folders has no labels.

Built on: the standard library (pathlib); the nodes: transformers, timm, torchvision, torch.
"""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import Any

from tysirai.core.taxonomy import register_taxonomy
from tysirai.data.loaders import register_labels

register_taxonomy(files("tysirai.packs.histo") / "taxonomy.yaml")

from tysirai.packs.histo import nodes as nodes  # noqa: E402  (registers the nodes)

__all__ = ["NCT_CRC_CLASSES", "read_nct_crc"]

NCT_CRC_CLASSES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
"""Adipose, background, debris, lymphocytes, mucus, smooth muscle, normal colon mucosa,
cancer-associated stroma, colorectal adenocarcinoma epithelium (the README of the dataset)."""


def read_nct_crc(root: Path, rels: list[str]) -> dict[str, dict[str, Any]]:
    """The label reader `histo.nct_crc`: the class of each image, from its folder."""
    index = {name: i for i, name in enumerate(NCT_CRC_CLASSES)}
    out: dict[str, dict[str, Any]] = {}
    for rel in rels:
        folder = PurePosixPath(rel).parent.name
        if folder in index:
            out[rel] = {"tissue": index[folder]}
    return out


register_labels("histo.nct_crc", read_nct_crc)
