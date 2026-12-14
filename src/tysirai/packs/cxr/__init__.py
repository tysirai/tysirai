"""Chest X-ray pack: multi-label classification of findings (#318).

The label reader `cxr.nih14` gives, for each image of a copy of NIH ChestX-ray14, its 14
findings as one list in the order of `NIH14_FINDINGS` (the order of the README of the dataset
and of the protocol `cxr/nih14@v1`): 1 found, 0 not found; `No Finding` is 0 for all 14. It
reads `Data_Entry_2017_v2020.csv`, found anywhere in the copy, and matches an image by its file
name.

`nih14_assignments` gives the split of every image from the list files of the copy
(`train_val_list.txt`, `test_list.txt`), for the manifest (`scripts/make_manifest.py --assign`):

    python -m tysirai.packs.cxr COPY > nih14-splits.tsv

The nodes of the TorchXRayVision classifiers are in `tysirai.packs.cxr.nodes`.

Built on: the standard library (csv).
"""

from __future__ import annotations

import csv
from importlib.resources import files
from pathlib import Path
from typing import Any

from tysirai.core.taxonomy import register_taxonomy
from tysirai.data.loaders import register_labels

register_taxonomy(files("tysirai.packs.cxr") / "taxonomy.yaml")

from tysirai.packs.cxr import nodes as nodes  # noqa: E402  (registers the nodes)

__all__ = ["NIH14_FINDINGS", "NIH14_LABELS", "nih14_assignments", "read_nih14"]

NIH14_FINDINGS = (
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening",
    "Hernia",
)  # fmt: skip
NIH14_LABELS = "Data_Entry_2017_v2020.csv"
NIH14_LISTS = {"train_val": "train_val_list.txt", "test": "test_list.txt"}
_NONE = "No Finding"


def _find(root: Path, name: str) -> Path:
    found = sorted(p for p in root.rglob(name) if p.is_file())
    if len(found) != 1:
        raise FileNotFoundError(f"{name}: expected one file in the copy, found {len(found)}")
    return found[0]


def read_nih14(root: Path, rels: list[str]) -> dict[str, dict[str, Any]]:
    """The label reader `cxr.nih14`: the 14 findings of each image, by file name."""
    table: dict[str, list[int]] = {}
    with _find(root, NIH14_LABELS).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            names = set(row["Finding Labels"].split("|"))
            unknown = names - set(NIH14_FINDINGS) - {_NONE}
            if unknown or (_NONE in names and len(names) > 1):
                raise ValueError(f"{row['Image Index']}: unexpected findings {sorted(names)}")
            image, vector = row["Image Index"], [int(n in names) for n in NIH14_FINDINGS]
            if table.setdefault(image, vector) != vector:
                raise ValueError(f"{image}: two rows with different findings")
    return {rel: {"findings": table[Path(rel).name]} for rel in rels if Path(rel).name in table}


def nih14_assignments(root: Path) -> dict[str, str]:
    """The split of every image of the list files of the copy, keyed by file name."""
    out: dict[str, str] = {}
    for split, name in NIH14_LISTS.items():
        for line in _find(root, name).read_text(encoding="utf-8").split():
            if line in out:
                raise ValueError(f"{line} is in two list files")
            out[line] = split
    return out


register_labels("cxr.nih14", read_nih14)
