"""Retina pack: classification of color fundus photographs (#397).

The encoders of the photographs are in `tysirai.packs.retina.nodes`.

Two label readers, for the copies of the catalog cards `tysirai/IDRiD-Cls` and
`tysirai/RFMiD-Cls`. Both releases keep one folder of images per split and one CSV file of
labels per split, and the image names restart in each split, so an image is matched by its
split (the word Training, Validation or Testing in the name of its folder) and its file name
without the extension:

1. `retina.idrid` reads the two CSV files of "B. Disease Grading" of IDRiD (Porwal et al.,
   2018) and gives `dr_grade` (0 to 4) and `dme_grade` (0 to 2).
2. `retina.rfmid` reads the three CSV files of "B. RFMiD_Challenge_Dataset" of RFMiD (Pachade
   et al., 2021) and gives `diseases`, a 0/1 list in the order of `RFMID_CLASSES` (the order of
   the CSV columns and of the protocol `retina/rfmid@v1`), and `disease_risk` (0 or 1).

The CSV files are found anywhere in the copy; an image of no split folder, or of no row, has no
labels.

Built on: the standard library (csv); the nodes: torchvision, timm, torch.
"""

from __future__ import annotations

import csv
from importlib.resources import files
from pathlib import Path, PurePosixPath
from typing import Any

from tysirai.core.taxonomy import register_taxonomy
from tysirai.data.loaders import register_labels

register_taxonomy(files("tysirai.packs.retina") / "taxonomy.yaml")

from tysirai.packs.retina import nodes as nodes  # noqa: E402  (registers the nodes)

__all__ = ["RFMID_CLASSES", "read_idrid", "read_rfmid"]

RFMID_CLASSES = (
    "DR", "ARMD", "MH", "DN", "MYA", "BRVO", "TSLN", "ERM", "LS", "MS", "CSR", "ODC", "CRVO",
    "TV", "AH", "ODP", "ODE", "ST", "AION", "PT", "RT", "RS", "CRS", "EDN", "RPEC", "MHL", "RP",
    "OTHER",
)  # fmt: skip
"""The 28 labels of the RFMiD challenge release; the names of the abbreviations are in the data
descriptor (Pachade et al., Data 6(2): 14, 2021)."""

_SPLITS = ("Training", "Validation", "Testing")


def _split(name: str) -> str | None:
    found = [s for s in _SPLITS if s in name]
    return found[0] if len(found) == 1 else None


def _tables(root: Path) -> dict[str, list[dict[str, str]]]:
    """The rows of the label files of the copy, by split; one file per split."""
    out: dict[str, list[dict[str, str]]] = {}
    for path in sorted(root.rglob("*.csv")):
        split = _split(path.name)
        if split is None:
            continue
        if split in out:
            raise ValueError(f"two label files of the split {split} in {root}")
        with path.open(newline="", encoding="utf-8-sig") as f:
            # IDRiD pads its rows with empty columns; a cell past the header is dropped
            rows = [
                {k.strip(): (v or "").strip() for k, v in r.items() if k is not None}
                for r in csv.DictReader(f)
            ]
        out[split] = [r for r in rows if any(r.values())]
    if not out:
        raise FileNotFoundError(f"no label file in {root}")
    return out


def _value(row: dict[str, str], column: str, top: int, image: str) -> int:
    cell = row.get(column, "")
    if not cell.isdigit() or int(cell) > top:
        raise ValueError(f"{image}: {column} is {cell!r}, not 0 to {top}")
    return int(cell)


def _match(
    rels: list[str], table: dict[tuple[str, str], dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for rel in rels:
        path = PurePosixPath(rel)
        key = (_split(path.parent.name) or "", path.stem)
        if key in table:
            out[rel] = table[key]
    return out


def _keyed(split: str, image: str, table: dict[tuple[str, str], Any]) -> tuple[str, str]:
    if (split, image) in table:
        raise ValueError(f"{image}: two rows in the split {split}")
    return split, image


def read_idrid(root: Path, rels: list[str]) -> dict[str, dict[str, Any]]:
    """The label reader `retina.idrid`: the retinopathy and macular edema grades of each image."""
    table: dict[tuple[str, str], dict[str, Any]] = {}
    for split, rows in _tables(root).items():
        for row in rows:
            image = row.get("Image name", "")
            table[_keyed(split, image, table)] = {
                "dr_grade": _value(row, "Retinopathy grade", 4, image),
                "dme_grade": _value(row, "Risk of macular edema", 2, image),
            }
    return _match(rels, table)


def read_rfmid(root: Path, rels: list[str]) -> dict[str, dict[str, Any]]:
    """The label reader `retina.rfmid`: the 28 disease labels and the disease risk of each image."""
    table: dict[tuple[str, str], dict[str, Any]] = {}
    for split, rows in _tables(root).items():
        if rows and tuple(rows[0])[2:] != RFMID_CLASSES:
            raise ValueError(f"the {split} labels are not the 28 classes of the challenge release")
        for row in rows:
            image = row.get("ID", "")
            table[_keyed(split, image, table)] = {
                "diseases": [_value(row, c, 1, image) for c in RFMID_CLASSES],
                "disease_risk": _value(row, "Disease_Risk", 1, image),
            }
    return _match(rels, table)


register_labels("retina.idrid", read_idrid)
register_labels("retina.rfmid", read_rfmid)
