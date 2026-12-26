"""Write the dataset-licenses pages of the medical and blink packs from the catalog cards.

    python scripts/dataset_licenses.py [--check]

Each row is the `license` of a card (name, url, redistribution, commercial, checked), so the
page says only what the card says. `--check` exits with 1 when a page differs from its cards,
or when a card with the task of one of these packs is in no pack below;
tests/unit/test_dataset_licenses.py runs it in CI. All pages are rendered before any is
written, and each is written through a temporary file. The STR and age pages are written by
hand from the official sources and are not touched.
"""

from __future__ import annotations

import argparse
import html
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PACKS = {  # pack folder: (title, catalog dataset folders)
    "cxr": (
        "Chest X-ray",
        ["NIH-ChestXray14-Cls", "CheXpert-Cls", "MIMIC-CXR-JPG-Cls", "VinDr-CXR-Cls"],
    ),
    "medvqa": ("Medical VQA", ["VQA-RAD-VQA", "SLAKE-VQA"]),
    "histo": ("Histopathology", ["NCT-CRC-HE-Cls", "PatchCamelyon-Cls"]),
    "retina": ("Retina", ["IDRiD-Cls", "RFMiD-Cls"]),
    "brain": ("Brain MRI", ["Figshare-Brain-Tumor-Cls", "BDNeuro-Brain-Tumor-Cls"]),
    "seg": ("Skin lesion segmentation", ["ISIC-2016-Seg", "ISIC-2017-Seg", "ISIC-2018-Seg"]),
    "blink": ("Eye blink", ["HUST-LBEW-Blink", "Epan-EyeBlink2-Blink"]),
}

INTRO = [
    "The terms of the datasets of this pack, as the `license` of their catalog cards",
    "records them, with the source the card links and the date it was checked. A card says",
    "when that source is not the official page (SLAKE, for example). TysirAI hosts data",
    "only where its license allows it (today: a copy of PatchCamelyon, CC0); the published",
    'dataset cards hold no data. "Unstated" means that the source',
    "states nothing on the point: it does not mean that the use is allowed.",
]


def cell(value: object) -> str:
    """Card text as plain text in a table cell: no HTML, no column break."""
    return html.escape(str(value), quote=False).replace("|", "\\|")


def render(title: str, folders: list[str], catalog: Path) -> str:
    rows = []
    for folder in folders:
        card = yaml.safe_load((catalog / "datasets" / folder / "card.yaml").read_text("utf-8"))
        terms = card["license"]
        url = str(terms.get("url") or "")
        name = cell(terms["name"])
        linked = f"[{name}]({url})" if url.startswith(("https://", "http://")) else name
        rows.append(
            f"| {cell(card['title'])} (`{cell(card['name'])}`) | {linked} "
            f"| {cell(terms['redistribution'])} | {cell(terms['commercial'])} "
            f"| {cell(terms['checked'])} |"
        )
    return "\n".join(
        [
            f"# {title} dataset licenses",
            "",
            *INTRO,
            "",
            "| Dataset | Terms | Redistribution | Commercial use | Checked |",
            "|---|---|---|---|---|",
            *rows,
            "",
            "This page is written by `scripts/dataset_licenses.py` from the cards.",
            "",
        ]
    )


def unlisted(catalog: Path) -> list[str]:
    """Cards with the task of a pack below that no pack lists."""
    listed = {f for _, folders in PACKS.values() for f in folders}
    tasks = set()
    for folder in listed:
        card = yaml.safe_load((catalog / "datasets" / folder / "card.yaml").read_text("utf-8"))
        tasks |= set(card.get("tasks") or [])
    out = []
    for path in sorted((catalog / "datasets").glob("*/card.yaml")):
        card = yaml.safe_load(path.read_text("utf-8"))
        if path.parent.name not in listed and set(card.get("tasks") or []) & tasks:
            out.append(path.parent.name)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="only compare the pages")
    args = parser.parse_args()
    catalog = ROOT / "catalog"
    pages = {
        ROOT / "docs" / "packs" / pack / "dataset-licenses.md": render(title, folders, catalog)
        for pack, (title, folders) in PACKS.items()
    }
    if args.check:
        problems = [
            f"out of date (run scripts/dataset_licenses.py): {page.relative_to(ROOT)}"
            for page, text in pages.items()
            if not page.is_file() or page.read_text("utf-8") != text
        ]
        problems += [
            f"{name}: a card of these packs that no pack lists" for name in unlisted(catalog)
        ]
        if problems:
            sys.exit("\n".join(problems))
        return
    for page, text in pages.items():
        tmp = page.with_suffix(".tmp")
        tmp.write_bytes(text.encode("utf-8"))
        os.replace(tmp, page)


if __name__ == "__main__":
    main()
