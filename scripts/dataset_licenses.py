"""Write the dataset-licenses pages of the medical and blink packs from the catalog cards.

    python scripts/dataset_licenses.py [--check]

Each row is the `license` of a card (name, url, redistribution, commercial, checked), so the
page says only what the card says. `--check` exits with 1 when a page differs from its cards;
tests/unit/test_dataset_licenses.py runs it in CI. The STR and age pages are written by hand
from the official sources and are not touched.
"""

from __future__ import annotations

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
    "seg": ("Skin lesion segmentation", ["ISIC-2016-Seg", "ISIC-2017-Seg", "ISIC-2018-Seg"]),
    "blink": ("Eye blink", ["HUST-LBEW-Blink", "Epan-EyeBlink2-Blink"]),
}

INTRO = [
    "The terms of the datasets of this pack, as the `license` of their catalog cards",
    "records them, with the date each was checked against its official source. TysirAI",
    'hosts none of this data; the published dataset cards hold no data. "Unstated" means',
    "that the source states nothing on the point: it does not mean that the use is allowed.",
]


def render(title: str, folders: list[str], catalog: Path) -> str:
    rows = []
    for folder in folders:
        card = yaml.safe_load((catalog / "datasets" / folder / "card.yaml").read_text("utf-8"))
        terms = card["license"]
        rows.append(
            f"| {card['title']} (`{card['name']}`) | [{terms['name']}]({terms['url']}) "
            f"| {terms['redistribution']} | {terms['commercial']} | {terms['checked']} |"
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


def main() -> None:
    catalog, check, stale = ROOT / "catalog", "--check" in sys.argv[1:], []
    for pack, (title, folders) in PACKS.items():
        page = ROOT / "docs" / "packs" / pack / "dataset-licenses.md"
        text = render(title, folders, catalog)
        if check:
            if not page.is_file() or page.read_text("utf-8") != text:
                stale.append(str(page.relative_to(ROOT)))
        else:
            page.write_bytes(text.encode("utf-8"))
    if stale:
        sys.exit("out of date (run scripts/dataset_licenses.py): " + ", ".join(stale))


if __name__ == "__main__":
    main()
