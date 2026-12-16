"""The histopathology pack: the NCT-CRC-HE label reader, on file names only."""

from __future__ import annotations

from pathlib import Path

from tysirai.data.loaders import _labels
from tysirai.packs.histo import NCT_CRC_CLASSES, read_nct_crc


def test_the_class_is_the_folder_of_the_image(tmp_path: Path) -> None:
    rels = [
        "NCT-CRC-HE-100K/ADI/ADI-AAAFLCLY.tif",
        "CRC-VAL-HE-7K/TUM/TUM-TCGA-AAAA.tif",
        "CRC-VAL-HE-7K/NORM/NORM-TCGA-BBBB.tif",
        "README.txt",
        "other/x.tif",
    ]
    found = read_nct_crc(tmp_path, rels)
    assert found == {
        rels[0]: {"tissue": 0},
        rels[1]: {"tissue": 8},
        rels[2]: {"tissue": NCT_CRC_CLASSES.index("NORM")},
    }
    assert len(NCT_CRC_CLASSES) == 9
    assert _labels("histo.nct_crc") is read_nct_crc
