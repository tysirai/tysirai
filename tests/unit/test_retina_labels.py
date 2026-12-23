"""The retina pack: the IDRiD and RFMiD label readers, on synthetic copies of the archives."""

from __future__ import annotations

from pathlib import Path

import pytest

from tysirai.data.loaders import _labels
from tysirai.packs.retina import RFMID_CLASSES, read_idrid, read_rfmid

IDRID_HEADER = "Image name,Retinopathy grade,Risk of macular edema ,,,"
TRAIN, TEST = "1. Original Images/a. Training Set", "1. Original Images/b. Testing Set"


def idrid(tmp_path: Path, train: list[str], test: list[str]) -> Path:
    root = tmp_path / "B. Disease Grading"
    labels = root / "2. Groundtruths"
    labels.mkdir(parents=True)
    for name, rows in [("a. IDRiD_Disease Grading_Training Labels.csv", train),
                       ("b. IDRiD_Disease Grading_Testing Labels.csv", test)]:  # fmt: skip
        (labels / name).write_bytes("\r\n".join([IDRID_HEADER, *rows, ",,,,,"]).encode())
    return root


def test_idrid_grades_by_split_and_name(tmp_path: Path) -> None:
    root = idrid(tmp_path, ["IDRiD_001,3,2,,,", "IDRiD_002,0,0,,,"], ["IDRiD_001,4,1"])
    found = read_idrid(root, [f"{TRAIN}/IDRiD_001.jpg", f"{TEST}/IDRiD_001.jpg",
                              f"{TRAIN}/IDRiD_009.jpg", "2. Groundtruths/x.jpg"])  # fmt: skip
    assert found == {
        f"{TRAIN}/IDRiD_001.jpg": {"dr_grade": 3, "dme_grade": 2},
        f"{TEST}/IDRiD_001.jpg": {"dr_grade": 4, "dme_grade": 1},
    }
    assert _labels("retina.idrid") is read_idrid


@pytest.mark.parametrize("row", ["IDRiD_001,5,0", "IDRiD_001,2,3", "IDRiD_001,,1"])
def test_idrid_refuses_a_grade_out_of_range(tmp_path: Path, row: str) -> None:
    with pytest.raises(ValueError, match="IDRiD_001"):
        read_idrid(idrid(tmp_path, [row], []), [])


def test_idrid_refuses_two_rows_of_one_image(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="two rows"):
        read_idrid(idrid(tmp_path, ["IDRiD_001,1,0", "IDRiD_001,1,0"], []), [])


def rfmid(
    tmp_path: Path, rows: dict[str, list[str]], columns: tuple[str, ...] = RFMID_CLASSES
) -> Path:
    root = tmp_path / "B. RFMiD_Challenge_Dataset"
    labels = root / "2. Groundtruths"
    labels.mkdir(parents=True)
    header = ",".join(["ID", "Disease_Risk", *columns])
    for name, lines in rows.items():
        (labels / name).write_text("﻿" + "\n".join([header, *lines]), encoding="utf-8")
    return root


def row(image: int, *positive: str) -> str:
    vector = [str(int(c in positive)) for c in RFMID_CLASSES]
    return ",".join([str(image), str(int(bool(positive))), *vector])


def test_rfmid_labels_in_the_order_of_the_classes(tmp_path: Path) -> None:
    root = rfmid(tmp_path, {"a. RFMiD_Training_Labels.csv": [row(1, "DR", "OTHER")],
                            "c. RFMiD_Testing_Labels.csv": [row(1)]})  # fmt: skip
    found = read_rfmid(root, ["1. Original Images/a. Training Set/1.png",
                              "1. Original Images/c. Testing Set/1.png",
                              "1. Original Images/b. Validation Set/1.png"])  # fmt: skip
    train = found["1. Original Images/a. Training Set/1.png"]
    assert train["disease_risk"] == 1
    assert [RFMID_CLASSES[i] for i, v in enumerate(train["diseases"]) if v] == ["DR", "OTHER"]
    assert found["1. Original Images/c. Testing Set/1.png"] == {
        "diseases": [0] * 28,
        "disease_risk": 0,
    }
    assert len(found) == 2
    assert _labels("retina.rfmid") is read_rfmid


def test_rfmid_refuses_the_45_class_release(tmp_path: Path) -> None:
    columns = (*RFMID_CLASSES[:-1], "ERM2")  # release A names the merged classes one by one
    root = rfmid(tmp_path, {"a. RFMiD_Training_Labels.csv": [row(1)]}, columns)
    with pytest.raises(ValueError, match="28 classes"):
        read_rfmid(root, [])


def test_rfmid_refuses_two_files_of_one_split_and_a_copy_without_labels(tmp_path: Path) -> None:
    root = rfmid(
        tmp_path, {"a. RFMiD_Training_Labels.csv": [row(1)], "RFMiD_Training_Labels.csv": []}
    )
    with pytest.raises(ValueError, match="two label files"):
        read_rfmid(root, [])
    with pytest.raises(FileNotFoundError):
        read_rfmid(tmp_path / "empty", [])
