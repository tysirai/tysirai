"""Labels and splits of the age datasets from the split files, matched by the end of the path."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest

from tysirai.packs.age import labels

ROWS = [
    {
        "img_path": "UTKFace/part1/26_1_4_20170103235712113.jpg",
        "age": 26,
        "race": "Other",
        "folder": 0,
    },
    {
        "img_path": "UTKFace/part3/39_1_20170116174525125.jpg",
        "age": 39,
        "race": "White",
        "folder": 9,
    },
]
CSV = (
    "filename,age,gender,x_min,y_min,x_max,y_max,head_roll,head_yaw,head_pitch\n"
    "13/nm0000313_rm1_1949-12-4_2010.jpg,61,M,46,67,91,133,0,0,0\n"
)


@pytest.fixture
def pinned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake(repository: str, revision: str, path: str, sha256: str) -> Path:
        target = tmp_path / Path(path).name
        if path.endswith(".json"):
            target.write_text(json.dumps(ROWS), encoding="utf-8")
        else:
            target.write_text(
                CSV if "test" in path else CSV.splitlines()[0] + "\n", encoding="utf-8"
            )
        return target

    monkeypatch.setattr(labels, "fetch_pinned", fake)
    labels._table.cache_clear()
    yield
    labels._table.cache_clear()


def test_paplham_labels_and_splits(pinned: None) -> None:
    files = ["images/26_1_4_20170103235712113.jpg", "x/39_1_20170116174525125.jpg", "other.jpg"]
    found = labels.read_labels("UTKFace", Path("."), files)
    assert found == {
        files[0]: {"age": 26.0, "gender": "female", "race": "4"},
        files[1]: {"age": 39.0, "gender": None, "race": None},  # a file name with 3 fields
    }
    assert labels.assignments("UTKFace") == {
        "26_1_4_20170103235712113.jpg": "folder0",
        "39_1_20170116174525125.jpg": "folder9",
    }


def test_names_differing_only_in_case_are_matched(pinned: None) -> None:
    files = ["release/26_1_4_20170103235712113.JPG"]
    found = labels.read_labels("UTKFace", Path("."), files)
    assert found == {files[0]: {"age": 26.0, "gender": "female", "race": "4"}}


def test_names_differing_only_in_spaces_are_matched(pinned: None) -> None:
    files = ["part1/26_1_4_20170103235712113 .jpg"]  # as one file of the UTKFace release
    found = labels.read_labels("UTKFace", Path("."), files)
    assert found == {files[0]: {"age": 26.0, "gender": "female", "race": "4"}}


@pytest.mark.parametrize("name", ["26_1_4_20170103235712113.pg", "26_1_4_20170103235712113.jpeg"])
def test_names_with_a_broken_jpeg_suffix_are_matched(pinned: None, name: str) -> None:
    files = [f"part3/{name}"]  # as `44_1_4_20170116235150272.pg` of the UTKFace release
    found = labels.read_labels("UTKFace", Path("."), files)
    assert found == {files[0]: {"age": 26.0, "gender": "female", "race": "4"}}


def test_a_suffix_without_a_dot_is_not_matched(pinned: None) -> None:
    files = ["part3/26_1_4_20170103235712113jpg"]
    assert labels.read_labels("UTKFace", Path("."), files) == {}


def test_imdb_clean_is_matched_by_folder_and_file(pinned: None) -> None:
    files = [
        os.path.join("crops", "13", "nm0000313_rm1_1949-12-4_2010.jpg"),
        "12/nm0000313_rm1_1949-12-4_2010.jpg",
    ]
    found = labels.read_labels("IMDB-Clean", Path("."), files)
    assert list(found) == [files[0]]
    assert found[files[0]] == {
        "age": 61.0,
        "gender": "male",
        "box": [46.0, 67.0, 91.0, 133.0],
        "identity": "nm0000313",
    }
    assert labels.assignments("IMDB-Clean") == {"13/nm0000313_rm1_1949-12-4_2010.jpg": "test"}


def test_readers_are_registered() -> None:
    from tysirai.data.loaders import _label_readers

    for name in ["agedb", "cacd", "appa-real", "fg-net", "utkface", "imdb-clean"]:
        assert f"age.{name}" in _label_readers


def test_appa_real_reads_the_real_age_and_annotations_of_the_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = [{"img_path": "APPA/000001.jpg", "age": 20, "std_age": 4.0, "folder": 0}]
    split = tmp_path / "CLAP2016.json"
    split.write_text(json.dumps(rows), encoding="utf-8")
    monkeypatch.setattr(labels, "fetch_pinned", lambda *args: split)
    labels._table.cache_clear()
    gt = (
        "file_name,num_ratings,apparent_age_avg,apparent_age_std,real_age\n"
        "000001.jpg,63,20.0793650793651,4.09681854260339,18\n"
    )
    categories = (
        "file,gender,race,makeup,time,happiness\n"
        "000001.jpg,female,caucasian,verysubtle,modernphoto,neutral\n"
    )
    files = dict(labels.APPA_REAL_FILES)  # the synthetic files stand for the official ones
    for name, text in [("gt_avg_train.csv", gt), ("allcategories_train.csv", categories)]:
        files[name] = (hashlib.sha256(text.encode()).hexdigest(), *files[name][1:])
    monkeypatch.setattr(labels, "APPA_REAL_FILES", files)
    copy = tmp_path / "copy"
    (copy / "release" / "train").mkdir(parents=True)
    images = ["release/train/000001.jpg", "release/train/000001.JPG"]
    try:
        assert labels.read_labels("APPA-REAL", copy, images[:1]) == {
            images[0]: {"age": None, "apparent": 20.0, "apparent_std": 4.0}
        }  # no release files in the copy: no real age
        (copy / "release" / "gt_avg_train.csv").write_text(gt, encoding="utf-8", newline="")
        (copy / "allcategories_train.csv").write_text(categories, encoding="utf-8", newline="")
        (copy / "._allcategories_train.csv").write_bytes(b"\x00\x05\x16\x07")  # macOS fork
        expected = {
            "age": 18.0,
            "apparent": 20.0,  # the split file, not the exact mean of the release
            "apparent_std": 4.0,
            "gender": "female",
            "race": "caucasian",
            "makeup": "verysubtle",
            "time": "modernphoto",
            "happiness": "neutral",
        }
        for image in images:  # the name of another case gets the fields of the release too
            assert labels.read_labels("APPA-REAL", copy, [image]) == {image: expected}
        (copy / "allcategories_train.csv").write_text(categories + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=r"allcategories_train\.csv: not the file"):
            labels.read_labels("APPA-REAL", copy, images[:1])
    finally:
        labels._table.cache_clear()
