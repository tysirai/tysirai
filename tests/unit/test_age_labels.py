"""Labels and splits of the age datasets from the split files, matched by the end of the path."""

from __future__ import annotations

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
