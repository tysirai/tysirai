"""Labels and splits of the age datasets, read from pinned files of their public sources.

The labels of a folder of images come from a label reader (`tysirai.data.loaders`), named by
the variant of the card (`labels`). The readers of this pack read:

- the split files of Paplham and Franc (CVPR 2024; repository
  `paplhjak/Facial-Age-Estimation-Benchmark-Databases`, MIT) at a pinned commit, for AgeDB,
  CACD, APPA-REAL, FG-NET and UTKFace: per image its age (for APPA-REAL the mean apparent age
  and its standard deviation), its identity when the dataset has one, and its folder;
- for APPA-REAL, the real age (`gt_avg_<split>.csv` of the release) and the extended
  annotations (`allcategories_<split>.csv`: gender, race, makeup, time, happiness), from the
  copy itself;
- the CSV files of IMDB-Clean (repository `yiminglin-ai/imdb-clean`, MIT) at a pinned commit.

Every file is downloaded once and checked against its SHA-256. An image is matched by the end
of its path: the file name (Paplham and Franc), or the last folder and the file name
(IMDB-Clean), so the copy may sit in any folder.

The splits of the cards follow the same files: AgeDB and UTKFace have
the 10 subject-exclusive folders of Paplham and Franc (`folder0` to `folder9`); CACD has their
`train`, `valid` and `test` folders; APPA-REAL and IMDB-Clean have their official splits;
FG-NET has one split `all` (its folders are the 82 subjects). `assignments` gives the split of
every image, for the manifest of a copy (`scripts/make_manifest.py --assign`):

    python -m tysirai.packs.age.labels AgeDB > agedb-splits.tsv

Built on: the standard library (csv, json).
"""

from __future__ import annotations

import csv
import functools
import hashlib
import json
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from tysirai.data.loaders import register_labels
from tysirai.hosts.pinned import fetch_pinned

__all__ = ["DATASETS", "IMDB_CLEAN", "PAPLHAM", "assignments", "read_labels"]

PAPLHAM = "paplhjak/Facial-Age-Estimation-Benchmark-Databases"
PAPLHAM_REVISION = "9be639bcd979c93db0e9c78002db78eb3f9167ab"
IMDB_CLEAN = "yiminglin-ai/imdb-clean"
IMDB_CLEAN_REVISION = "08b455ad7d24ed2906d4c94aad6018c5e0b37ce9"
IMDB_CLEAN_FILES = {
    "train": (
        "csvs/imdb_train_new_1024.csv",
        "984308987065825f28fd134e8ec4eab08e69bcd3a8ff9d1098e5b842fe3157f2",
    ),
    "valid": (
        "csvs/imdb_valid_new_1024.csv",
        "3e6d3f0870bf82074b40e21da02d5bb0a2fdbbef8aa8b06560d3b8ab2a4ba764",
    ),
    "test": (
        "csvs/imdb_test_new_1024.csv",
        "8ca2a7b67b9a0905e7fc115be46f23f47cdf7758da45addfbe9d8e2c5030d105",
    ),
}  # fmt: skip


def _folders(names: list[str]) -> Callable[[int], str]:
    return lambda folder: names[folder]


def _ten(folder: int) -> str:
    return f"folder{folder}"


def _gender(value: str) -> str:
    return {"m": "male", "f": "female"}[value.lower()]


def _utkface(row: dict[str, Any]) -> dict[str, Any]:
    """Gender and race from the file name `[age]_[gender]_[race]_[date&time].jpg`; 4 files
    of the release have a missing or malformed field, and get none."""
    parts = Path(row["img_path"]).name.split("_")
    fields: dict[str, Any] = {"age": float(row["age"]), "gender": None, "race": None}
    if len(parts) == 4 and parts[1] in ("0", "1"):
        fields |= {"gender": ("male", "female")[int(parts[1])], "race": parts[2]}
    return fields


DATASETS: dict[str, dict[str, Any]] = {
    "AgeDB": {
        "file": (
            "AgeDB.json",
            "bea9db2cf082a203763d2ea1f7f062cff67206bba608c505a5fd59323bbc17d8",
        ),
        "split": _ten,
        "fields": lambda r: {
            "age": float(r["age"]), "gender": _gender(r["gender"]), "identity": r["name"]
        },
    },
    "CACD": {
        "file": (
            "CACD2000.json",
            "f0d383dc1f41cdbec497ec51d27f2fb6b87db758d81f3f44e89a7b1c13c1c78b",
        ),
        "split": _folders(["train", "valid", "test"]),
        "fields": lambda r: {"age": float(r["age"]), "identity": str(r["id_num"])},
    },
    "APPA-REAL": {
        "file": (
            "CLAP2016.json",
            "a2db38eb3841b4ef8fac57f05f54c15332d858cdb2cb1cffa6aa3f460f467034",
        ),
        "split": _folders(["train", "valid", "test"]),
        # the real age is not in the split file: `read_labels` takes it from the copy
        "fields": lambda r: {
            "age": None, "apparent": float(r["age"]), "apparent_std": float(r["std_age"])
        },
    },
    "FG-NET": {
        "file": (
            "FG-Net.json",
            "d22dacd8d0de05f2cb520040a288057ae9d5c1d3c37cb94c0a4aa5ee5fe1dec7",
        ),
        "split": lambda folder: "all",
        "fields": lambda r: {"age": float(r["age"]), "identity": str(r["id_num"])},
    },
    "UTKFace": {
        "file": (
            "UTKFace.json",
            "773bbef940c3d844b0d18d266f6f764dfae396a858355a18a9123ab2e79152c1",
        ),
        "split": _ten,
        "fields": _utkface,
    },
}  # fmt: skip
"""Per dataset: the split file of Paplham and Franc, its folder to the split of the card, and
the fields of one image."""


def _key(path: str, depth: int) -> str:
    """The last `depth` parts of a path, with `/`."""
    return "/".join(path.replace("\\", "/").split("/")[-depth:])


def _fold(name: str) -> str:
    """A name without case and spaces, its JPEG suffix written `.jpg`, for `read_labels`."""
    return re.sub(r"\.?(jpe?g|pg)$", ".jpg", "".join(name.casefold().split()))


def _paplham(dataset: str) -> list[dict[str, Any]]:
    name, sha256 = DATASETS[dataset]["file"]
    rows = json.loads(fetch_pinned(PAPLHAM, PAPLHAM_REVISION, name, sha256).read_bytes())
    if not isinstance(rows, list):
        raise ValueError(f"{name}: expected a list of images")
    return rows


def _imdb_clean() -> dict[str, tuple[str, dict[str, Any]]]:
    """Image key (`<folder>/<file>`) to its split and fields."""
    table: dict[str, tuple[str, dict[str, Any]]] = {}
    for split, (path, sha256) in IMDB_CLEAN_FILES.items():
        text = fetch_pinned(IMDB_CLEAN, IMDB_CLEAN_REVISION, path, sha256).read_text("utf-8")
        for row in csv.DictReader(text.splitlines()):
            box = [float(row[k]) for k in ("x_min", "y_min", "x_max", "y_max")]
            fields = {
                "age": float(row["age"]),
                "gender": _gender(row["gender"]),
                "box": box,
                "identity": Path(row["filename"]).name.split("_")[0],  # the IMDb person id
            }
            table[_key(row["filename"], 2)] = (split, fields)
    return table


@functools.cache
def _table(dataset: str) -> tuple[int, dict[str, tuple[str, dict[str, Any]]]]:
    """Key depth, and key to split and fields, of every image of `dataset`."""
    if dataset == "IMDB-Clean":
        return 2, _imdb_clean()
    spec = DATASETS[dataset]
    table = {
        _key(row["img_path"], 1): (spec["split"](int(row["folder"])), spec["fields"](row))
        for row in _paplham(dataset)
    }
    return 1, table


def assignments(dataset: str) -> dict[str, str]:
    """The split of every image of `dataset`, keyed by the end of its path."""
    _, table = _table(dataset)
    return {key: split for key, (split, _) in table.items()}


_REAL_AGE = ("file_name", {"real_age": "age"})
_ANNOTATIONS = ("file", {k: k for k in ("gender", "race", "makeup", "time", "happiness")})
APPA_REAL_FILES = {
    "gt_avg_train.csv": (
        "5d803f1651ee77999139a08ef8bffc3d026f0342f4dbde6ac9532f7a406e7652", *_REAL_AGE
    ),
    "gt_avg_valid.csv": (
        "f510b51ae2c963c9b10a78d6344519585dfec95f6f560feaddd73e61749ced21", *_REAL_AGE
    ),
    "gt_avg_test.csv": (
        "fe600666b9f9c3408e61be63528d30d6c923af842471bd9c47c3a6ba6bcf3ff1", *_REAL_AGE
    ),
    "allcategories_train.csv": (
        "272487194870800413b73c78ec6a42a512fa89366d53a4f0d9e14f9a1fbccab6", *_ANNOTATIONS
    ),
    "allcategories_valid.csv": (
        "845f3d427b553c7a20cd7c58464a1dcdd9b8b9745f77d8011503ada942f73a39", *_ANNOTATIONS
    ),
    "allcategories_test.csv": (
        "a14aeb7881a089359fa3e26843740e14c8f353b1f626fb93e26cfe48ceca6126", *_ANNOTATIONS
    ),
}  # fmt: skip
"""The files of the APPA-REAL release (`gt_avg_<split>.csv`) and of its extended annotations
(`allcategories_<split>.csv`): their SHA-256 (checked on an official copy, 2026-12-13), the
column of the file name, and the columns read, renamed."""


def _appa_real(root: Path) -> dict[str, dict[str, Any]]:
    """The real age and the extended annotations of APPA-REAL, from the files found in the
    copy; a file that is not there adds nothing, a file of other content is refused.

    The apparent age stays that of the split file, which rounds the mean of the votes to a
    year and gives their population standard deviation; `gt_avg_*.csv` has the exact mean and
    the sample standard deviation, so it would change the results of `age/appa-real@v1`."""
    fields: dict[str, dict[str, Any]] = {}
    for file, (sha256, name, columns) in APPA_REAL_FILES.items():
        for path in sorted(root.rglob(file)):
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != sha256:
                raise ValueError(f"{path.name}: not the file of the official release (SHA-256)")
            rows = csv.DictReader(data.decode("utf-8").splitlines())
            missing = {name, *columns} - set(rows.fieldnames or [])
            if missing:
                raise ValueError(f"{path.name}: no column {sorted(missing)}")
            for row in rows:
                one = fields.setdefault(row[name], {})
                one |= {new: row[old] for old, new in columns.items()}
    for one in fields.values():
        if "age" in one:
            one["age"] = float(one["age"])
    return fields


def read_labels(dataset: str, root: Path, files: list[str]) -> dict[str, dict[str, Any]]:
    """The fields of each file of a copy; files that the table does not know are left out.

    A name is matched exactly, else without case and spaces and with a broken JPEG suffix
    repaired, when only one entry of the table matches (the official FG-NET release has
    `001A02.JPG` where the split file has `001a02.JPG`; the UTKFace release has
    `24_0_1_20170116220224657 .jpg` and `44_1_4_20170116235150272.pg`).
    For APPA-REAL, the release files in the copy add the real age and the extended
    annotations (`_appa_real`)."""
    depth, table = _table(dataset)
    extra = _appa_real(root) if dataset == "APPA-REAL" else {}
    folded: dict[str, str | None] = {}  # folded name to the name of the table, if only one
    for key in table:
        folded[_fold(key)] = None if _fold(key) in folded else key
    out = {}
    for rel in files:
        key = _key(rel, depth)
        name = key if key in table else folded.get(_fold(key))
        if name is not None:
            out[rel] = table[name][1] | extra.get(name, {})
    return out


def _reader(dataset: str) -> Callable[[Path, list[str]], dict[str, dict[str, Any]]]:
    return lambda root, files: read_labels(dataset, root, files)


if __name__ != "__main__":  # run with -m, the package has already registered the readers
    for _dataset in [*DATASETS, "IMDB-Clean"]:
        register_labels(f"age.{_dataset.lower()}", _reader(_dataset))


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in [*DATASETS, "IMDB-Clean"]:
        sys.exit(
            f"usage: python -m tysirai.packs.age.labels {{{','.join([*DATASETS, 'IMDB-Clean'])}}}"
        )
    for key, split in sorted(assignments(sys.argv[1]).items()):
        print(f"{key}\t{split}")
