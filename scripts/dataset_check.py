"""Compare a variant of a dataset card with the original files, for its `check.yaml` (#1012).

    python scripts/dataset_check.py CIFAR-10 release --originals FOLDER --copy FOLDER \
        --out check.yaml --page samples.html

`--originals` has the files as released, `--copy` the variant that the loader reads. The steps of
`tysirai.catalog.checks` made here are the files, the number of samples, what `load_dataset` gives
for each medium, and the labels of each layer. The other side of the comparison is a reader in this
file (`READERS`), written from the description of the dataset and without the loader, the makers and
the label readers of TysirAI, so that one error cannot be in both.

The dataset is the name of a card, or with its version (`APPA-REAL@v1`) an earlier one. The variant
of a card of the format 3 is `files`, or the name of an alternative; `--copy` is then a folder that
also has the official files that the alternative needs.

Every label is compared. The content is compared for every sample of a split of up to 100,000, else
for 10,000 random ones (`--seed`). With a difference nothing is written until `--issue` gives the
number of its issue.

A sample without a label or a file on both sides is counted as `missing`; on one side only, it is a
difference.

A copy with several media also needs the step `same_moment`, and a card with a calibration may have
its step. They are not written yet and come with the first such dataset (#1021): `same_moment` is
`not_run` until then, or `not_needed` when the reader says why.

`--page` writes 20 random samples with their labels, as the loader gives them, to an HTML file for
the last step, which a person does. The page holds samples of the dataset: it is not published.

Built on: numpy, pillow, tysirai.data.loaders (the side that is checked), tysirai.catalog.checks.
"""

from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import gzip
import hashlib
import html
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any
from zipfile import ZipFile

import numpy as np
import yaml
from PIL import Image, ImageOps

import tysirai
from tysirai.catalog.cards import DatasetCard, Layer, card_folder
from tysirai.catalog.checks import _ROUNDING, ALL_UP_TO, AT_RANDOM, Check, CheckFile, copy_hash
from tysirai.catalog.scanner import Registry, scan
from tysirai.data.loaders import load_dataset

ROOT = Path(__file__).resolve().parents[1]
SHOWN = 20
_NUMBERED = re.compile(r"\b(\d+) ([^\W\d][\w -]*?)(?=[,)]|$)")


@dataclass(frozen=True)
class File:
    """An original file. `checksum` (`md5:...`) and `size` when the official page gives them."""

    name: str
    url: str | None = None
    checksum: str | None = None
    size: int | None = None


@dataclass
class Split:
    """A split as the reader of this script finds it, in the order of the rows of the card or with
    the sample ids."""

    labels: Mapping[str, Sequence[Any]]
    """Layer to one label per sample, None where the original has none."""
    content: Callable[[int], Mapping[str, np.ndarray | None]]
    """Row to its media, each as an array, None where the original has no file. It is called with
    rising rows, so a reader can go through an archive once."""
    ids: Sequence[str] | None = None
    """The sample id of each row, for a card without an order of the rows, such as a folder tree."""


@dataclass
class Original:
    splits: dict[str, Split]
    names: dict[str, list[str]] = field(default_factory=dict)
    """Layer to its class names in the order of the numbers, from the original files. Without
    them only the numbers are compared."""


@dataclass(frozen=True)
class Reader:
    files: tuple[File, ...]
    read: Callable[[Path], Original]
    note: str | None = None
    one_moment: str | None = None
    """Of a copy with several media: why they need no `same_moment`, such as a crop of a photo."""


def _image(data: bytes) -> np.ndarray:
    """The pixels as stored, turned upright when the file says that the camera was turned."""
    return np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(data))))


def _mask(data: bytes) -> str:
    """A mask as one value that can be compared: its size, its type and its pixels."""
    pixels = _image(data)
    return f"{pixels.shape} {pixels.dtype} {hashlib.sha256(pixels.tobytes()).hexdigest()}"


def _files(archive: Path) -> Iterator[tuple[str, IO[bytes]]]:
    """The files of a tar archive in its order."""
    with tarfile.open(archive) as tar:
        for member in tar:
            if member.isfile() and (file := tar.extractfile(member)) is not None:
                yield member.name, file


def _members(archive: Path) -> dict[str, bytes]:
    """A small archive, by the names without their folders."""
    return {Path(name).name: file.read() for name, file in _files(archive)}


class _Stream:
    """The files of large tar archives, asked for in the order of the archives."""

    def __init__(self, archives: Sequence[Path]) -> None:
        self.archives = archives
        self.rest: Iterator[tuple[str, IO[bytes]]] = iter(())

    def names(self) -> list[str]:
        return [name for archive in self.archives for name, _ in _files(archive)]

    def read(self, name: str) -> bytes:
        for _ in range(2):  # once from here, and once from the start
            for found, file in self.rest:
                if found == name:
                    return file.read()
            self.rest = (pair for archive in self.archives for pair in _files(archive))
        raise KeyError(name)


def _rows(archive: ZipFile, name: str) -> list[dict[str, str]]:
    with archive.open(name) as file:
        return list(csv.DictReader(io.TextIOWrapper(file, "utf-8-sig", newline="")))


def _cifar10(folder: Path) -> Original:
    """Records of 3,073 bytes: the label, then the red, green and blue plane of 32 x 32."""
    parts = _members(folder / "cifar-10-binary.tar.gz")

    def split(names: list[str]) -> Split:
        rows = np.frombuffer(b"".join(parts[n] for n in names), np.uint8).reshape(-1, 3073)
        return Split(
            {"label": rows[:, 0].tolist()},
            lambda i: {"image": rows[i, 1:].reshape(3, 32, 32).transpose(1, 2, 0)},
        )

    return Original(
        {
            "train": split([f"data_batch_{i}.bin" for i in (4, 3, 2, 5, 1)]),
            "test": split(["test_batch.bin"]),
        },
        {"label": parts["batches.meta.txt"].decode().split()},
    )


APPA = ("train", "valid", "test")
NIH = tuple(f"images_{i:03}.tar.gz" for i in range(1, 13))
FINDINGS = (
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening",
    "Hernia",
)  # fmt: skip
TISSUES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
UTK = {
    "part1.tar.gz": ("1mb5Z24TsnKI3ygNIlX6ZFiwUj0_PmpAW", 873860912),
    "part2.tar.gz": ("19vdaXVRtkP-nyxz1MYwXiFsh_m_OL72b", 458577713),
    "part3.tar.gz": ("1oj9ZWsLV2-k2idoW_nRSrLQLUP3hus3b", 56967299),
}
FACES = {
    "blur": ("clear", "normal", "heavy"),
    "expression": ("typical", "exaggerated"),
    "illumination": ("normal", "extreme"),
    "invalid": ("no", "yes"),
    "occlusion": ("none", "partial", "heavy"),
    "pose": ("typical", "atypical"),
}
"""The numbers of a face after its box in the label file of WIDER FACE, by its readme.txt."""
WIDER = {
    "WIDER_train.zip": "e23b76129c825cafae8be944f65310b2e1ba1c76885afe732f179c41e5ed6d59",
    "WIDER_val.zip": "f9efbd09f28c5d2d884be8c0eaef3967158c866a593fc36ab0413e4b2a58a17a",
    "WIDER_test.zip": "3b0313e11ea292ec58894b47ac4c0503b230e12540330845d70a7798241f88d3",
}
WIDER_AT = (
    "https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/"
    "db171f1b7fedf4d3453e81297ff02f9915356d19/data/"
)
PCAM = {
    "train_x": "1571f514728f59376b705fc836ff4b63",
    "train_y": "35c2d7259d906cfc8143347bb8e05be7",
    "valid_x": "d5b63470df7cfa627aeec8b9dc0c066e",
    "valid_y": "2b85f58b927af9964a4c15b8f7e8f179",
    "test_x": "d8c2d60d490dbd479f8199bdfa0cf6ec",
    "test_y": "60a7035772fbdb7f34eb86d4420cf66a",
}
FIGSHARE = {
    "brainTumorDataPublic_1-766.zip": ("3381290", "74b949ad33f042e6e103523091cd1428"),
    "brainTumorDataPublic_767-1532.zip": ("3381296", "7e8a875500d2c8a346f270538e29890e"),
    "brainTumorDataPublic_1533-2298.zip": ("3381293", "8227bf6080cb71f15a88be8d25c79ae7"),
    "brainTumorDataPublic_2299-3064.zip": ("3381302", "b378a80d6174e5317d59eb28430c6652"),
}
SLAKE_AT = (
    "https://huggingface.co/datasets/BoKelvin/SLAKE/resolve/"
    "a9083ce6c34ac3ffb17671a605962924d8a8f9e9/"
)


def _cifar100(folder: Path) -> Original:
    """Records of 3,074 bytes: the coarse label, the fine label, then the planes as in CIFAR-10."""
    parts = _members(folder / "cifar-100-binary.tar.gz")

    def split(name: str) -> Split:
        rows = np.frombuffer(parts[name], np.uint8).reshape(-1, 3074)
        return Split(
            {"superclass": rows[:, 0].tolist(), "label": rows[:, 1].tolist()},
            lambda i: {"image": rows[i, 2:].reshape(3, 32, 32).transpose(1, 2, 0)},
        )

    return Original(
        {"train": split("train.bin"), "test": split("test.bin")},
        {
            "label": parts["fine_label_names.txt"].decode().split(),
            "superclass": parts["coarse_label_names.txt"].decode().split(),
        },
    )


def _slake(folder: Path) -> Original:
    """The questions with `q_lang` en of each JSON file, in its order."""
    images = ZipFile(folder / "imgs.zip")

    def split(name: str) -> Split:
        rows = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
        rows = [row for row in rows if row["q_lang"] == "en"]
        return Split(
            {n: [row[n] for row in rows] for n in ("answer", "answer_type", "content_type", "qid")},
            lambda i: {
                "image": _image(images.read(f"imgs/{rows[i]['img_name']}")),
                "question": np.asarray(rows[i]["question"]),
            },
        )

    return Original({name: split(name) for name in ("train", "validation", "test")})


def _vqa_rad(folder: Path) -> Original:
    """The official questions as the mirror says that it made its rows: without repeated ones and
    without those of the test set in train, in lower case, and in the order of the names img_0,
    img_1, img_10."""
    listed = json.loads((folder / "VQA_RAD Dataset Public.json").read_text(encoding="utf-8"))
    rows: dict[str, dict[tuple[str, str, str], None]] = {"test": {}, "train": {}}
    for row in listed:
        split = "test" if row["phrase_type"].startswith("test") else "train"
        rows[split][row["image_name"], row["question"], str(row["answer"])] = None

    def split(name: str) -> Split:
        kept = [key for key in rows[name] if name == "test" or key not in rows["test"]]
        kept = [kept[i] for i in sorted(range(len(kept)), key=str)]

        def plain(text: str) -> str:
            return re.sub(" +", " ", text.lower()).replace(" ?", "?").strip()

        def content(i: int) -> dict[str, np.ndarray | None]:
            photo = (folder / "VQA_RAD Image Folder" / kept[i][0]).read_bytes()
            return {"image": _image(photo), "question": np.asarray(plain(kept[i][1]))}

        return Split({"answer": [plain(answer) for _, _, answer in kept]}, content)

    return Original({"train": split("train"), "test": split("test")})


def _figshare(folder: Path) -> Original:
    """A MATLAB file per slice, `cvind.mat` with the fold of slice 1, 2, ..., and the image as the
    README makes it: `uint8(255/(max1-min1)*(im1-min1))`."""
    import h5py

    where: dict[int, ZipFile] = {}
    for name in FIGSHARE:
        archive = ZipFile(folder / name)
        where |= {int(Path(n).stem): archive for n in archive.namelist() if n.endswith(".mat")}

    def read(number: int, field: str) -> np.ndarray:
        with h5py.File(io.BytesIO(where[number].read(f"{number}.mat"))) as file:
            return np.asarray(file["cjdata"][field])

    def pixels(number: int) -> np.ndarray:
        stored = read(number, "image").T.astype(np.float64)  # MATLAB writes column by column
        scaled = 255 / (stored.max() - stored.min()) * (stored - stored.min())
        # MATLAB rounds a half up
        return np.repeat(np.floor(scaled + 0.5).astype(np.uint8)[..., None], 3, axis=2)

    def split(fold: int) -> Split:
        numbers = [i + 1 for i, f in enumerate(folds) if f == fold]
        patients = ["".join(map(chr, read(n, "PID").ravel())) for n in numbers]
        labels = [int(read(n, "label").item()) - 1 for n in numbers]
        ids = [f"{p}/{n}.mat" for p, n in zip(patients, numbers, strict=True)]
        return Split({"tumor": labels}, lambda i: {"image": pixels(numbers[i])}, ids)

    with h5py.File(folder / "cvind.mat") as file:
        folds = np.asarray(file["cvind"]).ravel().tolist()
    names = ["meningioma", "glioma", "pituitary tumor"]
    return Original({f"fold{k}": split(k) for k in range(1, 6)}, {"tumor": names})


def _pcam(folder: Path) -> Original:
    """Two HDF5 files per split, `x` with the patches and `y` with the labels."""
    import h5py

    def data(name: str, kind: str) -> Any:
        unpacked = tempfile.TemporaryFile()  # noqa: SIM115  (open while the patches are read)
        with gzip.open(folder / f"camelyonpatch_level_2_split_{name}_{kind}.h5.gz") as packed:
            shutil.copyfileobj(packed, unpacked, 1 << 24)
        return h5py.File(unpacked)[kind]

    def split(name: str) -> Split:
        patches, labels = data(name, "x"), data(name, "y")[:].ravel().tolist()
        return Split({"label": labels}, lambda i: {"image": patches[i]})

    return Original({name: split(name) for name in ("train", "valid", "test")})


def _nct_crc(folder: Path, label: Callable[[str], Any] = TISSUES.index) -> Original:
    """A folder per class in two archives. The card v1 numbers the classes, v2 names them."""

    def split(name: str) -> Split:
        archive = ZipFile(folder / f"{name}.zip")
        ids = [n for n in archive.namelist() if n.endswith(".tif")]
        labels = [label(n.split("/")[1]) for n in ids]
        return Split({"tissue": labels}, lambda i: {"image": _image(archive.read(ids[i]))}, ids)

    return Original({"train": split("NCT-CRC-HE-100K"), "test": split("CRC-VAL-HE-7K")})


def _wider(folder: Path) -> Original:
    """The label file has a name, the number of faces and a line per face: x, y, w, h, then six
    numbers. A photo without a face has one line of zeros. The lists of the Easy, Medium and Hard
    faces count from 1."""
    from scipy.io import loadmat

    with ZipFile(folder / "wider_face_split.zip") as archive:
        lines = {
            name: archive.read(f"wider_face_split/wider_face_{name}_bbx_gt.txt")
            .decode()
            .split("\n")
            for name in ("train", "val")
        }
    subsets: dict[str, dict[str, list[int]]] = {}
    with ZipFile(folder / "eval_tools.zip") as archive:
        for level in ("easy", "medium", "hard"):
            data = archive.read(f"eval_tools/ground_truth/wider_{level}_val.mat")
            found = loadmat(io.BytesIO(data))
            events = zip(found["event_list"], found["file_list"], found["gt_list"], strict=True)
            subsets[level] = {
                f"{event[0].item()}/{name[0].item()}.jpg": [int(i) - 1 for i in kept[0].ravel()]
                for event, names, lists in events
                for name, kept in zip(names[0], lists[0], strict=True)
            }

    def faces(name: str) -> dict[str, list[list[int]]]:
        out, rest = {}, iter(line.strip() for line in lines[name])
        for photo in rest:
            if photo:
                n = int(next(rest))
                rows = [[int(v) for v in next(rest).split()] for _ in range(max(n, 1))]
                out[photo] = rows[:n]
        return out

    def split(name: str) -> Split:
        archive = ZipFile(folder / f"WIDER_{name}.zip")
        ids = [n for n in archive.namelist() if n.endswith(".jpg")]
        photos = [n.split("/images/")[1] for n in ids]
        known = faces(name) if name in lines else {}
        rows = [known.get(photo) for photo in photos]
        labels: dict[str, list[Any]] = {
            # 59--people--driving--car is `people` in the card
            "event": [photo.split("--")[1].split("/")[0].replace("_", " ") for photo in photos],
            "faces": [of and [face[:4] for face in of] for of in rows],
        }
        for place, (layer, meanings) in enumerate(FACES.items(), start=4):
            labels[layer] = [of and [meanings[face[place]] for face in of] for of in rows]
        for level, lists in subsets.items():
            labels[level] = [lists[photo] if name == "val" else None for photo in photos]
        return Split(labels, lambda i: {"image": _image(archive.read(ids[i]))}, ids)

    return Original({name: split(name) for name in ("train", "val", "test")})


def _nih(folder: Path) -> Original:
    """The findings of an image are names between `|`; the two lists give the splits."""
    with (folder / "Data_Entry_2017_v2020.csv").open(newline="", encoding="utf-8") as file:
        found = {
            row["Image Index"]: row["Finding Labels"].split("|") for row in csv.DictReader(file)
        }
    archives = [folder / name for name in NIH]
    names = _Stream(archives).names()

    def split(listed: str) -> Split:
        wanted = set((folder / listed).read_text(encoding="utf-8").split())
        ids = [n for n in names if Path(n).name in wanted]
        labels = [[int(f in found[Path(n).name]) for f in FINDINGS] for n in ids]
        stream = _Stream(archives)
        return Split({"findings": labels}, lambda i: {"image": _image(stream.read(ids[i]))}, ids)

    return Original({"train_val": split("train_val_list.txt"), "test": split("test_list.txt")})


def _isic(images: str, masks: str) -> Callable[[Path], Original]:
    """The test images in one archive, and `<image name>_segmentation.png` in the other."""

    def read(folder: Path) -> Original:
        photos, truth = ZipFile(folder / images), ZipFile(folder / masks)
        mask_of = {Path(n).name.lower(): n for n in truth.namelist()}
        ids = [n for n in photos.namelist() if n.endswith(".jpg")]
        names = [mask_of.get(f"{Path(n).stem.lower()}_segmentation.png") for n in ids]
        labels = [_mask(truth.read(name)) if name else None for name in names]
        return Original(
            {"test": Split({"mask": labels}, lambda i: {"image": _image(photos.read(ids[i]))}, ids)}
        )

    return read


def _utkface(folder: Path) -> Original:
    """The labels are in the name: `[age]_[gender]_[race]_[date&time].jpg`. A name without
    one of the fields has the age only."""
    stream = _Stream([folder / name for name in UTK])
    ids = [name for name in stream.names() if Path(name).name[0].isdigit()]  # not .DS_Store
    fields = [Path(name).name.split("_") for name in ids]
    whole = [f if len(f) > 3 and f[1] and f[2] else None for f in fields]
    genders, races = ("male", "female"), ("White", "Black", "Asian", "Indian", "Others")
    labels = {
        "age": [int(f[0]) for f in fields],
        "gender": [f and genders[int(f[1])] for f in whole],
        "race": [f and races[int(f[2])] for f in whole],
    }
    return Original(
        {"all": Split(labels, lambda i: {"image": _image(stream.read(ids[i]))}, ids)},
        {"gender": list(genders), "race": list(races)},
    )


def _appa_real(folder: Path) -> Original:
    """`gt_avg` has a row per photo, `gt` one per vote, `allcategories` the extended annotations."""
    release, more = (ZipFile(folder / f.name) for f in READERS["tysirai/APPA-REAL@v2"].files)

    def split(name: str) -> Split:
        photos = _rows(release, f"appa-real-release/gt_avg_{name}.csv")
        votes: dict[str, list[dict[str, str]]] = {row["file_name"]: [] for row in photos}
        for row in _rows(release, f"appa-real-release/gt_{name}.csv"):
            votes[row["file_name"]].append(row)
        extended = {row["file"]: row for row in _rows(more, f"allcategories_{name}.csv")}
        files = [row["file_name"] for row in photos]

        def of_voters(column: str, read: Callable[[str], Any]) -> list[list[Any]]:
            return [
                [None if v[column] in ("", "-1") else read(v[column]) for v in votes[f]]
                for f in files
            ]

        def content(i: int) -> dict[str, np.ndarray | None]:
            path = f"appa-real-release/{name}/{files[i]}"
            face = _image(release.read(f"{path}_face.jpg"))
            return {"image": _image(release.read(path)), "image_face": face}

        labels: dict[str, list[Any]] = {
            "age": [int(row["real_age"]) for row in photos],
            "apparent": [float(row["apparent_age_avg"]) for row in photos],
            "apparent_std": [float(row["apparent_age_std"]) for row in photos],
            "votes_count": [int(row["num_ratings"]) for row in photos],
            "votes": of_voters("apparent_age", int),
            "voter_age": of_voters("worker_age", int),
            "voter_gender": of_voters("worker_gender", str),
        }
        for column in ("gender", "race", "makeup", "time", "happiness"):
            labels[column] = [extended[f][column] if f in extended else None for f in files]
        return Split(labels, content, [f"{name}/{f}" for f in files])

    return Original({name: split(name) for name in APPA})


NIH_FILES = tuple(
    File(name)
    for name in (*NIH, "Data_Entry_2017_v2020.csv", "train_val_list.txt", "test_list.txt")
)
NCT = (
    File(
        "NCT-CRC-HE-100K.zip",
        "https://zenodo.org/records/1214456/files/NCT-CRC-HE-100K.zip",
        "md5:6fd702d11df6292bc054397ae038a464",
    ),
    File(
        "CRC-VAL-HE-7K.zip",
        "https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip",
        "md5:2fd1651b4f94ebd818ebf90ad2b6ce06",
    ),
)
ISIC_AT = "https://isic-archive.s3.amazonaws.com/challenges"
ISIC = {
    "ISIC-2016": (
        ("2016/ISBI2016_ISIC_Part1_Test_Data.zip", 242932767),
        ("2016/ISBI2016_ISIC_Part1_Test_GroundTruth.zip", 2376407),
    ),
    "ISIC-2017": (
        ("2017/ISIC-2017_Test_v2_Data.zip", 5826753548),
        ("2017/ISIC-2017_Test_v2_Part1_GroundTruth.zip", 19120388),
    ),
    "ISIC-2018-Task1-2": (
        ("2018/ISIC2018_Task1-2_Test_Input.zip", 2370457338),
        ("2018/ISIC2018_Task1_Test_GroundTruth.zip", 9680101),
    ),
}

# by the version, since another one can have other splits; with `#name` that of an alternative
READERS = {
    "tysirai/CIFAR-10@v1": Reader(
        (
            File(
                "cifar-10-binary.tar.gz",
                "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
                "md5:c32a1d4ab5d03f1284b67883e8d87530",
            ),
        ),
        _cifar10,
        "The training rows are compared in the order data_batch_4, 3, 2, 5, 1 of the card.",
    ),
    "tysirai/CIFAR-100@v1": Reader(
        (
            File(
                "cifar-100-binary.tar.gz",
                "https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz",
                "md5:03b5dce01913d631647c71ecec9e9cb8",
            ),
        ),
        _cifar100,
    ),
    "tysirai/SLAKE@v1": Reader(
        (
            File("train.json", f"{SLAKE_AT}train.json", size=2964571),
            File("validation.json", f"{SLAKE_AT}validation.json", size=639139),
            File("test.json", f"{SLAKE_AT}test.json", size=635829),
            File(
                "imgs.zip",
                f"{SLAKE_AT}imgs.zip",
                "sha256:44eb7d9214e1ac5b7946e237b669401866df9114fd9a3618c5a84fbffcded0b0",
            ),
        ),
        _slake,
    ),
    "tysirai/VQA-RAD@v1": Reader(
        (
            File(
                "VQA_RAD Dataset Public.json",
                "https://osf.io/download/6qdas/",
                "sha256:948b7156059b864cf72344fb10669233526b175c243e5a046d20d4201d297a95",
            ),
        ),
        _vqa_rad,
        "The images are compared with those of `VQA_RAD Image Folder` of https://osf.io/89kps/. "
        "The mirror wrote the texts in lower case and left out 4 repeated questions; the same is "
        "done to the official file before the comparison.",
    ),
    "tysirai/Figshare-Brain-Tumor@v1": Reader(
        tuple(
            File(name, f"https://ndownloader.figshare.com/files/{key}", f"md5:{md5}")
            for name, (key, md5) in {
                **FIGSHARE,
                "cvind.mat": ("7005344", "5ea82eb3212c9fcb84290ccf0beb486d"),
            }.items()
        ),
        _figshare,
    ),
    "tysirai/PatchCamelyon@v1": Reader(
        tuple(
            File(
                name := f"camelyonpatch_level_2_split_{part}.h5.gz",
                f"https://zenodo.org/records/2546921/files/{name}",
                f"md5:{md5}",
            )
            for part, md5 in PCAM.items()
        ),
        _pcam,
    ),
    "tysirai/NCT-CRC-HE@v1": Reader(NCT, _nct_crc),
    "tysirai/NCT-CRC-HE@v2": Reader(NCT, lambda folder: _nct_crc(folder, str)),
    "tysirai/NIH-ChestXray14@v1": Reader(NIH_FILES, _nih),
    "tysirai/NIH-ChestXray14@v2": Reader(NIH_FILES, _nih),
    "tysirai/WIDER-FACE@v2": Reader(
        (
            *(File(n, f"{WIDER_AT}{n}", f"sha256:{sha256}") for n, sha256 in WIDER.items()),
            File(
                "wider_face_split.zip",
                "http://shuoyang1213.me/WIDERFACE/support/bbx_annotation/wider_face_split.zip",
                size=3591642,
            ),
            File(
                "eval_tools.zip",
                "http://shuoyang1213.me/WIDERFACE/support/eval_script/eval_tools.zip",
                size=8447003,
            ),
        ),
        _wider,
    ),
    "tysirai/UTKFace@v2": Reader(
        tuple(
            File(name, f"https://drive.google.com/uc?id={key}", size=size)
            for name, (key, size) in UTK.items()
        ),
        _utkface,
    ),
    "tysirai/APPA-REAL@v2": Reader(
        (
            File(
                "appa-real-release.zip",
                "https://data.chalearnlap.cvc.uab.cat/AppaRealAge/appa-real-release.zip",
                size=885442010,
            ),
            File(
                "allcategories_trainvalidtest_split.zip",
                "http://sergioescalera.com/wp-content/uploads/2018/06/"
                "allcategories_trainvalidtest_split.zip",
                size=32872,
            ),
        ),
        _appa_real,
        one_moment="image_face is cut from the same photo by the authors.",
    ),
    **{
        f"tysirai/{name}@v1": Reader(
            tuple(File(Path(at).name, f"{ISIC_AT}/{at}", size=size) for at, size in files),
            _isic(*(Path(at).name for at, _ in files)),
            "The official page gives no checksum: the sizes are those of its server. "
            "The copy has the test split only.",
        )
        for name, files in ISIC.items()
    },
}


def _digest(path: Path, name: str) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, name).hexdigest()


def _absent(value: Any) -> bool:
    return value is None or (isinstance(value, float) and value != value)


def _array(value: Any) -> np.ndarray:
    return np.asarray(value)  # an image as it is stored: no conversion of its mode


def difference(ours: np.ndarray, theirs: np.ndarray) -> float | None:
    """The largest difference of a value, 0 when equal; None when there is no such number: another
    shape or type, two texts, or a value that is missing on one side."""
    if ours.shape != theirs.shape or ours.dtype != theirs.dtype:
        return None
    if np.array_equal(ours, theirs, equal_nan=ours.dtype.kind == "f"):
        return 0.0
    if ours.dtype.kind not in "biuf":
        return None
    gap = float(np.abs(ours.astype(np.float64) - theirs.astype(np.float64)).max())
    return gap if gap > 0 else None  # NaN on one side, or integers too large for a float


def _names(layer: Layer, names: Sequence[str]) -> bool:
    """Whether the card gives the classes `names`: all of them and in this order, or in a long
    list some of them with their numbers, such as `0 apple, 99 worm`."""
    if layer.values:
        numbered = all(key.isdigit() for key in layer.values)
        keys = sorted(layer.values, key=int) if numbered else layer.values
        return [layer.values[key] for key in keys] == list(names)
    listed = re.escape(", ".join(names))
    said = " ".join(layer.scheme.split())
    if re.search(rf"(?<![\w-])(?<!, ){listed}(?![\w-]|, ?\w)", said):
        return True
    place = {name.replace("_", " "): i for i, name in enumerate(names)}
    some = [(int(i), n) for i, n in _NUMBERED.findall(said) if n in place]
    return bool(some) and all(place[n] == i for i, n in some)


def contents(card: DatasetCard, variant: str) -> tuple[list[str], list[str], list[str]]:
    """The media, the layers and the splits of a copy: a variant, `files` or an alternative."""
    if variant in card.variants:
        spec = card.variants[variant]
        fields = [[n for n in names if n not in spec.without]
                  for names in (card.samples.media, card.layers)]  # fmt: skip
        return fields[0], fields[1], list(spec.splits)
    alternative = card.alternatives.get(variant)
    if card.files is not None and variant == "files":
        media = list(card.samples.media)
    elif alternative is not None and alternative.field is not None:
        media = [alternative.field]
    else:
        raise ValueError(f"{card.name}@{card.version} has no variant {variant}")
    return media, list(card.layers), list(card.splits)


def _pairs(ours: Any, theirs: Split, n: int) -> tuple[list[tuple[int, int]], str | None]:
    """The rows of the loader and of the original that are one sample, and what has no pair."""
    if theirs.ids is None:
        n = min(n, len(ours))
        return list(zip(range(n), range(n), strict=True)), None
    place = {name: i for i, name in enumerate(theirs.ids)}
    if len(place) != n:
        return [], "the reader does not give one id for each sample"
    pairs = [(i, place[name]) for i, name in enumerate(ours["sample_id"]) if name in place]
    pairs.sort(key=lambda pair: pair[1])  # an archive is read once, in its order
    lost = [len(ours) - len(pairs), n - len({j for _, j in pairs})]
    text = f"{lost[0]} samples of the loader are not in the original, and {lost[1]} the other way"
    return pairs, text if any(lost) else None


def compare(
    card: DatasetCard,
    variant: str,
    reader: Reader,
    originals: Path,
    loaded: Mapping[str, Any],
    *,
    seed: int = 0,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """The steps of a variant that a script can do, and the differences found: one line for each
    medium and each layer. `loaded` has a `datasets.Dataset` of
    the loader for each split."""
    media, layers, splits = contents(card, variant)
    problems: dict[str, list[str]] = {name: [] for name in ("files", "count", *media, *layers)}
    for file in reader.files:
        kind, _, value = (file.checksum or "").partition(":")
        if kind and _digest(originals / file.name, kind) != value:
            problems["files"].append(f"{file.name}: not the {kind} of the official page")
        if file.size not in (None, (originals / file.name).stat().st_size):
            problems["files"].append(f"{file.name}: not the size of the official page")
    original = reader.read(originals)
    # the reader knows the release: a split of the card that this copy does not have is left out
    aside = card.splits.keys() - set(splits)
    original.splits = {k: s for k, s in original.splits.items() if k not in aside}
    found = {
        name: len(next(iter(s.labels.values())) if s.ids is None else s.ids)
        for name, s in original.splits.items()
    }
    wanted = {name: card.splits[name].size for name in splits}
    less = variant in card.alternatives  # it can lack samples
    if found.keys() != wanted.keys() or any(
        found[k] > wanted[k] if less else found[k] != wanted[k] for k in found
    ):
        problems["count"].append(f"original {found}, card {wanted}")
    for name in layers:
        names = original.names.get(name)
        if names and not _names(card.layers[name], names):
            problems[name].append(f"the card does not name the classes {names}")

    lines: dict[str, dict[str, Any]] = {
        n: {"compared": 0, "missing": 0, "differ": 0} for n in (*media, *layers)
    }
    unread: set[str] = set()
    for split, theirs in original.splits.items():
        if split not in loaded:
            continue  # a problem of the count
        ours = loaded[split]
        pairs, unpaired = _pairs(ours, theirs, found[split])
        n = len(pairs)
        if unpaired:
            problems["count"].append(f"{split}: {unpaired}")
        if len(ours) != found[split]:
            problems["count"].append(f"{split}: the loader gives {len(ours)}, not {found[split]}")
        if len(set(ours["sample_id"])) != len(ours):
            problems["count"].append(f"{split}: a sample id is repeated")
        for layer in layers:
            if layer not in theirs.labels or layer not in ours.column_names:
                unread.add(layer)
                continue
            given = getattr(ours.features[layer], "names", None)
            known = original.names.get(layer)
            if given and known and given != known:
                other = [
                    (i, a, b) for i, (a, b) in enumerate(zip(given, known, strict=False)) if a != b
                ]
                problems[layer].append(f"{split}: the loader has the classes {other or given}")
            mine, truth = ours[layer][:], theirs.labels[layer]
            if card.layers[layer].type == "seg.mask":  # the loader gives the path of a file
                mine = [None if _absent(m) else _mask(Path(m).read_bytes()) for m in mine]
            both = [(i, j) for i, j in pairs if not (_absent(mine[i]) and _absent(truth[j]))]
            wrong = [i for i, j in both
                     if _absent(mine[i]) or _absent(truth[j]) or mine[i] != truth[j]]  # fmt: skip
            lines[layer]["compared"] += len(both)
            lines[layer]["missing"] += n - len(both)
            lines[layer]["differ"] += len(wrong)
            if wrong:
                problems[layer].append(f"{split}: {len(wrong)} labels differ, rows {wrong[:3]}")
        rows = np.arange(n)
        if found[split] > ALL_UP_TO:
            rows = np.sort(np.random.default_rng(seed).choice(n, min(n, AT_RANDOM), replace=False))
            for medium in media:
                lines[medium]["seed"] = seed
        shown = [medium for medium in media if medium in ours.column_names]
        unread |= set(media) - set(shown)
        content = ours.select_columns(shown)
        for i, j in (pairs[k] for k in rows.tolist()) if shown else ():
            row, media_of = content[i], theirs.content(j)
            for medium in shown:
                if medium not in media_of:
                    unread.add(medium)
                    continue
                line, value, other = lines[medium], row[medium], media_of[medium]
                if value is None and other is None:
                    line["missing"] += 1
                    continue
                line["compared"] += 1
                one_side = value is None or other is None
                gap = None if one_side else difference(_array(value), other)
                if gap == 0:
                    continue
                line["differ"] += 1
                if gap is not None:
                    line["max_difference"] = max(gap, line.get("max_difference", 0.0))
                if line["differ"] <= 3:
                    what = "another size or type" if gap is None else f"by up to {gap}"
                    what = "on one side only" if one_side else what
                    problems[medium].append(f"{split} row {i} differs: {what}")

    if not less and not problems["count"] and set(splits) == set(card.splits):
        for layer in set(layers) - unread:
            line, coverage = lines[layer], card.layers[layer].coverage
            share = line["compared"] / max(1, line["compared"] + line["missing"])
            if abs(share - coverage) > _ROUNDING:
                problems[layer].append(f"coverage {share:.4f}, the card has {coverage}")

    def step(name: str) -> dict[str, Any]:
        line = lines.get(name, {})
        if problems[name]:
            return {"result": "failed", **line}
        if name in unread:
            return {"result": "not_run", "note": "No reader yet.", **line}
        if line and not line["compared"]:
            return {"result": "not_run", "note": "No sample has it.", **line}
        if line and problems["count"]:  # with a wrong number, equal rows are not enough
            return {"result": "not_run", "note": "The number of samples is wrong.", **line}
        return {"result": "passed", **line}

    bare = [f.name for f in reader.files if f.checksum is None and f.size is None]
    unsure = {"note": f"No official checksum or size: {', '.join(bare)}."} if bare else {}
    steps: dict[str, dict[str, Any]] = {
        "files": {**step("files"), **unsure},
        "count": {**step("count"), "found": found},
        "loader": {name: step(name) for name in media},
        "labels": {name: step(name) for name in layers},
    }
    if sum(card.samples.media.get(name) != "text" for name in media) > 1:
        steps["same_moment"] = (
            {"result": "not_needed", "note": reader.one_moment}
            if reader.one_moment
            else {"result": "not_run", "note": "Not written yet."}
        )
    return steps, [f"{name}: {text}" for name, given in problems.items() for text in given]


def page(card: DatasetCard, loaded: Mapping[str, Any], seed: int) -> str:
    """20 random samples of all splits with their labels, as the loader gives them."""
    places = [(split, i) for split, data in loaded.items() for i in range(len(data))]
    picked = np.random.default_rng(seed).choice(len(places), min(SHOWN, len(places)), replace=False)
    cells = []
    for split, i in (places[k] for k in sorted(picked.tolist())):
        row, shown = loaded[split][i], []
        for name, value in row.items():
            if name in card.layers and card.layers[name].type == "seg.mask" and value:
                value = Image.open(value)
            if isinstance(value, Image.Image):
                value.thumbnail((768, 768))  # the page shows 192 pixels, a photo can have 6,000
                buffer = io.BytesIO()
                value.save(buffer, "PNG")
                data = base64.b64encode(buffer.getvalue()).decode()
                shown.insert(0, f'<img alt="" src="data:image/png;base64,{data}">')
                continue
            names = getattr(loaded[split].features[name], "names", None)
            text = f"{value} {names[value]}" if names and value is not None else str(value)
            shown.append(f"<div><b>{html.escape(name)}</b> {html.escape(text)}</div>")
        cells.append(f"<figure>{''.join(shown)}</figure>")
    schemes = "".join(
        f"<p><b>{html.escape(name)}</b>: {html.escape(layer.scheme)}</p>"
        for name, layer in card.layers.items()
    )
    title = html.escape(f"{card.name}@{card.version}: {len(cells)} random samples, seed {seed}")
    return (
        f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{title}</title>'
        "<style>body{font:16px sans-serif;margin:2rem}main{display:grid;gap:1rem;"
        "grid-template-columns:repeat(auto-fill,minmax(200px,1fr))}figure{margin:0}"
        "img{width:192px;height:192px;object-fit:contain;image-rendering:pixelated}</style>"
        f"<h1>{title}</h1><p>Do the labels fit the samples? This page is not published.</p>"
        f"{schemes}<main>{''.join(cells)}</main></html>"
    )


def _commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    if git("status", "--porcelain", "--untracked-files=no", "--", "src", "scripts"):
        raise SystemExit("commit the changes in src and scripts first: the record names the commit")
    return git("rev-parse", "HEAD")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("dataset", help="name of the card, e.g. CIFAR-10 or APPA-REAL@v1")
    parser.add_argument("variant", help="or `files`, or an alternative, for the format 3")
    parser.add_argument("--originals", type=Path, required=True, help="folder of the release")
    parser.add_argument("--copy", type=Path, required=True, help="folder of the variant")
    parser.add_argument("--catalog", type=Path, default=ROOT / "catalog")
    parser.add_argument("--out", type=Path, help="check.yaml to write or to complete")
    parser.add_argument("--page", type=Path, help="HTML file with random samples, for step 5")
    parser.add_argument("--issue", type=int, help="number of the issue about a difference")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    name, _, version = args.dataset.partition("@")
    card = DatasetCard.load(card_folder(args.catalog / "datasets" / name, version))
    ref = f"{card.name}@{card.version}"
    if version and version != card.version:
        raise SystemExit(f"{name}@{version}: the catalog has {ref}")
    try:
        media, layers, splits = contents(card, args.variant)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    other = args.variant in card.alternatives
    reader = READERS.get(f"{ref}#{args.variant}" if other else ref)
    if reader is None:
        raise SystemExit(f"{ref} {args.variant}: no reader in this script yet")
    commit = _commit() if args.out else None
    with tempfile.TemporaryDirectory() as folder:  # not the registry of the user
        registry = Registry(Path(folder) / "data.json")
        scanned = scan([args.copy], [card], registry, verify=True)
        copies = [c for c in scanned if c.variant == args.variant]
        if len(copies) != 1 or not copies[0].complete:
            raise SystemExit(f"{ref}: no complete copy of the variant {args.variant} in --copy: "
                             f"{[c.summary() for c in copies]}")  # fmt: skip
        registry.update(scanned if other else copies, [args.copy])
        cards = [args.catalog / "datasets"]
        asked: dict[str, Any] = {"needs": [*media, *layers], "missing": "drop"} if other else {}
        loaded = {split: load_dataset(ref, split, registry=registry, catalogs=cards, **asked)
                  for split in splits}  # fmt: skip
    steps, problems = compare(card, args.variant, reader, args.originals, loaded, seed=args.seed)
    print("\n".join(problems) or "no difference")
    print(yaml.safe_dump(steps, sort_keys=False), end="")
    if args.page:
        args.page.write_text(page(card, loaded, args.seed), encoding="utf-8")
    if not args.out:
        return
    if problems and args.issue is None:
        sys.exit("not written: open an issue about the difference and give --issue")
    for step in (steps["files"], steps["count"], *steps["loader"].values(),
                 *steps["labels"].values()):  # fmt: skip
        if step["result"] == "failed":
            step["issue"] = args.issue
    entry = Check.model_validate(
        {
            "variant": args.variant,
            "copy_sha256": copy_hash(card, args.variant),
            "date": dt.date.today(),
            "tysirai": tysirai.__version__,
            "commit": commit,
            "compared_with": "original",
            "originals": [
                {"name": f.name, "url": f.url, "bytes": (args.originals / f.name).stat().st_size,
                 "sha256": _digest(args.originals / f.name, "sha256")}
                for f in reader.files
            ],
            "steps": {**steps, "by_eye": {"result": "not_run"}},
            "note": reader.note,
        }
    )  # fmt: skip
    others = []
    if args.out.is_file():
        old = CheckFile.model_validate(yaml.safe_load(args.out.read_text(encoding="utf-8")))
        others = [c for c in old.checks if c.variant != args.variant and old.card == ref]
    file = CheckFile(check="check/1", card=ref, checks=[*others, entry])
    data = file.model_dump(mode="json", exclude_none=True, exclude_defaults=False)
    args.out.write_text(yaml.safe_dump(data, sort_keys=False, width=100), encoding="utf-8")
    print(f"{args.out}: {entry.mark}")


if __name__ == "__main__":
    main()
