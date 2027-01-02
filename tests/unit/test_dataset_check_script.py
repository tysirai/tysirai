"""`scripts/dataset_check.py`: every kind of error in a copy is found, and an equal copy passes."""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from zipfile import ZipFile

import numpy as np
import pytest
import yaml
from PIL import Image
from test_listed_cards import make_card, sha, write

from tysirai.catalog.cards import DatasetCard, Layer
from tysirai.catalog.checks import load_checks, mark
from tysirai.catalog.listed import file_code
from tysirai.hosts.integrity import sha256_file

datasets = pytest.importorskip("datasets")
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "dataset_check.py"
_spec = importlib.util.spec_from_file_location("dataset_check", SCRIPT)
assert _spec is not None and _spec.loader is not None
script = importlib.util.module_from_spec(_spec)
sys.modules["dataset_check"] = script  # its dataclasses look their module up
_spec.loader.exec_module(script)

NAMES = ["red", "blue"]
PIXELS = np.random.default_rng(0).integers(0, 250, (6, 4, 4, 3), np.uint8)
LABELS = [0, 1, 1, 0, 1, 0]


def _read(folder: Path) -> Any:
    split = script.Split({"label": LABELS}, lambda i: {"image": PIXELS[i]})
    return script.Original({"test": split}, {"label": NAMES})


READER = script.Reader((script.File("toy.bin"),), _read)


def _write(tmp_path: Path, pixels: np.ndarray, labels: list[int], size: int = 6) -> None:
    """A catalog with the card of a parquet copy, the copy, and the original file."""
    (tmp_path / "copy").mkdir()
    file = tmp_path / "copy" / "test.parquet"
    features = datasets.Features(
        {"img": datasets.Image(), "label": datasets.ClassLabel(names=NAMES)}
    )
    rows = {"img": [Image.fromarray(p) for p in pixels], "label": labels}
    datasets.Dataset.from_dict(rows, features=features).to_parquet(str(file))
    (tmp_path / "toy.bin").write_bytes(b"toy")
    DatasetCard.parse(
        {
            "name": "lab/Toy", "version": "v1", "title": "Toy", "tasks": ["image-classification"],
            "license": {"name": "unknown", "redistribution": "unstated",
                        "commercial": "unstated", "checked": "2026-12-29"},
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{split}/{row}", "media": {"image": "image"}},
            "layers": {"label": {"type": "cls.label", "scheme": "one of red, blue"}},
            "splits": {"test": {"size": size}},
            "variants": {"hub": {"format": "parquet", "columns": {"image": "img", "label": "label"},
                                 "splits": {"test": ["test.parquet"]},
                                 "files": {"test.parquet": sha256_file(file)}}},
        }
    ).save(tmp_path / "catalog" / "datasets" / "Toy")  # fmt: skip


def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *more: str) -> Path:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setitem(script.READERS, "lab/Toy@v1", READER)
    monkeypatch.setattr(script, "_commit", lambda: "a" * 40)
    out = tmp_path / "catalog" / "datasets" / "Toy" / "check.yaml"
    folders = ["--originals", str(tmp_path), "--copy", str(tmp_path / "copy")]
    catalog = ["--catalog", str(tmp_path / "catalog"), "--out", str(out)]
    monkeypatch.setattr("sys.argv", ["x", "Toy", "hub", *folders, *catalog, *more])
    script.main()
    return out


def test_an_equal_copy_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path, PIXELS, LABELS)
    out = _run(tmp_path, monkeypatch, "--page", str(tmp_path / "page.html"))
    ((card, file),) = load_checks(tmp_path / "catalog").values()
    assert mark(card, file) == "checked by script"
    steps = file.checks[0].steps
    assert steps.count.found == {"test": 6}
    assert steps.loader["image"].compared == steps.labels["label"].compared == 6
    assert "tmp" not in out.read_text(encoding="utf-8")  # no local path
    page = (tmp_path / "page.html").read_text(encoding="utf-8")
    assert page.count("<img") == 6 and "1 blue" in page and str(tmp_path) not in page
    _run(tmp_path, monkeypatch)  # again: the entry is replaced, not repeated
    assert len(yaml.safe_load(out.read_text(encoding="utf-8"))["checks"]) == 1


def _one_pixel(pixels: np.ndarray) -> np.ndarray:
    changed = pixels.copy()
    changed[2, 1, 1, 0] += 5
    return changed


@pytest.mark.parametrize(
    ("pixels", "labels", "size", "step", "count"),
    [
        (_one_pixel(PIXELS), LABELS, 6, "image", 1),
        (PIXELS[..., ::-1], LABELS, 6, "image", 6),  # blue, green, red
        (PIXELS.transpose(0, 2, 1, 3), LABELS, 6, "image", 6),  # turned
        (PIXELS, [0, 1, 1, 0, 1, 1], 6, "label", 1),
        (PIXELS[:5], LABELS[:5], 6, "count", None),
        (PIXELS, LABELS, 7, "count", None),  # the card is wrong, not the copy
    ],
)
def test_each_error_is_found(
    pixels: np.ndarray,
    labels: list[int],
    size: int,
    step: str,
    count: int | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _write(tmp_path, pixels, labels, size)
    with pytest.raises(SystemExit, match="give --issue"):
        _run(tmp_path, monkeypatch)
    out = _run(tmp_path, monkeypatch, "--issue", "7")
    steps = yaml.safe_load(out.read_text(encoding="utf-8"))["checks"][0]["steps"]
    steps = {"files": steps["files"], "count": steps["count"], **steps["loader"], **steps["labels"]}
    assert [name for name, s in steps.items() if s["result"] == "failed"] == [step]
    assert steps[step]["issue"] == 7 and (count is None or steps[step]["differ"] == count)
    ((card, file),) = load_checks(tmp_path / "catalog").values()
    assert mark(card, file) == "problem"


def test_another_order_of_the_classes_is_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(tmp_path, PIXELS, LABELS)
    monkeypatch.setitem(globals(), "NAMES", NAMES[::-1])
    with pytest.raises(SystemExit, match="give --issue"):
        _run(tmp_path, monkeypatch)
    assert "label: test: the loader has the classes" in capsys.readouterr().out


def test_a_medium_without_a_reader_is_not_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path, PIXELS, LABELS)
    empty = script.Split({"label": LABELS}, lambda i: {})
    original = script.Original({"test": empty}, {"label": NAMES})
    monkeypatch.setitem(
        globals(), "READER", script.Reader((script.File("toy.bin"),), lambda _: original)
    )
    _run(tmp_path, monkeypatch)
    ((card, file),) = load_checks(tmp_path / "catalog").values()
    assert file.checks[0].steps.loader["image"].note == "No reader yet."
    assert file.checks[0].steps.labels["label"].result == "passed"
    assert mark(card, file) == "not checked"


def test_the_difference_of_two_arrays() -> None:
    a = np.zeros((2, 2), np.uint8)
    assert script.difference(a, a) == 0 and script.difference(a, a + 255) == 255
    assert script.difference(a, a.astype(np.int64)) is None and script.difference(a, a[:1]) is None


TREE = [
    {"path": "known/{n}_{age}.png", "field": "image", "labels": "in the name"},
    {"path": "unknown/{n}.png", "field": "image"},
]
PHOTOS = {f"known/{n}_{20 + n}.png" if n < 3 else f"unknown/{n}.png": PIXELS[n] for n in range(5)}


def _png(pixels: np.ndarray) -> bytes:
    file = io.BytesIO()
    Image.fromarray(pixels).save(file, "PNG")
    return file.getvalue()


def _tree(tmp_path: Path, coverage: float = 0.6) -> None:
    """A card of the format 3 whose samples in `unknown` have no age, with crops of two photos."""
    files = {name: _png(pixels) for name, pixels in PHOTOS.items()}
    crops = {f"crops/{Path(name).stem}.png": name for name in [*PHOTOS][:4:3]}
    for name, data in files.items():
        write(tmp_path / "copy/all" / name, data)
    folder = tmp_path / "catalog/datasets/Toy"
    rows, small = ["path\tsize\tsha256"], ["path\tsize\tsha256\tsample"]
    rows += [f"{name}\t{len(data)}\t{sha(data)}" for name, data in files.items()]
    for crop, name in crops.items():
        data = _png(PHOTOS[name][:2])
        write(tmp_path / "copy/small" / crop, data)
        small.append(f"{crop}\t{len(data)}\t{sha(data)}\t{file_code(name, sha(files[name]))}")
    listed = write(folder / "manifests/release.tsv", "\n".join(rows))
    places = {"files": "files/1", "card": "lab/Toy@v2", "tree": TREE}
    tree = write(folder / "files.yaml", places)
    make_card(
        folder.parent, "readable",
        samples={"id": "{path}", "media": {"image": "image"}},
        layers={"age": {"type": "age.real", "scheme": "years", "range": [1, 116],
                        "coverage": coverage}},
        splits={"all": {"size": 5}},
        files={"format": "image-folder", "list": "manifests/release.tsv", "names": "readable"},
        sha256={"files.yaml": tree, "manifests/release.tsv": listed},
        alternatives={"small": {
            "what": "crops", "url": "https://example.net", "by": "somebody",
            "same_as_official": "unknown", "checked": "2026-12-30", "field": "crop",
            "files": {"list": "manifests/small.tsv", "tree": ["crops/*.png"],
                      "sha256": write(folder / "manifests/small.tsv", "\n".join(small))},
        }},
    )  # fmt: skip
    write(folder / "files.yaml", places)  # `make_card` writes its own tree


def _original(names: list[str], ages: list[int | None], medium: str, rows: int) -> Any:
    """In another order than the card, so the samples are matched by their ids."""
    names, ages = names[::-1], ages[::-1]
    split = script.Split({"age": ages}, lambda i: {medium: PHOTOS[names[i]][:rows]}, names)
    return script.Reader((script.File("toy.bin"),), lambda _: script.Original({"all": split}))


def _run_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, variant: str, *more: str) -> Any:
    (tmp_path / "toy.bin").write_bytes(b"toy")
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(script, "_commit", lambda: "a" * 40)
    out = tmp_path / "catalog/datasets/Toy/check.yaml"
    monkeypatch.setattr("sys.argv", [
        "x", "Toy@v2", variant, "--originals", str(tmp_path), "--copy", str(tmp_path / "copy"),
        "--catalog", str(tmp_path / "catalog"), "--out", str(out), *more,
    ])  # fmt: skip
    script.main()
    return load_checks(tmp_path / "catalog")[out]


def test_a_card_of_the_format_3_with_samples_without_a_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tree(tmp_path)
    names = [*PHOTOS]
    reader = _original(names, [20, 21, 22, None, None], "image", 4)
    monkeypatch.setitem(script.READERS, "lab/Toy@v2", reader)
    with pytest.raises(SystemExit, match="small: no reader"):  # not the reader of the release
        _run_tree(tmp_path, monkeypatch, "small")
    card, file = _run_tree(tmp_path, monkeypatch, "files")
    age, image = file.checks[0].steps.labels["age"], file.checks[0].steps.loader["image"]
    assert (age.result, age.compared, age.missing) == ("passed", 3, 2)
    assert (image.result, image.compared, image.missing) == ("passed", 5, 0)
    assert mark(card, file) == "checked by script"

    crops = _original([names[0], names[3]], [20, None], "crop", 2)
    monkeypatch.setitem(script.READERS, "lab/Toy@v2#small", crops)
    card, file = _run_tree(tmp_path, monkeypatch, "small")
    assert [c.variant for c in file.checks] == ["files", "small"]
    steps = file.checks[1].steps
    assert steps.count.found == {"all": 2} and steps.loader["crop"].compared == 2
    assert (steps.labels["age"].compared, steps.labels["age"].missing) == (1, 1)
    assert file.checks[1].mark == "checked by script"


@pytest.mark.parametrize(
    ("ages", "names", "coverage", "step", "differ"),
    [
        ([20, 21, None, None, None], [*PHOTOS], 0.6, "age", 1),  # on one side only
        ([20, 21, 22, 23, None], [*PHOTOS], 0.6, "age", 1),
        ([20, 21, 22, None, None], [*PHOTOS], 1.0, "age", 0),  # the card is wrong
        ([20, 21, 22, None, None], [*[*PHOTOS][:4], "unknown/9.png"], 0.6, "count", None),
    ],
)
def test_an_error_in_a_folder_tree_is_found(
    ages: list[int | None],
    names: list[str],
    coverage: float,
    step: str,
    differ: int | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _tree(tmp_path, coverage)
    monkeypatch.setitem(PHOTOS, "unknown/9.png", PIXELS[5])
    reader = _original(names, ages, "image", 4)
    monkeypatch.setitem(script.READERS, "lab/Toy@v2", reader)
    with pytest.raises(SystemExit, match="give --issue"):
        _run_tree(tmp_path, monkeypatch, "files")
    card, file = _run_tree(tmp_path, monkeypatch, "files", "--issue", "7")
    steps = file.checks[0].steps
    found = {"count": steps.count, **steps.labels, **steps.loader}
    assert [k for k, s in found.items() if s.result == "failed"] == [step]
    assert differ is None or steps.labels["age"].differ == differ
    assert mark(card, file) == "problem"


def test_an_earlier_version_is_read_from_its_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path, PIXELS, LABELS)
    folder = tmp_path / "catalog/datasets/Toy"
    card = yaml.safe_load((folder / "card.yaml").read_text(encoding="utf-8"))
    write(folder / "v1/card.yaml", card)
    write(folder / "card.yaml", card | {"version": "v2"})
    with pytest.raises(SystemExit, match="v2 hub: no reader"):  # that of v1 is not used for it
        _run(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "sys.argv", ["x", "Toy@v1", *sys.argv[2:], "--out", str(folder / "v1/check.yaml")]
    )
    script.main()
    ((card_1, file),) = load_checks(tmp_path / "catalog").values()
    assert file.card == "lab/Toy@v1" and mark(card_1, file) == "checked by script"
    monkeypatch.setattr("sys.argv", ["x", "Toy@v3", *sys.argv[2:]])
    with pytest.raises(SystemExit, match="Toy@v3: the catalog has lab/Toy@v2"):
        script.main()
    hole, big = np.array([1.0, np.nan]), np.array([2**53])
    assert script.difference(hole, hole.copy()) == 0
    assert script.difference(hole, np.array([1.0, 2.0])) is None  # equal rows give 0 only
    assert script.difference(big, big + 1) is None
    assert script.difference(np.asarray("one"), np.asarray("two")) is None


@pytest.mark.parametrize(
    ("scheme", "values", "right"),
    [
        ("one of red, blue", None, True),
        ("0 or 1 (red, blue).", None, True),
        ("one of infrared, blue", None, False),
        ("one of red, blue, green", None, False),
        ("one of green, red, blue", None, False),
        ("one of 2 classes, 0 to 1 (0 red, 1 blue)", None, True),
        ("one of 2 classes (1 blue)", None, True),
        ("one of 2 classes (0 blue, 1 red)", None, False),
        ("one of 2 classes", None, False),
        ("the color", {"0": "red", "1": "blue"}, True),
        ("the color", {"1": "red", "0": "blue"}, False),
        ("the color", {"r": "red", "b": "blue"}, True),
    ],
)
def test_the_card_names_the_classes_in_their_order(
    scheme: str, values: dict[str, str] | None, right: bool
) -> None:
    layer = Layer.model_validate({"type": "cls.label", "scheme": scheme, "values": values})
    assert script._names(layer, NAMES) == right


def test_a_copy_can_have_some_of_the_splits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path, PIXELS, LABELS)
    path = tmp_path / "catalog/datasets/Toy/card.yaml"
    card = yaml.safe_load(path.read_text(encoding="utf-8"))
    write(path, card | {"splits": {"test": {"size": 6}, "train": {"size": 6}}})
    split = _read(tmp_path).splits["test"]
    whole = script.Original({"test": split, "train": split}, {"label": NAMES})
    monkeypatch.setitem(
        globals(), "READER", script.Reader((script.File("toy.bin"),), lambda _: whole)
    )
    out = _run(tmp_path, monkeypatch)
    step = yaml.safe_load(out.read_text(encoding="utf-8"))["checks"][0]["steps"]["count"]
    assert step == {"result": "passed", "found": {"test": 6}}


def _tar(path: Path, files: dict[str, bytes]) -> None:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))


def test_the_labels_of_utkface_are_in_the_names(tmp_path: Path) -> None:
    for i, (name, junk) in enumerate({"30_1_2_7.jpg": ".DS_Store", "41__0_9.jpg": "x"}.items()):
        files = {f"part{i + 1}/{name}": _png(PIXELS[i])} | ({} if i else {f"part1/{junk}": b""})
        _tar(tmp_path / f"part{i + 1}.tar.gz", files)
    _tar(tmp_path / "part3.tar.gz", {"part3/5_0_0_8.jpg": _png(PIXELS[2])})
    split = script._utkface(tmp_path).splits["all"]
    assert split.ids == ["part1/30_1_2_7.jpg", "part2/41__0_9.jpg", "part3/5_0_0_8.jpg"]
    assert split.labels["gender"] == ["female", None, "male"]  # the gender of 41__0_9 is empty
    assert split.labels == split.labels | {"age": [30, 41, 5], "race": ["Asian", None, "White"]}
    for i in (0, 2, 1):  # an earlier file is found again
        assert np.array_equal(split.content(i)["image"], PIXELS[i])


def test_the_two_lists_of_the_x_rays_give_the_splits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(script, "NIH", ("a.tar.gz", "b.tar.gz"))
    _tar(tmp_path / "a.tar.gz", {"images/2.png": _png(PIXELS[2]), "images/1.png": _png(PIXELS[1])})
    _tar(tmp_path / "b.tar.gz", {"images/3.png": _png(PIXELS[3])})
    rows = "Image Index,Finding Labels\n1.png,Hernia|Mass\n2.png,No Finding\n3.png,Edema\n"
    (tmp_path / "Data_Entry_2017_v2020.csv").write_text(rows, encoding="utf-8")
    (tmp_path / "train_val_list.txt").write_text("1.png\n3.png\n", encoding="utf-8")
    (tmp_path / "test_list.txt").write_text("2.png\n", encoding="utf-8")
    splits = script._nih(tmp_path).splits
    assert splits["train_val"].ids == ["images/1.png", "images/3.png"]
    found = [[f for f, on in zip(script.FINDINGS, row, strict=True) if on]
             for split in splits.values() for row in split.labels["findings"]]  # fmt: skip
    assert found == [["Mass", "Hernia"], ["Edema"], []]
    assert np.array_equal(splits["train_val"].content(1)["image"], PIXELS[3])
    assert np.array_equal(splits["test"].content(0)["image"], PIXELS[2])


@pytest.mark.parametrize(
    ("file", "passed"),
    [
        (script.File("toy.bin", checksum=f"sha256:{sha(b'toy')}", size=3), True),
        (script.File("toy.bin", checksum=f"sha256:{sha(b'other')}"), False),
        (script.File("toy.bin", size=4), False),
    ],
)
def test_the_checksum_or_the_size_of_the_official_page(
    file: Any, passed: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path, PIXELS, LABELS)
    monkeypatch.setitem(globals(), "READER", script.Reader((file,), _read))
    out = _run(tmp_path, monkeypatch, "--issue", "7")
    step = yaml.safe_load(out.read_text(encoding="utf-8"))["checks"][0]["steps"]["files"]
    assert step["result"] == ("passed" if passed else "failed") and "note" not in step


def test_the_votes_of_appa_real_are_joined_with_their_photo(tmp_path: Path) -> None:
    release, more = (f.name for f in script.READERS["tysirai/APPA-REAL@v2"].files)
    with ZipFile(tmp_path / release, "w") as a, ZipFile(tmp_path / more, "w") as b:
        for name in script.APPA:
            photo = f"appa-real-release/{name}/1.jpg"
            a.writestr(photo, _png(PIXELS[0]))
            a.writestr(f"{photo}_face.jpg", _png(PIXELS[1]))
            a.writestr(f"appa-real-release/gt_avg_{name}.csv", "file_name,num_ratings,"
                       "apparent_age_avg,apparent_age_std,real_age\n1.jpg,2,5.5,1,4\n")  # fmt: skip
            a.writestr(f"appa-real-release/gt_{name}.csv", "file_name,real_age,apparent_age,"
                       "worker_age,worker_gender\n1.jpg,4,5,-1,\n1.jpg,4,6,30,male\n")  # fmt: skip
            b.writestr(f"allcategories_{name}.csv", "file,gender,race,makeup,time,happiness\n"
                       "1.jpg,female,asian,makeup,oldphoto,happy\n")  # fmt: skip
    split = script._appa_real(tmp_path).splits["valid"]
    assert split.ids == ["valid/1.jpg"] and split.labels["apparent"] == [5.5]
    assert split.labels["votes"] == [[5, 6]] and split.labels["voter_age"] == [[None, 30]]
    assert split.labels["voter_gender"] == [[None, "male"]] and split.labels["race"] == ["asian"]
    assert np.array_equal(split.content(0)["image_face"], PIXELS[1])


def test_the_rows_of_vqa_rad_are_made_like_those_of_the_mirror(tmp_path: Path) -> None:
    rows = [("para", f"Q{i}", "Yes") for i in range(11)]
    rows += [("freeform", "Q0", "Yes"), ("test_para", "Q1", "Yes"), ("test_para", "Is  it ?", 3)]
    listed = [{"phrase_type": kind, "image_name": "a.jpg", "question": q, "answer": answer}
              for kind, q, answer in rows]  # fmt: skip
    write(tmp_path / "VQA_RAD Dataset Public.json", json.dumps(listed))
    write(tmp_path / "VQA_RAD Image Folder/a.jpg", _png(PIXELS[0]))
    splits = script._vqa_rad(tmp_path).splits
    train = [str(splits["train"].content(i)["question"]) for i in range(10)]
    # Q0 is there once, Q1 is in the test set, so Q10 is number 9
    assert train == ["q0", *(f"q{i}" for i in range(2, 11))]
    assert splits["test"].labels["answer"] == ["yes", "3"]
    assert str(splits["test"].content(1)["question"]) == "is it?"


def test_the_slices_of_figshare_are_scaled_like_in_its_readme(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    stored = np.array([[0, 1], [2, 510]], np.int16)
    for i, name in enumerate(script.FIGSHARE):
        file = io.BytesIO()
        with h5py.File(file, "w") as slices:
            slices["cjdata/image"] = stored.T
            slices["cjdata/label"] = np.array([[1.0 + i % 3]])
            slices["cjdata/PID"] = np.array([[ord(c)] for c in f"P{i}"], np.uint16)
        with ZipFile(tmp_path / name, "w") as archive:
            archive.writestr(f"{i + 1}.mat", file.getvalue())
    with h5py.File(tmp_path / "cvind.mat", "w") as folds:
        folds["cvind"] = np.array([[1.0], [2.0], [1.0], [5.0]])
    splits = script._figshare(tmp_path).splits
    assert splits["fold1"].ids == ["P0/1.mat", "P2/3.mat"] and splits["fold3"].ids == []
    assert splits["fold1"].labels["tumor"] == [0, 2]
    pixels = splits["fold5"].content(0)["image"]
    assert pixels.shape == (2, 2, 3) and pixels[..., 0].tolist() == [[0, 1], [1, 255]]  # 0.5 is 1


def test_the_classes_of_nct_crc_are_numbers_in_v1_and_names_in_v2(tmp_path: Path) -> None:
    for name in ("NCT-CRC-HE-100K", "CRC-VAL-HE-7K"):
        with ZipFile(tmp_path / f"{name}.zip", "w") as archive:
            for tissue in ("TUM", "ADI"):
                archive.writestr(f"{name}/{tissue}/{tissue}-A.tif", b"")
    for version, want in (("v1", [8, 0]), ("v2", ["TUM", "ADI"])):
        made = script.READERS[f"tysirai/NCT-CRC-HE@{version}"].read(tmp_path)
        assert {k: s.labels["tissue"] for k, s in made.splits.items()} == {
            "train": want,
            "test": want,
        }


def test_the_masks_of_isic_are_compared_by_their_pixels(tmp_path: Path) -> None:
    photo, mask, other = PIXELS[0], PIXELS[1, :, :, 0], PIXELS[2, :, :, 0]
    with ZipFile(tmp_path / "ISBI2016_ISIC_Part1_Test_Data.zip", "w") as archive:
        for name in ("A_1", "A_2"):  # not a real JPEG: its pixels would change
            archive.writestr(f"images/{name}.jpg", _png(photo))
        archive.writestr("images/A_1_superpixels.png", b"")
    with ZipFile(tmp_path / "ISBI2016_ISIC_Part1_Test_GroundTruth.zip", "w") as archive:
        archive.writestr("masks/A_1_Segmentation.png", _png(mask))
        archive.writestr("masks/A_2_Segmentation.png", _png(mask))
    reader = script.READERS["tysirai/ISIC-2016@v1"]
    made = reader.read(tmp_path).splits["test"]
    assert made.ids == ["images/A_1.jpg", "images/A_2.jpg"]
    assert np.array_equal(made.content(1)["image"], photo)

    (tmp_path / "1.png").write_bytes(_png(mask))
    (tmp_path / "2.png").write_bytes(_png(other))
    card = DatasetCard.load(SCRIPT.parents[1] / "catalog" / "datasets" / "ISIC-2016")
    rows = {"sample_id": made.ids, "image": [Image.fromarray(photo)] * 2}
    for second, differ in (("1.png", 0), ("2.png", 1)):
        paths = [str(tmp_path / "1.png"), str(tmp_path / second)]
        loaded = {"test": datasets.Dataset.from_dict(rows | {"mask": paths})}
        steps, _ = script.compare(card, "release", script.Reader((), reader.read), tmp_path, loaded)
        assert steps["labels"]["mask"]["compared"] == 2
        assert steps["labels"]["mask"]["differ"] == differ
        page = script.page(card, loaded, 0)
        assert page.count("<img") == 4 and str(tmp_path) not in page


def test_the_patches_of_patchcamelyon(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    for k, name in enumerate(("train", "valid", "test")):
        for kind, data in {"x": PIXELS[k : k + 2], "y": np.array([[[[k % 2]]], [[[1]]]])}.items():
            file = io.BytesIO()
            with h5py.File(file, "w") as stored:
                stored[kind] = data
            write(tmp_path / f"camelyonpatch_level_2_split_{name}_{kind}.h5.gz",
                  gzip.compress(file.getvalue()))  # fmt: skip
    splits = script._pcam(tmp_path).splits
    assert [s.labels["label"] for s in splits.values()] == [[0, 1], [1, 1], [0, 1]]
    assert np.array_equal(splits["test"].content(1)["image"], PIXELS[3])


def test_the_faces_of_wider_face(tmp_path: Path) -> None:
    savemat = pytest.importorskip("scipy.io").savemat
    names = {"train": "0--Parade/a", "val": "59--people--driving--car/b", "test": "1--Hand_Shake/c"}
    for name, photo in names.items():
        with ZipFile(tmp_path / f"WIDER_{name}.zip", "w") as archive:
            archive.writestr(f"WIDER_{name}/images/{photo}.jpg", _png(PIXELS[0]))
    lines = {
        "train": f"{names['train']}.jpg\n0\n{'0 ' * 10}\n",
        "val": f"{names['val']}.jpg\n2\n1 2 3 4 0 0 0 0 0 0 \n5 6 7 8 2 1 1 1 2 1 \n",
    }
    with ZipFile(tmp_path / "wider_face_split.zip", "w") as archive:
        for name, text in lines.items():
            archive.writestr(f"wider_face_split/wider_face_{name}_bbx_gt.txt", text)

    def cell(value: Any) -> np.ndarray:
        out = np.empty((1, 1), object)
        out[0, 0] = value
        return out

    event, _, photo = names["val"].rpartition("/")
    file = io.BytesIO()
    savemat(file, {"event_list": cell(event), "file_list": cell(cell(photo)),
                   "gt_list": cell(cell(np.array([[2]])))})  # fmt: skip
    with ZipFile(tmp_path / "eval_tools.zip", "w") as archive:
        for level in ("easy", "medium", "hard"):
            archive.writestr(f"eval_tools/ground_truth/wider_{level}_val.mat", file.getvalue())
    splits = script._wider(tmp_path).splits
    assert [splits[k].labels["event"] for k in splits] == [["Parade"], ["people"], ["Hand Shake"]]
    assert [splits[k].labels["faces"] for k in splits] == [
        [[]],
        [[[1, 2, 3, 4], [5, 6, 7, 8]]],
        [None],
    ]
    assert splits["val"].labels["occlusion"] == [["none", "heavy"]]
    assert [splits[k].labels["hard"] for k in splits] == [[None], [[1]], [None]]


def test_a_photo_and_its_crop_need_no_common_moment(tmp_path: Path) -> None:
    text = "the crop is made from the photo"
    data = datasets.Dataset.from_dict(
        {"sample_id": ["a"], "image": ["one"], "crop": ["other"], "label": [0]}
    )
    layers = {
        "label": SimpleNamespace(type="cls.label", scheme="red, blue", values=None, coverage=1.0)
    }
    spec = SimpleNamespace(without=[], splits=["test"])
    card = SimpleNamespace(
        samples=SimpleNamespace(media={"image": "image", "crop": "image"}), layers=layers,
        splits={"test": SimpleNamespace(size=1)}, variants={"hub": spec}, alternatives={},
    )  # fmt: skip
    content = {"image": np.asarray("one"), "crop": np.asarray("another")}
    split = script.Split({"label": [0]}, lambda i: content)
    for note, wanted in ((text, "not_needed"), (None, "not_run")):
        reader = script.Reader((), lambda _: script.Original({"test": split}), one_moment=note)
        steps, _ = script.compare(card, "hub", reader, tmp_path, {"test": data})
        assert steps["same_moment"]["result"] == wanted
        assert [steps["loader"][k]["differ"] for k in ("image", "crop")] == [0, 1]  # two texts
