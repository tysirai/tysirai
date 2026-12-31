"""`scripts/dataset_check.py`: every kind of error in a copy is found, and an equal copy passes."""

from __future__ import annotations

import importlib.util
import io
import sys
from pathlib import Path
from typing import Any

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
