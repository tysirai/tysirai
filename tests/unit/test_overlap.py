"""Copies between two sets of images (`tysirai.data.overlap`), on synthetic images."""

from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("imagehash")
from PIL import Image

from tysirai import service
from tysirai.data import overlap
from tysirai.data.overlap import Hashes, compare, compare_splits, hash_images


def picture(seed: int) -> Image.Image:
    """A smooth random RGB image, with content at several scales."""
    rng = np.random.default_rng(seed)
    total = np.zeros((160, 200, 3))
    for cells in (3, 6, 12):
        noise = Image.fromarray(rng.integers(0, 256, (cells, cells, 3), dtype=np.uint8))
        total += np.asarray(noise.resize((200, 160), Image.Resampling.BICUBIC), dtype=float) / 3
    return Image.fromarray(total.astype(np.uint8))


def saved(image: Image.Image, kind: str, **options: int) -> Image.Image:
    file = io.BytesIO()
    image.save(file, kind, **options)
    return Image.open(io.BytesIO(file.getvalue()))


@pytest.fixture(scope="module")
def right() -> Hashes:
    return hash_images((f"r{i}", picture(i)) for i in range(50))


def test_level_1_is_the_same_pixels_in_another_file(right: Hashes) -> None:
    left = hash_images([("png", saved(picture(3), "PNG")), ("bmp", saved(picture(4), "BMP"))])
    pairs, nearest = compare(left, right)
    assert [(p["left"], p["right"], p["level"]) for p in pairs] == [
        ("png", "r3", 1), ("bmp", "r4", 1),
    ]  # fmt: skip
    assert nearest == {"0": 2}


def test_level_2_finds_changed_copies_and_no_other_image(right: Hashes) -> None:
    image = picture(7)
    copies = {f"turn{t.value}": image.transpose(t) for t in Image.Transpose}
    copies |= {
        "small": image.resize((90, 72)),
        "stretched": image.resize((300, 150)),
        "jpeg": saved(image, "JPEG", quality=40),
        "small-turned": saved(image.resize((120, 96)).rotate(90, expand=True), "JPEG", quality=60),
    }
    pairs, _ = compare(hash_images([*copies.items(), ("other", picture(1000))]), right)
    assert {p["left"] for p in pairs} == set(copies)
    assert {(p["right"], p["level"]) for p in pairs} == {("r7", 2)}


def test_blocks_and_empty_sets(right: Hashes, monkeypatch: pytest.MonkeyPatch) -> None:
    whole = compare(right, right)
    assert len(whole[0]) == 50 and whole[1] == {"0": 50}
    monkeypatch.setattr("tysirai.data.overlap.BLOCK", 7)
    assert compare(right, right) == whole
    empty = hash_images([])
    assert compare(empty, right) == ([], {}) == compare(right, empty)
    with pytest.raises(ValueError, match="number of bits"):
        compare(right, right, 65)


def test_report_of_two_splits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("datasets")
    from tysirai.catalog.cards import DatasetCard
    from tysirai.eval.overlap_reports import Report
    from tysirai.hosts.integrity import sha256_file
    from tysirai.service import data_scan

    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    images = {"train": [1, 2, 3], "test": [2, 9], "control": [20, 21]}
    root = tmp_path / "data" / "Toy"
    files, splits = {}, {}
    for split, seeds in images.items():
        splits[split] = [f"{split}/{s}.png" for s in seeds]
        (root / split).mkdir(parents=True)
        for seed, rel in zip(seeds, splits[split], strict=True):
            picture(seed).save(root / rel)
            files[rel] = sha256_file(root / rel)
    card = DatasetCard.parse(
        {
            "name": "lab/Toy", "version": "v1", "title": "Toy", "tasks": ["cls/image"],
            "license": {"name": "unknown", "redistribution": "unstated",
                        "commercial": "unstated", "checked": "2026-12-28"},
            "acquire": {"access": "open", "source": "https://example.org/toy"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{path}", "media": {"image": "image"}},
            "layers": {"label": {"type": "cls.labels", "scheme": "toy"}},
            "splits": {s: {"size": len(v)} for s, v in splits.items()},
            "variants": {"png": {"format": "image-folder", "splits": splits, "files": files,
                                 "columns": {"image": "image", "label": "label"}}},
        }
    )  # fmt: skip
    card.save(tmp_path / "catalog" / "Toy")
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "config.yaml").write_text(
        f"catalogs: [{(tmp_path / 'catalog').as_posix()}]\n", encoding="utf-8"
    )
    data_scan([tmp_path / "data"])
    name = "lab/Toy@v1"
    report = compare_splits(name, "test", name, "train", control=(name, "control"))
    assert report["pairs"] == [
        {"left": "test/2.png", "right": "train/2.png", "level": 1, "distance": 0}
    ]
    assert report["left"]["n"] == 2 and report["right"]["split"] == "train"
    assert len(report["left"]["card_sha256"]) == 64 and report["reviewed"] is False
    assert Report.model_validate(report).pairs[0].left == "test/2.png"  # the evaluator reads it
    assert min(map(int, report["nearest"]["control"])) > report["method"]["max_distance"]

    from typer.testing import CliRunner

    from tysirai.cli.main import app

    out = tmp_path / "reports" / "overlap.json"
    args = ["data", "overlap", f"{name}:test", f"{name}:train", "--control", f"{name}:control"]
    done = CliRunner().invoke(app, [*args, "--out", str(out)])
    assert done.exit_code == 0, done.output
    assert "level 1, the same pixels: 1 pairs, 1 left images" in done.output
    assert json.loads(out.read_text(encoding="utf-8")) == report
    assert service.data_overlap(f"{name}:test", f"{name}:train", tmp_path / "2.json")["pairs"] == {
        "1": {"pairs": 1, "left": 1},
        "2": {"pairs": 0, "left": 0},
    }
    for wrong in ({"left": None}, {"max_distance": "4"}, {"max_distance": True}):
        good = {"left": f"{name}:test", "right": f"{name}:train", "out": tmp_path / "4.json"}
        with pytest.raises(service.UsageError):
            service.data_overlap(**{**good, **wrong})
    compared = overlap.compare_splits

    def slow(*args, **kwargs):  # another run writes the report meanwhile
        (tmp_path / "3.json").write_text("reviewed", encoding="utf-8")
        return compared(*args, **kwargs)

    monkeypatch.setattr(overlap, "compare_splits", slow)
    with pytest.raises(service.ServiceError):
        service.data_overlap(f"{name}:test", f"{name}:train", tmp_path / "3.json")
    assert (tmp_path / "3.json").read_text(encoding="utf-8") == "reviewed"
    monkeypatch.setattr(overlap, "compare_splits", compared)
    again = CliRunner().invoke(app, [*args, "--out", str(out)])  # it may hold a review
    assert again.exit_code == 2 and "exists" in again.output
    wrong = CliRunner().invoke(app, ["data", "overlap", name, name, "--out", str(tmp_path / "x")])
    assert wrong.exit_code == 2 and "DATASET:SPLIT" in wrong.output
