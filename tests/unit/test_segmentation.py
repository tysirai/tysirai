"""Segmentation: the metrics from pixel counts, the protocol checks, the ISIC label reader, and
an evaluation end to end on a folder of images of two sizes with their mask files."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Registry, ScanError, scan
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.eval.evaluator import EvaluationError, evaluate
from tysirai.eval.metrics.segmentation import hd95, image_counts, score_images
from tysirai.eval.protocol import Protocol, ProtocolError
from tysirai.hosts.integrity import sha256_file
from tysirai.packs.seg import read_isic
from tysirai.runs.store import RunStore

pytest.importorskip("scipy")
pytest.importorskip("datasets")
PIL = pytest.importorskip("PIL.Image")

ALL = ["dice", "iou", "accuracy", "precision", "recall", "specificity"]


def square(shape: tuple[int, int], top: int, left: int, size: int) -> np.ndarray:
    mask = np.zeros(shape, dtype=bool)
    mask[top : top + size, left : left + size] = True
    return mask


def test_counts_and_per_image_metrics() -> None:
    label = square((10, 10), 2, 2, 4)  # 16 pixels
    pred = square((10, 10), 2, 4, 4)  # 8 of them, and 8 more
    record = image_counts(pred, label)
    assert record["counts"] == [8, 8, 8, 76]
    scores = score_images([record], [*ALL, "hd95"])
    assert scores.get("dice") == pytest.approx(0.5)
    assert scores.get("iou") == pytest.approx(1 / 3)
    assert scores.get("accuracy") == pytest.approx(0.84)
    assert scores.get("precision") == pytest.approx(0.5)
    assert scores.get("specificity") == pytest.approx(76 / 84)
    assert scores.get("hd95") == pytest.approx(2.0)
    assert image_counts(label, label)["hd95"] == 0.0


def test_hd95_has_the_values_of_medpy() -> None:
    # expected: medpy.metric.binary.hd95 of medpy 0.5.2 on the same masks; the distances of
    # the two borders are pooled before the percentile, which is not the larger of the two
    a = np.zeros((12, 16), dtype=bool)
    a[2:9, 3:11] = True
    a[5, 13] = True
    b = np.zeros((12, 16), dtype=bool)
    b[4:12, 0:8] = True
    c = np.zeros((12, 16), dtype=bool)
    c[0:3, 12:16] = True
    assert hd95(a, b) == pytest.approx(3.605551275463989)
    assert hd95(a, c) == pytest.approx(10.059126028197399)
    assert hd95(b, c) == pytest.approx(14.244100608297504)
    assert hd95(c, b) == pytest.approx(14.244100608297504)
    assert hd95(a.astype(np.uint8) * 255, c.astype(np.uint8)) == pytest.approx(10.059126028197399)


def test_an_empty_prediction_on_a_lesion_has_no_precision() -> None:
    label, empty = square((10, 10), 2, 2, 4), np.zeros((10, 10), dtype=bool)
    missed, none = image_counts(empty, label), image_counts(empty, empty)
    false_alarm = image_counts(label, empty)
    scores = score_images([missed], ALL)
    assert [scores.get(m) for m in ("precision", "recall")] == pytest.approx([0, 0], abs=1e-6)
    assert scores.get("specificity") == 1.0 and scores.get("accuracy") == pytest.approx(0.84)
    assert score_images([none], ALL).values == dict.fromkeys(ALL, 1.0)
    assert score_images([false_alarm], ALL).get("precision") == pytest.approx(0, abs=1e-6)
    assert score_images([], ALL).n == 0


def test_empty_masks_and_pooled_values() -> None:
    empty = np.zeros((6, 8), dtype=bool)
    both_empty = image_counts(empty, empty)
    assert both_empty == {"counts": [0, 0, 0, 48], "hd95": 0.0}
    missed = image_counts(empty, square((6, 8), 0, 0, 2))
    assert missed["hd95"] == pytest.approx(math.hypot(6, 8))  # the image diagonal
    scores = score_images([both_empty, missed], ["dice", "pooled_dice", "hd95"])
    assert scores.get("dice") == pytest.approx(0.5)  # 1 for the empty image, 0 for the miss
    assert scores.get("pooled_dice") == pytest.approx(0.0, abs=1e-6)  # no true positive at all
    assert scores.get("hd95") == pytest.approx(5.0)
    assert scores.per_image([both_empty, missed], "dice") == pytest.approx([1.0, 0.0], abs=1e-6)
    with pytest.raises(ValueError, match="the mask is"):
        image_counts(empty, np.zeros((5, 8), dtype=bool))


# image: (gray value, size W x H); the label is the left half, or nothing for `c`
IMAGES = {"a.jpg": (100, (8, 6)), "b.jpg": (200, (6, 4)), "c.jpg": (100, (8, 6))}


def label_of(name: str, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    mask = np.zeros((h, w), dtype=bool)
    if name != "c.jpg":
        mask[:, : w // 2] = True
    return mask


@register_node("segtest.HalfMasker@1")
class HalfMasker(Node):
    """Marks the left half of a gray-100 image, nothing in another image."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"masks": Tensor("B", "H", "W", semantic="seg.mask")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        images = inputs["images"]
        masks = torch.zeros(images.shape[0], *images.shape[-2:])
        for b, image in enumerate(images):
            if int(image[0, 0, 0]) < 150:
                masks[b, :, : images.shape[-1] // 2] = 1.0
        return {"masks": masks}


MODEL = {
    "schema": "graph/1",
    "task": "toy/segmentation",
    "inputs": {"images": "image"},
    "nodes": {"seg": {"type": "segtest.HalfMasker@1", "inputs": {"images": "images"}}},
    "outputs": {"masks": "seg:masks"},
}
PROTOCOL = {
    "protocol": "protocol/2",
    "name": "toy/lesions",
    "version": "v1",
    "title": "Toy lesions",
    "task": "toy/segmentation",
    "inputs": {"images": "image"},
    "target": "mask",
    "prediction": "masks",
    "preprocessing": "none",
    "metrics": ["dice", "iou", "pooled_dice", "hd95"],
    "primary": "dice",
    "groups": {"all": {"title": "All"}},
    "datasets": [{"name": "toy", "dataset": "lab/Lesions-Seg@v1", "split": "test", "group": "all"}],
}


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "data" / "Lesions"
    (copy / "images").mkdir(parents=True)
    (copy / "truth").mkdir()
    for name, (value, size) in IMAGES.items():
        PIL.new("RGB", size, color=(value,) * 3).save(copy / "images" / name)
        mask = PIL.fromarray(label_of(name, size).astype(np.uint8) * 255)
        suffix = "_Segmentation.png" if name == "b.jpg" else "_segmentation.png"  # as ISIC 2016
        mask.save(copy / "truth" / f"{Path(name).stem}{suffix}")
    rels = [f"images/{name}" for name in IMAGES]
    card = DatasetCard.parse(
        {
            "name": "lab/Lesions-Seg",
            "version": "v1",
            "title": "Lesions",
            "tasks": ["toy/segmentation"],
            "license": {
                "name": "unknown",
                "redistribution": "unstated",
                "commercial": "unstated",
                "checked": "2026-12-10",
            },
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{path}", "media": {"image": "image"}},
            "layers": {"mask": {"type": "seg.mask", "scheme": "lesion 255, background 0"}},
            "splits": {"test": {"size": 3}},
            "variants": {
                "folder": {
                    "format": "image-folder",
                    "labels": "seg.isic",
                    "columns": {"image": "path", "mask": "mask"},
                    "splits": {"test": rels},
                    "files": {
                        p.relative_to(copy).as_posix(): sha256_file(p)
                        for p in sorted(copy.rglob("*.*"))
                    },
                }
            },
        }
    )
    catalog = tmp_path / "catalog"
    card.save(catalog / "Lesions-Seg")
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    core = tmp_path / "core"
    core.mkdir()
    (core / "catalog.yaml").write_text("schema: catalog/1\n", encoding="utf-8")
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + core.as_posix())
    return {"catalogs": [catalog], "store": RunStore(tmp_path / "runs"), "copy": copy}


def test_isic_reader(env: dict[str, Any]) -> None:
    found = read_isic(env["copy"], ["images/a.jpg", "images/z.jpg"])
    assert list(found) == ["images/a.jpg"]  # no mask file for z
    assert Path(found["images/a.jpg"]["mask"]).name == "a_segmentation.png"


def test_isic_reader_upper_case_extension(tmp_path: Path) -> None:
    (tmp_path / "a_Segmentation.PNG").write_bytes(b"")
    assert read_isic(tmp_path, ["a.jpg"])["a.jpg"]["mask"].endswith("a_Segmentation.PNG")


def test_changed_mask_is_refused(env: dict[str, Any]) -> None:
    mask = env["copy"] / "truth" / "a_segmentation.png"
    PIL.fromarray(np.zeros((8, 12), dtype=np.uint8)).save(mask)
    with pytest.raises(ScanError, match=r"a_segmentation\.png does not match its SHA-256"):
        evaluate(
            GraphModel(MODEL), Protocol.parse(PROTOCOL), device="cpu",
            catalogs=env["catalogs"], store=env["store"],
        )  # fmt: skip


def test_wrong_number_of_masks(env: dict[str, Any]) -> None:
    doc = json.loads(json.dumps(MODEL))
    doc["nodes"]["drop"] = {"type": "segtest.DropFirst@1", "inputs": {"masks": "seg:masks"}}
    doc["outputs"] = {"masks": "drop:masks"}
    with pytest.raises(EvaluationError, match=r"gives 0 masks for 1 images"):
        evaluate(
            GraphModel(doc), Protocol.parse(PROTOCOL), device="cpu", batch_size=2,
            catalogs=env["catalogs"], store=env["store"],
        )  # fmt: skip


@register_node("segtest.DropFirst@1")
class DropFirst(Node):
    inputs: ClassVar[dict[str, Port]] = {"masks": Tensor("B", "H", "W", semantic="seg.mask")}
    outputs: ClassVar[dict[str, Port]] = {"masks": Tensor("B", "H", "W", semantic="seg.mask")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"masks": inputs["masks"][1:]}


def test_end_to_end(env: dict[str, Any]) -> None:
    protocol = Protocol.parse(PROTOCOL)
    assert protocol.is_segmentation and not protocol.is_detection
    run = evaluate(
        GraphModel(MODEL), protocol, device="cpu", batch_size=2,
        catalogs=env["catalogs"], store=env["store"],
    )  # fmt: skip
    metrics = run.metrics["datasets"]["toy"]
    assert metrics["n"] == 3
    # a: right (Dice 1); b: missed (Dice 0); c: a mask where the label is empty (Dice 0)
    assert metrics["dice"] == pytest.approx(1 / 3)
    assert metrics["pooled_dice"] == pytest.approx(2 * 24 / (2 * 24 + 24 + 12))  # FP: c, FN: b
    assert metrics["hd95"] == pytest.approx((0 + math.hypot(4, 6) + math.hypot(6, 8)) / 3)
    rows = [json.loads(line) for line in (run.path / "predictions" / "toy.jsonl").open()]
    assert rows[0] == {"sample_id": "images/a.jpg", "counts": [24, 0, 0, 24], "hd95": 0.0}


def test_mask_of_another_size(env: dict[str, Any]) -> None:
    doc = json.loads(json.dumps(MODEL))
    doc["nodes"]["crop"] = {"type": "segtest.Crop@1", "inputs": {"masks": "seg:masks"}}
    doc["outputs"] = {"masks": "crop:masks"}
    with pytest.raises(EvaluationError, match="at the size of the image"):
        evaluate(
            GraphModel(doc), Protocol.parse(PROTOCOL), device="cpu",
            catalogs=env["catalogs"], store=env["store"],
        )  # fmt: skip


@register_node("segtest.Crop@1")
class Crop(Node):
    inputs: ClassVar[dict[str, Port]] = {"masks": Tensor("B", "H", "W", semantic="seg.mask")}
    outputs: ClassVar[dict[str, Port]] = {"masks": Tensor("B", "H", "W", semantic="seg.mask")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"masks": inputs["masks"][:, 1:, 1:]}


def test_protocol_rules() -> None:
    with pytest.raises(ProtocolError, match="not mixed"):
        Protocol.parse({**PROTOCOL, "metrics": ["dice", "mae"]})
    with pytest.raises(ProtocolError, match="no prefix, clip"):
        Protocol.parse({**PROTOCOL, "clip": [0, 1]})
