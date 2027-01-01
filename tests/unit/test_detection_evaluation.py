"""Detection evaluation end to end: a folder of images, a label reader with face boxes and a
subset, a detector with padded outputs, and the checks of a detection protocol."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.data.loaders import register_labels
from tysirai.eval.evaluator import evaluate
from tysirai.eval.protocol import Protocol, ProtocolError
from tysirai.hosts.integrity import sha256_file
from tysirai.packs.face.nodes import DETECTIONS
from tysirai.runs.store import RunStore

pytest.importorskip("datasets")
pytest.importorskip("torchvision")
PIL = pytest.importorskip("PIL.Image")

# image: (gray value, faces x, y, w, h, faces of the subset `big`)
IMAGES = {
    "a.png": (50, [[2, 2, 10, 10], [20, 20, 3, 3]], [0]),
    "b.png": (90, [[5, 5, 12, 12]], [0]),
    "c.png": (0, [[1, 1, 8, 8]], [0]),  # the detector finds nothing in a black image
}


@register_node("dettest.Detector@1")
class Detector(Node):
    """Finds the big face of each non-black image, read from its gray value."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = DETECTIONS  # the output of the face detectors
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def forward(self, **inputs: Any) -> dict[str, Any]:
        found = {50: [2, 2, 10, 10], 90: [5, 5, 12, 12]}
        n = len(inputs["images"])
        boxes, scores = torch.zeros(n, 1, 4), torch.zeros(n, 1)
        valid = torch.zeros(n, 1, dtype=torch.bool)
        landmarks = torch.zeros(n, 1, 5, 2)
        for b, image in enumerate(inputs["images"]):
            value = int(image[0, 0, 0])
            if value in found:
                boxes[b, 0] = torch.tensor(found[value], dtype=torch.float32)
                scores[b, 0], valid[b, 0] = 0.9, True
        return {"boxes": boxes, "landmarks": landmarks, "scores": scores, "valid": valid}


def read_faces(root: Path, files: list[str]) -> dict[str, dict[str, Any]]:
    return {rel: {"faces": IMAGES[rel][1], "big": IMAGES[rel][2]} for rel in files}


register_labels("dettest.faces", read_faces)

MODEL = {
    "schema": "graph/1",
    "task": "toy/detection",
    "inputs": {"images": "image"},
    "nodes": {"det": {"type": "dettest.Detector@1", "inputs": {"images": "images"}}},
    "outputs": {"boxes": "det:boxes", "scores": "det:scores", "valid": "det:valid"},
}
PROTOCOL = {
    "protocol": "protocol/2",
    "name": "toy/faces",
    "version": "v1",
    "title": "Toy faces",
    "task": "toy/detection",
    "inputs": {"images": "image"},
    "target": "faces",
    "prediction": "boxes",
    "detection": {"scores": "scores", "valid": "valid"},
    "preprocessing": "none",
    "metrics": ["ap", "ap@big"],
    "primary": "ap@big",
    "groups": {"all": {"title": "All"}},
    "datasets": [{"name": "faces", "dataset": "lab/Faces-Det@v1", "split": "test", "group": "all"}],
}


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "data" / "Faces"
    copy.mkdir(parents=True)
    for name, (value, _, _) in IMAGES.items():
        PIL.new("RGB", (32, 24), color=(value,) * 3).save(copy / name)
    rels = list(IMAGES)
    card = DatasetCard.parse(
        {
            "name": "lab/Faces-Det",
            "version": "v1",
            "title": "Faces",
            "tasks": ["toy/detection"],
            "license": {
                "name": "unknown",
                "redistribution": "unstated",
                "commercial": "unstated",
                "checked": "2026-12-07",
            },
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{path}", "media": {"image": "image"}},
            "layers": {
                "faces": {"type": "det.boxes", "scheme": "x, y, w, h"},
                "big": {"type": "det.subset", "scheme": "indices of the big faces"},
            },
            "splits": {"test": {"size": 3}},
            "variants": {
                "folder": {
                    "format": "image-folder",
                    "labels": "dettest.faces",
                    "columns": {"image": "path", "faces": "faces", "big": "big"},
                    "splits": {"test": rels},
                    "files": {rel: sha256_file(copy / rel) for rel in rels},
                }
            },
        }
    )
    catalog = tmp_path / "catalog"
    card.save(catalog / "Faces-Det")
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    core = tmp_path / "core"
    core.mkdir()
    (core / "catalog.yaml").write_text("schema: catalog/1\n", encoding="utf-8")
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + core.as_posix())
    return {"catalogs": [catalog], "store": RunStore(tmp_path / "runs")}


def test_end_to_end(env: dict[str, Any]) -> None:
    protocol = Protocol.parse(PROTOCOL)
    assert protocol.is_detection and protocol.subsets == ["big"]
    assert protocol.check_datasets(env["catalogs"]) == []
    run = evaluate(
        GraphModel(MODEL), protocol, device="cpu", store=env["store"], catalogs=env["catalogs"]
    )
    scores = run.metrics["datasets"]["faces"]
    # every big face but the one of the black image is found, with no false positive
    assert scores["ap@big"] == pytest.approx(2 / 3)
    assert scores["ap"] == pytest.approx(2 / 4)  # the small face of a.png is missed too
    assert scores["faces"] == 4 and scores["n"] == 3
    rows = [
        json.loads(x) for x in (run.path / "predictions" / "faces.jsonl").read_text().splitlines()
    ]
    assert rows[0]["prediction"] == [[2.0, 2.0, 10.0, 10.0, pytest.approx(0.9)]]
    assert rows[2]["prediction"] == [] and rows[0]["subsets"] == {"big": [0]}


@register_node("dettest.NanDetector@1")
class NanDetector(Detector):
    """The detector above, with a score that is not a number on the image b.png."""

    def forward(self, **inputs: Any) -> dict[str, Any]:
        out = super().forward(**inputs)
        for b, image in enumerate(inputs["images"]):
            if int(image[0, 0, 0]) == 90:
                out["scores"][b, 0] = float("nan")
        return out


def test_a_detection_that_is_not_finite_is_a_failure(env: dict[str, Any]) -> None:
    model = json.loads(json.dumps(MODEL))
    model["nodes"]["det"]["type"] = "dettest.NanDetector@1"
    run = evaluate(
        GraphModel(model),
        Protocol.parse(PROTOCOL),
        device="cpu",
        store=env["store"],
        catalogs=env["catalogs"],
    )
    # the face of b.png counts as missed, not as a detection with an unordered score
    assert run.metrics["datasets"]["faces"]["ap@big"] == pytest.approx(1 / 3)
    rows = [
        json.loads(x) for x in (run.path / "predictions" / "faces.jsonl").read_text().splitlines()
    ]
    assert rows[1]["prediction"] == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"detection": None}, "need `detection`"),
        ({"metrics": ["ap", "mae"]}, "not mixed"),
        ({"metrics": ["mae"], "primary": "mae"}, "only for the detection metrics"),
        ({"clip": [0, 1]}, "no prefix and no clip"),
        ({"metrics": ["ap@big_weighted", "ap@big"]}, "_weighted"),
    ],
)
def test_an_invalid_detection_protocol(change: dict[str, Any], message: str) -> None:
    data = PROTOCOL | change
    if data["detection"] is None:
        del data["detection"]
    with pytest.raises(ProtocolError, match=message):
        Protocol.parse(data)


def test_a_model_without_the_detection_outputs(env: dict[str, Any]) -> None:
    from tysirai.eval.evaluator import EvaluationError

    model = MODEL | {"outputs": {"boxes": "det:boxes", "scores": "det:scores"}}
    with pytest.raises(EvaluationError, match="valid"):
        evaluate(
            GraphModel(model),
            Protocol.parse(PROTOCOL),
            device="cpu",
            store=env["store"],
            catalogs=env["catalogs"],
        )


def test_an_image_without_a_face(env: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """Its false alarm lowers `coco_ap50`; `ap` leaves it out, and the run says so (#964)."""
    monkeypatch.setitem(IMAGES, "b.png", (90, [], []))
    said: list[str] = []
    protocol = PROTOCOL | {"metrics": ["ap", "coco_ap50"], "primary": "ap"}
    run = evaluate(
        GraphModel(MODEL),
        Protocol.parse(protocol),
        device="cpu",
        store=env["store"],
        catalogs=env["catalogs"],
        progress=said.append,
    )
    scores = run.metrics["datasets"]["faces"]
    assert scores["images_without_face"] == scores["predictions_without_face"] == 1
    assert scores["ap"] == pytest.approx(1 / 3)
    assert scores["coco_ap50"] == pytest.approx(34 / 101)  # levels 0 to 0.33, precision 1
    assert any("1 predictions on 1 images without a face are not in ap" in x for x in said)
    # a stored run gives the COCO metrics without running the model again
    import yaml

    from tysirai import service

    folder = env["store"].root.parent / "core" / "protocols" / "toy"
    folder.mkdir(parents=True)
    (folder / "faces-v1.yaml").write_text(yaml.safe_dump(protocol), encoding="utf-8")
    monkeypatch.setenv("TYSIRAI_RUNS", str(env["store"].root))
    again = service.runs_score(run.id, ["coco_ap50", "coco_ar100"])["datasets"]["faces"]
    assert again["coco_ap50"] == scores["coco_ap50"]
    assert again["coco_ar100"] == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    ("metric", "value"),
    [("ap@big", 2 / 3), ("coco_ap50", 51 / 101)],  # 2 of 4 faces: the levels 0 to 0.50
)
def test_a_detection_board(env: dict[str, Any], metric: str, value: float) -> None:
    from tysirai.catalog.tiers import find_card
    from tysirai.models.cards import ModelCard
    from tysirai.runs.leaderboard import BoardSpec, PublishedModel, build_board

    files = {"config.json": "a" * 64, "model.safetensors": "b" * 64}
    model = GraphModel(MODEL)
    model.loaded_from = "lab/det@v1"
    model.provenance = {"name": "lab/det@v1", "host": "fs", "revision": "r1", "files": files}
    protocol = Protocol.parse(PROTOCOL | {"metrics": ["ap", "ap@big", "coco_ap50"]})
    protocol = protocol.model_copy(update={"primary": metric})
    evaluate(model, protocol, device="cpu", store=env["store"], catalogs=env["catalogs"])
    card = ModelCard.parse(
        {
            "name": "lab/det",
            "version": "v1",
            "kind": "hosted",
            "task": "toy/detection",
            "interface": {"inputs": {"images": "image"}},
            "lineage": {"paper": "[CITATION NEEDED]", "original_code": "https://example.org"},
            "licenses": {"code": "MIT", "weights": "MIT", "training_data": "unknown"},
        }
    )
    spec = BoardSpec.parse(
        {
            "name": "toy-det",
            "title": "Toy detection",
            "protocol": "toy/faces@v1",
            "primary": {"metric": metric},
            "models": ["lab/det@v1"],
        }
    )
    out = env["store"].root.parent / "board"
    report = build_board(
        spec,
        [env["store"]],
        out,
        models=lambda name: PublishedModel(card, dict(files), "r1"),
        protocol=protocol,
        cards=lambda ref: find_card(ref, env["catalogs"]).card,
    )
    (row,) = report.rows
    assert row["primary"] == pytest.approx(value) and row["rank_group"] == 1
    low, high = row["ci"]
    assert 0.0 <= low <= row["primary"] <= high <= 1.0
    board = json.loads((out / "board.json").read_text(encoding="utf-8"))
    assert board["statistics"]["method"].startswith("percentile bootstrap, images resampled")
    lines = (out / "predictions/lab/det/v1/faces.jsonl").read_text(encoding="utf-8").splitlines()
    assert all("label" not in json.loads(x) and "subsets" not in json.loads(x) for x in lines)


def test_image_resamples_are_drawn_in_batches_and_never_undefined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from tysirai.eval.metrics.detection import image_curves
    from tysirai.runs.leaderboard import build
    from tysirai.runs.leaderboard.spec import BoardError

    face = np.array([[0, 0, 10, 10]])
    hit, miss = np.array([[0, 0, 10, 10, 0.9]]), np.array([[50, 50, 10, 10, 0.8]])
    good = image_curves([hit, miss, hit, hit, miss], [face] * 5, None)
    other = image_curves([miss, hit, hit, miss, hit], [face] * 5, None)
    rows = [[good], [other]]
    whole = build._resampled(rows, 250, 0, ["A"], build._resampled_ap)
    monkeypatch.setattr("tysirai.eval.stats._BATCH", 7)
    batched = build._resampled(rows, 250, 0, ["A"], build._resampled_ap)
    assert all(np.array_equal(a, b) for a, b in zip(whole, batched, strict=True))
    one_face = image_curves([hit] * 5, [face] + [np.zeros((0, 4))] * 4, None)
    with pytest.raises(BoardError, match="A: a resample"):  # most resamples miss the face
        build._resampled([[one_face]], 250, 0, ["A"], build._resampled_ap)
