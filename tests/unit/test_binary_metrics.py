"""Binary classification metrics (#265): hand-computed cases, scikit-learn as the oracle, the
breakdown by a layer, the F1 interval, the protocol section and a run end to end."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.data.loaders import register_labels
from tysirai.eval.evaluator import evaluate
from tysirai.eval.metrics.classification import binary_counts, binary_metrics, score_binary
from tysirai.eval.protocol import Protocol, ProtocolError
from tysirai.hosts.integrity import sha256_file
from tysirai.runs.store import RunStore

ALL = ["accuracy", "precision", "recall", "f1", "specificity"]


def metrics(pred: list[int], true: list[int]) -> dict[str, float]:
    return binary_metrics(binary_counts(np.array(pred), np.array(true)))


def test_hand_computed_cases() -> None:
    assert metrics([1, 0, 1], [1, 0, 1]) == dict.fromkeys(ALL, 1.0)
    assert metrics([0, 1], [1, 0]) == dict.fromkeys(ALL, 0.0)
    nothing = metrics([0, 0, 0], [1, 0, 0])  # no positive predicted: precision 0, not NaN
    assert nothing == {
        "accuracy": 2 / 3, "precision": 0.0, "recall": 0.0, "f1": 0.0, "specificity": 1.0
    }  # fmt: skip
    no_positive = metrics([1, 0], [0, 0])  # no positive in the labels: recall 0
    assert no_positive == {
        "accuracy": 0.5, "precision": 0.0, "recall": 0.0, "f1": 0.0, "specificity": 0.5
    }  # fmt: skip


def test_scikit_learn_gives_the_same_values() -> None:
    m = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    for _ in range(50):
        n = int(rng.integers(1, 40))
        pred, true = rng.integers(0, 2, n), rng.integers(0, 2, n)
        got = metrics(pred.tolist(), true.tolist())
        assert got["accuracy"] == pytest.approx(m.accuracy_score(true, pred))
        assert got["precision"] == pytest.approx(m.precision_score(true, pred, zero_division=0))
        assert got["recall"] == pytest.approx(m.recall_score(true, pred, zero_division=0))
        assert got["f1"] == pytest.approx(m.f1_score(true, pred, zero_division=0))
        specificity = m.recall_score(true, pred, pos_label=0, zero_division=0)
        assert got["specificity"] == pytest.approx(specificity)


def test_by_a_layer_the_macro_f1_and_the_interval() -> None:
    pred = [1, 1, 0, 0, None, 1]
    true = [1, 0, 0, 1, 1, 1]
    eyes = ["left", "left", "left", "right", "right", "right"]
    scores = score_binary(pred, true, metrics=[*ALL, "f1_macro_by"], by=eyes)
    assert (scores.n, scores.total, scores.failures) == (5, 6, 1)
    # the sample without a prediction is wrong (decision 64): its label 1 counts as a miss
    assert scores.counts == {"tp": 2, "fp": 1, "tn": 1, "fn": 2, "n": 6}
    assert scores.as_dict()["n"] == 5  # the answered samples, not the counted ones
    assert score_binary([None, None], [1, 0], metrics=["f1"]).interval is None
    assert scores.by["left"]["f1"] == pytest.approx(2 / 3) and scores.by["right"]["f1"] == 0.5
    assert scores.get("f1_macro_by") == pytest.approx(7 / 12)
    assert scores.interval is not None
    low, high = scores.interval
    assert 0 <= low <= scores.get("f1") <= high <= 1  # type: ignore[operator]
    assert score_binary(pred, true, metrics=["f1"]).interval == scores.interval  # seed 0
    perfect = score_binary([1, 0] * 20, [1, 0] * 20, metrics=["f1"])
    assert perfect.interval == (1.0, 1.0)
    with pytest.raises(ValueError, match="classes 0 and 1"):
        score_binary([2], [1], metrics=["f1"])
    with pytest.raises(ValueError, match="classes 0 and 1"):  # 0.9 is not class 0
        score_binary([0.9], [0], metrics=["f1"])
    assert score_binary([1.0, 0.0], [1, 0], metrics=["f1"]).get("f1") == 1.0
    with pytest.raises(ValueError, match="no value of the layer"):
        score_binary([1, 0], [1, 1], metrics=["f1"], by=["zuo", None])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="shown as \\['right'\\]"):  # names keep groups apart
        score_binary([1, 0], [1, 1], metrics=["f1"], by=["zuo", "right"], names={"zuo": "right"})
    with pytest.raises(ValueError, match="different lengths"):  # not a silent drop
        score_binary([1], [1, 0], metrics=["accuracy"])
    with pytest.raises(ValueError, match="different lengths"):
        score_binary([1, 0], [1, 0], metrics=["f1"], by=["left"])
    for none in ([None], []):  # nothing scored: the metrics are unavailable, not an error
        scores = score_binary(
            none, [1] * len(none), metrics=["f1", "f1_macro_by"], by=["left"] * len(none)
        )
        assert (
            scores.n == 0 and scores.values == {"f1": None, "f1_macro_by": None} and not scores.by
        )


def test_many_groups_match_a_mask_per_group() -> None:
    rng = np.random.default_rng(0)
    pred, true = rng.integers(0, 2, 500).tolist(), rng.integers(0, 2, 500).tolist()
    ids = [f"s{v}" for v in rng.integers(0, 60, 500)]
    got = score_binary(pred, true, metrics=["f1"], by=ids).by
    for g in set(ids):
        rows = [i for i, v in enumerate(ids) if v == g]
        want = binary_counts(np.array(pred)[rows], np.array(true)[rows])
        assert {k: got[g][k] for k in want} == want


def protocol(binary: dict[str, Any] | None, metrics: list[str]) -> dict[str, Any]:
    data: dict[str, Any] = {
        "protocol": "protocol/2",
        "name": "toy/blink",
        "version": "v1",
        "title": "Toy blinks",
        "task": "toy/blink",
        "inputs": {"images": "image"},
        "target": "label",
        "prediction": "cls:label",
        "preprocessing": "none",
        "metrics": metrics,
        "primary": metrics[0],
        "groups": {"all": {"title": "All"}},
        "datasets": [{"name": "test", "dataset": "lab/Blinks@v1", "split": "test", "group": "all"}],
    }
    if binary is not None:
        data["binary"] = binary
    return data


def test_the_protocol_section() -> None:
    parsed = Protocol.parse(protocol({"by": "eye"}, ["f1", "accuracy", "f1_macro_by"]))
    assert parsed.is_binary and not parsed.is_segmentation
    assert Protocol.parse(protocol(None, ["accuracy"])).is_segmentation  # unchanged
    with pytest.raises(ProtocolError, match="need the `binary` section"):
        Protocol.parse(protocol(None, ["f1"]))
    with pytest.raises(ProtocolError, match="f1_macro_by needs `by`"):
        Protocol.parse(protocol({}, ["f1_macro_by"]))
    with pytest.raises(ProtocolError, match="not binary metrics"):
        Protocol.parse(protocol({}, ["f1", "dice"]))


@register_node("binarytest.Bright@1")
class Bright(Node):
    """Class 1 when the mean pixel value is above 100."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"label": Tensor("B", dtype="int64", semantic="cls.label")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"label": (inputs["images"].float().mean(dim=(1, 2, 3)) > 100).long()}


def read_blinks(root: Path, files: list[str]) -> dict[str, dict[str, Any]]:
    table = json.loads((root / "labels.json").read_text(encoding="utf-8"))
    return {rel: table[Path(rel).name] for rel in files}


register_labels("binarytest.labels", read_blinks)

# file, gray value (class 1 above 100), label, eye
IMAGES = [
    ("a.png", 200, 1, "zuo"), ("b.png", 0, 0, "zuo"), ("c.png", 200, 0, "zuo"),
    ("d.png", 200, 1, "you"), ("e.png", 0, 1, "you"), ("f.png", 0, 0, "you"),
]  # fmt: skip


def test_a_binary_protocol_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("datasets")
    image = pytest.importorskip("PIL.Image")
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "data" / "Blinks"
    (copy / "test").mkdir(parents=True)
    for name, value, _, _ in IMAGES:
        image.new("RGB", (8, 8), color=(value,) * 3).save(copy / "test" / name)
    labels = {name: {"label": y, "eye": eye} for name, _, y, eye in IMAGES}
    (copy / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    rels = [f"test/{name}" for name, *_ in IMAGES]
    card = DatasetCard.parse(
        {
            "name": "lab/Blinks",
            "version": "v1",
            "title": "Blinks",
            "tasks": ["toy/blink"],
            "license": {
                "name": "unknown",
                "redistribution": "unstated",
                "commercial": "unstated",
                "checked": "2026-12-12",
            },
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{path}", "media": {"image": "image"}},
            "layers": {
                "label": {"type": "cls.label", "scheme": "blink"},
                "eye": {"type": "eye.side", "scheme": "zuo-you"},
            },
            "splits": {"test": {"size": len(rels)}},
            "variants": {
                "folder": {
                    "format": "image-folder",
                    "labels": "binarytest.labels",
                    "columns": {"image": "path", "label": "label", "eye": "eye"},
                    "splits": {"test": rels},
                    "files": {rel: sha256_file(copy / rel) for rel in rels},
                }
            },
        }
    )
    catalog = tmp_path / "catalog"
    card.save(catalog / "Blinks")
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    core = tmp_path / "core"
    core.mkdir()
    (core / "catalog.yaml").write_text("schema: catalog/1\n", encoding="utf-8")
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + core.as_posix())
    model = GraphModel(
        {
            "schema": "graph/1",
            "task": "toy/blink",
            "inputs": {"images": "image"},
            "nodes": {"cls": {"type": "binarytest.Bright@1", "inputs": {"images": "images"}}},
            "outputs": {"cls:label": "cls:label"},
        }
    )
    values = {"zuo": "left", "you": "right"}
    spec = Protocol.parse(protocol({"by": "eye", "values": values}, ["f1", "f1_macro_by"]))
    run = evaluate(model, spec, device="cpu", store=RunStore(tmp_path / "runs"), catalogs=[catalog])
    scores = run.metrics["datasets"]["test"]
    assert (scores["tp"], scores["fp"], scores["tn"], scores["fn"]) == (2, 1, 2, 1)
    assert scores["f1"] == pytest.approx(2 / 3)
    assert set(scores["by"]) == {"left", "right"} and scores["by"]["left"]["f1"] == 2 / 3
    assert scores["f1_macro_by"] == pytest.approx(2 / 3) and len(scores["f1_interval"]) == 2
    assert run.metrics["averages"]["all"]["f1"] == pytest.approx(2 / 3)


def test_a_float64_output_near_a_class_is_not_rounded_into_it() -> None:
    import torch

    from tysirai.eval.evaluator import _numbers

    values = _numbers(torch.tensor([1.00000001, 1e-50], dtype=torch.float64), 2, "p")
    with pytest.raises(ValueError, match="classes 0 and 1"):
        score_binary(values, [1, 0], metrics=["f1"])
