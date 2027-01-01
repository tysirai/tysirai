"""Single-label protocols (#362): the `multiclass` section, the metrics against scikit-learn,
the refusal of scores that are not probabilities, and a run end to end."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.data.loaders import DataNotFoundError, register_labels
from tysirai.eval.evaluator import evaluate
from tysirai.eval.metrics.multiclass import (
    _metric,
    fill_missing,
    multiclass_scores,
    score_multiclass,
    whole_softmax,
)
from tysirai.eval.protocol import Protocol, ProtocolError
from tysirai.hosts.integrity import sha256_file
from tysirai.runs.store import RunStore

sklearn_metrics = pytest.importorskip("sklearn.metrics")

CLASSES = ["red", "green", "blue"]


def protocol(metrics: list[str], multiclass: dict[str, Any] | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "protocol": "protocol/2",
        "name": "toy/colours",
        "version": "v1",
        "title": "Toy colours",
        "task": "toy/colours",
        "inputs": {"images": "image"},
        "target": "colour",
        "prediction": "cls:probs",
        "preprocessing": "none",
        "metrics": metrics,
        "primary": metrics[0],
        "groups": {"all": {"title": "All"}},
        "datasets": [
            {"name": "test", "dataset": "lab/Colours@v1", "split": "test", "group": "all"}
        ],
    }
    if multiclass is not None:
        data["multiclass"] = multiclass
    return data


def test_the_protocol_section() -> None:
    section = {"classes": CLASSES}
    parsed = Protocol.parse(protocol(["accuracy", "balanced_accuracy", "f1_macro"], section))
    assert parsed.is_multiclass and not parsed.is_segmentation and not parsed.is_binary
    with pytest.raises(ProtocolError, match="need the `multiclass` section"):
        Protocol.parse(protocol(["balanced_accuracy"]))
    with pytest.raises(ProtocolError, match="not single-label metrics"):
        Protocol.parse(protocol(["accuracy", "mae"], section))
    with pytest.raises(ProtocolError, match="not single-label metrics"):
        Protocol.parse(protocol(["accuracy", "dice"], section))
    with pytest.raises(ProtocolError, match="not both"):
        Protocol.parse({**protocol(["accuracy"], section), "binary": {}})
    with pytest.raises(ProtocolError, match="repeated"):
        Protocol.parse(protocol(["accuracy"], {"classes": ["a", "a"]}))
    # without the section, accuracy stays a segmentation metric
    assert Protocol.parse(protocol(["accuracy"])).is_segmentation


def test_the_metrics_match_scikit_learn() -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 3, 300)
    logits = rng.normal(0, 1, (300, 3)) + 1.5 * np.eye(3)[labels]
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    found = multiclass_scores(probs, labels)
    predicted = probs.argmax(axis=1)
    assert found["accuracy"] == pytest.approx(sklearn_metrics.accuracy_score(labels, predicted))
    assert found["balanced_accuracy"] == pytest.approx(
        sklearn_metrics.balanced_accuracy_score(labels, predicted)
    )
    assert found["f1_macro"] == pytest.approx(
        sklearn_metrics.f1_score(labels, predicted, average="macro")
    )
    assert found["auroc"] == pytest.approx(
        sklearn_metrics.roc_auc_score(labels, probs, multi_class="ovr", average="macro")
    )
    assert found["quadratic_kappa"] == pytest.approx(
        sklearn_metrics.cohen_kappa_score(labels, predicted, weights="quadratic")
    )
    # one class in the labels and the predictions: kappa is undefined, not an error
    one = np.tile([0.9, 0.05, 0.05], (5, 1))
    assert np.isnan(
        multiclass_scores(one, np.zeros(5, int), ["quadratic_kappa"])["quadratic_kappa"]
    )
    # two classes: the AUROC of the probability of class 1
    two = np.stack([1 - probs[:, 0], probs[:, 0]], axis=1)
    binary = (labels == 0).astype(int)
    assert multiclass_scores(two, binary)["auroc"] == pytest.approx(
        sklearn_metrics.roc_auc_score(binary, two[:, 1])
    )


def test_two_classes_use_the_column_of_class_1(monkeypatch: pytest.MonkeyPatch) -> None:
    # within the sum tolerance the two columns rank differently: class 0 gives 0, class 1 gives 1
    probs = np.array([[0.5, 0.5], [0.5004, 0.5005]])
    assert multiclass_scores(probs, np.array([0, 1]), ["auroc"])["auroc"] == pytest.approx(1.0)
    # class numbers given as floats (a parquet column): validated once, the draws use them too
    floats = score_multiclass(
        [[0.9, 0.1], [0.3, 0.7]], [0.0, 1.0], k=2, metrics=["auroc"], primary="auroc",
        resamples=50,
    )  # fmt: skip
    assert floats.get("auroc") == 1.0
    # metrics not asked for are not computed: accuracy needs no AUROC (and no scikit-learn)
    from tysirai.eval.metrics import multiclass

    def no_auroc(*_: Any) -> None:
        raise AssertionError("AUROC computed")

    monkeypatch.setattr(multiclass, "class_aurocs", no_auroc)
    found = score_multiclass(
        [[0.9, 0.1], [0.3, 0.7]], [0, 1], k=2, metrics=["accuracy"], primary="accuracy",
        resamples=50,
    )  # fmt: skip
    assert found.get("accuracy") == 1.0


def test_scores_refuse_logits_and_skip_failures() -> None:
    with pytest.raises(ValueError, match="not probabilities"):
        multiclass_scores(np.array([[2.0, -1.0], [0.5, 0.1]]), np.array([0, 1]))
    part = np.array([[0.5, 0.1], [0.2, 0.4]])  # a model with more classes than the protocol (#1162)
    assert multiclass_scores(part, np.array([0, 1]), ["accuracy"]) == {"accuracy": 1.0}
    with pytest.raises(ValueError, match="not probabilities"):  # but no model gives this itself
        whole_softmax([None, [float("nan"), 0.0], *part.tolist()])
    with pytest.raises(ValueError, match="class numbers 0 to 1"):
        multiclass_scores(np.array([[0.5, 0.5]]), np.array([2]))
    with pytest.raises(ValueError, match="not fractions"):
        multiclass_scores(np.array([[0.5, 0.5]]), np.array([0.5]))
    with pytest.raises(ValueError, match="not fractions"):  # as the evaluator stores them
        score_multiclass([[0.5, 0.5]], [0.5], k=2, metrics=["accuracy"], primary="accuracy")  # type: ignore[list-item]
    predictions: list[list[float] | None] = [
        [0.9, 0.1], [0.2, 0.8], None, [float("nan"), 1.0], [0.6, 0.4], [0.3, 0.7],
    ]  # fmt: skip
    found = score_multiclass(
        predictions, [0, 1, 1, 0, 1, 0], k=2, metrics=["accuracy", "auroc"],
        primary="accuracy", resamples=200,
    )  # fmt: skip
    assert (found.n, found.total, found.failures) == (4, 6, 2)
    # the two samples without a prediction are wrong for accuracy and the worst for AUROC: the
    # class-1 scores are 0.1, 0.8, -1, 2, 0.4, 0.7 against the labels 0, 1, 1, 0, 1, 0
    assert found.get("accuracy") == pytest.approx(2 / 6)
    assert found.get("auroc") == pytest.approx(3 / 9)
    assert found.interval is not None and found.interval[0] <= 2 / 6 <= found.interval[1]
    assert set(found.as_dict()) == {"n", "total", "failures", "accuracy", "auroc",
                                    "accuracy_interval"}  # fmt: skip
    # no answer at all is still scored, as the card says: wrong (#717)
    nothing = score_multiclass([None], [0], k=2, metrics=["accuracy"], primary="accuracy")
    assert nothing.n == 0 and nothing.get("accuracy") == 0.0


def test_group_averages_count_missing_answers_in_their_weights() -> None:
    import yaml

    from tysirai.eval.protocol import Protocol

    spec = Protocol.parse(yaml.safe_load("""
protocol: protocol/2
name: t/two
version: v1
title: two sets
task: medical/classification/multiclass
inputs: {images: image}
target: y
prediction: cls:probs
preprocessing: none
metrics: [accuracy, ece]
primary: accuracy
multiclass: {classes: [a, b]}
groups: {all: {title: All}}
datasets:
- {name: A, dataset: x/A@v1, split: test, group: all}
- {name: B, dataset: x/B@v1, split: test, group: all}
"""))  # fmt: skip

    def score(probs: list[list[float] | None], labels: list[int]) -> object:
        return score_multiclass(probs, labels, k=2, metrics=spec.metrics, primary="accuracy",
                                resamples=0)  # fmt: skip

    # A: two right; B: one right, one missing (wrong): 3 right of 4 samples
    scores = {"A": score([[1.0, 0.0], [0.0, 1.0]], [0, 1]), "B": score([[1.0, 0.0], None], [0, 1])}
    avg = spec.averages(scores)["all"]  # type: ignore[arg-type]
    assert avg["accuracy"] == pytest.approx(0.75) and avg["accuracy_weighted"] == pytest.approx(
        0.75
    )
    # B with no answer at all: 0, not a missing average
    scores["B"] = score([None, None], [0, 1])
    avg = spec.averages(scores)["all"]  # type: ignore[arg-type]
    assert avg["accuracy"] == pytest.approx(0.5) and avg["accuracy_weighted"] == pytest.approx(0.5)


def test_calibration_matches_torchmetrics_and_scikit_learn() -> None:
    from tysirai.eval.metrics import calibration

    rng = np.random.default_rng(1)
    logits = rng.normal(size=(200, 4)) * 2
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    labels = rng.integers(0, 4, 200)
    # torchmetrics 1.x MulticlassCalibrationError(num_classes=4, n_bins=15, norm="l1")
    assert calibration.ece(probs, labels) == pytest.approx(0.4666766822338104, abs=1e-6)
    # scikit-learn 1.7+ brier_score_loss(labels, probs, labels=[0, 1, 2, 3]); 1.5 and 1.6 take
    # two classes only
    expected = 1.1002298355082536
    assert calibration.brier(probs, labels) == pytest.approx(expected)
    found = multiclass_scores(probs, labels, ["ece", "brier"])
    assert found == pytest.approx({"ece": calibration.ece(probs, labels), "brier": expected})
    # bins (lo, hi]: 0.6 (right) is in (8/15, 9/15] and 0.62 (wrong) in the next bin; in one
    # bin, as torchmetrics puts them, the ECE would be |0.5 - 0.61| = 0.11
    edge = np.array([[0.6, 0.4], [0.62, 0.38]])
    assert calibration.ece(edge, np.array([0, 1])) == pytest.approx((0.4 + 0.62) / 2)
    assert calibration.ece(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([0, 1])) == 0.0
    with pytest.raises(ValueError, match="not probabilities"):
        multiclass_scores(np.array([[2.0, -1.0], [0.5, 0.1]]), np.array([0, 1]), ["ece"])
    # a sample without a prediction is wrong with full confidence: the worst Brier score
    found_ = score_multiclass([[1.0, 0.0], None], [0, 0], k=2, metrics=["brier"], primary="brier",
                              resamples=0)  # fmt: skip
    assert found_.get("brier") == pytest.approx(1.0) and found_.failures == 1
    spec = Protocol.parse(protocol(["accuracy", "ece", "brier"], {"classes": CLASSES}))
    assert spec.core_metrics == ["accuracy", "ece", "brier"]
    with pytest.raises(ProtocolError, match="need the `multiclass` section"):
        Protocol.parse(protocol(["ece"]))


@register_node("multiclassprotocoltest.Tones@1")
class Tones(Node):
    """One probability per class: the softmax of the mean of each colour channel."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"probs": Tensor("B", 3, semantic="cls.probs")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        means = inputs["images"].float().mean(dim=(2, 3)) / 25.5
        return {"probs": means.softmax(dim=1)}


def read_colours(root: Path, files: list[str]) -> dict[str, dict[str, Any]]:
    table = json.loads((root / "labels.json").read_text(encoding="utf-8"))
    return {rel: {"colour": table[Path(rel).name]} for rel in files}


register_labels("multiclassprotocoltest.labels", read_colours)

# file, colour, class (red 0, green 1, blue 2); e.png is blue but looks red
IMAGES = [
    ("a.png", (200, 10, 90), 0), ("b.png", (10, 200, 10), 1), ("c.png", (20, 30, 220), 2),
    ("d.png", (90, 180, 40), 1), ("e.png", (190, 30, 120), 2),
]  # fmt: skip


def test_a_multiclass_protocol_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("datasets")
    image = pytest.importorskip("PIL.Image")
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "data" / "Colours"
    (copy / "test").mkdir(parents=True)
    for name, colour, _ in IMAGES:
        image.new("RGB", (8, 8), color=colour).save(copy / "test" / name)
    labels = {name: label for name, _, label in IMAGES}
    (copy / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    rels = [f"test/{name}" for name, *_ in IMAGES]
    card = DatasetCard.parse(
        {
            "name": "lab/Colours",
            "version": "v1",
            "title": "Colours",
            "tasks": ["toy/colours"],
            "license": {
                "name": "unknown",
                "redistribution": "unstated",
                "commercial": "unstated",
                "checked": "2026-12-17",
            },
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{path}", "media": {"image": "image", "depth": "image"}},
            "layers": {"colour": {"type": "cls.label", "scheme": "3 colours"}},
            "splits": {"test": {"size": len(rels)}},
            "variants": {
                "folder": {
                    "format": "image-folder",
                    "labels": "multiclassprotocoltest.labels",
                    "columns": {"image": "path", "colour": "colour"},
                    "without": ["depth"],  # #907: a copy with a part of the dataset
                    "splits": {"test": rels},
                    "files": {rel: sha256_file(copy / rel) for rel in rels},
                }
            },
        }
    )
    catalog = tmp_path / "catalog"
    card.save(catalog / "Colours")
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    core = tmp_path / "core"
    core.mkdir()
    (core / "catalog.yaml").write_text("schema: catalog/1\n", encoding="utf-8")
    card.save(core / "datasets" / "Colours")  # a rescored run reads the cluster of the card
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + core.as_posix())
    model = GraphModel(
        {
            "schema": "graph/1",
            "task": "toy/colours",
            "inputs": {"images": "image"},
            "nodes": {
                "m": {"type": "multiclassprotocoltest.Tones@1", "inputs": {"images": "images"}}
            },
            "outputs": {"cls:probs": "m:probs"},
        }
    )
    metrics = ["accuracy", "balanced_accuracy", "f1_macro", "auroc"]
    spec = Protocol.parse(protocol(metrics, {"classes": CLASSES}))
    run = evaluate(model, spec, device="cpu", store=RunStore(tmp_path / "runs"), catalogs=[catalog])
    scores = run.metrics["datasets"]["test"]
    assert scores["n"] == 5 and scores["failures"] == 0
    assert scores["accuracy"] == pytest.approx(0.8)  # e.png is taken for red
    assert scores["balanced_accuracy"] == pytest.approx((1 + 1 + 0.5) / 3)
    assert len(scores["accuracy_interval"]) == 2
    assert run.metrics["averages"]["all"]["accuracy"] == pytest.approx(0.8)
    lines = (run.path / "predictions" / "test.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    assert isinstance(first["label"], int) and len(first["prediction"]) == 3
    depth = Protocol.parse(
        protocol(metrics, {"classes": CLASSES}) | {"inputs": {"images": "depth"}}
    )
    with pytest.raises(DataNotFoundError, match=r"'folder' is without \['depth'\]"):
        evaluate(model, depth, device="cpu", store=RunStore(tmp_path / "no"), catalogs=[catalog])
    from tysirai.eval.latency import benchmark_latency  # #699: a classification protocol

    timed = benchmark_latency(
        model, spec, n=4, warmup=1, repeats=1, batch_size=2, device="cpu", catalogs=[catalog]
    )
    assert timed["dataset"] == "test" and timed["batch_size"] == 2 and timed["failures"] == 0
    assert timed["ms_per_image_median"] > 0 and timed["images_per_second"] > 0
    assert "word_accuracy" not in timed and "ms_per_crop_mean" not in timed
    # #696: the calibration of the stored predictions, without running the model again
    import yaml

    from tysirai import service
    from tysirai.eval.metrics import calibration

    (core / "protocols" / "toy").mkdir(parents=True)
    text = yaml.safe_dump(protocol(metrics, {"classes": CLASSES}))
    (core / "protocols" / "toy" / "colours-v1.yaml").write_text(text, encoding="utf-8")
    monkeypatch.setenv("TYSIRAI_RUNS", str(tmp_path / "runs"))
    again = service.runs_score(run.id, ["ece", "brier"])["datasets"]["test"]
    rows = [json.loads(line) for line in lines]
    probs, truth = np.array([r["prediction"] for r in rows]), np.array([r["label"] for r in rows])
    assert again["ece"] == pytest.approx(calibration.ece(probs, truth))
    assert again["brier"] == pytest.approx(calibration.brier(probs, truth))
    assert len(again["ece_interval"]) == 2 and "accuracy" not in again
    with pytest.raises(service.UsageError, match="not single-label metrics"):
        service.runs_score(run.id, ["mae"])
    with pytest.raises(service.UsageError, match="no run"):
        service.runs_score("0" * 16, ["ece"])
    # #705: the predictions of the run, scored again from a file, give its metrics
    from tysirai.eval.from_file import FileScoringError, score_file

    exported = tmp_path / "predictions.jsonl"
    exported.write_text(
        "".join(json.dumps({"sample_id": r["sample_id"], "prediction": r["prediction"]}) + "\n"
                for r in rows), encoding="utf-8",
    )  # fmt: skip
    files_store = RunStore(tmp_path / "file-runs")
    from_file = score_file(exported, spec, name="Paper X", store=files_store, catalogs=[catalog])
    assert from_file.metrics["datasets"] == run.metrics["datasets"]  # the same records
    assert from_file.record["scored_from_file"]["datasets"]["test"] == {"samples": 5, "missing": 0}
    assert from_file.record["model"] == {"name": "Paper X"} and from_file.id != run.id
    again_file = score_file(exported, spec, name="Paper X", store=files_store, catalogs=[catalog])
    assert again_file.id == from_file.id and again_file.reused
    unnamed = score_file(exported, spec, store=files_store, catalogs=[catalog])
    assert unnamed.id != from_file.id and unnamed.record["model"] == {"name": None}
    # a null prediction is a missing answer too
    nulled = tmp_path / "nulled.jsonl"
    nulled.write_text(json.dumps({"sample_id": rows[0]["sample_id"], "prediction": None}) + "\n"
                      + "".join(exported.read_text(encoding="utf-8").splitlines(True)[1:]),
                      encoding="utf-8")  # fmt: skip
    missing = score_file(nulled, spec, store=files_store, catalogs=[catalog])
    assert missing.record["scored_from_file"]["datasets"]["test"] == {"samples": 5, "missing": 1}
    # two lines left out: missing answers, scored as wrong
    short = tmp_path / "short.jsonl"
    short.write_text("".join(exported.read_text(encoding="utf-8").splitlines(True)[2:]),
                     encoding="utf-8")  # fmt: skip
    partial = score_file(short, spec, store=files_store, catalogs=[catalog])
    scored = partial.metrics["datasets"]["test"]
    assert scored["failures"] == 2 and scored["accuracy"] == pytest.approx(
        sum(r["label"] == int(np.argmax(r["prediction"])) for r in rows[2:]) / 5
    )
    bad = tmp_path / "bad.jsonl"
    lines_ = exported.read_text(encoding="utf-8").splitlines(True)
    unknown = json.dumps({"sample_id": "test/nope.png", "prediction": [1, 0, 0]}) + "\n"
    bad.write_text("".join([lines_[0], *lines_, unknown]), encoding="utf-8")
    with pytest.raises(FileScoringError, match="1 repeated and 1 unknown sample ids"):
        score_file(bad, spec, store=files_store, catalogs=[catalog])
    bad.write_text('{"sample_id": "x"}\nnot json\n', encoding="utf-8")
    with pytest.raises(FileScoringError, match=r"line 1: .*line 2: not JSON"):
        score_file(bad, spec, store=files_store, catalogs=[catalog])
    bad.write_text('{"dataset": [], "sample_id": "x", "prediction": null}\n'
                   '{"sample_id": "x", "prediction": "cat"}\n', encoding="utf-8")  # fmt: skip
    with pytest.raises(FileScoringError, match=r"dataset must be a text; line 2: prediction must"):
        score_file(bad, spec, store=files_store, catalogs=[catalog])
    bad.write_text("".join(json.dumps({"sample_id": r["sample_id"], "prediction": [0.1, 0.2, 0.3]})
                           + "\n" for r in rows), encoding="utf-8")  # fmt: skip
    with pytest.raises(ValueError, match="not probabilities"):
        score_file(bad, spec, store=files_store, catalogs=[catalog])
    bad.write_text("not json\n" * 30, encoding="utf-8")
    with pytest.raises(FileScoringError) as many:
        score_file(bad, spec, store=files_store, catalogs=[catalog])
    assert len(many.value.errors) == 21 and many.value.errors[-1] == "stopped after 20 problems"
    bad.write_text("", encoding="utf-8")
    with pytest.raises(FileScoringError, match="test: the file has no line for this dataset"):
        score_file(bad, spec, store=files_store, catalogs=[catalog])
    from tysirai.runs.leaderboard import build as board_build

    chosen, why = board_build._choose(
        "Paper X",
        SimpleNamespace(files={}),
        [from_file],
        spec.ref,
        "x",  # type: ignore[arg-type]
    )
    assert chosen is None and "scored from a prediction file" in str(why)

    # the board: the metric is computed again on sample resamples
    from tysirai.models.cards import ModelCard
    from tysirai.runs.leaderboard import BoardError, BoardSpec, PublishedModel, build_board

    files = {"config.json": "a" * 64}
    card_of_model = ModelCard.parse(
        {
            "name": "lab/tones",
            "version": "v1",
            "kind": "hosted",
            "task": "toy/colours",
            "interface": {"inputs": {"images": "image"}},
            "lineage": {"paper": "[CITATION NEEDED]", "original_code": "https://example.org"},
            "licenses": {"code": "MIT", "weights": "MIT", "training_data": "unknown"},
        }
    )
    model.loaded_from = "lab/tones@v1"
    model.provenance = {"name": "lab/tones@v1", "host": "fs", "revision": "r1", "files": files}
    store = RunStore(tmp_path / "board-runs")
    evaluate(model, spec, device="cpu", store=store, catalogs=[catalog])
    for metric, want in (("balanced_accuracy", 2.5 / 3), ("accuracy", 0.8)):
        board = BoardSpec.parse(
            {
                "name": "toy-colours",
                "title": "Toy colours",
                "protocol": "toy/colours@v1",
                "primary": {"metric": metric},
                "models": ["lab/tones@v1"],
                "statistics": {"resamples": 200},
            }
        )
        out = tmp_path / f"board-{metric}"
        report = build_board(
            board,
            [store],
            out,
            models=lambda name: PublishedModel(card_of_model, dict(files), "r1"),
            protocol=spec,
            cards=lambda ref: card,
        )
        (row,) = report.rows
        assert row["primary"] == pytest.approx(want) and row["rank_group"] == 1
        low, high = row["ci"]
        assert 0.0 <= low <= row["primary"] <= high <= 1.0
        built = json.loads((out / "board.json").read_text(encoding="utf-8"))
        assert "metric computed again" in built["statistics"]["method"]
        assert ("exact binomial" in built["statistics"]["method"]) == (metric == "accuracy")
        views = json.loads((out / "samples.json").read_text(encoding="utf-8"))
        test = views["datasets"]["test"]
        assert test["right"] == [1, 4] and views["errors"] == {
            "lab/tones@v1": {"no_answer": 0, "wrong": 1}
        }
        (hard,) = test["hardest"]  # e.png, blue taken for red: one wrong class of three
        assert hard["predictions"] == {"lab/tones@v1": CLASSES[0]}
        assert test["confusion"]["lab/tones@v1"][2] == [1, 0, 1, 0]
    board = board.model_copy(
        update={"primary": board.primary.model_copy(update={"metric": "f1_macro"})}
    )
    with pytest.raises(BoardError, match="ranks by accuracy"):
        build_board(
            board,
            [store],
            tmp_path / "board-f1",
            models=lambda name: PublishedModel(card_of_model, dict(files), "r1"),
            protocol=spec,
            cards=lambda ref: card,
        )


@pytest.mark.parametrize("k", [2, 3])
def test_resampled_multiclass_weights_count_samples_and_fill_failures(k: int) -> None:
    from tysirai.runs.leaderboard import build

    rng = np.random.default_rng(2)
    n = 40
    labels = rng.integers(0, k, n)
    probs = rng.dirichlet(np.ones(k), n)
    probs[np.arange(n), labels] += 0.5  # better than chance
    probs /= probs.sum(axis=1, keepdims=True)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=5).astype(float)
    scored = np.ones(n)
    scored[3] = 0  # a sample without a prediction
    for metric in ("accuracy", "balanced_accuracy", "auroc", "quadratic_kappa"):
        filled = fill_missing(probs, labels, scored.astype(bool), metric)  # as the build does
        found = build._resampled_multiclass((filled, labels, scored, metric), counts)
        for value, w in zip(found, counts, strict=True):
            drawn = np.repeat(np.arange(n), w.astype(int))  # the resample, sample by sample
            want = _metric(metric, filled[drawn], labels[drawn])
            assert value == pytest.approx(want)
    wrong = fill_missing(probs, labels, scored.astype(bool), "accuracy")
    assert wrong[3].argmax() == (labels[3] + 1) % k  # a wrong class
    worst = fill_missing(probs, labels, scored.astype(bool), "auroc")[3]
    assert worst.tolist() == [-1.0 if c == labels[3] else 2.0 for c in range(k)]


def test_a_missing_answer_scores_as_the_worst_one() -> None:
    """#839: a model must not gain by not answering."""

    def score(given: list[Any], labels: Any, metric: str, k: int) -> float:
        found = score_multiclass(given, labels, k=k, metrics=[metric], primary=metric, resamples=0)
        return float(found.get(metric) or 0.0)

    grades = np.repeat(range(5), [34, 5, 32, 19, 13])  # the test set of IDRiD
    onehot = np.eye(5)
    nothing = score([None] * 103, grades, "quadratic_kappa", 5)
    assert nothing < 0 == score([onehot[0].tolist()] * 103, grades, "quadratic_kappa", 5)
    filled = fill_missing(onehot, np.arange(5), np.zeros(5, bool), "quadratic_kappa")
    assert filled.argmax(axis=1).tolist() == [4, 4, 4, 0, 0]
    assert score([None] * 6, [0, 1, 2] * 2, "auroc", 3) == 0.0
    rng = np.random.default_rng(0)
    for k in (2, 3):
        for _ in range(50):
            labels = rng.permutation(np.arange(30) % k)
            given: list[Any] = rng.dirichlet(np.ones(k), 30).tolist()
            before = score(given, labels, "auroc", k)
            given[int(rng.integers(30))] = None
            assert score(given, labels, "auroc", k) <= before + 1e-12


def test_single_label_runs_must_have_read_the_same_data() -> None:
    from types import SimpleNamespace

    from tysirai.runs.leaderboard import build

    spec = Protocol.parse(protocol(["accuracy"], {"classes": CLASSES}))

    def run(rid: str, variant: str) -> Any:
        record = {"identity": {"data": [{"name": "test", "variant": variant, "files": []}]}}
        return SimpleNamespace(id=rid, record=record)

    parts: Any = [SimpleNamespace(ref="p", protocol=spec)]
    same: Any = [("a", None, {"p": run("r1", "v")}), ("b", None, {"p": run("r2", "v")})]
    assert build._different_data(same, parts) == []
    other: Any = [same[0], ("b", None, {"p": run("r2", "w")})]
    (problem,) = build._different_data(other, parts)
    assert problem.startswith("b: run r2 read other data than run r1 of a")


def test_a_single_label_board_refuses_labels_outside_the_classes() -> None:
    from types import SimpleNamespace

    from tysirai.runs.leaderboard import BoardError, build

    spec = Protocol.parse(protocol(["auroc"], {"classes": CLASSES}))
    records = [
        {"sample_id": "a", "prediction": [0.5, 0.25, 0.25], "label": 0},
        {"sample_id": "b", "prediction": None, "label": 3},  # unscored, still checked
    ]
    run: Any = SimpleNamespace(id="r", predictions=lambda name: records)
    with pytest.raises(BoardError, match="outside 0 to 2"):
        build._multiclass_scores("m", run, spec, ["test"], "auroc", 0.5)


@pytest.mark.parametrize("metric", ["accuracy", "balanced_accuracy", "auroc", "quadratic_kappa"])
def test_the_board_scores_a_missing_prediction_as_the_scorer(metric: str) -> None:
    from types import SimpleNamespace

    from tysirai.runs.leaderboard import build

    rng = np.random.default_rng(3)
    labels = [int(v) for v in rng.integers(0, 3, 30)]
    probs: list[list[float] | None] = [list(p) for p in rng.dirichlet(np.ones(3), 30)]
    probs[4] = probs[11] = None  # two samples without a prediction
    want = score_multiclass(probs, labels, k=3, metrics=[metric], primary=metric, resamples=0)
    records = [
        {"sample_id": f"s{i:02d}", "prediction": p, "label": y}
        for i, (p, y) in enumerate(zip(probs, labels, strict=True))
    ]
    run = SimpleNamespace(id="r", predictions=lambda dataset: records)
    protocol = SimpleNamespace(multiclass=SimpleNamespace(classes=["a", "b", "c"]))
    primary = want.values[metric]
    assert primary is not None
    build._multiclass_scores("lab/a@v1", run, protocol, ["d"], metric, primary)  # type: ignore[arg-type]


@pytest.mark.parametrize("metric", ["auroc", "quadratic_kappa"])
def test_run_and_board_agree_with_missing_answers(metric: str) -> None:
    from types import SimpleNamespace

    from tysirai.runs.leaderboard import build

    rng = np.random.default_rng(3)
    labels = [i % 3 for i in range(30)]
    given: list[Any] = rng.dirichlet(np.ones(3), 30).tolist()
    given[4] = given[11] = None
    found = score_multiclass(given, labels, k=3, metrics=[metric], primary=metric, resamples=0)
    rows = [
        {"sample_id": f"{i:02}", "prediction": p, "label": y}
        for i, (p, y) in enumerate(zip(given, labels, strict=True))
    ]
    run = SimpleNamespace(id="r", predictions=lambda name: rows)
    protocol = SimpleNamespace(multiclass=SimpleNamespace(classes=["a", "b", "c"]))
    # it raises when its value is not the one of the run
    build._multiclass_scores("m", run, protocol, ["d"], metric, found.get(metric))  # type: ignore[arg-type]
