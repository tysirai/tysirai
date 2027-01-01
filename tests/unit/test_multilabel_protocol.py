"""Multi-label protocols (#318): the `multilabel` section, the scores of one dataset with the
interval of `auroc_mean`, and a run end to end."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, Text
from tysirai.data.loaders import register_labels
from tysirai.eval.evaluator import evaluate
from tysirai.eval.metrics.multilabel import class_aurocs, fill_missing, score_multilabel
from tysirai.eval.protocol import Protocol, ProtocolError
from tysirai.hosts.integrity import sha256_file
from tysirai.runs.store import RunStore

pytest.importorskip("sklearn")

CLASSES = ["Red", "Green", "Pleural_Thickening"]


def protocol(metrics: list[str], multilabel: dict[str, Any] | None = None) -> dict[str, Any]:
    data: dict[str, Any] = {
        "protocol": "protocol/2",
        "name": "toy/findings",
        "version": "v1",
        "title": "Toy findings",
        "task": "toy/findings",
        "inputs": {"images": "image"},
        "target": "findings",
        "prediction": "multilabel:probs",
        "preprocessing": "none",
        "metrics": metrics,
        "primary": metrics[0],
        "groups": {"all": {"title": "All"}},
        "datasets": [
            {"name": "test", "dataset": "lab/Findings@v1", "split": "test", "group": "all"}
        ],
    }
    if multilabel is not None:
        data["multilabel"] = multilabel
    return data


def test_the_protocol_section() -> None:
    section = {"classes": CLASSES}
    parsed = Protocol.parse(protocol(["auroc_mean", "auroc_pleural_thickening"], section))
    assert parsed.is_multilabel and not parsed.is_binary and not parsed.is_segmentation
    with pytest.raises(ProtocolError, match="need the `multilabel` section"):
        Protocol.parse(protocol(["auroc_mean"]))
    with pytest.raises(ProtocolError, match="name no class"):
        Protocol.parse(protocol(["auroc_mean", "auroc_blue"], section))
    with pytest.raises(ProtocolError, match="not mixed"):
        Protocol.parse(protocol(["auroc_mean", "mae"], section))
    with pytest.raises(ProtocolError, match="only for the multi-label metrics"):
        Protocol.parse(protocol(["mae"], section))
    with pytest.raises(ProtocolError, match="give one metric name"):
        Protocol.parse(protocol(["auroc_mean"], {"classes": ["A b", "a_B"]}))
    with pytest.raises(ProtocolError, match="give one metric name"):
        Protocol.parse(protocol(["auroc_mean"], {"classes": ["Mean Interval", "Other"]}))


def test_calibration_per_class_skips_failures_and_unscored_labels() -> None:
    from sklearn.metrics import brier_score_loss

    from tysirai.eval.metrics.calibration import binary_ece

    section = {"classes": CLASSES}
    names = ["ece_mean", "brier_mean", "ece_red", "brier_pleural_thickening"]
    assert Protocol.parse(protocol(["auroc_mean", *names], section)).core_metrics[1:] == names
    with pytest.raises(ProtocolError, match="name no class"):
        Protocol.parse(protocol(["auroc_mean", "ece_blue"], section))
    predictions: list[list[float] | None] = [
        [0.9, 0.2, 0.7], [0.1, 0.8, 0.4], None, [0.6, 0.3, 0.2], [0.3, 0.6, 0.9],
    ]  # fmt: skip
    labels = [[1, 0, 1], [0, 1, None], [1, 1, 1], [1, 0, -1], [0, 1, 1]]
    found = score_multilabel(
        predictions, labels, names=CLASSES, resamples=0,
        metrics=["auroc_mean", "ece_red", "brier_pleural_thickening", "ece_mean", "brier_mean"],
    )  # fmt: skip
    # the failure (row 3) is left out; Pleural_Thickening scores the rows 1 and 5 only
    red = np.array([0.9, 0.1, 0.6, 0.3]), np.array([1, 0, 1, 0])
    assert found.get("ece_red") == pytest.approx(binary_ece(*red))
    pt = brier_score_loss([1, 1], [0.7, 0.9])
    assert found.get("brier_pleural_thickening") == pytest.approx(pt)
    briers = [
        brier_score_loss(*red[::-1]),
        brier_score_loss([0, 1, 0, 1], [0.2, 0.8, 0.3, 0.6]),
        pt,
    ]
    assert found.get("brier_mean") == pytest.approx(np.mean(briers))
    assert 0 <= found.get("ece_mean") <= 1  # type: ignore[operator]
    with pytest.raises(ValueError, match="not probabilities"):
        score_multilabel(
            [[2.0, -1.0, 0.5]], [[1, 0, 1]], names=CLASSES, metrics=["ece_mean"], resamples=0
        )
    # without a calibration metric, logits are still scored by their ranks
    score_multilabel([[2.0, -1.0, 0.5]], [[1, 0, 1]], names=CLASSES, metrics=["auroc_mean"])


def test_scores_skip_failures_and_unscored_labels() -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, (40, 3)).astype(float)
    scores = labels + rng.normal(0, 0.8, (40, 3))
    given: list[list[Any]] = labels.tolist()
    given[0][1], given[1][2] = None, -1  # missing and uncertain: not scored
    predictions: list[list[float] | None] = scores.tolist()
    predictions[2] = None  # a failure
    found = score_multilabel(
        predictions, given, names=CLASSES, metrics=["auroc_mean", "auroc_red"], resamples=200
    )
    kept = [i for i in range(40) if i != 2]
    truth = np.array([[np.nan if v is None else v for v in row] for row in given])
    filled = scores.copy()
    low, high = scores[kept].min() - 1, scores[kept].max() + 1  # the worst for its labels (#839)
    filled[2] = np.where(truth[2] == 1, low, high)
    want = class_aurocs(filled, truth)
    assert (found.n, found.total, found.failures) == (39, 40, 1)
    assert found.get("auroc_mean") == pytest.approx(want.mean())
    assert found.get("auroc_red") == pytest.approx(want[0])
    assert found.interval is not None and found.interval[0] < want.mean() < found.interval[1]
    assert set(found.as_dict()) == {"n", "total", "failures", "auroc_mean", "auroc_red",
                                    "auroc_mean_interval"}  # fmt: skip
    nothing = score_multilabel([None], [[1, 0, 1]], names=CLASSES, metrics=["auroc_mean"])
    assert nothing.n == 0 and nothing.get("auroc_mean") is None
    nan = score_multilabel(
        [[float("nan"), 0.3, 0.1]], [[1, 0, 1]], names=CLASSES, metrics=["auroc_mean"]
    )
    assert (nan.n, nan.failures) == (0, 1)


def test_a_missing_answer_never_raises_an_auroc() -> None:
    rng = np.random.default_rng(0)
    metrics = ["auroc_mean", "auroc_red"]
    for _ in range(50):
        labels = rng.integers(0, 2, (30, 3)).astype(float)
        labels[0, 1] = np.nan
        given: list[Any] = rng.normal(0, 1, (30, 3)).tolist()
        before = score_multilabel(given, labels, names=CLASSES, metrics=metrics, resamples=0)
        given[int(rng.integers(30))] = None
        after = score_multilabel(given, labels, names=CLASSES, metrics=metrics, resamples=0)
        for m in metrics:
            assert (after.get(m) or 0) <= (before.get(m) or 0) + 1e-12


@register_node("multilabelprotocoltest.Tones@1")
class Tones(Node):
    """One score per class: the mean of each colour channel."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"probs": Tensor("B", 3, semantic="multilabel.probs")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        means = inputs["images"].float().mean(dim=(2, 3)) / 255
        return {"probs": means}


@register_node("multilabelprotocoltest.AskedTones@1")
class AskedTones(Tones):
    """The same scores, with the mass and the first token of the answers, as
    `vlm.YesNoScore@2`: a red image answers, the others start with "The"."""

    outputs: ClassVar[dict[str, Port]] = {
        **Tones.outputs,
        "mass": Tensor("B", 3, semantic="answer.mass"),
        "first": Text("B", 3, semantic="answer.first"),
    }

    def forward(self, **inputs: Any) -> dict[str, Any]:
        probs = super().forward(**inputs)["probs"]
        mass = torch.where(probs[:, :1] > 0.5, 0.75, 0.125).expand(-1, 3)
        first = [["Yes" if m > 0.5 else "The" for m in row] for row in mass.tolist()]
        return {"probs": probs, "mass": mass, "first": first}


def read_findings(root: Path, files: list[str]) -> dict[str, dict[str, Any]]:
    table = json.loads((root / "labels.json").read_text(encoding="utf-8"))
    return {rel: {"findings": table[Path(rel).name]} for rel in files}


register_labels("multilabelprotocoltest.labels", read_findings)

# file, colour, findings (Red, Green, Pleural_Thickening)
IMAGES = [
    ("a.png", (200, 10, 90), [1, 0, None]), ("b.png", (10, 200, 10), [0, 1, 0]),
    ("c.png", (180, 190, 200), [1, 1, 1]), ("d.png", (20, 30, 40), [0, 0, 0]),
    ("e.png", (90, 90, 150), [0, -1, 1]),
]  # fmt: skip


def test_a_multilabel_protocol_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("datasets")
    image = pytest.importorskip("PIL.Image")
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "data" / "Findings"
    (copy / "test").mkdir(parents=True)
    for name, colour, _ in IMAGES:
        image.new("RGB", (8, 8), color=colour).save(copy / "test" / name)
    labels = {name: findings for name, _, findings in IMAGES}
    (copy / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    rels = [f"test/{name}" for name, *_ in IMAGES]
    card = DatasetCard.parse(
        {
            "name": "lab/Findings",
            "version": "v1",
            "title": "Findings",
            "tasks": ["toy/findings"],
            "license": {
                "name": "unknown",
                "redistribution": "unstated",
                "commercial": "unstated",
                "checked": "2026-12-14",
            },
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{path}", "media": {"image": "image"}},
            "layers": {"findings": {"type": "multilabel.labels", "scheme": "3 findings"}},
            "splits": {"test": {"size": len(rels)}},
            "variants": {
                "folder": {
                    "format": "image-folder",
                    "labels": "multilabelprotocoltest.labels",
                    "columns": {"image": "path", "findings": "findings"},
                    "splits": {"test": rels},
                    "files": {rel: sha256_file(copy / rel) for rel in rels},
                }
            },
        }
    )
    catalog = tmp_path / "catalog"
    card.save(catalog / "Findings")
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
            "task": "toy/findings",
            "inputs": {"images": "image"},
            "nodes": {
                "m": {"type": "multilabelprotocoltest.Tones@1", "inputs": {"images": "images"}}
            },
            "outputs": {"multilabel:probs": "m:probs"},
        }
    )
    spec = Protocol.parse(protocol(["auroc_mean", "auroc_green"], {"classes": CLASSES}))
    run = evaluate(model, spec, device="cpu", store=RunStore(tmp_path / "runs"), catalogs=[catalog])
    scores = run.metrics["datasets"]["test"]
    scores_in = np.array([[c / 255 for c in colour] for _, colour, _ in IMAGES])
    truth = np.array([[np.nan if v is None else v for v in f] for *_, f in IMAGES], dtype=float)
    want = class_aurocs(scores_in, truth)
    assert scores["n"] == 5 and scores["failures"] == 0
    assert scores["auroc_mean"] == pytest.approx(np.nanmean(want))
    assert scores["auroc_green"] == pytest.approx(want[1])
    assert "auroc_mean_interval" not in scores  # the same value in every resample: no interval
    assert run.metrics["averages"]["all"]["auroc_mean"] == pytest.approx(np.nanmean(want))
    lines = (run.path / "predictions" / "test.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(lines[0])
    assert first["label"] == [1, 0, None] and len(first["prediction"]) == 3

    # the board: AUROC is computed again on image resamples, as AP on the detection boards
    from tysirai.models.cards import ModelCard
    from tysirai.runs.leaderboard import BoardSpec, PublishedModel, build_board

    files = {"config.json": "a" * 64}
    card_of_model = ModelCard.parse(
        {
            "name": "lab/tones",
            "version": "v1",
            "kind": "hosted",
            "task": "toy/findings",
            "interface": {"inputs": {"images": "image"}},
            "lineage": {
                "paper": "[CITATION NEEDED]",
                "original_code": "https://example.org",
                "training_data": [{"dataset": "lab/Findings"}],  # no part: may hold test images
            },
            "licenses": {"code": "MIT", "weights": "MIT", "training_data": "unknown"},
        }
    )
    model.loaded_from = "lab/tones@v1"
    model.provenance = {"name": "lab/tones@v1", "host": "fs", "revision": "r1", "files": files}
    store = RunStore(tmp_path / "board-runs")
    evaluate(model, spec, device="cpu", store=store, catalogs=[catalog])
    board = BoardSpec.parse(
        {
            "name": "toy-findings",
            "title": "Toy findings",
            "protocol": "toy/findings@v1",
            "primary": {"metric": "auroc_mean"},
            "models": ["lab/tones@v1"],
            "statistics": {"resamples": 200},
        }
    )
    out = tmp_path / "board"
    report = build_board(
        board,
        [store],
        out,
        models=lambda name: PublishedModel(card_of_model, dict(files), "r1"),
        protocol=spec,
        cards=lambda ref: card,
    )
    (row,) = report.rows
    assert row["primary"] == pytest.approx(np.nanmean(want))
    assert row["ci"] is None  # as in the run: the same value in every resample
    built = json.loads((out / "board.json").read_text(encoding="utf-8"))
    assert "AUROC computed again" in built["statistics"]["method"]
    assert row["training"] == ["lab/Findings"] and row["test_overlap"] is True
    # shown without a rank, also when no row of the board is left to rank
    assert (row["ranked"], row["rank"], row["rank_group"]) == (False, None, None)
    assert "answer_mass" not in run.metrics and "answer_mass" not in row  # not a VLM

    # #953: what the counted answers hold is recorded, in one piece and in shards; no score changes
    asking = GraphModel(
        {
            "schema": "graph/1",
            "task": "toy/findings",
            "inputs": {"images": "image"},
            "nodes": {
                "m": {"type": "multilabelprotocoltest.AskedTones@1", "inputs": {"images": "images"}}
            },
            "outputs": {
                "multilabel:probs": "m:probs", "answer:mass": "m:mass", "answer:first": "m:first"
            },
        }
    )  # fmt: skip
    asking.loaded_from, asking.provenance = model.loaded_from, model.provenance
    seen: list[str] = []
    masses = RunStore(tmp_path / "mass-runs")
    told = evaluate(
        asking, spec, device="cpu", store=masses, catalogs=[catalog], progress=seen.append
    )
    held = told.metrics["answer_mass"]["test"]
    assert held == {"median": 0.125, "below_half": 0.6, "first": {"The": 0.6, "Yes": 0.4}}
    assert told.metrics["datasets"] == run.metrics["datasets"]
    records = list(told.predictions("test"))
    assert records[0]["mass"] == [0.75] * 3 and records[1]["first"] == ["The"] * 3
    assert sum("hold a median of 0.12 of the probability" in line for line in seen) == 1
    for shard in ((1, 2), (2, 2)):
        parts_of = evaluate(
            asking, spec, device="cpu", store=RunStore(tmp_path / "mass-shards"),
            catalogs=[catalog], shard=shard,
        )  # fmt: skip
    assert parts_of is not None and parts_of.metrics == told.metrics
    # the board row of a VLM has it, or says that the run did not record it
    vlm = card_of_model.model_copy(update={"model_type": "vlm"})
    for runs, want_mass in ((masses, held), (store, None)):
        (asked,) = build_board(
            board,
            [runs],
            tmp_path / f"board-{want_mass is None}",
            models=lambda name: PublishedModel(vlm, dict(files), "r1"),
            protocol=spec,
            cards=lambda ref: card,
        ).rows
        assert asked["answer_mass"] == {"test": want_mass}
        assert asked["primary"] == row["primary"]
    from types import SimpleNamespace

    from tysirai.models.cards import TrainingData
    from tysirai.runs.leaderboard import build

    declared = TrainingData(dataset="lab/Findings", benchmark="toy/official@v1", part="train")
    lineage = card_of_model.lineage.model_copy(update={"training_data": [declared]})
    declaring = card_of_model.model_copy(update={"lineage": lineage})
    parts: Any = [SimpleNamespace(protocol=spec)]
    for on, flagged in (("lab/Findings@v1", False), ("lab/Findings@v2", True)):
        # a part of another version of the dataset is not kept apart from the tested one
        monkeypatch.setattr(
            build, "find_benchmark", lambda ref, of, on=on: SimpleNamespace(dataset=on)
        )
        assert build._training(declaring, parts) == {
            "training": ["lab/Findings"],
            "test_overlap": flagged,
        }
    # a board on two versions: the part declared on v1 does not cover v2
    monkeypatch.setattr(
        build, "find_benchmark", lambda ref, of: SimpleNamespace(dataset="lab/Findings@v1")
    )
    both = SimpleNamespace(datasets=[SimpleNamespace(dataset=f"lab/Findings@v{i}") for i in (1, 2)])
    assert build._training(declaring, [SimpleNamespace(protocol=both)])["test_overlap"] is True

    def missing(ref: str, of: str) -> Any:
        raise build.BenchmarkError(f"benchmark {ref} not found")

    monkeypatch.setattr(build, "find_benchmark", missing)  # not in the catalog: flagged
    assert build._training(declaring, parts)["test_overlap"] is True
    # #472: false only when the evaluator compared the ids, unknown (None) otherwise
    monkeypatch.setattr(
        build, "find_benchmark", lambda ref, of: SimpleNamespace(dataset="lab/Findings@v1")
    )
    unknown = SimpleNamespace(record={"leak_check": {"F": {"status": "unknown", "reasons": ["x"]}}})
    checked = SimpleNamespace(record={"leak_check": {"F": {"status": "checked"}}})
    assert build._training(declaring, parts, [checked])["test_overlap"] is False
    assert build._training(declaring, parts, [unknown])["test_overlap"] is None
    other = TrainingData(dataset="lab/Elsewhere")  # another name: may hold the test images
    lineage = card_of_model.lineage.model_copy(update={"training_data": [declared, other]})
    mixed = card_of_model.model_copy(update={"lineage": lineage})
    assert build._training(mixed, parts)["test_overlap"] is None
    pinned = declared.model_copy(update={"dataset": "lab/Findings@v2"})  # trained on v2
    lineage = card_of_model.lineage.model_copy(update={"training_data": [pinned]})
    other_version = card_of_model.model_copy(update={"lineage": lineage})
    assert build._training(other_version, parts)["test_overlap"] is True  # the part is of v1


def test_resampled_auroc_weights_count_samples_and_fill_failures() -> None:
    from tysirai.runs.leaderboard import build

    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, (30, 3)).astype(float)
    labels[0, 2] = np.nan  # not scored
    scores = labels + rng.normal(0, 1, (30, 3))
    counts = rng.multinomial(30, np.full(30, 1 / 30), size=4).astype(float)
    scored = np.ones(30)
    scored[5] = 0  # a sample without a prediction
    filled = fill_missing(scores, labels, scored.astype(bool))  # as the build does
    low, high = np.nanmin(scores[scored == 1]) - 1, np.nanmax(scores[scored == 1]) + 1
    assert filled[5] == pytest.approx(np.where(labels[5] == 1, low, high))
    big = 2.0**54
    huge = fill_missing(np.array([[-big, big], [0, 0]]), np.eye(2)[::-1], np.array([True, False]))
    assert huge[1, 0] < -big and huge[1, 1] > big  # strictly outside, where 1 is lost
    for column in (None, 1):
        found = build._resampled_auroc((filled, labels, scored, column), counts)
        for value, w in zip(found, counts, strict=True):
            drawn = np.repeat(np.arange(30), w.astype(int))  # the resample, sample by sample
            aurocs = class_aurocs(filled[drawn], labels[drawn])
            want = np.nanmean(aurocs) if column is None else aurocs[column]
            assert value == pytest.approx(want)


def test_a_model_without_one_score_per_class_is_refused() -> None:
    import torch

    from tysirai.eval.evaluator import EvaluationError, _predict_scores

    image = pytest.importorskip("PIL.Image")
    model = GraphModel(
        {
            "schema": "graph/1",
            "task": "toy/findings",
            "inputs": {"images": "image"},
            "nodes": {
                "m": {"type": "multilabelprotocoltest.Tones@1", "inputs": {"images": "images"}}
            },
            "outputs": {"multilabel:probs": "m:probs"},
        }
    )
    spec = Protocol.parse(
        protocol(["auroc_mean"], {"classes": ["a", "b"]})  # the model gives 3 scores
    )
    with pytest.raises(EvaluationError, match="not one score per class"):
        _predict_scores(model, spec, [image.new("RGB", (4, 4))], torch.device("cpu"))


def test_the_board_scores_a_missing_prediction_as_the_scorer() -> None:
    from types import SimpleNamespace

    from tysirai.runs.leaderboard import build

    rng = np.random.default_rng(4)
    labels = rng.integers(0, 2, (30, 2)).tolist()
    scores: list[list[float] | None] = rng.random((30, 2)).tolist()
    scores[2] = scores[17] = None  # two images without a prediction
    want = score_multilabel(scores, labels, names=["a", "b"], metrics=["auroc_mean"], resamples=0)
    records = [
        {"sample_id": f"s{i:02d}", "prediction": p, "label": y}
        for i, (p, y) in enumerate(zip(scores, labels, strict=True))
    ]
    run = SimpleNamespace(id="r", predictions=lambda dataset: records)
    protocol = SimpleNamespace(multilabel=SimpleNamespace(classes=["a", "b"]))
    primary = want.values["auroc_mean"]
    assert primary is not None
    build._multilabel_scores("lab/a@v1", run, protocol, ["d"], "auroc_mean", primary)  # type: ignore[arg-type]


def test_run_and_board_agree_with_missing_answers() -> None:
    from types import SimpleNamespace

    from tysirai.runs.leaderboard import build

    rng = np.random.default_rng(3)
    labels = rng.integers(0, 2, (30, 3)).tolist()
    given: list[Any] = rng.normal(0, 1, (30, 3)).tolist()
    given[4] = given[11] = None
    found = score_multilabel(given, labels, names=CLASSES, metrics=["auroc_mean"], resamples=0)
    rows = [
        {"sample_id": f"{i:02}", "prediction": p, "label": y}
        for i, (p, y) in enumerate(zip(given, labels, strict=True))
    ]
    run = SimpleNamespace(id="r", predictions=lambda name: rows)
    protocol = SimpleNamespace(multilabel=SimpleNamespace(classes=CLASSES))
    # it raises when its value is not the one of the run
    value = found.get("auroc_mean")
    build._multilabel_scores("m", run, protocol, ["d"], "auroc_mean", value)  # type: ignore[arg-type]
