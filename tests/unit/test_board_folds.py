"""A board whose rows are made of one model per protocol: the folds of one dataset (#785)."""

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
from tysirai.eval.protocol import Protocol
from tysirai.hosts.integrity import sha256_file
from tysirai.models.cards import ModelCard
from tysirai.runs.leaderboard import BoardError, BoardSpec, PublishedModel, build_board
from tysirai.runs.store import RunStore

pytest.importorskip("sklearn")
pytest.importorskip("scipy")

REFS = ["toy/fold1@v1", "toy/fold2@v1"]


@register_node("boardfoldstest.Bias@1")
class Bias(Node):
    """Dark or bright, from the mean of the image and a trained threshold."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"probs": Tensor("B", 2, semantic="cls.probs")}

    def __init__(self) -> None:
        super().__init__()
        self.threshold = torch.nn.Parameter(torch.tensor(0.5))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        mean = inputs["images"].float().mean(dim=(1, 2, 3)) / 255
        bright = torch.sigmoid(20 * (mean - self.threshold))
        return {"probs": torch.stack([1 - bright, bright], dim=1).detach()}


def _labels(root: Path, rels: list[str]) -> dict[str, dict[str, Any]]:
    return {rel: {"tone": int(rel.rsplit("_", 1)[1][0])} for rel in rels}


register_labels("boardfoldstest.labels", _labels)


def _protocol(fold: int) -> Protocol:
    return Protocol.parse(
        {
            "protocol": "protocol/2",
            "name": f"toy/fold{fold}",
            "version": "v1",
            "title": f"Fold {fold}",
            "task": "toy/tones",
            "inputs": {"images": "image"},
            "target": "tone",
            "prediction": "cls:probs",
            "preprocessing": "none",
            "metrics": ["balanced_accuracy", "accuracy"],
            "primary": "balanced_accuracy",
            "multiclass": {"classes": ["dark", "bright"]},
            "groups": {"test": {"title": f"Fold {fold}"}},
            "datasets": [
                {"name": "Tones", "dataset": "lab/Tones@v1", "split": f"fold{fold}",
                 "group": "test"}
            ],
        }
    )  # fmt: skip


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    image = pytest.importorskip("PIL.Image")
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "data" / "Tones"
    rels: dict[str, list[str]] = {}
    for fold, grays in {1: (20, 60, 200, 240), 2: (30, 110, 150, 160, 220, 250)}.items():
        rels[f"fold{fold}"] = []
        for i, gray in enumerate(grays):
            rel = f"fold{fold}/p{i}_{int(gray > 127)}.png"
            (copy / rel).parent.mkdir(parents=True, exist_ok=True)
            image.new("RGB", (4, 4), color=(gray,) * 3).save(copy / rel)
            rels[f"fold{fold}"].append(rel)
    card = DatasetCard.parse(
        {
            "name": "lab/Tones",
            "version": "v1",
            "title": "Tones",
            "tasks": ["toy/tones"],
            "license": {"name": "unknown", "redistribution": "unstated",
                        "commercial": "unstated", "checked": "2026-12-27"},
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{path}", "media": {"image": "image"},
                        "cluster": {"unit": "patient", "pattern": "/(p[0-9]+)_"}},
            "layers": {"tone": {"type": "cls.label", "scheme": "dark or bright"}},
            "splits": {k: {"size": len(v)} for k, v in rels.items()},
            "variants": {
                "folder": {
                    "format": "image-folder",
                    "labels": "boardfoldstest.labels",
                    "columns": {"image": "path", "tone": "tone"},
                    "splits": rels,
                    "files": {r: sha256_file(copy / r) for v in rels.values() for r in v},
                }
            },
        }
    )  # fmt: skip
    catalog = tmp_path / "catalog"
    card.save(catalog / "Tones")
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    (tmp_path / "core").mkdir()
    (tmp_path / "core/catalog.yaml").write_text("schema: catalog/1\n", encoding="utf-8")
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + (tmp_path / "core").as_posix())
    store = RunStore(tmp_path / "runs")
    protocols = {f"toy/fold{k}@v1": _protocol(k) for k in (1, 2)}
    published: dict[str, PublishedModel] = {}

    def run(name: str, threshold: float, folds: tuple[int, ...], trained: str | None) -> None:
        """Publish a model and evaluate it on `folds`; `trained` names its training dataset."""
        model = GraphModel(
            {
                "schema": "graph/1",
                "task": "toy/tones",
                "inputs": {"images": "image"},
                "nodes": {"m": {"type": "boardfoldstest.Bias@1", "inputs": {"images": "images"}}},
                "outputs": {"cls:probs": "m:probs"},
            }
        )
        with torch.no_grad():
            next(p for p in model.parameters()).fill_(threshold)
        weights = f"{len(published):064x}"
        files = {"config.json": "a" * 64, "model.safetensors": weights}
        model.loaded_from = name
        model.provenance = {"name": name, "host": "fs", "revision": "r1", "files": files}
        for k in folds:
            evaluate(model, protocols[f"toy/fold{k}@v1"], device="cpu", store=store,
                     catalogs=[catalog])  # fmt: skip
        data = "undisclosed" if trained is None else [{"dataset": trained}]
        described = {
            "name": name.split("@")[0], "version": "v1", "kind": "hosted", "task": "toy/tones",
            "interface": {"inputs": {"images": "image"}},
            "lineage": {"paper": "[CITATION NEEDED]", "original_code": "https://example.org",
                        "training_data": data},
            "licenses": {"code": "MIT", "weights": "MIT", "training_data": "unknown"},
        }  # fmt: skip
        published[name] = PublishedModel(ModelCard.parse(described), files, "r1")

    def build(models: list[Any], out: str = "board", **primary: str) -> Any:
        board = BoardSpec.parse(
            {
                "name": "toy-folds",
                "title": "Toy folds",
                "protocols": [{"ref": r} for r in REFS],
                "primary": {"metric": "balanced_accuracy", "aggregate": "mean_over_protocols",
                            **primary},
                "statistics": {"resamples": 100},
                "models": models,
            }
        )  # fmt: skip
        return build_board(board, [store], tmp_path / out, models=published.__getitem__,
                           protocols=protocols, cards=lambda ref: card)  # fmt: skip

    return {"run": run, "build": build, "published": published, "protocols": protocols,
            "out": tmp_path / "board"}  # fmt: skip


def test_a_row_of_one_model_per_fold(
    setup: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.runs.leaderboard import build as module

    # the smallest folds leave a class out of some resamples: balanced accuracy skips it
    setup["run"]("lab/probe@v1", 0.5, (1,), "lab/Other@v1")
    setup["run"]("lab/probe-fold2@v1", 0.61, (2,), "lab/Other@v1")  # misses one of 4 bright ones
    setup["run"]("lab/zero@v1", 0.9, (1, 2), None)
    row_of_two = {REFS[0]: "lab/probe@v1", REFS[1]: "lab/probe-fold2@v1"}
    report = setup["build"](["lab/zero@v1", row_of_two])
    probe, zero = report.rows
    # fold 1: 1; fold 2: (1 + 3/4) / 2; the mean over the folds
    assert probe["primary"] == pytest.approx((1 + (1 + 3 / 4) / 2) / 2)
    assert (probe["model"], probe["version"]) == ("lab/probe", "v1")
    assert probe["models"] == row_of_two and "models" not in zero
    assert set(probe["datasets"]) == {"Tones-fold1", "Tones-fold2"}
    # the error when every sample is answered: none of 4, then 1 of 6 (#965)
    curves = [probe["datasets"][f"Tones-fold{k}"]["error_at_coverage"] for k in (1, 2)]
    assert [c[-1] for c in curves] == [0, pytest.approx(1 / 6)]
    assert probe["ci"][0] <= probe["primary"] <= probe["ci"][1]
    assert probe["training"] == ["lab/Other@v1"] and probe["test_overlap"] is None
    board = json.loads((setup["out"] / "board.json").read_text(encoding="utf-8"))
    assert board["averaged"] == ["Tones-fold1", "Tones-fold2"]
    assert [d["resample_unit"] for d in board["datasets"]] == ["patient", "patient"]
    assert [p["sha256"] for p in board["protocols"]] == [
        module.canonical_hash(_protocol(k).identity()) for k in (1, 2)
    ]  # the published protocols: only the board shows other names
    saved = setup["out"] / "predictions/lab/probe/v1"
    for k, n in ((1, 4), (2, 6)):
        assert len((saved / f"Tones-fold{k}.jsonl").read_text("utf-8").splitlines()) == n
    views = json.loads((setup["out"] / "samples.json").read_text(encoding="utf-8"))
    assert set(views["datasets"]) == {"Tones-fold1", "Tones-fold2"}


def test_the_overlap_of_a_row_is_that_of_each_model_on_its_own_fold(
    setup: dict[str, Any],
) -> None:
    setup["run"]("lab/probe@v1", 0.5, (1,), "lab/Other@v1")
    setup["run"]("lab/probe-fold2@v1", 0.5, (2,), "lab/Tones@v1")  # no part declared
    (row,) = setup["build"]([{REFS[0]: "lab/probe@v1", REFS[1]: "lab/probe-fold2@v1"}]).rows
    assert row["test_overlap"] is True and row["ranked"] is False
    assert row["training"] == ["lab/Other@v1", "lab/Tones@v1"]


def test_the_models_of_a_row_are_one_graph(setup: dict[str, Any]) -> None:
    setup["run"]("lab/probe@v1", 0.5, (1,), None)
    setup["run"]("lab/probe-fold2@v1", 0.5, (2,), None)
    setup["published"]["lab/probe-fold2@v1"].files["config.json"] = "b" * 64
    with pytest.raises(BoardError, match=r"another config\.json than lab/probe@v1"):
        setup["build"]([{REFS[0]: "lab/probe@v1", REFS[1]: "lab/probe-fold2@v1"}])


def test_protocols_with_other_classes_are_refused(setup: dict[str, Any]) -> None:
    setup["protocols"][REFS[1]].multiclass.classes[:] = ["negative", "positive"]
    with pytest.raises(BoardError, match="different classes"):
        setup["build"](["lab/zero@v1"])


def test_a_protocol_with_pooled_folds_is_refused(setup: dict[str, Any]) -> None:
    one = setup["protocols"][REFS[1]]
    setup["protocols"][REFS[1]] = one.model_copy(update={"folds": "pooled"})
    with pytest.raises(BoardError, match="pooled folds"):
        setup["build"](["lab/zero@v1"])


def test_the_local_runs_of_a_board_with_a_row_of_several_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai import service

    spec = tmp_path / "folds.yaml"
    row = f'{{"{REFS[0]}": "lab/a@v1", "{REFS[1]}": "lab/b@v1"}}'
    refs = ", ".join(f'{{ref: "{r}"}}' for r in REFS)
    spec.write_text(
        f"name: folds\ntitle: Folds\nprotocols: [{refs}]\nprimary: {{metric: accuracy}}\n"
        f'models: [{row}, "lab/z@v1"]\n',
        encoding="utf-8",
    )
    run = {"id": "r1", "model": "lab/b@v1", "protocol": REFS[1], "limit": None}
    monkeypatch.setattr(service, "runs_list", lambda: [run])
    found = service.board(str(spec))
    assert found["models"] == ["lab/a@v1", "lab/b@v1", "lab/z@v1"]
    assert [r["id"] for r in found["runs"]] == ["r1"]
    assert found["missing"] == ["lab/a@v1", "lab/z@v1"]


@pytest.mark.parametrize(
    ("models", "message"),
    [
        ([{REFS[0]: "lab/a@v1"}], "a row names a model for"),
        ([{REFS[0]: "lab/a@v1", REFS[1]: "lab/b"}], "not a published model pinned"),
        (["lab/a@v1", {REFS[0]: "lab/A@v1", REFS[1]: "lab/b@v1"}], "repeated models"),
    ],
)
def test_a_wrong_row_is_refused(models: list[Any], message: str) -> None:
    data = {"name": "b", "title": "B", "protocols": [{"ref": r} for r in REFS],
            "primary": {"metric": "accuracy"}, "models": models}  # fmt: skip
    with pytest.raises(BoardError, match=message):
        BoardSpec.parse(data)


def test_the_names_of_a_specification() -> None:
    spec = BoardSpec.parse(
        {"name": "b", "title": "B", "protocols": [{"ref": r} for r in REFS],
         "primary": {"metric": "accuracy"},
         "models": ["lab/z@v1", {REFS[1]: "lab/b@v1", REFS[0]: "lab/a@v1"}]}
    )  # fmt: skip
    assert spec.model_names == ["lab/z@v1", "lab/b@v1", "lab/a@v1"]
    assert list(spec.rows[1].values()) == ["lab/a@v1", "lab/b@v1"]  # in the order of the protocols
    assert set(spec.rows[0].values()) == {"lab/z@v1"}
