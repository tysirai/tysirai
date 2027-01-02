"""A model of another library on a protocol (#1162): its classes, its run and its record."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("timm")
pytest.importorskip("datasets")
import yaml
from PIL import Image
from test_leaderboard import CARD
from test_multiclass_protocol import protocol
from test_outside_models import NEW, _address, _change, _home, _timm, _vit, hub
from test_outside_vlm import hub as vlm_hub
from test_outside_vlm import library
from test_vqa import METRICS, small_vqa
from test_vqa import protocol as vqa_protocol
from typer.testing import CliRunner

import tysirai
from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.cli.main import app
from tysirai.data.loaders import register_labels
from tysirai.eval.classes import ClassesError
from tysirai.eval.evaluator import evaluate
from tysirai.eval.protocol import Protocol
from tysirai.hosts.integrity import sha256_file
from tysirai.models.cards import ModelCard
from tysirai.runs.leaderboard import BoardError, PublishedModel, build_board, published_model
from tysirai.runs.leaderboard.spec import BoardSpec
from tysirai.runs.store import RunStore

__all__ = ["_home", "hub", "library", "vlm_hub"]  # the fixtures

CLASSES = ["dog", "owl", "tabby cat"]  # the small models have: tabby, dog, owl
ORDER = [1, 2, 0]
IMAGES = [("a.png", (200, 10, 90), 0), ("b.png", (10, 200, 10), 1), ("c.png", (20, 30, 220), 2)]


def _labels(root: Path, files: list[str]) -> dict[str, dict[str, Any]]:
    table = {name: label for name, _, label in IMAGES}
    return {rel: {"colour": table[Path(rel).name]} for rel in files}


register_labels("outsideevaluationtest.labels", _labels)


@pytest.fixture
def place(tmp_path: Path, _home: None, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A catalog with a dataset of three images, its copy, and `toy/colours@v1`."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    monkeypatch.setenv("TYSIRAI_RUNS", str(tmp_path / "runs"))
    copy = tmp_path / "data" / "Colours"
    (copy / "test").mkdir(parents=True)
    for name, colour, _ in IMAGES:
        Image.new("RGB", (40, 40), color=colour).save(copy / "test" / name)
    rels = [f"test/{name}" for name, *_ in IMAGES]
    terms = {"name": "unknown", "redistribution": "unstated", "commercial": "unstated"}
    card = DatasetCard.parse(
        {
            "name": "lab/Colours", "version": "v1", "title": "Colours", "tasks": ["toy/colours"],
            "license": {**terms, "checked": "2026-12-17"},
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{path}", "media": {"image": "image"}},
            "layers": {"colour": {"type": "cls.label", "scheme": "3 classes"}},
            "splits": {"test": {"size": len(rels)}},
            "variants": {
                "folder": {
                    "format": "image-folder", "labels": "outsideevaluationtest.labels",
                    "columns": {"image": "path", "colour": "colour"}, "splits": {"test": rels},
                    "files": {rel: sha256_file(copy / rel) for rel in rels},
                }
            },
        }
    )  # fmt: skip
    core = tmp_path / "core"
    (core / "protocols" / "toy").mkdir(parents=True)
    (core / "catalog.yaml").write_text("schema: catalog/1\n", encoding="utf-8")
    card.save(core / "datasets" / "Colours")
    _protocol(core, CLASSES)
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + core.as_posix())
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    return tmp_path


def _protocol(core: Path, classes: list[str]) -> None:
    text = yaml.safe_dump(protocol(["accuracy"], {"classes": classes}))
    (core / "protocols" / "toy" / "colours-v1.yaml").write_text(text, encoding="utf-8")


def _run(place: Path, model: Any, **given: Any) -> Any:
    return evaluate(model, "toy/colours@v1", device="cpu", store=RunStore(place / "runs"), **given)


def _predictions(run: Any) -> torch.Tensor:
    lines = (run.path / "predictions" / "test.jsonl").read_text(encoding="utf-8").splitlines()
    rows = sorted((json.loads(line) for line in lines), key=lambda r: r["sample_id"])
    return torch.tensor([r["prediction"] for r in rows])


def _probs(model: Any) -> torch.Tensor:
    """The output of the model, in its own order of the classes."""
    images = [
        torch.tensor(colour, dtype=torch.uint8).view(3, 1, 1).expand(3, 40, 40)
        for _, colour, _ in IMAGES
    ]
    with torch.no_grad():
        return model(images=images)["cls:probs"].double()


def test_the_scores_have_the_order_of_the_protocol(place: Path) -> None:
    address = _address(_vit(place / "vit"))
    said: list[str] = []
    run = _run(place, address, progress=said.append)
    wanted = _probs(tysirai.load(address))[:, ORDER]
    torch.testing.assert_close(_predictions(run).double(), wanted, atol=1e-6, rtol=0)
    right = (wanted.argmax(1) == torch.tensor([label for *_, label in IMAGES])).double().mean()
    assert run.metrics["datasets"]["test"]["accuracy"] == pytest.approx(float(right))
    assert any("matched by name" in line for line in said)
    model = run.record["model"]
    assert model["classes"] == {"matched": "name", "by_number": [], "left_out": 0}
    assert model["source"]["host"] == "folder" and model["source"]["library"] == "transformers"
    assert model["source"]["version"] and "model.safetensors" in model["source"]["files"]
    assert model["name"] is None and str(place) not in json.dumps(model)  # no path of a computer
    (leak,) = run.record["leak_check"].values()
    assert leak["status"] == "unknown"
    assert leak["reasons"] == [
        "the model is a model of another library; its training data is not recorded"
    ]
    assert _run(place, address).reused


def test_a_mapping_for_other_names_and_for_more_classes(place: Path) -> None:
    folder = _vit(place / "vit")
    _protocol(place / "core", ["hound", "owl"])  # the image of class 2 has no class any more
    address = _address(folder)
    with pytest.raises(ClassesError, match="hound"):
        _run(place, address, limit=2)
    assert not (place / "runs").exists() or not list((place / "runs").iterdir())
    run = _run(place, address, limit=2, classes={"hound": "dog"})
    wanted = _probs(tysirai.load(address))[:2, [1, 2]]  # not rescaled
    torch.testing.assert_close(_predictions(run).double(), wanted, atol=1e-6, rtol=0)
    assert run.record["model"]["classes"] == {
        "matched": "mapping", "by_number": [], "left_out": 1, "mapping": {"hound": "dog"},
    }  # fmt: skip
    assert _run(place, address, limit=2, classes={"hound": 1, "owl": 2}).id == run.id
    assert _run(place, address, limit=2, classes={"hound": 0}).id != run.id


def test_a_model_without_names(place: Path) -> None:
    folder = _timm(place / "timm", num_classes=3)
    _change(folder, "config.json", label_names=None)
    address = _address(folder)
    with pytest.raises(ClassesError, match="same-order"):
        _run(place, address)
    said: list[str] = []
    run = _run(place, address, classes="same-order", progress=said.append)
    wanted = _probs(tysirai.load(address))
    torch.testing.assert_close(_predictions(run).double(), wanted, atol=1e-6, rtol=0)
    assert run.record["model"]["classes"]["matched"] == "same-order"
    assert run.record["model"]["source"]["library"] == "timm"
    assert any("order of the protocol, as given" in line for line in said)


def test_the_full_form_and_a_stack_are_models_of_another_library_too(place: Path) -> None:
    address = _address(_vit(place / "vit"))
    plain = _run(place, address)
    tysirai.load(address).save_pretrained(place / "full")
    full = _run(place, tysirai.load(_address(place / "full")))
    stack = tysirai.build(
        {
            "schema": "graph/1",
            "task": "toy/colours",
            "inputs": {"images": "image"},
            "nodes": {"net": {"type": "graph", "source": address, "inputs": {"images": "images"}}},
            "outputs": {"cls:probs": "net:cls:probs"},
        }
    )
    for other in (full, _run(place, stack)):
        assert torch.equal(_predictions(other), _predictions(plain))
        source = dict(other.record["model"]["source"])
        source.pop("saved_with", None)  # a saved model names the version that wrote it
        assert source == plain.record["model"]["source"]
        assert other.record["model"]["classes"] == plain.record["model"]["classes"]


def test_a_repository_is_recorded_with_its_commit(place: Path, hub: Any) -> None:
    run = _run(place, f"lab/Model@{NEW}")
    model = run.record["model"]
    assert model["name"] == f"lab/Model@{NEW}"
    assert (model["source"]["repository"], model["source"]["commit"]) == ("lab/Model", NEW)
    (leak,) = run.record["leak_check"].values()
    assert leak["reasons"][0].startswith(f"lab/Model@{NEW} is a model of another library")


def test_a_vision_language_model_is_recorded_with_its_source(
    vlm_hub: Any, library: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = small_vqa(tmp_path, monkeypatch)
    spec = Protocol.parse({**vqa_protocol([*METRICS], {}), "prediction": "text"})
    run = evaluate(
        f"lab/Model@{NEW}", spec, device="cpu", store=RunStore(tmp_path / "runs"),
        catalogs=[catalog],
    )  # fmt: skip
    source = run.record["model"]["source"]
    assert (source["repository"], source["commit"]) == ("lab/Model", NEW)
    assert source["library"] == "transformers" and source["version"]


def test_accuracy_without_classes_says_what_is_missing(place: Path) -> None:
    spec = Protocol.parse(protocol(["accuracy"]))
    with pytest.raises(ClassesError, match="needs the names of the classes, in `classes`"):
        evaluate(_address(_vit(place / "vit")), spec, device="cpu", store=RunStore(place / "runs"))


def _tones() -> Any:
    from test_multiclass_protocol import Tones  # noqa: F401  (registers the node)

    return tysirai.build(
        {
            "schema": "graph/1", "task": "toy/colours", "inputs": {"images": "image"},
            "nodes": {"m": {"type": "multiclassprotocoltest.Tones@1",
                            "inputs": {"images": "images"}}},
            "outputs": {"cls:probs": "m:probs"},
        }
    )  # fmt: skip


def test_classes_are_only_for_models_of_other_libraries(place: Path) -> None:
    with pytest.raises(ClassesError, match="only for a model of another library"):
        _run(place, _tones(), classes="same-order")
    run = _run(place, _tones())  # nothing is added to the identity and the record of other models
    assert "classes" not in run.record["identity"]
    assert set(run.record["model"]) == {"name", "provenance"}


BOARD = {
    "board": "board/1", "name": "toy", "title": "Toy", "protocol": "toy/colours@v1",
    "primary": {"metric": "accuracy"}, "models": ["lab/toy@v1"],
}  # fmt: skip


def test_a_board_with_a_model_of_another_library(place: Path, hub: Any) -> None:
    pytest.importorskip("scipy")
    ours = _tones()
    ours.loaded_from, ours.provenance = "lab/toy@v1", {"files": {"config.json": "0" * 64}}
    _run(place, ours)
    name = f"lab/Model@{NEW}"

    def models(wanted: str) -> PublishedModel:
        if wanted == name:
            return published_model(wanted)
        return PublishedModel(ModelCard.parse(CARD), {"config.json": "0" * 64}, "r1")

    def built(out: str, **more: Any) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        spec = BoardSpec.parse(BOARD | more)
        report = build_board(spec, [RunStore(place / "runs")], place / out, models=models)
        board = json.loads((place / out / "board.json").read_text(encoding="utf-8"))
        return board, {r["model"]: r for r in report.rows}

    with pytest.raises(BoardError, match=f"{name}: no run"):
        built("none", outside=[name])
    run = _run(place, name)
    board, rows = built("with", outside=[name])
    row = rows["lab/Model"]
    assert board["spec"]["outside"] == [name] and row["version"] == row["revision"] == NEW
    assert row["outside"] is True and row["source"] == run.record["model"]["source"]
    assert row["training"] is None and row["test_overlap"] is None and row["ranked"]
    assert row["task"] == "toy/colours" and row["licenses"]["code"] == "unknown"
    assert "outside" not in rows["lab/toy"] and "source" not in rows["lab/toy"]
    board, rows = built("without")
    assert "outside" not in board["spec"] and list(rows) == ["lab/toy"]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"models": [f"lab/Model@{NEW}"]}, "name it in `outside`"),
        ({"outside": ["lab/Model@v1"]}, "the full commit"),
        ({"outside": ["lab/Model"]}, "the full commit"),
        ({"outside": [f"lab/Model@{NEW}", f"lab/model@{NEW}"]}, "named twice"),
        ({"outside": ["file:///data/model"]}, "a board needs a repository"),
        ({"outside": []}, "at least 1 item"),
    ],
)
def test_the_models_that_a_board_refuses(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(BoardError, match=message):
        BoardSpec.parse(BOARD | changes)


@pytest.mark.parametrize("seeds", [None, [0]])
def test_a_copy_of_a_model_of_another_library_is_no_model_of_ours(
    place: Path, monkeypatch: pytest.MonkeyPatch, seeds: list[int] | None
) -> None:
    from types import SimpleNamespace

    from tysirai import api
    from tysirai.runs.leaderboard import build

    tysirai.load(_address(_vit(place / "vit"))).save_pretrained(place / "full")
    (place / "full" / "tysirai_card.yaml").write_text(yaml.safe_dump(CARD), encoding="utf-8")
    there = (place / "full", SimpleNamespace(files={}, revision="r1"))
    monkeypatch.setattr(api, "fetch", lambda name: there)
    monkeypatch.setattr(build, "_seeds", lambda name, card: seeds)
    if seeds:  # TysirAI trained it: a model as any other
        assert not published_model("lab/toy@v1").outside
    else:
        with pytest.raises(BoardError, match="name the original in `outside`"):
            published_model("lab/toy@v1")


def test_the_command_line_and_the_check(place: Path) -> None:
    _protocol(place / "core", ["hound", "owl", "tabby"])
    command = ["evaluate", _address(_vit(place / "vit")), "--protocol", "toy/colours@v1",
               "--device", "cpu"]  # fmt: skip

    def call(*more: str) -> Any:
        return CliRunner().invoke(app, [*command, *more])

    refused = call()
    assert refused.exit_code == 1 and "hound" in refused.output
    checks = {c["area"]: c for c in json.loads(call("--check", "--json").stdout)}
    assert checks["classes"]["status"] == "fail" and "hound" in checks["classes"]["detail"]
    assert checks["one batch"]["status"] == "not checked"
    file = place / "classes.yaml"
    file.write_text("hound: dog\n", encoding="utf-8")
    passed = call("--check", "--json", "--classes", str(file))
    checks = {c["area"]: c for c in json.loads(passed.stdout)}
    assert checks["classes"]["status"] == checks["one batch"]["status"] == "ok", checks
    assert call("--classes", str(file)).exit_code == 0
    again = call("--classes", str(file), "--json")
    assert json.loads(again.stdout)["reused"] is True
    for text in ("- dog\n", "hound: 1.5\n", "hound: [\n"):
        file.write_text(text, encoding="utf-8")
        assert call("--classes", str(file)).exit_code == 2
    assert call("--classes", str(place / "none.yaml")).exit_code == 2


def test_the_task_of_the_command_line_reaches_the_model(
    place: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _protocol(place / "core", ["hound", "owl", "tabby"])
    asked: list[Any] = []

    def load(name: str, *, task: str | None = None, **more: Any) -> Any:
        asked.append(task)
        raise ValueError("enough")

    monkeypatch.setattr("tysirai.api.load", load)
    command = ["evaluate", "lab/Model", "--protocol", "toy/colours@v1", "--task", "features"]
    assert CliRunner().invoke(app, command).exit_code == 1
    assert asked == ["features"]
