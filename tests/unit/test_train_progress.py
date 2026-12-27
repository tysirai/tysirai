"""Evaluation of training checkpoints (#740), on a CTC model trained a few steps."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

pytest.importorskip("accelerate")
datasets = pytest.importorskip("datasets")
pytest.importorskip("rapidfuzz")

from test_trainer import GRAPH, _data  # noqa: E402  (the toy CTC model and its images)

import tysirai  # noqa: E402
from tysirai.catalog.cards import DatasetCard  # noqa: E402
from tysirai.catalog.scanner import Registry, scan  # noqa: E402
from tysirai.cli.main import app  # noqa: E402
from tysirai.eval.evaluator import EvaluationError  # noqa: E402
from tysirai.hosts.integrity import sha256_file  # noqa: E402
from tysirai.runs.store import RunStore  # noqa: E402
from tysirai.train.progress import _chosen, evaluate_checkpoints  # noqa: E402
from tysirai.train.recipe import Recipe  # noqa: E402
from tysirai.train.trainer import train  # noqa: E402


def _protocol(split: str) -> dict[str, Any]:
    return {
        "name": f"toy/{split}", "version": "v1", "title": "Toy", "task": "str/recognition",
        "inputs": {"images": "image"}, "target": "text", "prediction": "text:labels",
        "preprocessing": "none", "metrics": ["word_accuracy"], "primary": "word_accuracy",
        "groups": {"all": {"title": "All"}},
        "datasets": [{"name": "A", "dataset": "lab/Toy@v1", "split": split, "group": "all"}],
    }  # fmt: skip


@pytest.fixture
def out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The folder of a run of 5 steps with a checkpoint per step; its dataset is registered."""
    home = tmp_path / "home"
    monkeypatch.setenv("TYSIRAI_HOME", str(home))
    monkeypatch.setenv("TYSIRAI_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy, catalog = tmp_path / "data" / "Toy", tmp_path / "catalog"
    splits = {"train": 16, "val": 4, "test": 4}
    files = {s: f"data/{s}-00000-of-00001.parquet" for s in splits}
    (copy / "data").mkdir(parents=True)
    for split, n in splits.items():
        _data(n).cast_column("image", datasets.Image()).to_parquet(str(copy / files[split]))
    card = DatasetCard.parse({
        "name": "lab/Toy", "version": "v1", "title": "Toy", "tasks": ["str/recognition"],
        "license": {"name": "unknown", "redistribution": "unstated", "commercial": "unstated",
                    "checked": "2026-12-03"},
        "acquire": {"access": "open", "source": "https://example.org"},
        "governance": {"access": "public", "allowed_uses": ["research"]},
        "samples": {"id": "{split}/{row}", "media": {"image": "image"}},
        "layers": {"text": {"type": "text.labels", "scheme": "word"}},
        "splits": {s: {"size": n} for s, n in splits.items()},
        "variants": {"parquet": {
            "format": "parquet", "columns": {"image": "image", "text": "text"},
            "splits": {s: [f] for s, f in files.items()},
            "files": {f: sha256_file(copy / f) for f in files.values()},
        }},
    })  # fmt: skip
    card.save(catalog / "Toy")
    (catalog / "protocols" / "toy").mkdir(parents=True)
    for split in splits:
        text = yaml.safe_dump(_protocol(split))
        (catalog / "protocols" / "toy" / f"{split}-v1.yaml").write_text(text, encoding="utf-8")
    home.mkdir()
    config = yaml.safe_dump({"catalogs": [str(catalog)]})
    (home / "config.yaml").write_text(config, encoding="utf-8")
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    (tmp_path / "graph.json").write_text(json.dumps(GRAPH), encoding="utf-8")
    recipe = Recipe.model_validate({
        "recipe": "recipe/1", "model": str(tmp_path / "graph.json"),
        "data": {"train": [{"dataset": "lab/Toy@v1", "split": "train"}]},
        "loss": {"type": "ctc", "logits": "cols:logits"},
        "optimizer": {"name": "adam", "lr": 0.1},
        "steps": 5, "batch_size": 4, "checkpoint_every": 1,
    })  # fmt: skip
    train(recipe, tmp_path / "run", device="cpu")
    return tmp_path / "run"


def _run(out: Path, *more: str) -> Any:
    command = ["evaluate-checkpoints", str(out), "--device", "cpu", "--json", *more]
    result = CliRunner().invoke(app, command)
    return result if result.exit_code else json.loads(result.stdout)


def test_the_last_checkpoint_is_the_saved_model(out: Path) -> None:
    last = f"file://{out}/checkpoints/step-000000005"
    a = tysirai.evaluate(last, "toy/val@v1", device="cpu")
    assert a is not None and a.record["leak_check"]["A"]["status"] != "unknown"
    assert a.record["model"]["checkpoint"] == {"step": 5}
    assert str(out.parent) not in (a.path / "run.json").read_text(encoding="utf-8")
    b = tysirai.evaluate(f"file://{out}/model", "toy/val@v1", device="cpu",
                         store=RunStore(out.parent / "other"))  # fmt: skip
    assert b is not None and a.id == b.id and a.predictions("A") == b.predictions("A")
    # the training splits of the recipe are known, so scoring on them is refused
    for source in (last, f"file://{out}/model"):
        with pytest.raises(EvaluationError, match="split train is the training data"):
            tysirai.evaluate(source, "toy/train@v1", device="cpu")


def test_one_row_per_checkpoint_and_only_new_ones_are_evaluated(out: Path) -> None:
    rows = _run(out, "--protocol", "toy/val@v1", "--every", "2")
    assert [r["step"] for r in rows] == [2, 4, 5]  # the last one always
    assert all(0 <= r["averages"]["all"] <= 1 and r["metric"] == "word_accuracy" for r in rows)
    assert not any(r["reused"] for r in rows) and len({r["run"] for r in rows}) == 3
    again = _run(out, "--protocol", "toy/val@v1")
    assert [(r["step"], r["reused"]) for r in again] == [
        (1, False), (2, True), (3, False), (4, True), (5, True),
    ]  # fmt: skip
    table = CliRunner().invoke(
        app, ["evaluate-checkpoints", str(out), "--protocol", "toy/val@v1", "--device", "cpu"]
    )
    assert table.exit_code == 0 and "word_accuracy" in table.stdout, table.output


def test_a_running_training_has_no_model_folder_yet(out: Path) -> None:
    shutil.rmtree(out / "model")
    (out / "train.json").unlink()
    assert len(_run(out, "--protocol", "toy/val@v1", "--every", "5")) == 1


def test_a_run_of_an_older_version_uses_its_saved_model(out: Path) -> None:
    (out / "graph.json").unlink()
    assert len(_run(out, "--protocol", "toy/val@v1", "--every", "5")) == 1
    shutil.rmtree(out / "model")
    result = _run(out, "--protocol", "toy/val@v1")
    assert result.exit_code == 2 and "graph.json" in result.output


def test_a_test_split_needs_the_option_and_the_run_says_so(out: Path) -> None:
    with pytest.raises(EvaluationError, match="not on validation splits only"):
        evaluate_checkpoints(out, "toy/test@v1", device="cpu")
    assert _run(out, "--protocol", "toy/test@v1").exit_code != 0
    assert not (out.parent / "runs").exists()
    (row,) = _run(out, "--protocol", "toy/test@v1", "--every", "5", "--allow-test")
    run = RunStore(out.parent / "runs").get(row["run"])
    assert run is not None
    assert run.record["model"]["checkpoint"] == {"step": 5, "curve_on_test": True}


def test_which_checkpoints(tmp_path: Path) -> None:
    for step in (9, 10, 100):
        folder = tmp_path / "checkpoints" / f"step-{step}"
        folder.mkdir(parents=True)
        (folder / "state.pt").touch()
    (tmp_path / "checkpoints" / "step-200.tmp").mkdir()  # not whole yet
    assert [p.name for p in _chosen(tmp_path, 1)] == ["step-9", "step-10", "step-100"]
    assert [p.name for p in _chosen(tmp_path, 2)] == ["step-10", "step-100"]
    assert [p.name for p in _chosen(tmp_path, 9)] == ["step-100"]
    (tmp_path / "many" / "seed-1").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="one seed"):
        _chosen(tmp_path / "many", 1)
