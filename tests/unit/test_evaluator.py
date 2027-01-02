"""Evaluator and run store, end to end on a toy model, a toy protocol and toy data."""

from __future__ import annotations

import copy
import json
import shutil
import sys
import uuid
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
import torch
import yaml
from packaging.version import Version
from torch import nn
from typer.testing import CliRunner

import tysirai
from tysirai.catalog import benchmarks
from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.names import Names
from tysirai.catalog.scanner import Registry, scan
from tysirai.cli.main import app
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, Text
from tysirai.eval import evaluator
from tysirai.eval.evaluator import EvaluationError, evaluate, model_identity
from tysirai.eval.protocol import Protocol, ProtocolError
from tysirai.hosts.base import HostError
from tysirai.hosts.integrity import sha256_file
from tysirai.models.cards import TrainingData
from tysirai.runs.store import RunError, RunStore, check_run, merge_runs

datasets = pytest.importorskip("datasets")
pytest.importorskip("rapidfuzz")
pytest.importorskip("torchvision")
PIL = pytest.importorskip("PIL.Image")

WORDS = ["CAT", "DOG", "OWL", "EMU", "YAK"]


@register_node("evaltest.Reader@1")
class Reader(Node):
    """Reads the word encoded by the mean pixel value of each image (a test fixture)."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"labels": Text("B", semantic="text")}

    def __init__(self) -> None:
        super().__init__()
        self.shift = nn.Parameter(torch.zeros(1))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        images = inputs["images"].float()
        index = (images.mean(dim=(1, 2, 3)) / 10 + self.shift).round().long()
        return {"labels": [WORDS[int(i) % len(WORDS)] for i in index]}


@register_node("evaltest.RaggedReader@1")
class RaggedReader(Reader):
    """The reader, taking a list of images of different sizes; it records the batches."""

    ragged: ClassVar[frozenset[str]] = frozenset({"images"})
    batches: ClassVar[list[list[tuple[int, ...]]]] = []

    def forward(self, **inputs: Any) -> dict[str, Any]:
        images = inputs["images"]
        RaggedReader.batches.append([tuple(img.shape) for img in images])
        labels = [
            super(RaggedReader, self).forward(images=img[None])["labels"][0] for img in images
        ]
        return {"labels": labels}


GRAPH = {
    "schema": "graph/1",
    "task": "str/recognition",
    "inputs": {"images": "image"},
    "nodes": {"reader": {"type": "evaltest.Reader@1", "inputs": {"images": "images"}}},
    "outputs": {"text:labels": "reader:labels"},
}


def image(word_index: int, size: tuple[int, int]) -> Any:
    return PIL.new("RGB", size, color=(10 * word_index,) * 3)


def write_split(path: Path, items: list[tuple[int, tuple[int, int], str]]) -> None:
    features = datasets.Features({"image": datasets.Image(), "text": datasets.Value("string")})
    data = datasets.Dataset.from_dict(
        {"image": [image(i, s) for i, s, _ in items], "text": [t for _, _, t in items]},
        features=features,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    data.to_parquet(str(path))


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TYSIRAI_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "data" / "Toy"
    a = [(0, (8, 4), "CAT"), (1, (8, 4), "dog"), (2, (6, 3), "Owl!"), (3, (8, 4), "EMU")]
    b = [(4, (5, 5), "YAK"), (0, (5, 5), "CAT"), (1, (7, 2), "COW")]
    write_split(copy / "data/a-00000-of-00001.parquet", a)
    write_split(copy / "data/b-00000-of-00001.parquet", b)
    files = {f"data/{s}-00000-of-00001.parquet": "" for s in "ab"}
    files = {rel: sha256_file(copy / rel) for rel in files}
    first, second = files
    card = DatasetCard.parse(
        {
            "name": "lab/Toy-STR",
            "version": "v1",
            "title": "Toy",
            "tasks": ["str/recognition"],
            "license": {
                "name": "unknown",
                "redistribution": "unstated",
                "commercial": "unstated",
                "checked": "2026-12-03",
            },
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{split}/{row}", "media": {"image": "image"}},
            "layers": {"text": {"type": "text.labels", "scheme": "word"}},
            "splits": {"a": {"size": 4}, "b": {"size": 3}},
            "variants": {
                "parquet": {
                    "format": "parquet",
                    "columns": {"image": "image", "text": "text"},
                    "splits": {"a": [first], "b": [second]},
                    "files": files,
                }
            },
        }
    )
    catalog = tmp_path / "catalog"
    card.save(catalog / "Toy-STR")
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    protocol = Protocol.parse(
        {
            "name": "toy/bench",
            "version": "v1",
            "title": "Toy",
            "task": "str/recognition",
            "inputs": {"images": "image"},
            "target": "text",
            "prediction": "text:labels",
            "preprocessing": "none",
            "metrics": ["word_accuracy", "one_minus_ned"],
            "primary": "word_accuracy",
            "groups": {"all": {"title": "All"}},
            "datasets": [
                {"name": "A", "dataset": "lab/Toy-STR@v1", "split": "a", "group": "all"},
                {"name": "B", "dataset": "lab/Toy-STR@v1", "split": "b", "group": "all"},
            ],
        }
    )
    torch.manual_seed(0)
    return {
        "model": GraphModel(GRAPH),
        "protocol": protocol,
        "catalogs": [catalog],
        "store": RunStore(tmp_path / "runs"),
        "tmp": tmp_path,
        "copy": copy,
    }


def run(env: dict[str, Any], **kwargs: Any) -> Any:
    options = {"device": "cpu", "batch_size": 2, "catalogs": env["catalogs"], "store": env["store"]}
    return evaluate(env["model"], env["protocol"], **{**options, **kwargs})


def test_end_to_end(env: dict[str, Any]) -> None:
    result = run(env)
    assert not result.reused and result.path.is_dir()
    assert result.record["metric_cards"] == {  # the card and version of each metric, not hashed
        "word_accuracy": "word_accuracy@1",
        "one_minus_ned": "one_minus_ned@1",
    }
    assert "metric_cards" not in result.record["identity"]
    a = result.metrics["datasets"]["A"]
    assert a["n"] == 4 and a["word_accuracy"] == 1.0  # case and "!" are normalized away
    b = result.metrics["datasets"]["B"]
    assert b["n"] == 3 and b["word_accuracy"] == pytest.approx(2 / 3)
    avg = result.metrics["averages"]["all"]
    assert avg["word_accuracy"] == pytest.approx((1 + 2 / 3) / 2)
    assert avg["word_accuracy_weighted"] == pytest.approx(6 / 7)
    preds = result.predictions("B")
    assert preds[2] == {"sample_id": "b/2", "prediction": "DOG", "label": "COW"}
    record = check_run(result.path)
    assert record["protocol"] == "toy/bench@v1" and record["settings"]["batch_size"] == 2
    assert record["complexity"]["parameters"] == 1
    assert record["model"]["name"] is None
    assert record["taxonomy"]["task"] == "text/str"  # the alias str/recognition
    text = (result.path / "run.json").read_text(encoding="utf-8")
    assert str(env["tmp"]) not in text and str(env["tmp"]).replace("\\", "/") not in text


def test_reuse_and_new_hash(env: dict[str, Any]) -> None:
    first = run(env)
    again = run(env, batch_size=3)  # not part of the identity
    assert again.reused and again.id == first.id
    limited = run(env, limit=2)
    assert limited.id != first.id and limited.metrics["datasets"]["A"]["n"] == 2
    with torch.no_grad():
        env["model"].executor.state_dict()["nodes.reader.shift"].add_(1.0)
    changed = run(env)
    assert changed.id != first.id and not changed.reused


def test_a_reuse_under_another_model_records_that_model(
    env: dict[str, Any], tmp_path: Path
) -> None:
    from tysirai.runs.leaderboard.build import _collect

    first = run(env)  # a local model: no name
    env["model"].loaded_from = "lab/Toy@v2"
    env["model"].provenance = {"name": "lab/Toy@v2", "files": {"a": "1"}}
    again = run(env)
    assert again.reused and again.id == first.id
    assert [m["name"] for m in again.models] == [None, "lab/Toy@v2"]
    run(env)  # the same model again: recorded once
    stored = env["store"].get(first.id)  # check_run passes: models/ is outside run.json
    assert stored is not None and [m["name"] for m in stored.models] == [None, "lab/Toy@v2"]
    assert len(list((stored.path / "models").glob("*.json"))) == 1
    names = [r.record["model"]["name"] for r in _collect([env["store"]])[0]]
    assert names == [None, "lab/Toy@v2"]  # the board finds the run under both models
    target = RunStore(tmp_path / "target")
    target.root.mkdir()
    shutil.copytree(stored.path, target.path(first.id), ignore=shutil.ignore_patterns("models"))
    record_path = target.path(first.id) / "run.json"  # the target run made by another model
    record = json.loads(record_path.read_text(encoding="utf-8"))
    record["model"] = {"name": "lab/Toy@v3", "provenance": None}
    record_path.write_text(json.dumps(record), encoding="utf-8")
    assert merge_runs(env["store"], target).same == [first.id]  # the model record is merged
    merged = target.get(first.id)
    assert merged is not None and [m["name"] for m in merged.models] == ["lab/Toy@v3", "lab/Toy@v2"]
    merge_runs(target, env["store"])  # the primary model of the source is merged too
    back = env["store"].get(first.id)
    assert back is not None
    assert [m["name"] for m in back.models] == [None, "lab/Toy@v2", "lab/Toy@v3"]


def test_a_read_only_store_still_reuses_the_run(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.runs import store as store_module

    first = run(env)
    env["model"].loaded_from = "lab/Toy@v2"

    def refuse(*args: Any) -> None:
        raise PermissionError("read-only")

    monkeypatch.setattr(store_module, "write_json", refuse)
    again = run(env)
    assert again.reused and again.id == first.id and len(again.models) == 1


def test_resume_keeps_finished_datasets(env: dict[str, Any], monkeypatch) -> None:
    from tysirai.eval import evaluator

    calls = {"n": 0}
    real = evaluator._predict

    def failing(*args: Any) -> list[str]:
        calls["n"] += 1
        if calls["n"] == 3:  # dataset A is done (2 batches); fail in B
            raise RuntimeError("interrupted")
        return real(*args)

    monkeypatch.setattr(evaluator, "_predict", failing)
    with pytest.raises(RuntimeError, match="interrupted"):
        run(env)
    monkeypatch.setattr(evaluator, "_predict", real)
    seen: list[str] = []
    result = run(env, progress=seen.append)
    assert any("kept from an earlier attempt" in m for m in seen)
    assert result.metrics["datasets"]["A"]["n"] == 4


def test_an_interrupted_test_set_resumes_from_its_saved_batches(
    env: dict[str, Any], tmp_path: Path, monkeypatch
) -> None:
    """#460: the batches made before an interruption are kept, and the run is the same."""
    from tysirai.eval import evaluator

    whole = run(env, store=RunStore(tmp_path / "whole"))
    calls = {"n": 0}
    real = evaluator._predict

    def counting(*args: Any) -> list[str]:
        calls["n"] += 1
        if calls["n"] == 2:  # the second batch of A: its first batch is saved
            raise RuntimeError("interrupted")
        return real(*args)

    monkeypatch.setattr(evaluator, "_predict", counting)
    with pytest.raises(RuntimeError, match="interrupted"):
        run(env)
    part = env["store"].partial(whole.id) / "predictions" / "A.jsonl.part"
    assert [json.loads(line)["sample_id"] for line in part.read_text().splitlines()] == [
        "a/0",
        "a/1",
    ]
    calls["n"] = 10  # no more failures
    seen: list[str] = []
    result = run(env, progress=seen.append)
    assert calls["n"] == 10 + 1 + 2  # A: its second batch only; B: two batches
    assert "A: 2 predictions kept from an interrupted attempt" in seen
    assert any(m.startswith("A: 4 of 4 samples, ") and "/s" in m for m in seen)
    assert any(m.startswith("B: 2 of 3 samples, ") for m in seen)  # after its first batch
    assert result.id == whole.id
    for name in ("A", "B"):
        assert result.predictions(name) == whole.predictions(name)
    assert not list(result.path.rglob("*.part"))  # the run holds its finished files only
    check_run(result.path)


OLD, NEW = ({"commit": "abc", "dirty": True, "sources": c * 64} for c in "01")


@pytest.mark.parametrize("shard", [None, (1, 1)])
@pytest.mark.parametrize("stop", [2, 3])  # in the middle of A, or in B once A is complete
def test_an_interrupted_attempt_of_other_code_is_made_again(
    env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shard: Any, stop: int
) -> None:
    """#838: two edits of one commit are two codes, and a run never mixes them."""
    from tysirai.eval import evaluator

    clean = run(env, store=RunStore(tmp_path / "clean"))
    real = evaluator._predict
    calls = {"n": 0}

    def wrong_then_stop(*args: Any) -> list[str]:
        calls["n"] += 1
        if calls["n"] == stop:
            raise RuntimeError("interrupted")
        return ["wrong"] * len(real(*args))

    monkeypatch.setattr(evaluator, "code", lambda: OLD)
    monkeypatch.setattr(evaluator, "_predict", wrong_then_stop)
    with pytest.raises(RuntimeError, match="interrupted"):
        run(env, shard=shard)
    monkeypatch.setattr(evaluator, "code", lambda: NEW)
    again: list[str] = []

    def counted(*args: Any) -> list[str]:
        texts = real(*args)
        again.extend(texts)
        return texts

    monkeypatch.setattr(evaluator, "_predict", counted)
    seen: list[str] = []
    made = run(env, shard=shard, progress=seen.append)
    assert any("the code changed since the interrupted attempt" in m for m in seen), seen
    assert len(again) == 4 + 3  # every sample of A and B, none kept
    assert made.id == clean.id and made.metrics == clean.metrics
    for name in ("A", "B"):
        assert made.predictions(name) == clean.predictions(name)
    assert "attempts" not in made.record  # nothing of the first attempt is in the run
    assert all(s["code"] == NEW for s in made.record.get("shards", []))


def test_shards_of_other_code_are_combined_with_a_warning(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("tysirai.eval.evaluator.code", lambda: OLD)
    assert run(env, shard=(1, 2)) is None
    monkeypatch.setattr("tysirai.eval.evaluator.code", lambda: NEW)
    seen: list[str] = []
    made = run(env, shard=(2, 2), progress=seen.append)
    assert any("has shards made by other code" in m for m in seen)
    assert [s["code"] for s in made.record["shards"]] == [OLD, NEW]


def test_a_commit_that_leaves_the_sources_alone_is_the_same_code() -> None:
    from tysirai.runs.provenance import code_key

    code = {"commit": "a", "dirty": False, "sources": "0" * 64}
    assert code_key({"code": code}) == code_key({"code": {**code, "commit": "b"}})
    assert code_key({"code": code}) != code_key({"code": code, "plugins": [{"sha256": "1"}]})
    assert code_key({"code": {"commit": "a"}}) != code_key({"code": {"commit": "b"}})


def test_a_resumed_run_records_each_attempt(env: dict[str, Any], monkeypatch) -> None:
    """#475: a whole run resumed with another batch size lists both attempts and says so; a run
    made in one attempt has no `attempts`."""
    from tysirai.eval import evaluator

    real = evaluator._predict
    calls = {"n": 0}

    def failing_once(*args: Any) -> list[str]:
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("interrupted")
        return real(*args)

    monkeypatch.setattr(evaluator, "_predict", failing_once)
    with pytest.raises(RuntimeError, match="interrupted"):
        run(env, batch_size=2)
    seen: list[str] = []
    result = run(env, batch_size=3, progress=seen.append)
    attempts = result.record["attempts"]
    assert [a["settings"]["batch_size"] for a in attempts] == [2, 3]
    assert all(a["environment"] and a["started"] for a in attempts)
    assert result.record["settings"]["batch_size"] == 3  # the call that completed it
    assert any("2 attempts with different settings" in m for m in seen)
    assert not (env["store"].partial(result.id) / "attempts.jsonl").exists()
    assert not list(result.path.rglob("attempts.jsonl"))
    check_run(result.path)


def test_a_text_prediction_file_gives_the_metrics_of_its_run(
    env: dict[str, Any], tmp_path: Path
) -> None:
    from tysirai.eval.from_file import score_file

    result = run(env)
    lines = []
    for d in env["protocol"].datasets:
        for r in result.predictions(d.name)[1:]:  # the first sample of each: no answer
            lines.append(json.dumps({"dataset": d.name, **r, "label": "ignored"}) + "\n")
    path = tmp_path / "texts.jsonl"
    path.write_text("".join(lines), encoding="utf-8")
    scored = score_file(path, env["protocol"], store=RunStore(tmp_path / "files"),
                        catalogs=env["catalogs"])  # fmt: skip
    for d in env["protocol"].datasets:
        records = result.predictions(d.name)
        answers = [""] + [r["prediction"] for r in records[1:]]  # an empty text: wrong
        expected = env["protocol"].score(d, answers, [r["label"] for r in records])
        assert scored.metrics["datasets"][d.name]["word_accuracy"] == expected.word_accuracy
        assert scored.record["scored_from_file"]["datasets"][d.name]["missing"] == 1


def test_a_run_records_its_precision(env: dict[str, Any]) -> None:
    """#787: the dtype and the autocast change predictions and are not in the run id."""
    seen: list[str] = []
    with torch.autocast("cpu", dtype=torch.bfloat16):
        made = run(env)
    settings = made.record["settings"]
    assert settings["dtype"] == ["float32"] and settings["autocast"] == "bfloat16"
    assert run(env, progress=seen.append).id == made.id  # reused, and the difference is said
    assert any("made with autocast bfloat16; this call runs with autocast None" in m for m in seen)


def test_a_run_made_in_one_attempt_lists_no_attempts(env: dict[str, Any]) -> None:
    assert "attempts" not in run(env).record


def test_a_part_file_left_next_to_a_finished_dataset_is_removed(
    env: dict[str, Any], monkeypatch
) -> None:
    from tysirai.eval import evaluator

    real = evaluator._predict
    calls = {"n": 0}

    def failing(*args: Any) -> list[str]:
        calls["n"] += 1
        if calls["n"] == 3:  # A is finished; stop in B
            raise RuntimeError("interrupted")
        return real(*args)

    monkeypatch.setattr(evaluator, "_predict", failing)
    with pytest.raises(RuntimeError, match="interrupted"):
        run(env)
    work = next(p for p in (env["store"].root / ".partial").iterdir() if p.is_dir()) / "predictions"
    (work / "A.jsonl.part").write_text("", encoding="utf-8")  # stopped before its removal
    monkeypatch.setattr(evaluator, "_predict", real)
    result = run(env)
    assert not list(result.path.rglob("*.part"))
    check_run(result.path)


def test_saved_batches_of_other_samples_or_a_cut_line(tmp_path: Path) -> None:
    from tysirai.eval.evaluator import _resume_part

    part = tmp_path / "A.jsonl.part"
    seen: list[str] = []
    part.write_text('{"sample_id": "a/0"}\n{"sample_id": "a/1"}\n{"sample_', encoding="utf-8")
    assert _resume_part(part, ["a/0", "a/1", "a/2"], "A", seen.append) == 2  # a count (#621)
    assert part.read_text(encoding="utf-8").endswith("}\n")  # the cut line is gone
    # cut inside a UTF-8 character: the complete lines are kept
    part.write_bytes('{"sample_id": "a/0"}\n{"sample_id": "a/1", "prediction": "é'.encode()[:-1])
    assert _resume_part(part, ["a/0", "a/1"], "A", seen.append) == 1
    assert part.read_bytes() == b'{"sample_id": "a/0"}\n'
    assert _resume_part(part, ["b/0", "b/1"], "A", seen.append) == 0
    assert not part.exists() and "other samples" in seen[-1]


def test_wrong_output(env: dict[str, Any]) -> None:
    env["protocol"] = env["protocol"].model_copy(update={"prediction": "text:other"})
    with pytest.raises(EvaluationError, match="no output"):
        run(env)


def test_identity_covers_weights() -> None:
    torch.manual_seed(0)
    a, b = GraphModel(GRAPH), GraphModel(GRAPH)
    assert model_identity(a) == model_identity(b)
    with torch.no_grad():
        b.executor.state_dict()["nodes.reader.shift"].add_(0.5)
    assert model_identity(a)["weights"] != model_identity(b)["weights"]
    assert model_identity(a)["graph"] == model_identity(b)["graph"]


def test_merge(env: dict[str, Any], tmp_path: Path) -> None:
    other = RunStore(tmp_path / "other-machine")
    made = run(env, store=other)
    target = env["store"]
    report = merge_runs(other, target)
    assert report.copied == [made.id] and target.get(made.id) is not None
    assert merge_runs(other, target).same == [made.id]
    pred = other.path(made.id) / "predictions" / "A.jsonl"  # same id, other predictions
    pred.write_text(pred.read_text(encoding="utf-8").replace("CAT", "BAT"), encoding="utf-8")
    report = merge_runs(other, target)
    assert report.invalid == [made.id]  # the source no longer matches its record
    shutil.rmtree(target.path(made.id))
    with pytest.raises(RunError):
        check_run(other.path(made.id))


def test_merge_conflict(env: dict[str, Any], tmp_path: Path) -> None:
    other = RunStore(tmp_path / "other-machine")
    made = run(env, store=other)
    mine = run(env)
    assert mine.id == made.id
    folder = other.path(made.id)
    pred = folder / "predictions" / "A.jsonl"
    pred.write_text(pred.read_text(encoding="utf-8").replace("CAT", "BAT"), encoding="utf-8")
    record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    record["files"]["predictions/A.jsonl"] = sha256_file(pred)
    (folder / "run.json").write_text(json.dumps(record), encoding="utf-8")
    report = merge_runs(other, env["store"])
    assert report.conflicts == [made.id]
    assert "CAT" in (mine.path / "predictions" / "A.jsonl").read_text(encoding="utf-8")


def test_runs_are_found_by_what_they_used(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai import service
    from tysirai.catalog import names, tiers

    made = run(env)
    env["store"].add_model(made, {"name": "lab/Mine@v2"})

    def ids(**kwargs: Any) -> list[str]:
        return [r["id"] for r in service.runs_list(**kwargs)]

    assert service.runs_list()[0]["datasets"] == ["lab/Toy-STR@v1"]  # once, for its two splits
    assert ids(dataset="lab/Toy-STR") == ids(dataset="lab/Toy-STR@v1") == [made.id]
    assert ids(dataset="lab/Toy-STR@v2") == ids(dataset="lab/Toy") == []
    assert ids(model="lab/Mine") == ids(model="lab/Mine@v2", protocol="toy/bench") == [made.id]
    assert ids(model="lab/Mine", protocol="toy/bench@v2") == []

    cards = tiers.all_cards(env["catalogs"])
    monkeypatch.setattr(tiers, "all_cards", lambda: cards)
    assert ids(outdated=True) == []
    cards[0] = cards[0].model_copy(update={"title": "Another title"})
    (row,) = service.runs_list(outdated=True)
    assert row["cards"] == {"lab/Toy-STR@v1": "changed"}
    result = CliRunner().invoke(app, ["runs", "list", "--outdated"], env={"COLUMNS": "200"})
    assert result.exit_code == 0 and "card changed" in result.output
    card = cards.pop()
    cards.clear()
    assert service.runs_list(outdated=True)[0]["cards"] == {"lab/Toy-STR@v1": "unknown"}

    renamed = names.Names(renamed={"lab/Toy-STR": "lab/Toy"})  # the run keeps the old name (#891)
    monkeypatch.setattr(names, "load_names", lambda: renamed)
    assert ids(dataset="lab/Toy") == ids(dataset="lab/Toy-STR@v1") == [made.id]
    assert ids(dataset="lab/Toy@v2") == []
    cards.append(card.model_copy(update={"name": "lab/Toy"}))
    assert service.runs_list(outdated=True)[0]["cards"] == {"lab/Toy-STR@v1": "changed"}

    (made.path / "metrics.json").write_text("{}", encoding="utf-8")
    assert "error" in service.runs_list(dataset="lab/Other")[0]  # unreadable: never left out


def test_cli_runs(env: dict[str, Any], tmp_path: Path) -> None:
    made = run(env, store=RunStore(tmp_path / "other"))
    runner = CliRunner()
    result = runner.invoke(app, ["runs", "merge", str(tmp_path / "other"), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["copied"] == [made.id]
    result = runner.invoke(app, ["runs", "list", "--json"])
    assert result.exit_code == 0
    assert [r["id"] for r in json.loads(result.output)] == [made.id]
    assert json.loads(result.output)[0]["model"] is None  # built in the test: no name
    table = runner.invoke(app, ["runs", "list"]).output
    assert "local" in table and "None" not in table
    assert runner.invoke(app, ["runs", "merge", str(tmp_path / "absent")]).exit_code == 2


def test_cli_evaluate_reports_missing_data(env: dict[str, Any]) -> None:
    result = CliRunner().invoke(
        app, ["evaluate", "file:///nowhere", "--protocol", "str/benchmark@v1"]
    )
    assert result.exit_code == 1
    result = CliRunner().invoke(app, ["evaluate", "x", "--protocol", "str/nothing@v1"])
    assert result.exit_code == 2
    for bad in ("2", "a/3", "2/", "\u00b2/3"):  # --shard is I/N, in ASCII digits
        args = ["evaluate", "x", "--protocol", "str/benchmark@v1", "--shard", bad]
        result = CliRunner().invoke(app, args)
        assert result.exit_code == 2 and "expected I/N" in result.output


def test_malformed_and_linked_runs_are_invalid(env: dict[str, Any], tmp_path: Path) -> None:
    other = RunStore(tmp_path / "other-machine")
    bad = other.root / "0123456789abcdef"
    bad.mkdir(parents=True)
    (bad / "run.json").write_text('{"run": "run/1", "status": "complete"}', encoding="utf-8")
    listed = other.root / "fedcba9876543210"
    listed.mkdir()
    (listed / "run.json").write_text("[1, 2]", encoding="utf-8")
    report = merge_runs(other, env["store"])
    assert sorted(report.invalid) == ["0123456789abcdef", "fedcba9876543210"]
    made = run(env, store=other)
    outside = tmp_path / "secret.txt"
    outside.write_text("x", encoding="utf-8")
    try:
        (made.path / "predictions" / "extra.jsonl").symlink_to(outside)
    except OSError:
        pytest.skip("symbolic links need a privilege on this system")
    with pytest.raises(RunError, match="symbolic links"):
        check_run(made.path)


def test_identity_keeps_the_order_of_split_files(env: dict[str, Any]) -> None:
    made = run(env)
    files = made.record["identity"]["data"][0]["files"]
    assert isinstance(files, list) and files[0][0] == "data/a-00000-of-00001.parquet"


def test_complexity_records_its_measurement(env: dict[str, Any]) -> None:
    measured = run(env).record["complexity"]
    assert measured["measured_with"] == "toy/bench@v1"
    assert measured["flops_counter"].startswith("torch ")


def test_complexity_counts_a_module_fed_by_a_parameter() -> None:
    """SRN feeds a view of an embedding weight to a Linear layer, which broke the counter."""
    from tysirai.eval.complexity import complexity

    class Order(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = torch.nn.Embedding(4, 3)
            self.linear = torch.nn.Linear(4, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            order = self.embedding.weight.unsqueeze(0).transpose(1, 2)  # (1, 3, 4)
            return self.linear(order) + x.sum()

    model = Order()
    measured = complexity(model, {"x": torch.zeros(1)})
    assert measured["flops"] == 2 * 3 * 4 * 2  # one (3, 4) x (4, 2) product
    assert all(p.requires_grad for p in model.parameters())  # restored after the count


@pytest.mark.parametrize("name", ["/tmp/x", "../x", "a/b", ".hidden", ""])
def test_dataset_names_are_one_safe_component(env: dict[str, Any], name: str) -> None:
    from tysirai.eval.protocol import ProtocolError

    data = env["protocol"].model_dump(mode="json")
    data["datasets"][0]["name"] = name
    with pytest.raises(ProtocolError, match=r"datasets.0.name"):
        Protocol.parse(data)


def test_dataset_names_differ_ignoring_case(env: dict[str, Any]) -> None:
    from tysirai.eval.protocol import ProtocolError

    data = env["protocol"].model_dump(mode="json")
    data["datasets"][1]["name"] = "a"
    with pytest.raises(ProtocolError, match="repeated"):
        Protocol.parse(data)


def test_a_ragged_input_gets_the_batch_in_order(env: dict[str, Any]) -> None:
    doc = {
        **GRAPH,
        "nodes": {"reader": {**GRAPH["nodes"]["reader"], "type": "evaltest.RaggedReader@1"}},
    }
    model = GraphModel(doc)
    assert model.graph.accepts_ragged("images") and not GraphModel(GRAPH).graph.accepts_ragged(
        "images"
    )
    RaggedReader.batches.clear()
    result = run({**env, "model": model}, batch_size=4)
    assert result.metrics["datasets"]["A"]["word_accuracy"] == 1.0
    first = RaggedReader.batches[0]
    assert first == [(3, 4, 8), (3, 4, 8), (3, 3, 6), (3, 4, 8)]  # one batch of mixed sizes
    assert result.predictions("B") == run(env, batch_size=4).predictions("B")


def test_complexity_counts_the_layers_with_a_fused_kernel() -> None:
    """The fused kernels of PyTorch have no rule in its counter (#929)."""
    from torch import nn

    from tysirai.eval.complexity import complexity

    class Layer(nn.Module):
        def __init__(self, layer: nn.Module, copies: int = 1) -> None:
            super().__init__()
            self.layer, self.copies = layer, copies

        def forward(self, x: Any) -> Any:
            return self.layer(*[x] * self.copies)

    t, d, h = 10, 32, 16  # tokens, width, hidden size
    attention = 4 * 2 * t * d * d + 2 * 2 * t * t * d
    lstm = 2 * t * 4 * h * (d + h)
    layers = [
        (nn.LSTM(d, h, batch_first=True), 1, lstm),
        (nn.LSTM(d, h, batch_first=True, bidirectional=True), 1, 2 * lstm),
        (nn.GRU(d, h, batch_first=True), 1, lstm * 3 // 4),
        (nn.MultiheadAttention(d, 4, batch_first=True), 3, attention),
        (nn.TransformerEncoderLayer(d, 4, 64, batch_first=True), 1, attention + 2 * 2 * t * d * 64),
    ]

    def switches() -> tuple[bool, ...]:
        b = torch.backends
        return b.mha.get_fastpath_enabled(), b.mkldnn.enabled, b.cudnn.enabled, b.cudnn.benchmark

    before = switches()
    for layer, copies, by_hand in layers:
        model = Layer(layer, copies).eval()
        assert complexity(model, {"x": torch.zeros(1, t, d)})["flops"] == by_hand, layer
    with pytest.raises(RuntimeError):
        complexity(Layer(nn.LSTM(d, h)), {"x": torch.zeros(1, t, d + 1)})
    assert switches() == before  # also after an error


def test_a_kept_complexity_of_an_older_count_is_measured_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from tysirai.eval import evaluator

    counts: list[int] = []

    def count(model: Any, inputs: Any) -> dict[str, Any]:
        counts.append(1)
        return {"flops": len(counts)}

    monkeypatch.setattr(evaluator, "complexity", count)
    store: Any = SimpleNamespace(root=tmp_path)

    def flops() -> int:
        x = {"x": torch.zeros(1, 3)}
        found = evaluator._complexity(store, {"id": "m"}, None, x, "p@v1")  # type: ignore[arg-type]
        assert found is not None
        return int(found["flops"])

    assert (flops(), flops()) == (1, 1)  # kept
    monkeypatch.setattr(evaluator, "METHOD", evaluator.METHOD + 1)
    assert flops() == 2


def test_complexity_counts_grouped_query_attention() -> None:
    """Key and value heads shared by groups of query heads (Qwen3-VL); older torch asserted."""
    from tysirai.eval.complexity import _attention_flops, complexity

    query, key = (1, 8, 5, 16), (1, 2, 7, 16)
    expected = 2 * (2 * 8 * 5 * 16 * 7)  # two products of 8 heads: QK^T and the scores by V
    assert _attention_flops(query, key, key) == expected
    if Version(torch.__version__).release < (2, 5):
        pytest.skip("scaled_dot_product_attention has enable_gqa from torch 2.5")

    class Attention(torch.nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.scaled_dot_product_attention(q, k, k, enable_gqa=True)

    measured = complexity(Attention(), {"q": torch.rand(query), "k": torch.rand(key)})
    assert measured["flops"] == expected


@register_node("evaltest.OffsetReader@1")
class OffsetReader(Reader):
    """The reader, with the word index moved by `offset` (an argument to override)."""

    def __init__(self, offset: int = 0) -> None:
        super().__init__()
        self.offset = offset

    def forward(self, **inputs: Any) -> dict[str, Any]:
        labels = super().forward(**inputs)["labels"]
        return {"labels": [WORDS[(WORDS.index(w) + int(self.offset)) % len(WORDS)] for w in labels]}


def test_a_subset_of_datasets_is_another_run(env: dict[str, Any]) -> None:
    whole = run(env)
    only_b = run(env, datasets=["B"])
    assert only_b.id != whole.id and set(only_b.metrics["datasets"]) == {"B"}
    assert only_b.metrics["averages"]["all"]["word_accuracy"] == pytest.approx(2 / 3)
    record = check_run(only_b.path)
    assert [d["name"] for d in record["identity"]["data"]] == ["B"]
    assert (
        record["identity"]["protocol"]["sha256"] != whole.record["identity"]["protocol"]["sha256"]
    )
    with pytest.raises(ProtocolError, match="C"):
        run(env, datasets=["B", "C"])


def test_overrides_change_the_graph_not_the_weights(env: dict[str, Any]) -> None:
    graph = {**GRAPH, "nodes": {"reader": {**GRAPH["nodes"]["reader"]}}}
    graph["nodes"]["reader"]["type"] = "evaltest.OffsetReader@1"
    folder = GraphModel(graph).save_pretrained(env["tmp"] / "offset-model")
    name = folder.resolve().as_uri()
    plain = evaluate(name, env["protocol"], **_options(env))
    moved = evaluate(name, env["protocol"], overrides={"reader.offset": 1}, **_options(env))
    assert moved.id != plain.id
    assert moved.predictions("A")[0]["prediction"] == "DOG"  # CAT moved by one word
    record = check_run(moved.path)
    assert record["model"]["overrides"] == {"reader.offset": 1}
    assert record["identity"]["model"]["weights"] == plain.record["identity"]["model"]["weights"]
    assert "overrides" not in plain.record["model"]
    with pytest.raises(ValueError, match="no node 'nothing'"):
        evaluate(name, env["protocol"], overrides={"nothing.offset": 1}, **_options(env))
    with pytest.raises(ValueError, match="bogus"):
        evaluate(name, env["protocol"], overrides={"reader.bogus": 1}, **_options(env))
    same = evaluate(name, env["protocol"], overrides={"reader.offset": 1}, **_options(env))
    assert same.id == moved.id  # the same change again: the same run
    graph = {**graph, "nodes": {"reader": {**graph["nodes"]["reader"], "args": {"offset": 1}}}}
    graph["nodes"]["spare"] = {"type": "evaltest.OffsetReader@1", "inputs": {"images": "images"}}
    folder = GraphModel(graph).save_pretrained(env["tmp"] / "spare-model")
    two = folder.resolve().as_uri()
    unchanged = evaluate(two, env["protocol"], overrides={"reader.offset": 1}, **_options(env))
    assert "overrides" not in unchanged.record["model"]  # the saved value: no change
    with pytest.raises(ValueError, match=r"offset: expected int, got 1\.0"):  # not an int (#759)
        evaluate(two, env["protocol"], overrides={"reader.offset": 1.0}, **_options(env))
    with pytest.raises(ValueError, match="argument 'bogus'"):
        evaluate(two, env["protocol"], overrides={"spare.bogus": 1}, **_options(env))
    with pytest.raises(ValueError, match="overrides apply to a model given by name"):
        run(env, overrides={"reader.offset": 1})


def _options(env: dict[str, Any]) -> dict[str, Any]:
    return {"device": "cpu", "batch_size": 2, "catalogs": env["catalogs"], "store": env["store"]}


@pytest.mark.parametrize("item", ["keep_ratio=true", "reader.=1", ".offset=1", "reader.offset"])
def test_cli_set_needs_node_and_argument(item: str) -> None:
    result = CliRunner().invoke(
        app, ["evaluate", "x", "--protocol", "str/benchmark@v1", "--set", item]
    )
    assert result.exit_code == 2 and "NODE.ARG=VALUE" in result.output


def test_latency_times_one_image_at_a_time(env: dict[str, Any], monkeypatch) -> None:
    from tysirai.eval import latency

    sizes: list[int] = []
    real = latency._predict

    def counting(model: Any, protocol: Any, images: list[Any], device: Any) -> list[str]:
        sizes.append(len(images))
        return real(model, protocol, images, device)

    monkeypatch.setattr(latency, "_predict", counting)
    result = latency.benchmark_latency(
        env["model"], env["protocol"], "A", n=3, warmup=1, repeats=2, device="cpu",
        catalogs=env["catalogs"],
    )  # fmt: skip
    assert sizes == [1] * (1 + 3 * 2)  # batch size 1: the warm-up, then 2 timed passes
    assert result["n"] == 3 and result["warmup"] == 1 and result["batch_size"] == 1
    assert result["ms_per_crop_mean"] > 0 and result["ms_per_crop_median"] > 0
    assert result["peak_memory_gb"] is None and result["device"] == "cpu"
    assert result["joules_per_crop"] is None and result["mean_power_w"] is None
    assert result["word_accuracy"] == 1.0 and result["torch"] == torch.__version__
    counters = iter([100.0, 160.0])  # joules before and after the timed passes
    monkeypatch.setattr(latency, "energy_j", lambda device: next(counters))
    result = latency.benchmark_latency(
        env["model"], env["protocol"], "A", n=3, warmup=1, repeats=2, device="cpu",
        catalogs=env["catalogs"],
    )  # fmt: skip
    assert result["joules_per_crop"] == pytest.approx(60.0 / 6)
    assert result["mean_power_w"] > 0
    sizes.clear()
    monkeypatch.setattr(latency, "energy_j", lambda device: None)
    # the warm-up, an energy reading, 4 ms for 2 images and 4 ms for 1, an energy reading:
    # each image weighs the same
    clock = iter([0.0, 0.0, 0.0, 0.0, 0.0, 0.004, 0.0, 0.004, 0.0, 0.0])
    monkeypatch.setattr(latency, "time", SimpleNamespace(perf_counter=lambda: next(clock)))
    result = latency.benchmark_latency(
        env["model"], env["protocol"], n=3, warmup=1, repeats=1, batch_size=2, device="cpu",
        catalogs=env["catalogs"],
    )  # fmt: skip
    assert sizes == [1, 2, 1]  # the warm-up, then calls of 2 images and the rest
    assert result["dataset"] == "A" and result["batch_size"] == 2  # the first dataset
    assert result["images_per_second"] == pytest.approx(3 / 0.008)
    assert result["ms_per_crop_mean"] == pytest.approx(8 / 3)
    assert result["ms_per_crop_median"] == pytest.approx(2.0)
    assert result["word_accuracy"] == 1.0
    with pytest.raises(ValueError, match="fewer than 2 timed calls"):
        latency.benchmark_latency(env["model"], env["protocol"], n=2, repeats=1, batch_size=2)
    with pytest.raises(EvaluationError, match="needed"):
        latency.benchmark_latency(
            env["model"], env["protocol"], "A", n=4, warmup=1, catalogs=env["catalogs"]
        )
    with pytest.raises(EvaluationError, match="no dataset"):
        latency.benchmark_latency(env["model"], env["protocol"], "C", catalogs=env["catalogs"])


def test_latency_command_checks_its_options() -> None:
    result = CliRunner().invoke(app, ["benchmark-latency", "lab/Toy@v1", "-n", "1"])
    assert result.exit_code == 2 and "n must be at least 2" in result.output


# Benchmarks: the training data of the model against the tested samples.


def model_card(dataset: str = "lab/Toy-STR", **item: Any) -> SimpleNamespace:
    used = [TrainingData(dataset=dataset, **item)]
    return SimpleNamespace(lineage=SimpleNamespace(training_data=used))


def test_evaluator_refuses_a_test_on_training_samples(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, write_benchmark: Any
) -> None:
    root = env["tmp"] / "core"
    write_benchmark(root, ["a/1", "a/3"])
    monkeypatch.setattr(benchmarks, "core_root", lambda: root)
    env["model"].card = model_card(benchmark="toy/split@v1", part="train")
    with pytest.raises(EvaluationError, match=r"A: 2 test samples .* for example a/1"):
        run(env)
    env["model"].card = model_card(benchmark="toy/split@v1", part="test")  # the official split b
    with pytest.raises(EvaluationError, match="B: 3 test samples"):
        run(env)
    env["model"].card = model_card(benchmark="toy/split@v1", part="train")
    write_benchmark(root, ["a/3"])
    assert run(env, limit=1).metrics["datasets"]["A"]["n"] == 1  # a/3 is not read
    write_benchmark(root, ["c/0"])  # samples of no tested split
    made = run(env)
    assert made.metrics["datasets"]["A"]["n"] == 4
    assert made.record["leak_check"] == {"A": {"status": "checked"}, "B": {"status": "checked"}}


def test_the_leak_check_knows_the_other_names_of_a_dataset(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, write_benchmark: Any
) -> None:
    root = env["tmp"] / "core"
    monkeypatch.setattr(benchmarks, "core_root", lambda: root)
    table = Names(
        renamed={"lab/Toy-Age": "lab/Toy-STR"},
        same_samples={"lab/Toy-STR": [["v1", "v2"]]},
        derived_from={"lab/Crops": ["lab/Toy-STR"]},
    )
    read: list[Names] = []
    monkeypatch.setattr(evaluator, "known_names", lambda: read.append(table) or table)

    def check() -> dict[str, Any]:  # in a new store: a reused run keeps its first record
        store = RunStore(env["tmp"] / uuid.uuid4().hex)
        return dict(run(env, store=store).record["leak_check"]["A"])

    # the old name, and a version that differs in its labels only
    for name in ("lab/Toy-Age", "lab/Toy-Age@v1", "lab/Toy-STR@v2"):
        env["model"].card = model_card(name, benchmark="toy/split@v1", part="train")
        write_benchmark(root, ["a/1", "a/3"])
        with pytest.raises(EvaluationError, match=r"A: 2 test samples .* for example a/1"):
            check()
        write_benchmark(root, ["c/0"])  # samples of no tested split
        assert check() == {"status": "checked"}, name
    env["model"].card = model_card("lab/Toy-Age@v3", benchmark="toy/split@v1", part="train")
    (reason,) = check()["reasons"]
    assert "trained on lab/Toy-Age@v3; toy/split@v1 is on lab/Toy-STR@v1" in reason
    env["model"].card = model_card("lab/Crops@v1")
    (reason,) = check()["reasons"]
    assert "lab/Crops@v1, another dataset with a source in common: its samples" in reason

    read.clear()
    check()
    assert len(read) == 1  # one table for every check of a run

    env["model"].card = None
    folder = env["tmp"] / "trained"
    folder.mkdir()
    env["model"].loaded_from = "file://" + folder.as_posix()
    data = [{"dataset": "lab/Crops", "split": "a", "ids": None}]
    (folder / "training.json").write_text(json.dumps({"data": data}), encoding="utf-8")
    (reason,) = check()["reasons"]
    assert reason == (
        "trained on lab/Crops, another dataset with a source in common, without a version"
    )
    data = [{"dataset": "lab/Toy-Age@v1", "split": "a", "ids": None}]
    (folder / "training.json").write_text(json.dumps({"data": data}), encoding="utf-8")
    with pytest.raises(EvaluationError, match="split a is the training data of the model"):
        check()


def test_protocol_benchmark_field(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, write_benchmark: Any
) -> None:
    protocol = env["protocol"]
    assert all("benchmark" not in d for d in protocol.identity()["datasets"])  # same old hash
    root = env["tmp"] / "core"
    write_benchmark(root, ["a/0"])
    monkeypatch.setattr(benchmarks, "core_root", lambda: root)
    data = protocol.model_dump(mode="json")
    data["datasets"][1]["benchmark"] = "toy/split@v1"  # its test part is the split b: right
    data["datasets"][0]["benchmark"] = "toy/split@v1"  # A is the split a: wrong
    changed = type(protocol).parse(data)
    assert changed.identity()["datasets"][1]["benchmark"] == "toy/split@v1"
    problems = changed.check_datasets(env["catalogs"])
    assert problems == ["A: the test part of toy/split@v1 is not the official split a"]
    with pytest.raises(EvaluationError, match="does not match its datasets: A: the test part"):
        evaluate(env["model"], changed, device="cpu", catalogs=env["catalogs"], store=env["store"])


def test_protocol_fold_field(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, write_benchmark: Any
) -> None:
    root = env["tmp"] / "core"
    folds = [{"parts": {"test": {"official": s, "size": n}}} for s, n in (("b", 3), ("a", 4))]
    write_benchmark(root, ["a/0"], kind="official", folds=folds)
    monkeypatch.setattr(benchmarks, "core_root", lambda: root)
    data = env["protocol"].model_dump(mode="json")
    assert all("fold" not in d for d in env["protocol"].identity()["datasets"])  # same old hash
    data["datasets"][0].update(benchmark="toy/split@v1", fold=1)  # A is the split a: right
    data["datasets"][1].update(benchmark="toy/split@v1")  # B is the split b of fold 0: right
    changed = type(env["protocol"]).parse(data)
    assert changed.identity()["datasets"][0]["fold"] == 1
    assert changed.check_datasets(env["catalogs"]) == []
    data["datasets"][1]["fold"] = 1
    assert type(env["protocol"]).parse(data).check_datasets(env["catalogs"]) == [
        "B: the test part of toy/split@v1 fold 1 is not the official split b"
    ]
    data["datasets"][1]["fold"] = 2
    assert type(env["protocol"]).parse(data).check_datasets(env["catalogs"]) == [
        "B: toy/split@v1 has 2 folds, not fold 2"
    ]
    data["datasets"][1].update(benchmark=None, fold=1)
    with pytest.raises(ValueError, match="fold: needs a benchmark"):
        type(env["protocol"]).parse(data)


def test_a_split_of_another_size_than_its_card_is_refused(env: dict[str, Any]) -> None:
    path = env["catalogs"][0] / "Toy-STR" / "card.yaml"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("size: 4", "size: 5", 1), encoding="utf-8")
    with pytest.raises(EvaluationError, match="split 'a' has 4 samples; its card states 5"):
        run(env)


def test_a_reused_run_is_checked_against_the_training_data(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, write_benchmark: Any
) -> None:
    said: list[str] = []
    first = run(env, progress=said.append)  # no card: the run is made, its check unknown
    assert first.record["leak_check"]["A"] == {
        "status": "unknown", "reasons": ["the model has no card"]
    }  # fmt: skip
    assert "A: test samples not compared with the training data: the model has no card" in said
    root = env["tmp"] / "core"
    write_benchmark(root, ["a/2"])
    monkeypatch.setattr(benchmarks, "core_root", lambda: root)
    env["model"].card = model_card(benchmark="toy/split@v1", part="train")
    with pytest.raises(EvaluationError, match=r"A: 1 test samples .* a/2"):
        run(env)  # the same run id: the stored predictions are checked
    env["model"].card = None
    assert run(env).id == first.id


def test_a_training_split_outside_the_variant_is_no_leak(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    path = env["catalogs"][0] / "Toy-STR" / "card.yaml"
    card = yaml.safe_load(path.read_text(encoding="utf-8"))
    card["splits"]["c"] = {"size": 2}  # an official split of which the copy has no file
    path.write_text(yaml.safe_dump(card, sort_keys=False), encoding="utf-8")
    root = env["tmp"] / "core" / "benchmarks" / "toy"
    root.mkdir(parents=True)
    parts = {"train": {"official": "c", "size": 2}, "test": {"official": "b", "size": 3}}
    doc = {
        "name": "toy/split", "version": "v1", "title": "Toy", "dataset": "lab/Toy-STR@v1",
        "defined_by": "[CITATION NEEDED]", "kind": "official", "folds": [{"parts": parts}],
    }  # fmt: skip
    (root / "split-v1.yaml").write_text(yaml.safe_dump(doc), encoding="utf-8")
    monkeypatch.setattr(benchmarks, "core_root", lambda: env["tmp"] / "core")
    env["model"].card = model_card(benchmark="toy/split@v1", part="train")
    made = run(env)
    assert made.metrics["datasets"]["B"]["n"] == 3
    (reason,) = made.record["leak_check"]["B"]["reasons"]
    assert "has no file of split c" in reason


def test_a_benchmark_missing_from_the_catalog(env: dict[str, Any]) -> None:
    env["model"].card = model_card("lab/Other@v1", benchmark="other/split@v1", part="train")
    made = run(env)
    assert made.metrics["datasets"]["A"]["n"] == 4  # another dataset: not looked up
    assert "lab/Other@v1, another dataset" in made.record["leak_check"]["A"]["reasons"][0]
    env["model"].card = model_card("lab/Toy-STR@v1", benchmark="toy/none@v1", part="train")
    with pytest.raises(EvaluationError, match=r"toy/none@v1, part train, .*catalog refresh"):
        run(env)


def test_a_run_in_shards_is_the_run_in_one_piece(env: dict[str, Any], tmp_path: Path) -> None:
    whole = run(env, store=RunStore(tmp_path / "one-piece"))
    assert run(env, shard=(2, 3)) is None and run(env, shard=(3, 3)) is None
    assert env["store"].get(whole.id) is None  # shard 1 is missing: no run yet
    root = env["store"].partial(whole.id) / "shards"
    for index in (2, 3):  # each shard predicted its positions only: I-1, I-1+N, ...
        for name in ("A", "B"):
            lines = (root / f"{index}-of-3" / f"{name}.jsonl").read_text(encoding="utf-8")
            records = [json.loads(line) for line in lines.splitlines()]
            assert records == whole.predictions(name)[index - 1 :: 3]
    with pytest.raises(EvaluationError, match="shards in progress"):
        run(env)  # a run in one piece would take the shard files into the run
    made = run(env, shard=(1, 3), batch_size=1)  # the last shard completes it
    assert made is not None and made.id == whole.id and made.metrics == whole.metrics
    for name in ("A", "B"):
        assert made.predictions(name) == whole.predictions(name)
    files = json.loads((made.path / "run.json").read_text(encoding="utf-8"))["files"]
    assert files == json.loads((whole.path / "run.json").read_text(encoding="utf-8"))["files"]
    assert not (made.path / "shards").exists()
    again = run(env, shard=(2, 3))  # a shard of a complete run reuses it
    assert again is not None and again.id == made.id and again.reused


def test_shards_on_two_machines_are_merged(env: dict[str, Any], tmp_path: Path) -> None:
    whole = run(env, store=RunStore(tmp_path / "one-piece"))
    other = RunStore(tmp_path / "other-machine")
    assert run(env, shard=(1, 3)) is None
    assert (
        run(env, store=other, shard=(2, 3)) is None and run(env, store=other, shard=(3, 3)) is None
    )
    report = merge_runs(other, env["store"])
    assert len(report.shards) == 6 and not report.conflicts  # shards 2 and 3: A, B, settings
    assert len(merge_runs(other, env["store"]).shards) == 0  # already there
    made = run(env, shard=(1, 3))  # any shard run again on the target finds all three
    assert made is not None and [s["shard"] for s in made.record["shards"]] == [1, 2, 3]
    assert made is not None and made.id == whole.id and made.metrics == whole.metrics
    for name in ("A", "B"):
        assert made.predictions(name) == whole.predictions(name)
    assert merge_runs(other, env["store"]).shards == []  # the target run is complete


def test_merged_shards_of_another_count_or_bytes_conflict(
    env: dict[str, Any], tmp_path: Path
) -> None:
    other = RunStore(tmp_path / "other-machine")
    assert run(env, shard=(1, 2)) is None
    assert run(env, store=other, shard=(1, 3)) is None
    rid = next(p.name for p in (other.root / ".partial").iterdir() if p.is_dir())
    assert merge_runs(other, env["store"]).conflicts == [f"{rid}/count"]
    third = RunStore(tmp_path / "third-machine")
    assert run(env, store=third, shard=(1, 2)) is None
    file = third.partial(rid) / "shards" / "1-of-2" / "A.jsonl"
    file.write_text(file.read_text(encoding="utf-8").replace("CAT", "BAT"), encoding="utf-8")
    report = merge_runs(third, env["store"])
    assert report.conflicts == [f"{rid}/1-of-2/A.jsonl"] and report.shards == []
    (third.partial(rid) / "shards" / "1-of-2" / "B.jsonl").unlink()
    with env["store"].lock(f"{rid}.shard-1-of-2"):  # a shard running on the target: skipped
        assert merge_runs(third, env["store"]).conflicts == []
    zero = RunStore(tmp_path / "zero")
    (zero.partial(rid) / "shards").mkdir()
    (zero.partial(rid) / "shards" / "count").write_text("0", encoding="utf-8")
    assert merge_runs(zero, env["store"]).invalid == [f"{rid}/count"]
    empty = RunStore(tmp_path / "empty")
    (empty.partial(rid) / "shards").mkdir()
    (empty.partial(rid) / "shards" / "count").write_text("2", encoding="utf-8")
    fresh = RunStore(tmp_path / "fresh")
    assert merge_runs(empty, fresh).shards == []
    assert not (fresh.root / ".partial" / rid / "shards").exists()  # no unused claim is left


def test_a_shard_refused_for_its_training_data_leaves_nothing(env: dict[str, Any]) -> None:
    folder = env["tmp"] / "trained"
    folder.mkdir()
    env["model"].loaded_from = "file://" + folder.as_posix()
    data = [{"dataset": "lab/Toy-STR@v1", "split": "b", "ids": None}]  # the second dataset
    record = folder / "training.json"
    record.write_text(json.dumps({"init": "scratch", "data": data}), encoding="utf-8")
    for shard in ((1, 2), None):  # in one piece: the same reason, not "shards in progress"
        with pytest.raises(EvaluationError, match="B: split b is the training data"):
            run(env, shard=shard)
        partial = env["store"].root / ".partial"
        assert not partial.exists() or not [p for p in partial.iterdir() if p.is_dir()]
    record.unlink()
    assert not run(env).reused  # the run id is free


def test_shards_of_another_count_are_refused(env: dict[str, Any]) -> None:
    assert run(env, shard=(1, 2)) is None
    with pytest.raises(EvaluationError, match="shards of another count"):
        run(env, shard=(1, 3))
    rid = next(p.name for p in (env["store"].root / ".partial").iterdir() if p.is_dir())
    assert not (
        env["store"].partial(rid) / "shards" / "1-of-3"
    ).exists()  # refused before predicting
    with pytest.raises(ValueError, match="1 <= I <= N"):
        run(env, shard=(0, 3))


def test_a_protocol_that_does_not_match_its_datasets_is_refused(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Protocol, "check_datasets", lambda self, catalogs=None: ["A: wrong part"])
    with pytest.raises(EvaluationError, match="does not match its datasets: A: wrong part"):
        run(env)


def test_a_run_records_its_code_and_a_reuse_by_other_code_warns(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    first = run(env)
    assert first.record["code"] == {"commit": None, "dirty": None}
    monkeypatch.setattr("tysirai.eval.evaluator.code", lambda: {"commit": "def", "dirty": False})
    said: list[str] = []
    assert run(env, progress=said.append).id == first.id  # another commit, no changes
    assert any("the code now is def;" in line for line in said), said
    monkeypatch.setattr("tysirai.eval.evaluator.code", lambda: {"commit": None, "dirty": True})
    said.clear()
    run(env, progress=said.append)
    assert any("the code now is None with changes" in line for line in said), said


def test_the_code_of_a_checkout() -> None:
    from tysirai.runs.provenance import code

    found = code()
    assert set(found) == {"commit", "dirty", "sources"} and len(found["sources"]) == 64
    root = Path(__file__).resolve().parents[2]
    if shutil.which("git") and (root / ".git").exists():  # this test runs from a checkout
        assert len(found["commit"]) in (40, 64)  # SHA-1 or SHA-256 object names
        assert isinstance(found["dirty"], bool)
    else:
        assert found["commit"] is None and found["dirty"] is None


def test_the_check_of_an_evaluation_that_can_run(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.check import check_evaluation

    config = {"catalogs": [str(c) for c in env["catalogs"]]}
    home = env["tmp"] / "home"
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    monkeypatch.setattr("tysirai.api.load", lambda *a, **k: env["model"])
    monkeypatch.setattr("tysirai.eval.protocol.load_protocol", lambda *a, **k: env["protocol"])

    def check() -> dict[str, Any]:
        return {c.area: c for c in check_evaluation("lab/M@v1", "toy/bench@v1", device="cpu")}

    found = check()
    assert found["one batch"].status == "ok" and "not in the store" in found["run"].detail
    assert found["training data"].status == "not checked"  # the model has no card
    assert not (env["tmp"] / "runs").exists()
    said = iter(["selected", "unknown"])  # of the two datasets
    with monkeypatch.context() as patch:
        patch.setattr(
            "tysirai.eval.evaluator._leak_check",
            lambda *a: {"status": next(said), "reasons": ["why"]},
        )
        chosen = check()["training data"]
    assert chosen.status == "warn" and "not a test score" in (chosen.fix or "")
    assert chosen.detail == "selected for A (why), unknown for B (why)"
    made = run(env)
    assert found["run"].detail.startswith(f"run {made.id} ")  # the id that evaluate gives
    assert "is in the store" in check()["run"].detail
    (env["copy"] / "data/a-00000-of-00001.parquet").unlink()
    assert check()["one batch"].status != "ok"


def test_an_exported_file_has_its_own_run(env: dict[str, Any]) -> None:
    before = run(env)
    model = GraphModel(GRAPH)
    model.executor.stand_ins["reader"] = lambda values: values.update(
        {"reader:labels": ["CAT"] * len(values["images"])}
    )
    model.export = {"format": "onnx", "sha256": "0" * 64, "engine": "onnxruntime 1.0"}
    made = run({**env, "model": model}, device=None)  # the CPU, also where there is a GPU
    assert made.id != before.id and not made.reused
    assert {r["prediction"] for r in made.predictions("A")} == {"CAT"}
    assert made.record["settings"]["device"] == "cpu"
    assert made.record["settings"]["engine"] == "onnxruntime 1.0"
    assert made.record["model"]["export"] == {"format": "onnx", "sha256": "0" * 64}
    assert made.record["complexity"] is None  # it counts the network of the graph
    assert run(env).id == before.id  # the original keeps its own run
    limited = run({**env, "model": model}, limit=2, shard=(1, 2))
    assert limited is None and run({**env, "model": model}, limit=2, shard=(2, 2)) is not None
    with pytest.raises(EvaluationError, match="runs on the CPU"):
        run({**env, "model": model}, device="cuda")


@pytest.fixture
def plugin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """An installed distribution `acme-private` with a node and a metric."""
    import importlib

    from tysirai.core.registry import REGISTRY
    from tysirai.eval.metrics import card

    site = tmp_path / "site"
    folder = site / "acme_plugin"
    folder.mkdir(parents=True)
    (folder / "__init__.py").write_text(
        "def exact(protocol, records):\n"
        "    return [float(r['prediction'] == r['label']) for r in records]\n",
        encoding="utf-8",
    )
    (folder / "nodes.py").write_text(
        "from tysirai.core.registry import register_node\n"
        f"from {__name__} import Reader\n"
        "@register_node('plugtest.Reader@1')\n"
        "class PluginReader(Reader):\n    pass\n"
        "class ByPath(Reader):\n    pass\n",
        encoding="utf-8",
    )
    data = yaml.safe_load(
        (Path(card.__file__).parent / "cards" / "word_accuracy.yaml").read_text(encoding="utf-8")
    )
    data |= {"name": "exact", "title": "Exact", "per_sample": "exact", "missing": "excluded",
             "aggregate": "mean", "scorer": "acme_plugin:exact"}  # fmt: skip
    data.pop("protocol_name", None)
    (folder / "exact.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    info = site / "acme_private-1.2.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: acme-private\nVersion: 1.2\n", encoding="utf-8"
    )
    (info / "entry_points.txt").write_text(
        "[tysirai.nodes]\nacme = acme_plugin.nodes\n[tysirai.metrics]\nacme = acme_plugin\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(site))
    card._registry.cache_clear()
    importlib.import_module("acme_plugin.nodes")
    yield folder
    REGISTRY._nodes.pop("plugtest.Reader")
    for name in ("acme_plugin", "acme_plugin.nodes"):
        sys.modules.pop(name, None)
    card._registry.cache_clear()


@pytest.mark.parametrize("shards", [False, True])
def test_a_reuse_after_an_edit_of_a_plugin_warns(
    env: dict[str, Any], plugin: Path, shards: bool
) -> None:
    graph = copy.deepcopy(GRAPH)
    graph["nodes"]["reader"]["type"] = "plugtest.Reader@1"
    env["model"] = GraphModel(graph)
    data = env["protocol"].model_dump(mode="json", exclude_none=True)
    env["protocol"] = Protocol.parse(data | {"metrics": ["word_accuracy", "exact"]})
    if shards:
        run(env, shard=(1, 2))
    first = run(env, shard=(2, 2)) if shards else run(env)
    (entry,) = first.record["plugins"]
    assert entry["nodes"] == ["plugtest.Reader@1"] and entry["metrics"] == ["exact@1"]
    assert entry["version"] == "1.2" and len(entry["sha256"]) == 64
    assert all(s["plugins"] == [entry] for s in first.record.get("shards", []))
    text = (first.path / "run.json").read_text(encoding="utf-8")
    assert "acme" not in text  # a run folder is published as it is
    said: list[str] = []
    assert run(env, progress=said.append).id == first.id
    assert not any("other sources" in line for line in said), said
    nodes = plugin / "nodes.py"
    nodes.write_text(nodes.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
    assert run(env, progress=said.append).id == first.id
    (warned,) = [line for line in said if "other sources" in line]
    assert "exact@1, plugtest.Reader@1;" in warned


def test_the_packages_that_count_as_plugins(env: dict[str, Any], plugin: Path) -> None:
    from tysirai.runs.plugins import changed, plugins

    nodes = {
        "a": {"type": "acme_plugin.nodes.ByPath", "inputs": {"images": "images"}},
        "b": {"type": "torch.nn.Identity", "inputs": {"x": "images"}},
    }
    model = GraphModel({**GRAPH, "nodes": nodes, "outputs": {"text:labels": "a:labels"}})
    (entry,) = plugins([model.graph], [("text", "word_accuracy")])
    assert entry["nodes"] == ["ByPath"] and entry["metrics"] == []  # not its import path
    assert changed({}, [entry]) == []  # a record made before the field existed
    (own,) = plugins([env["model"].graph])  # this test file: a module without a distribution
    assert own["nodes"] == ["evaltest.Reader@1"] and own["version"] is None


def test_a_run_in_shards_records_the_settings_of_each_shard(env: dict[str, Any]) -> None:
    assert run(env, shard=(1, 2), batch_size=1) is None
    made = run(env, shard=(2, 2), batch_size=3)
    shards = made.record["shards"]
    assert [s["shard"] for s in shards] == [1, 2]
    assert [s["settings"]["batch_size"] for s in shards] == [1, 3]
    assert all(s["environment"]["python"] and "dirty" in s["code"] for s in shards)
    assert not (made.path / "shards.json").exists()  # in the record, not a file of the run


def test_a_reuse_with_other_settings_says_so(env: dict[str, Any]) -> None:
    run(env, batch_size=2)
    said: list[str] = []
    run(env, batch_size=4, progress=said.append)
    assert any("batch size 2; this call asked for cpu and 4" in line for line in said), said


def test_the_cases_the_leak_check_cannot_decide_are_unknown(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, write_benchmark: Any
) -> None:
    from tysirai.eval.evaluator import _leak_check

    root = env["tmp"] / "core"
    write_benchmark(root, ["c/0"])
    monkeypatch.setattr(benchmarks, "core_root", lambda: root)
    srcs = [SimpleNamespace(card=SimpleNamespace(name="lab/Toy-STR", version="v2"))]
    srcs[0].copy = SimpleNamespace(variant="default")
    card = SimpleNamespace(lineage=SimpleNamespace(training_data="undisclosed"))
    model: Any = SimpleNamespace(card=card, executor=SimpleNamespace(keys={}))
    assert _leak_check(model, srcs, Names()) == {
        "status": "unknown", "reasons": ["the card says its training data is undisclosed"]
    }  # fmt: skip
    model.card = model_card()  # no benchmark part
    check = _leak_check(model, srcs, Names())
    assert check["status"] == "unknown" and "without a benchmark part" in check["reasons"][0]
    model.card = model_card(benchmark="toy/split@v1", part="train")  # a part of v1, v2 is read
    assert _leak_check(model, srcs, Names()) == {
        "status": "unknown", "reasons": ["part train of toy/split@v1 is on lab/Toy-STR@v1"]
    }  # fmt: skip
    model.card = model_card("lab/Toy-STR@v2", benchmark="toy/split@v1", part="train")
    assert _leak_check(model, srcs, Names()) == {  # declared on v2, the part is of v1
        "status": "unknown",
        "reasons": ["trained on lab/Toy-STR@v2; toy/split@v1 is on lab/Toy-STR@v1"],
    }
    model.card = SimpleNamespace(lineage=SimpleNamespace(training_data=[]))  # trained on nothing
    assert _leak_check(model, srcs, Names()) == {"status": "checked"}


def test_a_withdrawn_dataset_is_refused_unless_allowed(env: dict[str, Any]) -> None:
    from tysirai.data.loaders import (
        DeprecatedDatasetWarning,
        WithdrawnDatasetError,
        allowing_withdrawn,
    )

    path = env["catalogs"][0] / "Toy-STR" / "card.yaml"
    card = yaml.safe_load(path.read_text(encoding="utf-8"))
    card["governance"]["status"] = "withdrawn"
    path.write_text(yaml.safe_dump(card, sort_keys=False), encoding="utf-8")
    with pytest.raises(WithdrawnDatasetError, match="withdrawn"):
        run(env)
    with allowing_withdrawn(), pytest.warns(DeprecatedDatasetWarning, match="withdrawn"):
        made = run(env)
    terms = made.record["terms"]["A"]
    assert terms == {
        "dataset": "lab/Toy-STR@v1", "status": "withdrawn", "access": "public",
        "allowed_uses": ["research"],
    }  # fmt: skip
    from tysirai import service
    from tysirai.data.loaders import check_withdrawn
    from tysirai.runs.explore import samples

    with pytest.raises(service.UsageError, match="allow_withdrawn must be true or false"):
        service.evaluate("lab/Toy@v1", "x@v1", allow_withdrawn="false")  # type: ignore[arg-type]
    with pytest.warns(DeprecatedDatasetWarning):  # the samples of a run made: still shown
        assert samples(made, catalogs=env["catalogs"], protocol=env["protocol"])[1]
    with pytest.raises(WithdrawnDatasetError):  # what a training run checks before writing
        check_withdrawn("lab/Toy-STR@v1", env["catalogs"])


def test_a_deprecated_dataset_warns(env: dict[str, Any]) -> None:
    from tysirai.data.loaders import DeprecatedDatasetWarning

    path = env["catalogs"][0] / "Toy-STR" / "card.yaml"
    card = yaml.safe_load(path.read_text(encoding="utf-8"))
    card["governance"]["status"] = "deprecated"
    path.write_text(yaml.safe_dump(card, sort_keys=False), encoding="utf-8")
    with pytest.warns(DeprecatedDatasetWarning, match="deprecated"):
        run(env)


def test_a_label_mask_outside_its_copy_is_refused(tmp_path: Path) -> None:
    from tysirai.eval.evaluator import EvaluationError, _check_masks

    copy = tmp_path / "copy"
    copy.mkdir()
    src: Any = SimpleNamespace(copy=SimpleNamespace(root=str(copy)), card=None, size=1)
    entry = SimpleNamespace(name="seg")
    with pytest.raises(EvaluationError, match="is not in its copy"):
        _check_masks(entry, [src], [tmp_path / "elsewhere.png"], None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "write",
    [
        lambda p: p.data.add_(1.0),
        lambda p: p.data.copy_(p.data + 1.0),
        lambda p: p.data.numpy().__iadd__(1.0),
        lambda p: p.detach().numpy().__iadd__(1.0),
    ],
    ids=["data", "data-copy", "data-numpy", "detach-numpy"],
)
def test_a_write_beside_the_version_counter_is_a_new_run(env: dict[str, Any], write: Any) -> None:
    """#754: the stored run of the old weights is not given for the changed ones."""
    env["model"] = GraphModel(GRAPH)
    first = run(env)
    write(env["model"].executor.state_dict(keep_vars=True)["nodes.reader.shift"])
    assert run(env).id != first.id


def test_a_checked_run_is_hashed_again_only_when_a_file_changes(
    env: dict[str, Any], monkeypatch
) -> None:
    """#486: `check_run` keeps its result per folder while the files keep their size and time."""
    import os

    from tysirai.runs import store

    made = run(env)
    calls = {"n": 0}
    real = store.sha256_file

    def counting(path: Path) -> str:
        calls["n"] += 1
        return real(path)

    monkeypatch.setattr(store, "sha256_file", counting)
    store._CHECKED.clear()
    record = check_run(made.path)
    hashed = calls["n"]
    assert hashed > 0 and check_run(made.path) == record and calls["n"] == hashed
    target = made.path / "metrics.json"
    text = target.read_text(encoding="utf-8")
    target.write_text(text.replace("1", "2", 1), encoding="utf-8")
    st = target.stat()
    os.utime(target, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    with pytest.raises(RunError, match="files differ"):
        check_run(made.path)


def test_a_trained_folder_is_checked_by_its_training_record(env: dict[str, Any]) -> None:
    folder = env["tmp"] / "trained"
    folder.mkdir()
    env["model"].loaded_from = "file://" + folder.as_posix()

    def trained_on(
        split: str, ids: str | None = None, init: str = "scratch", chosen: str | None = None
    ) -> None:
        data = [{"dataset": "lab/Toy-STR@v1", "split": split, "ids": ids}]
        on = [{"dataset": "lab/Toy-STR@v1", "split": chosen, "ids": None}] if chosen else []
        record = json.dumps({"init": init, "data": data, "selected_on": on})
        (folder / "training.json").write_text(record, encoding="utf-8")

    trained_on("train")  # a split that is not scored: ids are unique in a card
    made = run(env, store=RunStore(env["tmp"] / "s1"))
    assert made.record["leak_check"]["A"] == {"status": "checked"}
    trained_on("train", init="loaded")  # the data of the starting weights is not known
    made = run(env, store=RunStore(env["tmp"] / "s4"))
    assert "started from other weights" in made.record["leak_check"]["A"]["reasons"][0]
    trained_on("train", chosen="a")  # the epoch was chosen on a scored split (#758)
    said: list[str] = []
    made = run(env, store=RunStore(env["tmp"] / "s5"), progress=said.append)
    assert made.record["leak_check"]["A"]["status"] == "selected"
    assert "selected on split a" in made.record["leak_check"]["A"]["reasons"][0]
    assert any("not a test score" in line for line in said)
    assert made.record["leak_check"]["B"] == {"status": "checked"}
    trained_on("a", ids="0f")  # a part of the scored split, by an ids file: not compared
    made = run(env, store=RunStore(env["tmp"] / "s2"))
    assert made.record["leak_check"]["A"]["status"] == "unknown"
    assert "a part of split a" in made.record["leak_check"]["A"]["reasons"][0]
    assert made.record["leak_check"]["B"] == {"status": "checked"}
    trained_on("a")  # the whole scored split
    with pytest.raises(EvaluationError, match="split a is the training data of the model"):
        run(env, store=RunStore(env["tmp"] / "s3"))


def test_a_published_model_is_checked_by_the_record_of_its_repository(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1181: `training.json` beside the versions, as `scripts/training_cards.py` writes it."""
    note: dict[str, Any] = {}
    asked: list[str] = []
    failure: list[Exception] = []
    stores: list[Path] = []

    class Host:
        name = "hub"

        def read_note(self, repo: str, rel: str) -> bytes | None:
            asked.append(f"{repo}/{rel}")
            if failure:
                raise failure[0]
            return json.dumps(note).encode() if note else None

    monkeypatch.setattr("tysirai.hosts.resolver.open_hosts", lambda: [Host()])
    model = env["model"]
    model.loaded_from = "lab/Toy@v2"
    model.provenance = {"name": "lab/Toy@v2", "host": "hub", "revision": "r", "files": {}}
    model.card = model_card("lab/Web@v1")

    def leaks() -> dict[str, Any]:
        model.training_record = None  # a model loaded again, and no stored run
        stores.append(env["tmp"] / f"s{len(stores)}")
        return run(env, store=RunStore(stores[-1])).record["leak_check"]

    def checked(train: str, val: str | None = None, **changed: Any) -> dict[str, Any]:
        def split(name: str) -> list[dict[str, Any]]:
            return [{"dataset": "lab/Toy-STR@v1", "split": name, "ids": None}]

        data = {"train": split(train), "val": split(val) if val else []}
        recipe = {"recipe": "probe/1", "data": data, "select": "accuracy"} | changed
        note.update(schema="training-record/1", model="lab/Toy", version="v2", recipe=recipe)
        return leaks()

    plain = leaks()  # no record: as the card says
    assert plain["A"]["status"] == "unknown" and asked == ["lab/Toy/training.json"]
    assert checked("train") == plain  # the card names the data of the encoder
    found = checked("train", val="a")
    assert found["A"]["status"] == "selected" and found["B"] == plain["B"]
    assert "selected on split a" in found["A"]["reasons"][0]
    training = {"recipe": "recipe/1", "select": None}
    assert checked("train", val="a", **training) == plain  # it chose nothing
    del note["recipe"]["select"]  # the record has the recipe as it is in its file
    model.card = None
    assert leaks()["A"] == {"status": "checked"}  # `init` is scratch by default
    note["recipe"]["recipe"] = "probe/1"  # `select` has a default: `C` was chosen on split a
    assert leaks()["A"]["status"] == "selected"
    model.card = SimpleNamespace(lineage=SimpleNamespace(training_data=[]))
    said: list[str] = []
    local = PermissionError(13, "Permission denied", "/home/someone/.cache/note")
    for error, why in ((HostError("the host is busy"), "host is busy"), (local, "PermissionError")):
        failure[:] = [error]
        model.training_record = None
        made = run(env, store=RunStore(env["tmp"] / f"f{len(asked)}"), progress=said.append)
        found = made.record["leak_check"]["A"]
        assert found["status"] == "unknown" and why in found["reasons"][0]
        assert sum(why in line for line in said) == 2  # one line per dataset
        assert "someone" not in json.dumps(made.record)  # no local path in a published run
    failure.clear()
    model.card = model_card("lab/Web@v1")
    with pytest.raises(EvaluationError, match="split a is the training data of the model"):
        checked("a")
    note["version"] = "v1"  # the record of another version
    assert leaks() == plain
    note.update(version="v2", recipe={})
    assert "not complete" in leaks()["A"]["reasons"][0]
    training = {"recipe": {"data": {"train": [{"dataset": "lab/Toy-STR@v1", "split": "a"}]}}}
    note.update(model="LAB/toy", **training)  # the Hub ignores the case of a name
    with pytest.raises(EvaluationError, match="split a is the training data of the model"):
        leaks()

    folder = env["tmp"] / "copy"  # a local copy of the repository, with its card and the record
    folder.mkdir()
    (folder / "training.json").write_text(json.dumps(note), encoding="utf-8")
    model.loaded_from = "file://" + folder.as_posix()
    used = model.card.lineage
    model.card = SimpleNamespace(name="lab/Toy", version="v2", lineage=used)
    with pytest.raises(EvaluationError, match="split a is the training data of the model"):
        leaks()
    model.card = SimpleNamespace(name="lab/Toy", version="v1", lineage=used)
    assert leaks() == plain
    for damaged in ("{", '{"data": [{}]}'):
        (folder / "training.json").write_text(damaged, encoding="utf-8")
        found = leaks()["A"]
        assert found["status"] == "unknown" and "training.json of the model" in found["reasons"][0]


@register_node("evaltest.Keeps@1")
class Keeps(Node):
    """Gives the labels as they are, and keeps a tensor that is saved but is no parameter."""

    inputs: ClassVar[dict[str, Port]] = {"labels": Text("B", semantic="text")}
    outputs: ClassVar[dict[str, Port]] = {"labels": Text("B", semantic="text")}

    def __init__(self, persistent: bool) -> None:
        super().__init__()
        self.register_buffer("kept", torch.ones(1), persistent=persistent)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"labels": inputs["labels"]}


def test_the_weights_of_a_stack_outside_its_components_are_not_known(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1181: a saved tensor and the weights that a node fetches are weights too. A component
    that was changed before it was put into the stack stays a changed one."""
    from tysirai.core.compose import compose
    from tysirai.eval.evaluator import _leak_check, resolve_sources

    folder = GraphModel(GRAPH).save_pretrained(env["tmp"] / "reader")
    (folder / "training.json").write_text('{"data": []}', encoding="utf-8")

    def stack(source: str, persistent: bool = False) -> dict[str, Any]:
        read = {"type": "graph", "source": source, "inputs": {"images": "images"}}
        keep = {
            "type": "evaltest.Keeps@1",
            "args": {"persistent": persistent},
            "inputs": {"labels": "read:text:labels"},
        }
        nodes = {"read": read, "keep": keep}
        return {**GRAPH, "nodes": nodes, "outputs": {"text:labels": "keep:labels"}}

    srcs = resolve_sources(env["protocol"], Registry(), env["catalogs"])[0][1]

    def leaks(model: Any) -> dict[str, Any]:
        return _leak_check(model, srcs, Names())

    source = "file://" + folder.as_posix()
    none = {"status": "unknown", "reasons": ["the model has no card"]}
    assert leaks(tysirai.build(stack(source))) == {"status": "checked"}
    assert leaks(tysirai.build(stack(source, persistent=True))) == none
    with monkeypatch.context() as patch:
        patch.setattr(Keeps, "fetches", True)
        assert leaks(tysirai.build(stack(source))) == none

    inner = tysirai.build(stack(source))
    with torch.no_grad():
        inner.executor.node("read__reader").shift.add_(0.01)
    (why,) = leaks(compose(stack("lab/Inner@v1"), lambda _: inner))["reasons"]
    assert why.startswith("component read.read: its weights were changed")
    assert inner.component_records["read"].changed is False  # the model given is as it was


def test_the_components_of_a_stack_are_checked(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """#1181: by their own records, each with the name of the component."""
    folder = GraphModel(GRAPH).save_pretrained(env["tmp"] / "reader")

    def trained(split: str, chosen: list[str]) -> None:
        def splits(names: list[str]) -> list[dict[str, Any]]:
            return [{"dataset": "lab/Toy-STR@v1", "split": n, "ids": None} for n in names]

        record = {"init": "scratch", "data": splits([split]), "selected_on": splits(chosen)}
        (folder / "training.json").write_text(json.dumps(record), encoding="utf-8")

    def stack(source: str, nodes: dict[str, Any] | None = None) -> dict[str, Any]:
        read = {"type": "graph", "source": source, "inputs": {"images": "images"}}
        out = {"text:labels": "read:text:labels"}
        return {**GRAPH, "nodes": {"read": read, **(nodes or {})}, "outputs": out}

    def leaks(model: Any) -> dict[str, Any]:
        store = RunStore(env["tmp"] / f"s{len(list(env['tmp'].glob('s*')))}")
        env["model"] = model
        return run(env, store=store).record["leak_check"]

    source = "file://" + folder.as_posix()
    outer = tysirai.build(stack(source)).save_pretrained(env["tmp"] / "outer")
    nested = "file://" + outer.as_posix()
    trained("train", [])
    assert leaks(tysirai.build(stack(source))) == {n: {"status": "checked"} for n in "AB"}
    trained("train", ["a"])
    found = leaks(tysirai.build(stack(source)))
    why = "component read: the model was selected on split a, which is scored here"
    assert found == {"A": {"status": "selected", "reasons": [why]}, "B": {"status": "checked"}}
    trained("a", [])
    with pytest.raises(EvaluationError, match="component read: A: split a is the training data"):
        leaks(tysirai.build(stack(source)))
    (folder / "training.json").unlink()
    found = leaks(tysirai.build(stack(source)))
    assert found["A"]["reasons"] == ["component read: the model has no card"]

    # saved: the record of a local component is not in the file, that of a published one is read
    kept = "it was a local model when the stack was saved; its training data is not kept"
    assert leaks(tysirai.load(nested))["A"]["reasons"] == [f"component read: {kept}"]
    found = leaks(tysirai.build(stack(nested)))
    assert found["A"]["reasons"] == [f"component read.read: {kept}"]
    model = tysirai.load(nested)
    model.card = SimpleNamespace(lineage=SimpleNamespace(training_data=[]))
    assert leaks(model)["A"] == {"status": "checked"}  # the card speaks for the whole stack
    model = tysirai.load(nested)
    model.component_records["read"].changed = True
    assert "weights were changed" in leaks(model)["A"]["reasons"][1]
    trained("train", [])
    model = tysirai.build(stack(source))  # trained further in memory: nothing was written
    with torch.no_grad():
        model.executor.node("read__reader").shift.add_(0.01)
    (why,) = leaks(model)["A"]["reasons"]
    assert why.startswith("component read: its weights were changed")

    def published() -> Any:
        model = tysirai.load(nested)
        given = {"name": "lab/Toy@v2", "host": "hub", "revision": "r", "files": {}}
        model.component_provenance["read"] = given
        return model

    note = {"data": {"train": [{"dataset": "lab/Toy-STR@v1", "split": "a"}]}}
    record = {"schema": "training-record/1", "model": "lab/Toy", "version": "v2", "recipe": note}
    host = SimpleNamespace(
        name="hub", read_file=lambda resolved, rel: resolved.files[rel],
        read_note=lambda *_: json.dumps(record).encode(),
    )  # fmt: skip
    files: dict[str, bytes] = {}
    version = SimpleNamespace(repo="lab/Toy", version="v2", files=files)
    monkeypatch.setattr("tysirai.hosts.resolver.open_hosts", lambda: [host])
    monkeypatch.setattr("tysirai.api.resolve_ref", lambda *_: (host, version))
    card = model_card("lab/Web@v1")
    card.backends, card.backend = None, lambda _: "torch"  # its files are at the root
    monkeypatch.setattr("tysirai.api.read_card", lambda *_: card)
    with pytest.raises(EvaluationError, match="component read: A: split a is the training data"):
        leaks(published())
    record["version"] = "v1"  # of another version: only the card is left
    found = leaks(published())["A"]["reasons"]
    assert len(found) == 1 and found[0].startswith("component read: trained on lab/Web@v1")

    own = {"data": [{"dataset": "lab/Toy-STR@v1", "split": "a", "ids": None}]}
    files["training.json"] = json.dumps(own).encode()  # in the version, as `tysirai train` writes
    with pytest.raises(EvaluationError, match="component read: A: split a is the training data"):
        leaks(published())
    del files["training.json"]
    files["tysirai.json"] = (outer / "tysirai.json").read_bytes()  # it is a stack too
    model = tysirai.build(stack(nested)).save_pretrained(env["tmp"] / "deep")

    def deep() -> Any:
        given = {"name": "lab/Toy@v2", "host": "hub", "revision": "r", "files": {}}
        made = tysirai.load("file://" + model.as_posix())
        made.component_provenance["read"] = given
        return made

    assert leaks(deep())["A"]["reasons"] == found  # its card names the training data of the whole
    monkeypatch.setattr("tysirai.api.read_card", lambda *_: None)
    assert f"component read.read: {kept}" in leaks(deep())["A"]["reasons"]
    files.clear()

    def busy(*_: Any) -> Any:
        raise HostError("the host is busy")

    monkeypatch.setattr("tysirai.api.resolve_ref", busy)
    (why,) = leaks(published())["A"]["reasons"]
    assert why.startswith("component read: ") and "the host is busy" in why


@register_node("evaltest.CutReader@1")
class CutReader(Reader):
    """The reader, with the answers DOG cut by a token limit."""

    outputs: ClassVar[dict[str, Port]] = {
        "labels": Text("B", semantic="text"),
        "cut": Tensor("B", dtype="bool", semantic="text.cut"),
    }

    def forward(self, **inputs: Any) -> dict[str, Any]:
        labels = super().forward(**inputs)["labels"]
        return {"labels": labels, "cut": torch.tensor([word == "DOG" for word in labels])}


def test_cut_answers_are_recorded_and_counted(
    env: dict[str, Any], tmp_path: Path, monkeypatch
) -> None:
    """#825: `cut` in the records, the same count in one piece, resumed and in shards."""
    from tysirai.eval import evaluator

    plain = run(env, store=RunStore(tmp_path / "plain"))
    assert "cut" not in plain.metrics
    assert not any("cut" in r for name in ("A", "B") for r in plain.predictions(name))
    nodes = {"reader": {"type": "evaltest.CutReader@1", "inputs": {"images": "images"}}}
    outputs = {"text:labels": "reader:labels", "text:cut": "reader:cut"}
    env["model"] = GraphModel(GRAPH | {"nodes": nodes, "outputs": outputs})
    seen: list[str] = []
    whole = run(env, store=RunStore(tmp_path / "one-piece"), progress=seen.append)
    assert whole.metrics["cut"] == {"A": 1, "B": 1}
    assert "A: 1 of 4 answers were cut by their token limit" in seen
    assert [r.get("cut") for r in whole.predictions("A")] == [None, True, None, None]
    assert whole.metrics["datasets"] == plain.metrics["datasets"]  # the scores do not change

    for shard in ((1, 2), (2, 2)):
        made = run(env, store=RunStore(tmp_path / "shards"), shard=shard)
    assert made is not None and made.metrics == whole.metrics

    calls = {"n": 0}
    real = evaluator._predict

    def failing(*args: Any) -> list[str]:
        calls["n"] += 1
        if calls["n"] == 3:  # dataset A is done, with its cut answer
            raise RuntimeError("interrupted")
        return real(*args)

    monkeypatch.setattr(evaluator, "_predict", failing)
    with pytest.raises(RuntimeError, match="interrupted"):
        run(env)
    monkeypatch.setattr(evaluator, "_predict", real)
    assert run(env).metrics == whole.metrics


@pytest.mark.parametrize("kind", ["text", "audio"])
def test_an_input_that_is_no_image_or_video_is_refused_before_the_model(
    env: dict[str, Any], kind: str
) -> None:
    (file,) = (env["catalogs"][0] / "Toy-STR").glob("*.yaml")
    card = yaml.safe_load(file.read_text(encoding="utf-8"))
    card["samples"]["media"]["image"] = kind
    file.write_text(yaml.safe_dump(card), encoding="utf-8")
    problems = env["protocol"].check_datasets(env["catalogs"])
    assert len(problems) == 2 and problems[0].startswith("A: ")
    assert f"the input 'images' reads 'image' of lab/Toy-STR, which is {kind}" in problems[0]
    with pytest.raises(EvaluationError, match=f"'images' .* which is {kind}"):
        evaluate("lab/No-Such-Model", env["protocol"], catalogs=env["catalogs"])


@pytest.mark.parametrize("given", [{"backend": "onnx"}, {"task": "toy/str"}])
def test_a_named_build_is_not_loaded_for_a_protocol_that_does_not_fit(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch, given: dict[str, str]
) -> None:
    from tysirai import api, service

    monkeypatch.setattr("tysirai.eval.protocol.load_protocol", lambda *a: env["protocol"])
    monkeypatch.setattr(api, "load", lambda *a, **k: pytest.fail("the model was loaded"))
    monkeypatch.setattr(
        Protocol, "check_datasets", lambda self, catalogs=None: [d.name for d in self.datasets]
    )
    with pytest.raises(service.ServiceError, match=r"does not match its datasets: B$"):
        service.evaluate("lab/Model", "toy/bench", datasets=["B"], **given)


@pytest.mark.parametrize(
    ("made", "way"),
    [
        ({"from": ["label"], "join": True}, "join"),
        ({"from": "label", "map": {"a": "b"}}, "map"),
        ({"from": "label", "bins": {"low": [0, 1]}}, "bins"),
        ({"from": "image", "apply": "image.gray@1"}, None),  # it may give an image
    ],
)
def test_an_input_made_of_labels_is_refused_before_the_model(
    env: dict[str, Any], made: dict[str, Any], way: str | None
) -> None:
    data = env["protocol"].model_dump(mode="json", by_alias=True, exclude_none=True)
    data["inputs"] = {"images": "made"}
    for one in data["datasets"]:
        one["fields"] = {"made": made}
    problems = Protocol.model_validate(data).check_datasets(env["catalogs"])
    if way is None:
        assert problems == []
        return
    assert len(problems) == 2
    assert f"reads 'made' of lab/Toy-STR, which is made by {way};" in problems[0]
