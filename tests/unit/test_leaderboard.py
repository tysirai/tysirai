"""Board specifications and the build of a board from runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from test_evaluator import env, run  # noqa: F401  (fixtures shared with the evaluator tests)
from typer.testing import CliRunner

from tysirai.catalog.cards import Cluster
from tysirai.catalog.tiers import find_card
from tysirai.cli.main import app
from tysirai.eval.evaluator import evaluate
from tysirai.eval.protocol import Protocol
from tysirai.eval.stats import NoCommonSamples
from tysirai.hosts.integrity import sha256_file
from tysirai.models.cards import ModelCard
from tysirai.runs.leaderboard import (
    BOARD_RESULTS,
    BoardError,
    BoardSpec,
    PublishedModel,
    build_board,
    paper_links,
)
from tysirai.runs.leaderboard.build import hashed_id
from tysirai.runs.store import RunStore

FILES = {"config.json": "a" * 64, "model.safetensors": "b" * 64}
CARD = {
    "name": "lab/toy",
    "version": "v1",
    "kind": "hosted",
    "task": "str/recognition",
    "interface": {"inputs": {"images": "image"}},
    "lineage": {
        "paper": 'Doe, "A Toy Reader", ICCV 2019, arXiv:1904.01906',
        "original_code": "https://example.org/toy",
    },
    "licenses": {"code": "MIT", "weights": "MIT", "training_data": "unknown"},
}


def spec(**changes: Any) -> BoardSpec:
    data = {
        "name": "toy",
        "title": "Toy board",
        "protocol": "toy/bench@v1",
        "primary": {"metric": "word_accuracy"},
        "models": ["lab/toy@v1"],
        **changes,
    }
    return BoardSpec.parse(data)


def published(files: dict[str, str] = FILES) -> Any:
    model = PublishedModel(ModelCard.parse(CARD), dict(files), "r1")
    return lambda name: model


def as_published(env: dict[str, Any], files: dict[str, str] = FILES) -> None:  # noqa: F811
    """Make the toy model look loaded from the published lab/toy@v1."""
    env["model"].loaded_from = "lab/toy@v1"
    env["model"].provenance = {"name": "lab/toy@v1", "host": "fs", "revision": "r1", "files": files}


def catalog(env: dict[str, Any]) -> Any:  # noqa: F811
    return lambda ref: find_card(ref, env["catalogs"]).card


def build(env: dict[str, Any], out: Path, board: BoardSpec | None = None, **kw: Any) -> Any:  # noqa: F811
    return build_board(
        board or spec(),
        [env["store"]],
        out,
        models=kw.pop("models", published()),
        protocol=kw.pop("protocol", env["protocol"]),
        cards=kw.pop("cards", catalog(env)),
        **kw,
    )


def files_of(folder: Path) -> dict[str, bytes]:
    return {
        p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()
    }


def test_a_board_ranks_the_default_build_of_a_model(env: dict[str, Any]) -> None:  # noqa: F811
    nested = {f"backends/{b}/{f}": d for b in ("torch", "onnx") for f, d in FILES.items()}
    of_build = {"kind": "hosted", "files": FILES}
    data = {k: v for k, v in CARD.items() if k != "kind"}
    data |= {"card": "model-card/4", "default_backend": "torch", "files": {}}
    data["backends"] = {"torch": of_build, "onnx": of_build}
    models = {"models": lambda name: PublishedModel(ModelCard.parse(data), dict(nested), "r1")}
    as_published(env, nested)
    made = run(env)
    (row,) = build(env, env["tmp"] / "board", **models).rows
    assert row["run"] == made.id and row["rank"] == 1

    env["model"].backend = "onnx"
    other = run(env)
    assert other.id != made.id  # the same graph and weights
    (row,) = build(env, env["tmp"] / "again", **models).rows
    assert row["run"] == made.id
    data["default_backend"] = "onnx"
    (row,) = build(env, env["tmp"] / "onnx", **models).rows
    assert row["run"] == other.id
    del data["backends"]["torch"]
    data["backends"]["tflite"], data["default_backend"] = of_build, "tflite"
    with pytest.raises(BoardError, match="ran the build 'onnx' of lab/toy@v1; the board ranks"):
        build(env, env["tmp"] / "none", **models)


def test_build_writes_rows_and_predictions_without_labels(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    made = run(env)
    report = build(env, env["tmp"] / "board")
    (row,) = report.rows
    assert row["run"] == made.id and row["rank"] == 1
    assert row["model"] == "lab/toy" and row["version"] == "v1" and row["revision"] == "r1"
    assert row["primary"] == pytest.approx((1 + 2 / 3) / 2)  # mean over datasets A and B
    assert row["arxiv"] == "1904.01906" and row["year"] == 2019
    assert row["licenses"] == {"code": "MIT", "weights": "MIT", "training_data": "unknown"}
    assert row["families"] == {}  # the toy card has no taxonomy record
    out = env["tmp"] / "board"
    board = json.loads((out / "board.json").read_text(encoding="utf-8"))
    assert board["schema"] == BOARD_RESULTS and board["averaged"] == ["A", "B"]
    assert board["statistics"]["confidence"] == 0.95 and board["statistics"]["seed"] == 0
    assert [d["name"] for d in board["datasets"]] == ["A", "B"]
    assert board["datasets"][1] == {
        "name": "B", "card": "lab/Toy-STR@v1", "split": "b", "group": "all", "averaged": True,
        "title": "Toy", "samples": 3, "paper": "[CITATION NEEDED]", "arxiv": None, "year": None,
        "source": "[CITATION NEEDED]", "license": "unknown", "redistribution": "unstated",
        "commercial": "unstated", "resample_unit": "sample",
    }  # fmt: skip
    assert "step-down max-T over all pairs of rows" in board["statistics"]["method"]
    assert board["statistics"]["method"].endswith("is shown but not ranked")
    assert row["ranked"] is True and row["rank_group"] == 1
    assert row["coverage"] == {"A": [4, 4], "B": [3, 3]}
    low, high = row["ci"]
    assert low <= row["primary"] <= high and row["rank_group"] == 1
    lines = (out / "predictions/lab/toy/v1/B.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[2]) == {"sample_id": "b/2", "prediction": "DOG"}
    assert all("label" not in json.loads(x) for x in lines)
    text = "".join(p.read_text(encoding="utf-8") for p in out.rglob("*") if p.is_file())
    assert str(env["tmp"]) not in text and str(env["tmp"]).replace("\\", "/") not in text


def test_a_card_cluster_resamples_whole_clusters(
    env: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    as_published(env)
    run(env)
    from tysirai.runs.leaderboard import build as module

    given: list[Any] = []
    real = module.mean_of_means_ci

    def recorded(*args: Any, **kw: Any) -> Any:
        given.append(kw.get("clusters"))
        return real(*args, **kw)

    monkeypatch.setattr(module, "mean_of_means_ci", recorded)

    def clustered(ref: str) -> Any:
        card = find_card(ref, env["catalogs"]).card
        cluster = Cluster(unit="patient", pattern=r"^[a-z]/([0-9])")
        return card.model_copy(
            update={"samples": card.samples.model_copy(update={"cluster": cluster})}
        )

    report = build(env, env["tmp"] / "board", cards=clustered)
    board = json.loads((env["tmp"] / "board/board.json").read_text(encoding="utf-8"))
    assert [d["resample_unit"] for d in board["datasets"]] == ["patient", "patient"]
    (ids,) = given  # A: a/0 to a/3, B: b/0 to b/2; one patient per digit
    assert [list(c) for c in ids] == [[0, 1, 2, 3], [0, 1, 2]]
    (row,) = report.rows
    assert row["ci"][0] <= row["primary"] <= row["ci"][1]

    def unmatched(ref: str) -> Any:
        card = clustered(ref)
        cluster = Cluster(unit="patient", pattern="^nothing")
        return card.model_copy(
            update={"samples": card.samples.model_copy(update={"cluster": cluster})}
        )

    with pytest.raises(BoardError, match="no patient in the sample id"):
        build(env, env["tmp"] / "other", cards=unmatched)


def test_a_dataset_without_card_fails_the_build(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    run(env)

    def missing(ref: str) -> Any:
        raise LookupError(f"{ref} is in no catalog")

    with pytest.raises(BoardError, match="A: lab/Toy-STR@v1 is in no catalog"):
        build(env, env["tmp"] / "board", cards=missing)


def test_same_runs_give_the_same_files(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    run(env)
    build(env, env["tmp"] / "one")
    build(env, env["tmp"] / "two")
    assert files_of(env["tmp"] / "one") == files_of(env["tmp"] / "two")
    build(env, env["tmp"] / "one")  # an earlier build is replaced
    assert files_of(env["tmp"] / "one") == files_of(env["tmp"] / "two")


def test_a_model_without_run_fails(env: dict[str, Any]) -> None:  # noqa: F811
    with pytest.raises(BoardError, match="lab/toy@v1: no run"):
        build(env, env["tmp"] / "board")
    assert not (env["tmp"] / "board").exists()


def test_a_run_of_another_protocol_fails(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    other = Protocol.parse({**env["protocol"].model_dump(mode="json"), "name": "toy/other"})
    evaluate(env["model"], other, device="cpu", catalogs=env["catalogs"], store=env["store"])
    with pytest.raises(BoardError, match=r"no run of toy/bench@v1 \(runs of \['toy/other@v1'\]\)"):
        build(env, env["tmp"] / "board")


def test_a_changed_protocol_content_is_refused(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    run(env)
    changed = Protocol.parse({**env["protocol"].model_dump(mode="json"), "title": "Changed"})
    with pytest.raises(BoardError, match="another content of toy/bench@v1"):
        build(env, env["tmp"] / "board", protocol=changed)


def test_runs_of_other_files_or_limited_are_not_used(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env, {**FILES, "model.safetensors": "c" * 64})
    run(env)
    as_published(env)
    run(env, limit=2)
    with pytest.raises(BoardError) as caught:
        build(env, env["tmp"] / "board")
    (problem,) = caught.value.errors
    assert "other files than the published lab/toy@v1" in problem
    assert "limited to 2 samples" in problem


def test_a_run_of_changed_source_files_is_refused(
    env: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    as_published(env)
    monkeypatch.setattr("tysirai.eval.evaluator.code", lambda: {"commit": "abc", "dirty": True})
    run(env)
    with pytest.raises(BoardError, match="a checkout with changed source files"):
        build(env, env["tmp"] / "board")


def test_a_run_with_a_shard_of_changed_source_files_is_refused(
    env: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    as_published(env)
    monkeypatch.setattr("tysirai.eval.evaluator.code", lambda: {"commit": "abc", "dirty": True})
    assert run(env, shard=(1, 2)) is None
    monkeypatch.setattr("tysirai.eval.evaluator.code", lambda: {"commit": "abc", "dirty": False})
    said: list[str] = []
    made = run(env, shard=(2, 2))  # a clean shard completes the run
    assert made.record["code"]["dirty"] is False
    run(env, progress=said.append)  # reused: the dirty shard is named
    assert any("abc with changes" in line for line in said), said
    with pytest.raises(BoardError, match="a checkout with changed source files"):
        build(env, env["tmp"] / "board")


def test_a_run_with_shards_of_other_code_is_refused(
    env: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1180; another commit with the same source files is the same code."""
    as_published(env)
    code = {"commit": "abc", "dirty": False, "sources": "1" * 64}
    monkeypatch.setattr("tysirai.eval.evaluator.code", lambda: code)
    assert run(env, shard=(1, 2)) is None
    monkeypatch.setattr("tysirai.eval.evaluator.code", lambda: {**code, "commit": "def"})
    made = run(env, shard=(2, 2))
    assert build(env, env["tmp"] / "board").rows[0]["run"] == made.id
    file = made.path / "run.json"
    record = json.loads(file.read_text(encoding="utf-8"))
    record["shards"][1]["code"]["sources"] = "2" * 64
    file.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(BoardError, match="shards made by different versions of the code"):
        build(env, env["tmp"] / "other")


def test_a_run_with_an_attempt_of_changed_source_files_is_refused(
    env: dict[str, Any],  # noqa: F811
) -> None:
    """#838: a run resumed before the code was compared can hold such an attempt."""
    as_published(env)
    made = run(env)
    file = made.path / "run.json"
    record = json.loads(file.read_text(encoding="utf-8"))
    codes = [{"commit": "abc", "dirty": True}, {"commit": "abc", "dirty": False}]
    record |= {"code": codes[1], "attempts": [{"code": c} for c in codes]}
    file.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(BoardError, match="a checkout with changed source files"):
        build(env, env["tmp"] / "board")


def test_a_row_says_what_its_run_was_made_with(env: dict[str, Any]) -> None:  # noqa: F811
    """#787: the device, precision, versions and commit; `board.json` lists what differs."""
    import torch

    as_published(env)
    made = run(env)
    (row,) = build(env, env["tmp"] / "board").rows
    assert row["made_with"] == {
        "tysirai": [made.record["identity"]["tysirai"]],
        "device": ["cpu"],
        "torch": [torch.__version__],
        "precision": ["float32"],
        "commit": [made.record["code"]["commit"]],
    }
    board = json.loads((env["tmp"] / "board" / "board.json").read_text(encoding="utf-8"))
    assert board["made_with"] == {}


def test_what_differs_between_the_rows() -> None:
    from types import SimpleNamespace

    from tysirai.runs.leaderboard.build import _made_with, _mixed

    def of(*parts: dict[str, Any], key: str = "attempts") -> Any:
        return SimpleNamespace(record={"identity": {"tysirai": "0.1.7"}, key: list(parts)})

    cpu = {"settings": {"device": "cpu", "dtype": ["float32"], "autocast": None},
           "environment": {"libraries": {"torch": "2.9.1"}}, "code": {"commit": "abc"}}  # fmt: skip
    gpu = {**cpu, "settings": {"device": "cuda:1", "dtype": ["float32"], "autocast": "bfloat16"}}
    resumed = {"made_with": _made_with([of(cpu, gpu)])}  # both attempts made predictions
    assert resumed["made_with"]["device"] == ["cpu", "cuda"]
    assert resumed["made_with"]["precision"] == ["float32", "float32, autocast bfloat16"]
    old = {"made_with": _made_with([of({"settings": {"device": "cpu"}}, key="shards")])}
    assert old["made_with"]["precision"] == old["made_with"]["commit"] == [None]
    assert _mixed([resumed, old]) == {
        "torch": ["2.9.1", None],
        "device": ["cpu", "cuda"],
        "precision": ["float32", "float32, autocast bfloat16", None],
    }


def test_the_newest_framework_version_is_taken(
    env: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    as_published(env)
    monkeypatch.setattr("tysirai.__version__", "0.0.9")
    newer = run(env)
    monkeypatch.setattr("tysirai.__version__", "0.0.10")
    newest = run(env)
    monkeypatch.setattr("tysirai.__version__", "0.0.2")
    run(env)
    assert len({newer.id, newest.id}) == 2
    (row,) = build(env, env["tmp"] / "board").rows
    assert row["run"] == newest.id and row["tysirai"] == "0.0.10"


def test_rows_are_ranked_by_the_primary_value(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    better = run(env)
    second = {**CARD, "name": "lab/worse"}
    env["model"].loaded_from = "lab/worse@v1"
    env["model"].provenance = {**env["model"].provenance, "name": "lab/worse@v1"}
    with torch.no_grad():
        env["model"].executor.state_dict()["nodes.reader.shift"].add_(1.0)
    worse = run(env)
    cards = {
        "lab/toy@v1": PublishedModel(ModelCard.parse(CARD), dict(FILES)),
        "lab/worse@v1": PublishedModel(ModelCard.parse(second), dict(FILES)),
    }
    board = spec(models=["lab/worse@v1", "lab/toy@v1"])
    rows = build(env, env["tmp"] / "board", board, models=cards.__getitem__).rows
    assert [r["run"] for r in rows] == [better.id, worse.id]
    assert [r["rank"] for r in rows] == [1, 2]
    assert rows[0]["rank_group"] == 1 and rows[1]["rank_group"] in (1, 2)

    def none_in_common(*args: Any, **kw: Any) -> Any:
        raise NoCommonSamples((0, 1), 1)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("tysirai.runs.leaderboard.build.rank_groups", none_in_common)
        with pytest.raises(
            BoardError, match="lab/toy@v1 and lab/worse@v1 score no common sample on B"
        ):
            build(env, env["tmp"] / "other", board, models=cards.__getitem__)
    by_model = {r["model"]: r["ci"] for r in rows}
    assert len(by_model["lab/toy"]) == 2
    assert by_model["lab/worse"] is None  # each dataset all right or all wrong: no interval
    assert sorted(p.name for p in (env["tmp"] / "board/predictions/lab").iterdir()) == [
        "toy",
        "worse",
    ]


def test_a_row_below_the_coverage_is_shown_and_not_ranked(env: dict[str, Any]) -> None:  # noqa: F811
    from tysirai.runs.leaderboard import build as module

    as_published(env)
    better = run(env)
    second = {**CARD, "name": "lab/worse"}
    env["model"].loaded_from = "lab/worse@v1"
    env["model"].provenance = {**env["model"].provenance, "name": "lab/worse@v1"}
    with torch.no_grad():
        env["model"].executor.state_dict()["nodes.reader.shift"].add_(1.0)
    worse = run(env)
    cards = {
        "lab/toy@v1": PublishedModel(ModelCard.parse(CARD), dict(FILES)),
        "lab/worse@v1": PublishedModel(ModelCard.parse(second), dict(FILES)),
    }
    real = module._coverage
    calls: list[int] = []

    def coverage(family: str, values: Any) -> list[int]:
        calls.append(1)
        answered, total = real(family, values)
        return [answered, total] if len(calls) <= 2 else [answered - 1, total]  # the second row

    card_for = module.card_for

    def excluding(family: str, name: str) -> Any:  # the toy metric scores every sample
        return card_for(family, name).model_copy(update={"missing": "excluded"})

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "_coverage", coverage)
        patch.setattr(module, "card_for", excluding)
        board = spec(models=["lab/worse@v1", "lab/toy@v1"])
        rows = build(env, env["tmp"] / "board", board, models=cards.__getitem__).rows
    assert [r["run"] for r in rows] == [better.id, worse.id]
    assert [(r["ranked"], r["rank"], r["rank_group"]) for r in rows] == [
        (True, 1, 1),
        (False, None, None),
    ]
    assert "ci" in rows[1]  # shown with its value and interval
    assert "not_ranked" not in rows[0] and rows[1]["not_ranked"] == ["coverage"]


def test_a_row_trained_on_the_test_data_is_shown_and_not_ranked(env: dict[str, Any]) -> None:  # noqa: F811
    from tysirai.runs.leaderboard import build as module

    as_published(env)
    better = run(env)
    env["model"].loaded_from = "lab/worse@v1"
    env["model"].provenance = {**env["model"].provenance, "name": "lab/worse@v1"}
    with torch.no_grad():
        env["model"].executor.state_dict()["nodes.reader.shift"].add_(1.0)
    worse = run(env)
    cards = {
        "lab/toy@v1": PublishedModel(ModelCard.parse(CARD), dict(FILES)),
        "lab/worse@v1": PublishedModel(ModelCard.parse({**CARD, "name": "lab/worse"}), dict(FILES)),
    }
    real = module._training
    board = spec(models=["lab/worse@v1", "lab/toy@v1"])
    for overlap in (True, None):

        def training(card: Any, *args: Any, found: bool | None = overlap) -> dict[str, Any]:
            own = real(card, *args)
            return {**own, "test_overlap": found} if card.name == "lab/toy" else own

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(module, "_training", training)
            out = env["tmp"] / f"board-{overlap}"
            rows = build(env, out, board, models=cards.__getitem__).rows
        ranks = {r["run"]: r["rank"] for r in rows}
        assert ranks == ({better.id: None, worse.id: 1} if overlap else {better.id: 1, worse.id: 2})
        assert {r["model"]: r["ci"] is None for r in rows} == {"lab/toy": False, "lab/worse": True}
        assert rows[-1]["run"] == (better.id if overlap else worse.id)  # unranked rows come last
        why = {r["model"]: r["not_ranked"] for r in rows if "not_ranked" in r}
        assert why == ({"lab/toy": ["test_overlap"]} if overlap else {})


@pytest.mark.parametrize(
    ("check", "why"),
    [
        ({"status": "selected", "reasons": ["the model was selected on split test"]},
         ["selected_on_test"]),
        ({"status": "unknown", "overlap": {"samples": 2, "of": 4}}, ["shared_samples"]),
        ({"status": "selected", "overlap": {"samples": 1, "of": 4}},
         ["selected_on_test", "shared_samples"]),
        ({"status": "unknown", "overlap": {"samples": 0, "of": 4}}, None),
        ({"status": "unknown", "reasons": ["undisclosed"]}, None),
        ({"status": "checked"}, None),
    ],
)  # fmt: skip
def test_a_row_with_test_samples_in_its_training_or_choice_is_not_ranked(
    env: dict[str, Any], check: dict[str, Any], why: list[str] | None  # noqa: F811
) -> None:  # fmt: skip
    """#1180, decision 168: only the datasets of the average count."""
    as_published(env)
    made = run(env)
    file = made.path / "run.json"
    record = json.loads(file.read_text(encoding="utf-8"))
    build(env, env["tmp"] / "first")
    board = json.loads((env["tmp"] / "first" / "board.json").read_text(encoding="utf-8"))
    for name, changed in ((board["averaged"][-1], why), ("extra", None)):
        record["leak_check"] = {name: check}
        file.write_text(json.dumps(record), encoding="utf-8")
        out = env["tmp"] / f"board-{name}"
        (row,) = build(env, out).rows
        assert row.get("not_ranked") == changed and row["ranked"] is (changed is None)
        assert row["ci"] is not None or row["primary"] is not None
        method = json.loads((out / "board.json").read_text(encoding="utf-8"))["statistics"][
            "method"
        ]
        assert "not_ranked" in method


def test_runs_scored_with_another_card_version_are_refused(env: dict[str, Any]) -> None:  # noqa: F811
    from tysirai.runs.leaderboard import build as module

    as_published(env)
    run(env)
    card_for = module.card_for

    def newer(family: str, name: str) -> Any:  # a later card of a shown metric, not the primary
        card = card_for(family, name)
        later = card.model_copy(update={"version": card.version + 1})
        return later if name == "one_minus_ned" else card

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "card_for", newer)
        with pytest.raises(BoardError, match="one_minus_ned@1, not the installed one_minus_ned@2"):
            build(env, env["tmp"] / "board")


def test_an_unrelated_output_folder_is_not_replaced(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    run(env)
    out = env["tmp"] / "mine"
    out.mkdir()
    (out / "notes.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(BoardError, match="not a built board"):
        build(env, out)
    assert (out / "notes.txt").read_text(encoding="utf-8") == "keep"


def test_an_uncounted_complexity_is_unknown(
    env: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tysirai.eval.evaluator as evaluator

    zero = {"parameters": 0, "weights_bytes": 10, "flops": 0, "flops_counter": "torch"}
    monkeypatch.setattr(evaluator, "complexity", lambda model, inputs: dict(zero))
    as_published(env)
    run(env)
    (row,) = build(env, env["tmp"] / "board").rows
    assert row["complexity"] == {
        "parameters": None, "weights_bytes": 10, "flops": None, "flops_counter": "torch",
    }  # fmt: skip


def test_an_unreadable_run_is_skipped(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    run(env)
    (env["store"].root / "0123456789abcdef").mkdir()
    report = build(env, env["tmp"] / "board")
    assert len(report.rows) == 1 and report.skipped[0].startswith("0123456789abcdef")


@pytest.mark.parametrize(
    "case",
    [
        {"identity": {"limit": "5"}},  # a text, not a number
        {"identity": {"limit": True}},
        {"complexity": {"parameters": "12"}},
        {"model": {"overrides": ["a"]}},
        {"shards": [{"code": "abc"}]},
    ],
)
def test_check_record_refuses_a_field_of_another_type(case: dict[str, Any]) -> None:
    from tysirai.runs.leaderboard.build import _check_record

    record: dict[str, Any] = {"identity": {}, "files": {}}
    for key, value in case.items():
        record[key] = value if not isinstance(value, dict) else {**record.get(key, {}), **value}
    with pytest.raises(ValueError, match=rf"the field {next(iter(case))}\b"):
        _check_record(record)


def test_check_record_refuses_a_reuse_with_another_type() -> None:
    from tysirai.runs.leaderboard.build import _check_record

    _check_record({"identity": {}, "files": {}}, [{"name": "lab/m@v1", "provenance": {}}])
    with pytest.raises(ValueError, match="the field provenance of the model section of a reuse"):
        _check_record({"identity": {}, "files": {}}, [{"provenance": "x"}])


def test_a_run_whose_record_has_a_field_of_another_type_is_skipped(
    env: dict[str, Any],  # noqa: F811
) -> None:
    as_published(env)
    made = run(env)
    record = json.loads((made.path / "run.json").read_text(encoding="utf-8"))
    record["metric_cards"] = {name: 1 for name in record.get("metric_cards") or {"x": 1}}
    (made.path / "run.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(BoardError, match=rf"no run.*skipped {made.id}: the field metric_cards\."):
        build(env, env["tmp"] / "board")


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"models": ["lab/toy"]}, "pinned to a version"),
        ({"models": ["lab/toy@latest"]}, "tag such as v1"),
        ({"models": ["lab/toy@v1", "lab/toy@v1"]}, "repeated"),
        ({"models": ["lab/toy@v1", "lab/Toy@v1"]}, "repeated"),
        ({"models": ["hf://lab/toy@v1"]}, "pinned to a version"),
        ({"protocol": "toy/bench"}, "pinned to a version"),
        ({"primary": {"metric": "word_accuracy", "aggregate": "median"}}, "primary.aggregate"),
        ({"extra": 1}, "extra"),
        ({"statistics": {"confidence": 1.5}}, "statistics.confidence"),
        ({"statistics": {"resamples": 10}}, "statistics.resamples"),
        ({"statistics": {"seed": -1}}, "statistics.seed"),
        ({"regimes": {"synthetic": ["lab/other@v1"]}}, "no row of the board"),
        ({"regimes": {"real": ["lab/toy@v1"], "zero-shot": ["lab/toy@v1"]}}, "several regimes"),
        ({"regimes": {"mixed": ["lab/toy@v1"]}}, "regimes.mixed"),
    ],
)
def test_invalid_specifications(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(BoardError, match=message):
        spec(**changes)


def test_unknown_primary_metric(env: dict[str, Any]) -> None:  # noqa: F811
    with pytest.raises(BoardError, match="no metric card"):
        build(env, env["tmp"] / "board", spec(primary={"metric": "cer"}))
    with pytest.raises(BoardError, match="not a metric of"):  # a card, not in the protocol
        build(env, env["tmp"] / "board", spec(primary={"metric": "mae"}))


@pytest.mark.parametrize(
    ("paper", "expected"),
    [
        ('X, "T", ICCV 2019, arXiv:1904.01906', {"arxiv": "1904.01906", "year": 2019}),
        ("X, arXiv:1507.05717; IEEE TPAMI 39, 2017", {"arxiv": "1507.05717", "year": 2017}),
        ("[CITATION NEEDED]", {"arxiv": None, "year": None}),
        ("Pattern Recognition 90, 2019", {"arxiv": None, "year": 2019}),
    ],
)
def test_paper_links(paper: str, expected: dict[str, Any]) -> None:
    assert paper_links(paper) == expected


def test_the_str_board_specification_is_valid() -> None:
    from tysirai.runs.leaderboard import load_board

    board = load_board(Path(__file__).parents[2] / "catalog" / "boards" / "str.yaml")
    assert board.protocol == "str/benchmark@v1" and len(board.models) == 30


def test_cli_rejects_an_invalid_specification(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("board: board/1\nname: x\n", encoding="utf-8")
    result = CliRunner().invoke(
        app, ["leaderboard", "build", str(path), "--out", str(tmp_path / "o")]
    )
    assert result.exit_code == 2


def test_cli_reports_every_missing_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYSIRAI_RUNS", str(tmp_path / "runs"))
    RunStore().root.mkdir(parents=True)
    monkeypatch.setattr(
        "tysirai.runs.leaderboard.build.published_model",
        lambda name: PublishedModel(ModelCard.parse(CARD), dict(FILES)),
    )
    spec_file = Path(__file__).parents[2] / "catalog" / "boards" / "str.yaml"
    result = CliRunner().invoke(
        app, ["leaderboard", "build", str(spec_file), "--out", str(tmp_path / "o")]
    )
    assert result.exit_code == 1
    assert result.output.count(": no run") == 30


def test_a_protocol_without_averaged_dataset_is_refused(env: dict[str, Any]) -> None:  # noqa: F811
    data = env["protocol"].model_dump(mode="json")
    data["groups"]["all"]["average"] = False
    with pytest.raises(BoardError, match="no averaged dataset"):
        build(env, env["tmp"] / "board", protocol=Protocol.parse(data))


def test_copies_of_one_run_in_two_stores(env: dict[str, Any]) -> None:  # noqa: F811
    """The later copy is taken whatever the order of the stores."""
    import shutil

    as_published(env)
    made = run(env)
    other = RunStore(env["tmp"] / "other")
    other.root.mkdir()
    shutil.copytree(made.path, other.path(made.id))
    later = other.path(made.id)
    lines = (later / "predictions/A.jsonl").read_text(encoding="utf-8").splitlines()
    first_record = json.loads(lines[0])  # "!" is dropped by the normalization: same scores
    lines[0] = json.dumps({**first_record, "prediction": first_record["prediction"] + "!"})
    (later / "predictions/A.jsonl").write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    record = json.loads((later / "run.json").read_text(encoding="utf-8"))
    record["finished"] = "2999-01-01T00:00:00+00:00"
    record["files"]["predictions/A.jsonl"] = sha256_file(later / "predictions/A.jsonl")
    (later / "run.json").write_text(json.dumps(record), encoding="utf-8")
    for i, stores in enumerate(([env["store"], other], [other, env["store"]])):
        out = env["tmp"] / f"board{i}"
        build_board(
            spec(), stores, out, models=published(), protocol=env["protocol"], cards=catalog(env)
        )
        first = (out / "predictions/lab/toy/v1/A.jsonl").read_text(encoding="utf-8").splitlines()[0]
        assert json.loads(first)["prediction"].endswith("!")  # the later copy, in both orders


def test_a_sample_without_a_face_has_no_published_prediction(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    made = run(env)
    path = made.path / "predictions/B.jsonl"
    records = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    records[0]["found"], records[1]["found"] = False, True
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    record = json.loads((made.path / "run.json").read_text(encoding="utf-8"))
    record["files"]["predictions/B.jsonl"] = sha256_file(path)
    (made.path / "run.json").write_text(json.dumps(record), encoding="utf-8")
    build(env, env["tmp"] / "board")
    text = (env["tmp"] / "board/predictions/lab/toy/v1/B.jsonl").read_text(encoding="utf-8")
    got = [json.loads(x)["prediction"] for x in text.splitlines()]
    assert got == [None, records[1]["prediction"], records[2]["prediction"]]


def test_hashed_sample_ids_replace_the_file_names(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    run(env)
    plain = env["tmp"] / "plain"
    build(env, plain)
    assert (
        "sample_ids" not in json.loads((plain / "board.json").read_text(encoding="utf-8"))["spec"]
    )
    out = env["tmp"] / "hashed"
    build(env, out, spec(sample_ids="sha256"))
    lines = (out / "predictions/lab/toy/v1/B.jsonl").read_text(encoding="utf-8").splitlines()
    want = hashlib.sha256(b"Toy-STR/b/2").hexdigest()
    assert hashed_id("lab/Toy-STR@v1", "b/2") == want
    assert json.loads(lines[2]) == {"sample_id": want, "prediction": "DOG"}
    assert "b/2" not in "".join(lines)
    assert (
        json.loads((out / "board.json").read_text(encoding="utf-8"))["spec"]["sample_ids"]
        == "sha256"
    )


def test_the_training_regime_of_a_row(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    run(env)

    def built(name: str, **changes: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        out = env["tmp"] / name
        build(env, out, spec(**changes))
        (line,) = (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        return json.loads(line), json.loads((out / "board.json").read_text(encoding="utf-8"))

    row, board = built("plain")
    assert row["regime"] is None and "regimes" not in board["spec"]
    named, board = built("named", regimes={"synthetic": ["lab/toy@v1"]})
    assert named["regime"] == "synthetic"
    assert board["spec"]["regimes"] == {"synthetic": ["lab/toy@v1"]}
    assert {**named, "regime": None} == row  # the rank and the values stay


def test_the_seeds_of_a_row(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    run(env)
    for seeds in (None, [0]):
        out = env["tmp"] / f"board{seeds}"
        model = PublishedModel(ModelCard.parse(CARD), dict(FILES), "r1", seeds)
        build(env, out, models=lambda name, model=model: model)
        (line,) = (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        assert json.loads(line)["seeds"] == seeds


def test_the_input_of_a_row(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    run(env)
    for seen in (None, {"pixels": 512, "view": "full frame"}):
        out = env["tmp"] / f"board{seen is None}"
        model = PublishedModel(ModelCard.parse(CARD), dict(FILES), "r1", None, seen)
        build(env, out, models=lambda name, model=model: model)
        (line,) = (out / "results.jsonl").read_text(encoding="utf-8").splitlines()
        assert json.loads(line).get("input") == seen


def test_the_input_comes_from_the_graph(tmp_path: Path) -> None:
    from tysirai.runs.leaderboard.build import _input_of

    flair = {"type": "retina.FLAIRPreprocess@1", "args": {"size": 512}}
    crop = {"type": "histo.Preprocess@2", "args": {"resize": 256, "crop": 224}}
    other = {"type": "cls.LinearHead@1", "args": {"in_features": 8, "num_classes": 2}}

    def seen(**nodes: dict[str, Any]) -> dict[str, Any] | None:
        wired = {k: {**n, "inputs": {"images": "images"}} for k, n in nodes.items()}
        graph = {"schema": "graph/1", "task": "t", "inputs": {"images": "image"}, "nodes": wired,
                 "outputs": {"x": f"{next(iter(nodes))}:x"}}  # fmt: skip
        (tmp_path / "config.json").write_text(json.dumps(graph), encoding="utf-8")
        return _input_of(tmp_path)

    assert seen(pre=flair, head=other) == {"pixels": 512, "view": "full frame"}
    assert seen(pre=crop) == {"pixels": 224, "view": "center crop"}
    assert seen(head=other) is None
    assert seen(a=flair, b=crop) is None  # which one the encoder reads is not known


def test_the_seeds_come_from_the_record_of_the_version(monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai.runs.leaderboard.build import _seeds

    card = ModelCard.parse(CARD)
    record: dict[str, Any] = {"model": card.name, "version": card.version, "recipe": {"seed": 5}}
    notes: dict[str, bytes | None] = {"training.json": json.dumps(record).encode()}

    class Store:
        def read_note(self, repo: str, rel: str) -> bytes | None:
            return notes[rel]

    monkeypatch.setattr("tysirai.api.resolve_ref", lambda ref: (Store(), None))
    name = f"{card.name}@{card.version}"
    assert _seeds(name, card) == [5]
    notes["training.json"] = json.dumps({**record, "version": "v9"}).encode()
    assert _seeds(name, card) is None  # the record of another version
    notes["training.json"] = None
    assert _seeds(name, card) is None


def test_two_versions_keep_their_own_predictions(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    run(env)
    env["model"].loaded_from = "lab/toy@v2"
    env["model"].provenance = {**env["model"].provenance, "name": "lab/toy@v2"}
    with torch.no_grad():
        env["model"].executor.state_dict()["nodes.reader.shift"].add_(1.0)
    run(env)
    board = spec(models=["lab/toy@v1", "lab/toy@v2"])
    build(env, env["tmp"] / "board", board)
    folders = sorted(p.name for p in (env["tmp"] / "board/predictions/lab/toy").iterdir())
    assert folders == ["v1", "v2"]
    one = (env["tmp"] / "board/predictions/lab/toy/v1/A.jsonl").read_text(encoding="utf-8")
    two = (env["tmp"] / "board/predictions/lab/toy/v2/A.jsonl").read_text(encoding="utf-8")
    assert one != two


def test_predictions_that_disagree_with_the_scores_fail(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    made = run(env)
    path = made.path / "predictions/A.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[0] = json.dumps({**json.loads(lines[0]), "prediction": "WRONG"})
    path.write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    record = json.loads((made.path / "run.json").read_text(encoding="utf-8"))
    record["files"]["predictions/A.jsonl"] = sha256_file(path)
    (made.path / "run.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(BoardError, match="from its predictions"):
        build(env, env["tmp"] / "board")


def test_an_earlier_build_of_version_1_is_replaced(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    run(env)
    out = env["tmp"] / "board"
    out.mkdir()
    (out / "board.json").write_text(json.dumps({"schema": "board-results/1"}), encoding="utf-8")
    build(env, out)
    board = json.loads((out / "board.json").read_text(encoding="utf-8"))
    assert board["schema"] == BOARD_RESULTS


def test_rows_with_other_samples_fail(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    run(env)
    second = {**CARD, "name": "lab/other"}
    env["model"].loaded_from = "lab/other@v1"
    env["model"].provenance = {**env["model"].provenance, "name": "lab/other@v1"}
    with torch.no_grad():  # other weights: another run
        env["model"].executor.state_dict()["nodes.reader.shift"].add_(1.0)
    other = run(env)
    path = other.path / "predictions/A.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[0] = json.dumps({**json.loads(lines[0]), "sample_id": "elsewhere"})  # same scores
    path.write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    record = json.loads((other.path / "run.json").read_text(encoding="utf-8"))
    record["files"]["predictions/A.jsonl"] = sha256_file(path)
    (other.path / "run.json").write_text(json.dumps(record), encoding="utf-8")
    cards = {
        "lab/toy@v1": PublishedModel(ModelCard.parse(CARD), dict(FILES)),
        "lab/other@v1": PublishedModel(ModelCard.parse(second), dict(FILES)),
    }
    board = spec(models=["lab/toy@v1", "lab/other@v1"])
    with pytest.raises(BoardError, match="other samples"):
        build(env, env["tmp"] / "board", board, models=cards.__getitem__)


def test_repeated_sample_ids_fail(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    made = run(env)
    path = made.path / "predictions/A.jsonl"
    lines = path.read_text(encoding="utf-8").splitlines()
    lines[1] = json.dumps({**json.loads(lines[1]), "sample_id": json.loads(lines[0])["sample_id"]})
    path.write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    record = json.loads((made.path / "run.json").read_text(encoding="utf-8"))
    record["files"]["predictions/A.jsonl"] = sha256_file(path)
    (made.path / "run.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(BoardError, match="repeats sample ids"):
        build(env, env["tmp"] / "board")


def test_the_record_of_a_published_card_2_is_derived(tmp_path: Path) -> None:
    from tysirai.runs.leaderboard.build import _derived_record

    root = Path(__file__).resolve().parents[2] / "catalog" / "configs" / "str"
    record = _derived_record(root / "CRNN-STR")
    assert record is not None and record.blueprint == "text/str@1"
    assert {r: [e.family for e in es] for r, es in record.roles.items()}["prediction"] == ["ctc"]
    assert _derived_record(tmp_path) is None  # no graph


def test_a_run_with_changed_node_arguments_is_not_used(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    env["model"].overrides = {"reader.offset": 1}  # as tysirai.load(..., overrides=...) sets it
    run(env)
    with pytest.raises(
        BoardError, match=r"changed node arguments of lab/toy@v1: \['reader.offset'\]"
    ):
        build(env, env["tmp"] / "board")


def test_a_run_of_weights_changed_after_loading_is_refused(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    env["model"].provenance["weights"] = "0" * 64  # the hash of the published weights (#470)
    run(env)  # the weights that ran are not those
    with pytest.raises(BoardError) as caught:
        build(env, env["tmp"] / "board")
    (problem,) = caught.value.errors
    assert "ran weights changed after the published lab/toy@v1 was loaded" in problem


def test_a_text_board_checks_that_its_rows_read_the_same_data(
    env: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tysirai.runs.leaderboard import build as module

    as_published(env)
    run(env)
    monkeypatch.setattr(module, "_different_data", lambda chosen, parts: ["checked"])
    with pytest.raises(BoardError) as caught:  # a text recognition board, not paired
        build(env, env["tmp"] / "board")
    assert caught.value.errors == ["checked"]


def test_rows_of_any_protocol_read_the_same_data(env: dict[str, Any]) -> None:  # noqa: F811
    from types import SimpleNamespace

    from tysirai.runs.leaderboard.build import _different_data

    def of(rid: str, files: str) -> Any:
        record = {"identity": {"data": [{"name": "A", "files": [["a.parquet", files]]}]}}
        return {"p": SimpleNamespace(id=rid, record=record)}

    part = SimpleNamespace(ref="p", protocol=env["protocol"])  # text recognition, not paired
    chosen = [("lab/a@v1", None, of("r1", "x")), ("lab/b@v1", None, of("r2", "y"))]
    (problem,) = _different_data(chosen, [part])
    assert problem.startswith("lab/b@v1: run r2 read other data than run r1")
    same = [chosen[0], ("lab/c@v1", None, of("r3", "x"))]
    assert _different_data(same, [part]) == []


def test_rows_scored_with_other_metric_cards_are_refused(env: dict[str, Any]) -> None:  # noqa: F811
    from types import SimpleNamespace

    from tysirai.runs.leaderboard.build import _different_cards

    def of(rid: str, cards: dict[str, str] | None) -> Any:
        record = {} if cards is None else {"metric_cards": cards}
        return {"p": SimpleNamespace(id=rid, record=record)}

    part = SimpleNamespace(ref="p", protocol=env["protocol"])
    one = {"word_accuracy": "word_accuracy@1", "one_minus_ned": "one_minus_ned@1"}
    two = {**one, "word_accuracy": "word_accuracy@2"}
    chosen = [("lab/a@v1", None, of("r1", one)), ("lab/b@v1", None, of("r2", two))]
    (problem,) = _different_cards(chosen, [part])
    assert problem.startswith("lab/b@v1: run r2 was scored with other metric cards than run r1")
    assert "word_accuracy (word_accuracy@2, not word_accuracy@1)" in problem
    # a run made before the record listed the cards counts as version 1 of each
    old = ("lab/c@v1", None, of("r3", None))
    assert _different_cards([chosen[0], old], [part]) == []
    assert len(_different_cards([old, chosen[1]], [part])) == 1


def test_a_run_before_a_missing_only_card_change_counts_when_it_answered_all(
    env: dict[str, Any],  # noqa: F811
) -> None:
    from types import SimpleNamespace

    from tysirai.runs.leaderboard import build as module

    card_for = module.card_for
    datasets = [d.name for d in env["protocol"].datasets]

    def changed(missing_only: bool) -> Any:
        def card(family: str, name: str) -> Any:  # one_minus_ned at version 2
            found = card_for(family, name)
            if name != "one_minus_ned":
                return found
            same = (1,) if missing_only else ()
            return found.model_copy(update={"version": 2, "same_when_answered": same})

        return card

    def of(rid: str, cards: dict[str, str] | None, missing: str | None = None) -> Any:
        def predictions(name: str) -> list[dict[str, Any]]:
            return [{"sample_id": "a", "prediction": None if name == missing else "x"}]

        record = {} if cards is None else {"metric_cards": cards}
        return {"p": SimpleNamespace(id=rid, record=record, predictions=predictions)}

    part = SimpleNamespace(ref="p", protocol=env["protocol"])
    new = {"word_accuracy": "word_accuracy@1", "one_minus_ned": "one_minus_ned@2"}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(module, "_UNANSWERED", {})  # the fake run ids are reused by other tests
        patch.setattr(module, "card_for", changed(missing_only=True))
        complete = [("lab/a@v1", None, of("r1", new)), ("lab/b@v1", None, of("r2", None))]
        assert module._different_cards(complete, [part]) == []
        assert module._old_cards(complete, [part]) == []
        gap = [complete[0], ("lab/c@v1", None, of("r3", None, missing=datasets[-1]))]
        assert len(module._different_cards(gap, [part])) == 1
        (problem,) = module._old_cards(gap, [part])
        assert problem.startswith("lab/c@v1: run r3 was scored with one_minus_ned@1")
        assert f"without an answer on {datasets[-1]}" in problem
        patch.setattr(module, "card_for", changed(missing_only=False))
        (problem,) = module._old_cards(complete[1:], [part])  # another change: still refused
        assert "without an answer" not in problem
        reads: list[str] = []
        run = SimpleNamespace(id="r4", record={}, predictions=lambda n: reads.append(n) or [])
        patch.setattr(module, "card_for", changed(missing_only=True))
        module._old_cards([("lab/d@v1", None, {"p": run})], [part])
        assert reads == datasets  # each dataset read once, for all the metrics of the protocol


def test_resampled_draws_whole_clusters() -> None:
    from tysirai.runs.leaderboard.build import _resampled

    seen = []

    def score(part: Any, weights: Any) -> Any:
        seen.append(weights)
        return weights.sum(axis=1)

    _resampled([[(np.zeros(4),)]], 20, 0, ["d"], score, [np.array([0, 0, 1, 1])])
    weights = np.concatenate(seen)
    assert (weights[:, 0] == weights[:, 1]).all() and (weights[:, 2] == weights[:, 3]).all()
    assert set(weights.sum(axis=1)) == {4.0}  # two draws of clusters of two images
    assert len({tuple(w) for w in weights}) > 1  # the draws change between resamples


def test_coverage_counts_the_samples_with_a_value() -> None:
    from tysirai.runs.leaderboard.build import _coverage

    assert _coverage("number", [1.0, float("nan"), 2.0]) == [2, 3]
    assert _coverage("multilabel", (None, None, np.array([1.0, 0.0, 1.0, 0.0]), None)) == [2, 4]
