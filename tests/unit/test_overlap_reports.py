"""The overlap reports beside a dataset card, as an evaluation reads them (#819)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from test_evaluator import env, model_card, run  # noqa: F401  (`env` is a fixture)

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.names import Names
from tysirai.eval import overlap_reports
from tysirai.eval.evaluator import EvaluationError
from tysirai.eval.overlap_reports import Compared, Report, Without
from tysirai.runs.store import RunStore


@pytest.fixture(autouse=True)
def names(monkeypatch: pytest.MonkeyPatch) -> None:
    renamed = Names(renamed={"lab/Old-Web": "lab/Web"})
    monkeypatch.setattr(overlap_reports, "load_names", lambda: renamed)


def report(**changes: Any) -> dict[str, Any]:
    made = {
        "overlap": "overlap/1",
        "left": {"dataset": "lab/Toy-STR@v1", "split": "a", "n": 4, "card_sha256": "0" * 64},
        "right": {"dataset": "lab/Web@v1", "split": "train", "n": 9, "card_sha256": "0" * 64},
        "method": {"name": "phash", "bits": 64, "turns": 8, "max_distance": 4},
        "nearest": {"left": {}},
        "pairs": [
            {"left": "a/1", "right": "w/5", "level": 1, "distance": 0},
            {"left": "a/1", "right": "w/6", "level": 2, "distance": 3},
            {"left": "a/3", "right": "w/7", "level": 2, "distance": 4},
        ],
        "reviewed": True,
    }
    return made | changes


def write(env: dict[str, Any], **changes: Any) -> None:  # noqa: F811
    folder = env["catalogs"][0] / "Toy-STR" / "overlaps"
    folder.mkdir(exist_ok=True)
    (folder / "web.json").write_text(json.dumps(report(**changes)), encoding="utf-8")


def trained(env: dict[str, Any], dataset: str = "lab/Web@v1", ids: str | None = None) -> None:  # noqa: F811
    folder = env["tmp"] / "trained"
    folder.mkdir(exist_ok=True)
    data = [{"dataset": dataset, "split": "train", "ids": ids}]
    record = json.dumps({"init": "scratch", "data": data, "selected_on": []})
    (folder / "training.json").write_text(record, encoding="utf-8")
    env["model"].loaded_from = "file://" + folder.as_posix()


def test_a_reviewed_report_adds_the_score_without_the_copies(env: dict[str, Any]) -> None:  # noqa: F811
    trained(env)
    before = run(env)
    assert before.record["leak_check"]["A"]["reasons"] == [
        "trained on lab/Web@v1, another dataset: its samples are not compared"
    ]
    write(env)
    said: list[str] = []
    made = run(env, store=RunStore(env["tmp"] / "again"), progress=said.append)
    assert made.id == before.id and made.metrics == before.metrics
    check = made.record["leak_check"]["A"]
    assert check["status"] == "unknown" and "2 samples are in both" in check["reasons"][0]
    assert check["overlap"]["samples"] == 2 and check["overlap"]["of"] == 4
    assert len(check["overlap"]["reports"]["web.json"]) == 64
    assert check["overlap"]["without"]["n"] == 2
    lines = (made.path / "predictions" / "A.jsonl").read_text(encoding="utf-8").splitlines()
    kept = [r for r in map(json.loads, lines) if r["sample_id"] in ("a/0", "a/2")]
    (entry, _) = env["protocol"].datasets
    alone = env["protocol"].score(
        entry, [r["prediction"] for r in kept], [r["label"] for r in kept]
    )
    assert check["overlap"]["without"] == alone.as_dict()
    assert any("A: 2 of 4 test samples are in the training data" in line for line in said)
    other = made.record["leak_check"]["B"]  # the report is of split a only
    assert "overlap" not in other and "not compared" in other["reasons"][0]


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        ({"reviewed": False}, "report web.json is not reviewed"),
        ({"left": {"dataset": "lab/Toy-STR@v2", "split": "a", "n": 4}}, "web.json is refused"),
        ({"right": {"dataset": "lab/Web@v2", "split": "train", "n": 9}}, "web.json is refused"),
        ({"right": {"dataset": "lab/Web@v1", "split": "val", "n": 9}}, "are not compared"),
        ({"right": {"dataset": "lab/Else@v1", "split": "train", "n": 9}}, "are not compared"),
    ],
)
def test_a_report_that_does_not_count(env: dict[str, Any], changes: Any, words: str) -> None:  # noqa: F811
    trained(env)
    write(env, **changes)
    check = run(env).record["leak_check"]["A"]
    assert "overlap" not in check and words in check["reasons"][0]
    assert "its samples are not compared" in check["reasons"][0]


def test_no_pair_stays_unknown_and_names_the_method(env: dict[str, Any]) -> None:  # noqa: F811
    trained(env, "lab/Old-Web@v1")  # an old name of the dataset of the report
    write(env, pairs=[])
    check = run(env).record["leak_check"]["A"]
    assert check["status"] == "unknown"
    assert "(phash, at most 4 of 64 bits): nothing found" in check["reasons"][0]
    assert check["overlap"]["samples"] == 0 and "without" not in check["overlap"]


def test_a_part_chosen_by_an_ids_file_is_not_compared(env: dict[str, Any]) -> None:  # noqa: F811
    trained(env, ids="0" * 64)
    write(env)
    check = run(env).record["leak_check"]["A"]
    assert "overlap" not in check and "not compared" in check["reasons"][0]


def test_every_scored_sample_is_a_copy(env: dict[str, Any]) -> None:  # noqa: F811
    trained(env)
    write(env, pairs=[{"left": f"a/{i}", "right": "w/1"} for i in range(4)])
    said: list[str] = []
    check = run(env, progress=said.append).record["leak_check"]["A"]
    assert check["overlap"]["samples"] == 4 and check["overlap"]["without"] is None
    assert any("no other sample is left" in line for line in said)


def test_a_broken_report_stops_the_run(env: dict[str, Any]) -> None:  # noqa: F811
    write(env, reviewed="yes")
    with pytest.raises(EvaluationError, match=r"web\.json: not an overlap report"):
        run(env)


def test_the_training_part_of_a_model_card(
    env: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tysirai.catalog import benchmarks

    folder = env["tmp"] / "core" / "benchmarks" / "web"
    folder.mkdir(parents=True)
    (folder / "split-v1.yaml").write_text(
        "{name: web/split, version: v1, title: Web, dataset: lab/Web@v1, defined_by: x, "
        "kind: official, folds: [{parts: {train: {official: train, size: 9}}}]}",
        encoding="utf-8",
    )
    monkeypatch.setattr(benchmarks, "core_root", lambda: env["tmp"] / "core")
    write(env)
    env["model"].card = model_card("lab/Web@v1", benchmark="web/split@v1", part="train")
    assert run(env).record["leak_check"]["A"]["overlap"]["samples"] == 2
    env["model"].card = model_card("lab/Web@v1")  # no part: which samples is not known
    made = run(env, store=RunStore(env["tmp"] / "again"))
    assert "overlap" not in made.record["leak_check"]["A"]


def test_a_part_given_by_ids_counts_its_own_pairs_only() -> None:
    compared = Compared("lab/Toy-STR@v1", ["a", "b"], {"r": (Report(**report()), "sha")})
    text = compared.reason("lab/Web@v1", None, {"w/6"})
    assert compared.samples == {"a/1"} and "split b is not compared" in text


def test_trials_and_the_card_with_reports(env: dict[str, Any]) -> None:  # noqa: F811
    trials = [{"samples": ["a/1", "a/2"]}, {"samples": ["a/2", "a/4"]}]
    assert list(Without(trials, {"a/1"})) == trials[1:] and len(Without(trials, {"a/2"})) == 0
    folder = env["catalogs"][0] / "Toy-STR"
    card = DatasetCard.load(folder)
    assert card.overlap_reports == []
    write(env)
    again = DatasetCard.load(folder)
    assert again.overlap_reports == [folder / "overlaps" / "web.json"]
    assert again.model_dump() == card.model_dump()  # so the run ids stay
