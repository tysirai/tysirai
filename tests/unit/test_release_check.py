"""The release check of a board: rebuilt rows against published rows."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "release_check.py"
_spec = importlib.util.spec_from_file_location("release_check", SCRIPT)
assert _spec is not None and _spec.loader is not None
release = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(release)


def row(model: str = "lab/a", **changes: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "model": model,
        "version": "v1",
        "rank": 1,
        "run": "r1",
        "primary": 0.5,
        "average": {"word_accuracy": 0.5, "one_minus_ned": 0.8},
        "groups": {"classic": {"word_accuracy": 0.5}},
        "datasets": {"A": {"n": 3, "word_accuracy": 0.5, "one_minus_ned": 0.8}},
        "ci": [0.4, 0.6],
        "rank_group": 1,
    }
    return {**base, **changes}


def without_statistics(r: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in r.items() if k not in ("ci", "rank_group")}


def board(*rows: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {f"{r['model']}@{r['version']}": r for r in rows}


def test_same_rows_agree_and_rank_is_not_compared() -> None:
    assert release.compare(board(row()), board(row(rank=2))) == []


def test_statistics_are_compared_unless_the_published_board_has_none() -> None:
    new, old = row(), without_statistics(row())
    assert release.compare(board(new), board(old), statistics=False) == []  # board-results/1
    changed = release.compare(board(new), board(row(ci=[0.4, 0.61])))
    assert changed == ["lab/a@v1: ci changed: [0.4, 0.61] -> [0.4, 0.6]"]
    no_ci = {k: v for k, v in new.items() if k != "ci"}
    assert release.compare(board(new), board(no_ci)) == ["lab/a@v1: ci missing"]
    assert release.compare(board(old), board(new)) == [
        "lab/a@v1: ci missing",
        "lab/a@v1: rank_group missing",
    ]


def test_groups_of_another_rule_are_not_compared() -> None:
    new, old = board(row()), board(row(rank_group=2))
    assert release.compare(new, old, groups=False) == []
    assert release.compare(new, old) == ["lab/a@v1: rank_group changed: 2 -> 1"]


def test_intervals_of_another_rule_are_not_compared() -> None:
    new, old = board(row()), board(row(ci=[0.4, 0.61]))
    assert release.compare(new, old, intervals=False) == []
    assert len(release.compare(new, old)) == 1


def test_a_curve_that_the_published_board_does_not_have_is_not_compared() -> None:
    scores = row()["datasets"]["A"]
    new = board(row(datasets={"A": {**scores, "error_at_coverage": [0.1, 0.5]}}))
    assert release.compare(new, board(row())) == []  # published before the curve
    assert release.compare(new, new) == []
    other = board(row(datasets={"A": {**scores, "error_at_coverage": [0.2, 0.5]}}))
    assert len(release.compare(new, other)) == 1
    assert len(release.compare(board(row()), new)) == 1  # it is gone
    worse = board(row(datasets={"A": {**scores, "n": 4}}))
    assert len(release.compare(new, worse)) == 1  # the other scores are compared


def test_changes_and_missing_models_are_listed() -> None:
    rebuilt = board(row(run="r2"), row("lab/new"))
    published = board(row(), row("lab/old"))
    assert release.compare(rebuilt, published) == [
        "lab/new@v1: not on the published board",
        "lab/old@v1: not rebuilt",
        "lab/a@v1: run changed: 'r1' -> 'r2'",
    ]


def test_a_changed_dataset_score_is_found() -> None:
    other = row(datasets={"A": {"n": 3, "word_accuracy": 0.5 + 1e-9, "one_minus_ned": 0.8}})
    (problem,) = release.compare(board(other), board(row()))
    assert problem.startswith("lab/a@v1: datasets changed")


def test_published_rows_are_read_from_a_folder(tmp_path: Path) -> None:
    rows = [row(), row("lab/b")]
    (tmp_path / "results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    assert set(release._rows(tmp_path)) == {"lab/a@v1", "lab/b@v1"}


def test_a_changed_group_average_is_found() -> None:
    other = row(groups={"classic": {"word_accuracy": 0.6}})
    (problem,) = release.compare(board(other), board(row()))
    assert problem.startswith("lab/a@v1: groups changed")


def test_a_model_published_twice_is_refused(tmp_path: Path) -> None:
    rows = [row(), row(run="r9")]
    (tmp_path / "results.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="more than once"):
        release._rows(tmp_path)


def test_counts_added_after_the_published_board_are_not_a_difference() -> None:
    """The images without a face of a detection board (#964)."""
    counts = {"images_without_face": 4, "predictions_without_face": 9}
    old = {"faces": {"n": 3, "ap": 0.5}}
    new = {"faces": {**old["faces"], **counts}}
    assert release.compare(board(row(datasets=new)), board(row(datasets=old))) == []
    changed = {"faces": {**new["faces"], "predictions_without_face": 8}}
    assert len(release.compare(board(row(datasets=new)), board(row(datasets=changed)))) == 1
    assert len(release.compare(board(row(datasets=old)), board(row(datasets=new)))) == 1
