"""Refusals of the board build that no other test reaches: a run whose stored primary value is
not what its predictions score again (detection, multi-label and single-label boards), and a run
that gave the model the ground truth (an oracle)."""

from __future__ import annotations

import re
from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from tysirai.runs.leaderboard import BoardError, build


def _run(records: list[dict[str, Any]]) -> Any:
    return SimpleNamespace(id="r", predictions=lambda name: records)


def _refused_then_kept(score: Callable[[float], Any]) -> None:
    """A wrong primary value is refused; the value the message gives is then accepted."""
    with pytest.raises(BoardError, match="from its predictions") as caught:
        score(-1.0)
    found = re.search(r"scores (\S+) from its predictions", str(caught.value))
    assert found is not None
    score(float(found.group(1)))


def test_a_detection_board_scores_its_runs_again() -> None:
    records = [
        {"sample_id": "a", "prediction": [[0, 0, 10, 10, 0.9]], "label": [[0, 0, 10, 10]]},
        {"sample_id": "b", "prediction": [[50, 50, 10, 10, 0.8]], "label": [[0, 0, 10, 10]]},
    ]
    run = _run(records)
    _refused_then_kept(lambda p: build._detection_curves("m", run, None, ["A"], "ap", p))  # type: ignore[arg-type]


def test_a_multilabel_board_scores_its_runs_again() -> None:
    pytest.importorskip("sklearn")  # the AUROC of the multi-label metrics
    spec: Any = SimpleNamespace(multilabel=SimpleNamespace(classes=["Red", "Green"]))
    records = [
        {"sample_id": "a", "prediction": [0.9, 0.2], "label": [1, 0]},
        {"sample_id": "b", "prediction": [0.1, 0.7], "label": [0, 1]},
        {"sample_id": "c", "prediction": [0.6, 0.4], "label": [0, 1]},
    ]
    run = _run(records)
    _refused_then_kept(lambda p: build._multilabel_scores("m", run, spec, ["A"], "auroc_mean", p))


def test_a_single_label_board_scores_its_runs_again() -> None:
    spec: Any = SimpleNamespace(
        prefix_found=False, multiclass=SimpleNamespace(classes=["a", "b", "c"])
    )
    records = [
        {"sample_id": "a", "prediction": [0.8, 0.1, 0.1], "label": 0},
        {"sample_id": "b", "prediction": [0.2, 0.7, 0.1], "label": 2},
    ]
    run = _run(records)
    _refused_then_kept(lambda p: build._multiclass_scores("m", run, spec, ["A"], "accuracy", p))


def test_an_oracle_run_is_kept_off_the_board() -> None:
    record = {
        "model": {"name": "lab/toy@v1"},
        "protocol": "toy/p@v1",
        "identity": {},
        "oracles": ["m"],
    }
    run: Any = SimpleNamespace(id="r1", record=record)
    model: Any = SimpleNamespace(files={})
    chosen, why = build._choose("lab/toy@v1", model, [run], "toy/p@v1", "sha")
    assert chosen is None and why is not None and "an oracle" in why
