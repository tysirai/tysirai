"""The scores that boards and `tysirai compare` compute again from the predictions (#1182): each
metric as itself, equal to the score of the run, and on the samples that the run scored."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tysirai.eval.metrics.multiclass import (
    CALIBRATION_METRICS,
    MULTICLASS_METRICS,
    score_multiclass,
)
from tysirai.eval.metrics.multilabel import score_multilabel
from tysirai.eval.protocol import Protocol
from tysirai.eval.scorers import score_records
from tysirai.runs import compare
from tysirai.runs.leaderboard import BoardError, build

pytest.importorskip("sklearn")
pytest.importorskip("scipy")

SELECTIVE = ["aurc", "augrc", "accuracy@cov80", "coverage@err20"]
SINGLE = [*MULTICLASS_METRICS, *CALIBRATION_METRICS, *SELECTIVE]
SEVERAL = [f"{kind}_{of}" for kind in ("auroc", "ece", "brier") for of in ("mean", "left_lung")]
CLASSES = {"multiclass": ["a", "b", "c"], "multilabel": ["Heart", "Left Lung", "Right Lung"]}
PREFIX = {"graph": "g.json", "output": "faces", "found": "found"}


@pytest.fixture(autouse=True)
def _few_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    """An interval of 20 draws: no test here reads it."""
    scorers: tuple[Any, ...] = (score_multiclass, score_multilabel)
    for score in scorers:
        monkeypatch.setitem(score.__kwdefaults__, "resamples", 20)


def spec(family: str, metric: str, **more: Any) -> Protocol:
    return Protocol.parse(
        {
            "protocol": "protocol/2", "name": "toy/again", "version": "v1", "title": "Toy",
            "task": "toy/again", "inputs": {"images": "image"}, "target": "y",
            "prediction": "out:y", "preprocessing": "none", "metrics": [metric],
            "primary": metric, family: {"classes": CLASSES[family]},
            "groups": {"all": {"title": "All"}},
            "datasets": [{"name": "A", "dataset": "lab/A@v1", "split": "test", "group": "all"}],
            **more,
        }
    )  # fmt: skip


def records(family: str, n: int = 60, seed: int = 0) -> list[dict[str, Any]]:
    """Predictions better than chance, in no order of the ids; two samples have no answer."""
    rng, out = np.random.default_rng(seed), []
    for i in rng.permutation(n):
        if family == "multiclass":
            y: Any = int(rng.integers(0, 3))
            p = rng.dirichlet(np.ones(3)) + 0.5 * np.eye(3)[y]
            p = p / p.sum()
        else:
            y = [int(v) for v in rng.integers(0, 2, 3)]
            p = np.clip(0.3 + 0.4 * np.array(y) + rng.normal(0, 0.3, 3), 0, 1)
        out.append({"sample_id": f"s{i:02d}", "prediction": p.tolist(), "label": y})
    out[4]["prediction"] = out[11]["prediction"] = None
    if family == "multilabel":
        out[7]["label"] = [None, -1, 1]  # not scored on two classes
    return out


def scored(protocol: Protocol, rows: list[dict[str, Any]]) -> float:
    scores, _ = score_records(protocol, protocol.datasets[0], rows, cluster=None)
    value = scores.get(protocol.primary)
    assert value is not None
    return float(value)


def prepared(protocol: Protocol, rows: list[dict[str, Any]], value: float) -> tuple[Any, Any, Any]:
    """The sample ids and what the board resamples, and the function that scores it."""
    run: Any = SimpleNamespace(id="r", predictions=lambda name: rows)
    prepare, score, _ = build._RESAMPLED[protocol.family]
    ids, (part,) = prepare("m", run, protocol, ["A"], protocol.primary, value)
    return ids[0], part, score


CASES = [("multiclass", m) for m in SINGLE] + [("multilabel", m) for m in SEVERAL]


@pytest.mark.parametrize(("family", "metric"), CASES)
def test_each_metric_is_computed_again_as_itself(family: str, metric: str) -> None:
    protocol, rows = spec(family, metric), records(family)
    want = scored(protocol, rows)
    ids, part, score = prepared(protocol, rows, want)  # it refuses another value
    with pytest.raises(BoardError, match="from its predictions"):
        prepared(protocol, rows, want + 0.01)
    by_id = {r["sample_id"]: r for r in rows}
    counts = np.random.default_rng(1).multinomial(60, np.full(60, 1 / 60), size=4)
    # a resample has each sample as often as drawn
    drawn = [[by_id[i] for i, k in zip(ids, w, strict=True) for _ in range(k)] for w in counts]
    if metric.startswith("auroc") or metric == "quadratic_kappa":
        drawn = []  # a missing answer is filled from all the samples: tested in their files
    for w, found in zip(drawn, score(part, counts.astype(float)), strict=False):
        assert found == pytest.approx(scored(protocol, w))


@pytest.mark.parametrize("metric", SINGLE)
def test_samples_that_the_prefix_drops_are_dropped(metric: str) -> None:
    rows = [r | {"found": True} for r in records("multiclass")]
    for row in rows[20:30]:
        row |= {"found": False, "prediction": None}
    protocol = spec("multiclass", metric, prefix=PREFIX)
    ids, part, score = prepared(protocol, rows, scored(protocol, rows))
    assert len(ids) == 60  # the rows of a board keep the same samples
    lost = {r["sample_id"] for r in rows[20:30]}
    only = np.array([[float(i not in lost) for i in ids], [float(i in lost) for i in ids]])
    found = score(part, only)
    assert found[0] == pytest.approx(scored(protocol, rows)) and np.isnan(found[1])
    assert build._coverage("multiclass", part) == [48, 50]  # of the samples that are scored
    # with `not_found: image` the model reads the image, and the sample is scored
    image = spec("multiclass", metric, prefix=PREFIX | {"not_found": "image"})
    want = scored(image, rows)
    _, part, score = prepared(image, rows, want)
    assert build._coverage("multiclass", part) == [48, 60] and part[4].tolist() == [1.0] * 60
    assert score(part, np.ones((1, 60)))[0] == pytest.approx(want)


@pytest.mark.parametrize("label", [None, 7])
@pytest.mark.parametrize("metric", SINGLE)
def test_the_label_of_a_dropped_sample_is_not_read(
    monkeypatch: pytest.MonkeyPatch, metric: str, label: int | None
) -> None:
    """Nothing scores it, so it may be empty or no class: the run has a score all the same."""
    protocol = spec("multiclass", metric, prefix=PREFIX)
    good = [r | {"found": True} for r in records("multiclass")]
    for row in good[20:30]:
        row |= {"found": False, "prediction": None, "label": label}
    bad = [r | {"prediction": r["prediction"] and r["prediction"][::-1]} for r in good]
    ids, part, _ = prepared(protocol, good, scored(protocol, good))
    assert len(ids) == 60 and build._coverage("multiclass", part) == [48, 50]
    (pair,) = _compare(monkeypatch, protocol, good, bad)["pairs"]
    assert pair["difference"] == pytest.approx(scored(protocol, good) - scored(protocol, bad))
    good[0]["label"] = 7  # of a sample that is scored
    with pytest.raises(BoardError, match="labels outside 0 to 2"):
        prepared(protocol, good, 0.5)


def test_an_unknown_metric_is_refused_by_name() -> None:
    part = (np.eye(2), np.array([0, 1]), np.ones(2), "nope", np.ones(2))
    with pytest.raises(BoardError, match=r"'nope'.*not computed again"):
        build._resampled_multiclass(part, np.ones((1, 2)))


def _compare(
    monkeypatch: pytest.MonkeyPatch, protocol: Protocol, *runs: Any, cluster: Any = None
) -> dict[str, Any]:
    monkeypatch.setattr(compare, "load_protocol", lambda ref: protocol)
    monkeypatch.setattr(build, "dataset_card", lambda ref: SimpleNamespace(cluster=cluster))
    made: list[Any] = [
        SimpleNamespace(
            id=f"r{i}",
            record={
                "protocol": protocol.ref,
                "identity": {"protocol": "p", "data": "d"},
                "model": {"name": f"lab/r{i}@v1"},
            },
            metrics={"datasets": {"A": {protocol.primary: scored(protocol, rows)}}},
            predictions=lambda name, rows=rows: rows,
        )
        for i, rows in enumerate(runs)
    ]
    return compare.compare_runs(made, resamples=200)


@pytest.mark.parametrize(("family", "metric"), CASES)
def test_two_runs_are_compared_on_each_metric(
    monkeypatch: pytest.MonkeyPatch, family: str, metric: str
) -> None:
    protocol, good = spec(family, metric), records(family)
    bad = [dict(r) for r in good]
    for row in bad[30:45]:
        if row["prediction"] is not None:
            row["prediction"] = row["prediction"][::-1]
    (pair,) = _compare(monkeypatch, protocol, good, bad)["pairs"]
    assert pair["difference"] == pytest.approx(scored(protocol, good) - scored(protocol, bad))
    low, high = pair["interval"]
    assert low <= pair["difference"] <= high


def test_dropped_samples_are_not_in_the_test_of_mcnemar(monkeypatch: pytest.MonkeyPatch) -> None:
    protocol = spec("multiclass", "accuracy", prefix=PREFIX)
    good = [
        {"sample_id": f"s{i}", "prediction": [0.8, 0.1, 0.1], "label": 0, "found": True}
        for i in range(12)
    ]
    bad = [dict(r) for r in good]
    for row in bad[:4]:
        row["prediction"] = [0.1, 0.8, 0.1]  # wrong
    for row in bad[4:7]:
        row |= {"found": False, "prediction": None}  # dropped: no error of the model
    (pair,) = _compare(monkeypatch, protocol, good, bad)["pairs"]
    assert (pair["mcnemar"]["b"], pair["mcnemar"]["c"]) == (4, 0)


@pytest.mark.parametrize("metric", SINGLE)
@pytest.mark.parametrize("cluster", [None, SimpleNamespace(of=lambda i: i[:2])])
def test_dropped_samples_are_never_drawn(
    monkeypatch: pytest.MonkeyPatch, metric: str, cluster: Any
) -> None:
    """The same pair as without the dropped samples, here two thirds and four whole clusters."""
    protocol = spec("multiclass", metric, prefix=PREFIX)
    good = [r | {"found": True} for r in records("multiclass") if r["prediction"]]
    bad = [r | {"prediction": r["prediction"][::-1]} for r in good]
    both = [
        [r if r["sample_id"] < "s20" else r | {"found": False, "prediction": None} for r in rows]
        for rows in (good, bad)
    ]
    kept = [[r for r in rows if r["found"]] for rows in both]
    assert len(both[0]) > 2 * len(kept[0])
    found = _compare(monkeypatch, protocol, *both, cluster=cluster)
    want = _compare(monkeypatch, protocol, *kept, cluster=cluster)
    assert found["pairs"] == want["pairs"]


def test_a_sample_that_one_run_drops_stays_for_the_others(monkeypatch: pytest.MonkeyPatch) -> None:
    protocol = spec("multiclass", "accuracy", prefix=PREFIX)
    good = [r | {"found": True} for r in records("multiclass")]
    other = [dict(r) for r in good]
    other[0] |= {"found": False, "prediction": None}  # another processor found nothing
    (pair,) = _compare(monkeypatch, protocol, good, other)["pairs"]
    assert pair["difference"] == pytest.approx(scored(protocol, good) - scored(protocol, other))


def test_dropped_samples_are_not_in_the_views_of_a_board() -> None:
    protocol = spec("multiclass", "accuracy", prefix=PREFIX)
    rows = [
        {"sample_id": "s0", "prediction": [0.8, 0.1, 0.1], "label": 0, "found": True},
        {"sample_id": "s1", "prediction": [0.8, 0.1, 0.1], "label": 1, "found": True},
        {"sample_id": "s2", "prediction": None, "label": 2, "found": False},
    ]
    run: Any = SimpleNamespace(id="r", predictions=lambda name: rows)
    part: Any = SimpleNamespace(ref="p", protocol=protocol)
    views = build._sample_views([part], [("lab/m@v1", {"p": run})], hashed=False)
    assert views is not None
    assert views["datasets"]["A"]["n"] == 2 and views["datasets"]["A"]["right"] == [1, 1]
    assert views["errors"]["lab/m@v1"] == {"no_answer": 0, "wrong": 1}
