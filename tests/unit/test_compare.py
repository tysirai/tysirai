"""`tysirai compare` (#695): paired differences, intervals, McNemar and Holm on known values,
the resampling by cluster, and the refusals."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tysirai.eval.protocol import Protocol
from tysirai.runs import compare

pytest.importorskip("scipy")


def _protocol(metrics: list[str], **more: Any) -> Protocol:
    return Protocol.parse(
        {
            "protocol": "protocol/2",
            "name": "toy/compare",
            "version": "v1",
            "title": "Toy",
            "task": "toy/compare",
            "inputs": {"images": "image"},
            "target": "y",
            "prediction": "out:y",
            "preprocessing": "none",
            "metrics": metrics,
            "primary": metrics[0],
            "groups": {"all": {"title": "All"}},
            "datasets": [{"name": "A", "dataset": "lab/A@v1", "split": "test", "group": "all"}],
            **more,
        }
    )


def _run(rid: str, records: list[dict[str, Any]], metrics: dict[str, float], **record: Any) -> Any:
    return SimpleNamespace(
        id=rid,
        record={
            "protocol": "toy/compare@v1",
            "identity": {"protocol": "p", "data": "d"},
            "model": {"name": f"lab/{rid}@v1"},
            **record,
        },
        metrics={"datasets": {"A": metrics}},
        predictions=lambda name: records,
    )


@pytest.fixture
def setup(monkeypatch: pytest.MonkeyPatch) -> Any:
    from tysirai.runs.leaderboard import build

    state = SimpleNamespace(protocol=None, cluster=None)
    monkeypatch.setattr(compare, "load_protocol", lambda ref: state.protocol)
    monkeypatch.setattr(
        build,
        "dataset_card",
        lambda ref: SimpleNamespace(cluster=state.cluster),
    )
    return state


def test_holm_and_mcnemar_on_known_values() -> None:
    assert compare.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert compare.holm([0.5, 0.9]) == pytest.approx([1.0, 1.0])
    found = compare.mcnemar([1, 1, 1, 0, 0, 1, float("nan")], [0, 0, 1, 1, 0, 0, 1])
    assert (found["b"], found["c"]) == (3, 1)
    assert found["p_value"] == pytest.approx(0.625)  # 2 * P(X <= 1), X ~ B(4, 0.5)
    assert compare.mcnemar([1, 0], [1, 0])["p_value"] == 1.0


def test_two_runs_by_the_errors_on_their_surest_samples(setup: Any) -> None:
    """The same answers, with a confidence that knows the errors and one that does not (#965)."""
    from tysirai.eval.metrics.multiclass import score_multiclass

    setup.protocol = _protocol(["aurc"], multiclass={"classes": ["a", "b"]})
    rng = np.random.default_rng(0)
    right = rng.uniform(size=80) < 0.7
    runs, values = [], []
    for k, top in enumerate([np.where(right, 0.9, 0.6), rng.uniform(0.55, 0.95, 80)]):
        probs = [[float(p), float(1 - p)] for p in top]
        labels = [int(not ok) for ok in right]
        found = score_multiclass(probs, labels, k=2, metrics=["aurc"], primary="aurc", resamples=0)
        values.append(found.get("aurc"))
        rows = [{"sample_id": f"s{i:02d}", "prediction": p, "label": y}
                for i, (p, y) in enumerate(zip(probs, labels, strict=True))]  # fmt: skip
        runs.append(_run(f"r{k}", rows, {"aurc": values[-1]}))
    result = compare.compare_runs(runs, resamples=300)
    assert result["direction"] == "lower"
    (pair,) = result["pairs"]
    assert pair["difference"] == pytest.approx(values[0] - values[1])
    assert pair["interval"][1] < 0 and "mcnemar" not in pair


def test_single_label_accuracy_with_mcnemar_and_holm(setup: Any) -> None:
    setup.protocol = _protocol(["accuracy"], multiclass={"classes": ["a", "b"]})
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 60)

    def records(right: np.ndarray) -> list[dict[str, Any]]:
        out = []
        for i, (y, ok) in enumerate(zip(labels, right, strict=True)):
            p = [0.9, 0.1] if (y == 0) == bool(ok) else [0.1, 0.9]
            out.append({"sample_id": f"s{i:02d}", "prediction": p, "label": int(y)})
        return out

    rights = [rng.uniform(size=60) < q for q in (0.9, 0.6, 0.55)]
    rights[2][0] = False  # the third run also gives no answer to the first sample
    runs = []
    for k, right in enumerate(rights):
        rows = records(right)
        if k == 2:
            rows[0]["prediction"] = None  # filled as wrong, as on the boards
        runs.append(_run(f"r{k}", rows, {"accuracy": float(right.mean())}))
    result = compare.compare_runs(runs, resamples=500)
    assert result["metric"] == "accuracy" and result["resample_unit"] == "sample"
    pairs = {(p["a"], p["b"]): p for p in result["pairs"]}
    assert set(pairs) == {("r0", "r1"), ("r0", "r2"), ("r1", "r2")}
    first = pairs[("r0", "r1")]
    assert first["difference"] == pytest.approx(rights[0].mean() - rights[1].mean())
    low, high = first["interval"]
    assert low <= first["difference"] <= high
    b = int((rights[0] & ~rights[1]).sum())
    c = int((~rights[0] & rights[1]).sum())
    assert (first["mcnemar"]["b"], first["mcnemar"]["c"]) == (b, c)
    assert compare.holm([p["p_value"] for p in result["pairs"]]) == [
        p["p_holm"] for p in result["pairs"]
    ]
    with pytest.warns(UserWarning, match="100 resamples are too few for 3 pairs.*use 119"):
        few = compare.compare_runs(runs, resamples=100)
    assert min(p["p_value"] for p in few["pairs"]) >= 2 / 101
    table = compare.latex(result)
    assert "lab/r0@v1".replace("_", "\\_") in table and "McNemar" in table
    assert table.count("\\\\") == 4  # the header and three pairs


def test_a_per_sample_metric_is_paired_on_the_common_samples(setup: Any) -> None:
    setup.protocol = _protocol(["mae"])
    labels = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    a = [11.0, 22.0, 33.0, 44.0, 55.0, 66.0]  # errors 1 to 6
    b = [10.0, 20.0, None, 40.0, 50.0, 61.0]  # errors 0 0 - 0 0 1: one missing answer

    def rows(pred: list[Any]) -> list[dict[str, Any]]:
        return [
            {"sample_id": f"p{i // 2}_{i}", "prediction": x, "label": y}
            for i, (x, y) in enumerate(zip(pred, labels, strict=True))
        ]

    runs = [_run("a", rows(a), {"mae": 3.5}), _run("b", rows(b), {"mae": 0.2})]
    result = compare.compare_runs(runs, resamples=500)
    (pair,) = result["pairs"]
    assert pair["difference"] == pytest.approx((1 + 2 + 4 + 5 + 5) / 5)  # sample 3 left out
    assert "mcnemar" not in pair
    from tysirai.catalog.cards import Cluster

    setup.cluster = Cluster(unit="patient", pattern=r"^p(\d+)_")
    by_patient = compare.compare_runs(runs, resamples=500)
    assert by_patient["resample_unit"] == "cluster"
    assert by_patient["pairs"][0]["difference"] == pytest.approx(pair["difference"])
    assert by_patient["pairs"][0]["interval"] != pair["interval"]


def test_runs_of_some_datasets_are_compared_on_those(setup: Any) -> None:
    entry = {"dataset": "lab/A@v1", "split": "test"}
    setup.protocol = _protocol(
        ["mae"],
        groups={"all": {"title": "All"}, "extra": {"title": "Extra", "average": False}},
        datasets=[
            {**entry, "name": "A", "group": "all"},
            {**entry, "name": "B", "group": "all"},
            {**entry, "name": "C", "group": "extra"},
        ],
    )
    rows = [{"sample_id": f"s{i}", "prediction": float(i), "label": 0.0} for i in range(4)]
    runs = [_run(r, rows, {"mae": 1.5}) for r in ("r0", "r1")]  # evaluate --datasets A
    assert compare.compare_runs(runs, resamples=50)["datasets"] == ["A"]
    for r in runs:
        r.metrics = {"datasets": {"C": {"mae": 1.5}}}
    with pytest.raises(compare.CompareError, match="no dataset"):
        compare.compare_runs(runs, resamples=50)


def test_runs_that_cannot_be_compared_are_refused(setup: Any) -> None:
    setup.protocol = _protocol(["mae"])
    rows = [{"sample_id": "a", "prediction": 1.0, "label": 1.0}]
    one = _run("one", rows, {"mae": 0.0})
    with pytest.raises(compare.CompareError, match="two or more"):
        compare.compare_runs([one])
    other = _run("other", rows, {"mae": 0.0}, protocol="toy/else@v1")
    with pytest.raises(compare.CompareError, match="runs of one protocol only"):
        compare.compare_runs([one, other])
    data = _run("data", rows, {"mae": 0.0}, identity={"protocol": "p", "data": "e"})
    with pytest.raises(compare.CompareError, match="other data"):
        compare.compare_runs([one, data])
    fewer = _run("fewer", [{"sample_id": "b", "prediction": 1.0, "label": 1.0}], {"mae": 0.0})
    with pytest.raises(compare.CompareError, match="other samples"):
        compare.compare_runs([one, fewer])
    wrong = _run("wrong", rows, {"mae": 5.0})
    with pytest.raises(compare.CompareError, match="from its predictions"):
        compare.compare_runs([one, wrong])
    with pytest.raises(compare.CompareError, match="not a metric"):
        compare.compare_runs([one, _run("two", rows, {"mae": 0.0})], metric="accuracy")


def test_the_service_names_the_problem(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai import service

    monkeypatch.setenv("TYSIRAI_RUNS", str(tmp_path / "runs"))
    with pytest.raises(service.UsageError, match="no run"):
        service.compare(["0" * 16, "1" * 16])
    with pytest.raises(service.UsageError, match="resamples"):
        service.compare(["0" * 16, "1" * 16], resamples=10)


def _made(batch: int = 64, commit: str = "aaa", **more: Any) -> dict[str, Any]:
    return {
        "settings": {
            "device": "cpu",
            "batch_size": batch,
            "dtype": ["float32"],
            "autocast": None,
        },
        "code": {"commit": commit, "dirty": False},
        "environment": {
            "python": "3.12.1",
            "device": "cpu",
            "libraries": {"tysirai": "0.1.7", "torch": "2.9.1"},
            "packages": {"torch": "2.9.1", "numpy": "2.1.0"},
        },
        **more,
    }


def _differ(*records: dict[str, Any]) -> dict[str, list[Any]]:
    runs = []
    for i, record in enumerate(records):
        identity = {"protocol": "p", "data": "d", "tysirai": "0.1.7", "limit": None}
        base = {"identity": identity, "metric_cards": {"mae": "mae@v1"}}
        runs.append(_run(f"r{i}", [], {}, **{**base, **record}))
    return {d["field"]: list(d["values"].values()) for d in compare.differences(runs, "mae")}


def test_the_differences_between_runs() -> None:
    assert _differ(_made(), _made()) == {}
    assert _differ(_made(), _made(batch=8, commit="bbb")) == {
        "settings.batch_size": [[64], [8]],
        "code.commit": [["aaa"], ["bbb"]],
    }
    gpu = _made()
    gpu["environment"] |= {"gpu": "A100", "packages": {"torch": "2.8.0"}}
    assert _differ(_made(), gpu) == {
        "environment.gpu": [[None], ["A100"]],
        "packages.numpy": [["2.1.0"], [None]],
        "packages.torch": [["2.9.1"], ["2.8.0"]],
    }


def test_a_run_in_shards_lists_every_value() -> None:
    parts = [_made(), _made(batch=8)]
    assert _differ(_made(), _made(shards=parts)) == {"settings.batch_size": [[64], [64, 8]]}
    # also when both runs have the same two values: neither has one setting
    both = _made(attempts=parts)
    assert _differ(both, both) == {"settings.batch_size": [[64, 8], [64, 8]]}


def test_a_missing_value_is_unknown() -> None:
    old = _made()
    del old["code"], old["environment"]["packages"]
    unknown = [["unknown"], ["unknown"]]
    assert _differ(old, old) == {"code.commit": unknown, "code.dirty": unknown}
    old["environment"]["libraries"]["torch"] = "2.4.0"
    assert _differ(_made(), old)["libraries.torch"] == [["2.9.1"], ["2.4.0"]]
