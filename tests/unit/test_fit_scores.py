"""Thresholds fitted on a validation run and applied to a test run (#921)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from tysirai import service
from tysirai.catalog.cards import DatasetCard
from tysirai.eval.fit import Fit, _choose, _nll, _scaled, fit_temperature, score_with_fit
from tysirai.eval.protocol import Protocol, ProtocolError
from tysirai.runs.store import RunStore, run_id, write_json

CLASSES = ["Edema", "Pleural Effusion", "Hernia"]
MODEL = {"graph": "g", "weights": "w"}


def protocol(
    split: str, name: str = "toy/x", classes: list[str] = CLASSES, single: bool = False
) -> Protocol:
    kind = {"prediction": "cls:probs", "metrics": ["accuracy"], "primary": "accuracy",
            "multiclass": {"classes": classes}} if single else {
            "prediction": "multilabel:probs", "metrics": ["auroc_mean"], "primary": "auroc_mean",
            "multilabel": {"classes": classes}}  # fmt: skip
    return Protocol.parse(
        {
            "protocol": "protocol/2", "name": name, "version": "v1", "title": "Toy",
            "task": "toy/findings", "inputs": {"images": "image"}, "target": "findings",
            "preprocessing": "none", "groups": {"all": {"title": "All"}},
            "datasets": [{"name": "d", "dataset": "lab/F@v1", "split": split, "group": "all"}],
            **kind,
        }
    )  # fmt: skip


def records(seed: int, n: int, prefix: str) -> list[dict[str, Any]]:
    """Scores and labels of three classes; the last one has no positive sample."""
    rng = np.random.default_rng(seed)
    y = np.c_[rng.random((n, 2)) < 0.2, np.zeros(n)].astype(int)
    p = 1 / (1 + np.exp(-(rng.normal(size=(n, 3)) + 2 * y - 2)))
    return [
        {"sample_id": f"{prefix}{i // 2}_{i}", "prediction": p[i].tolist(), "label": y[i].tolist()}
        for i in range(n)
    ]


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Makes a stored run of a protocol on a split, from its records."""
    core = tmp_path / "core"
    (core / "protocols" / "toy").mkdir(parents=True)
    (core / "catalog.yaml").write_text("schema: catalog/1\n", encoding="utf-8")
    official = protocol("held_out", "toy/official").model_dump(mode="json", exclude_unset=True)
    (core / "protocols" / "toy" / "official-v1.yaml").write_text(
        yaml.safe_dump(official), encoding="utf-8"
    )
    DatasetCard.parse(
        {
            "name": "lab/F", "version": "v1", "title": "F", "tasks": ["toy/findings"],
            "license": {"name": "unknown", "redistribution": "unstated",
                        "commercial": "unstated", "checked": "2026-12-14"},
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{path}", "media": {"image": "image"},
                        "cluster": {"unit": "patient", "pattern": "([a-z]+[0-9]+)_"}},
            "layers": {"findings": {"type": "multilabel.labels", "scheme": "3 findings"}},
            "splits": {s: {"size": 400} for s in ("val", "test", "held_out")},
        }
    ).save(core / "datasets" / "F")  # fmt: skip
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + core.as_posix())
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TYSIRAI_RUNS", str(tmp_path / "runs"))
    known: dict[str, Protocol] = {}
    monkeypatch.setattr("tysirai.eval.protocol.load_protocol", lambda ref: known[ref])

    def make(
        split: str, rows: list[dict[str, Any]], model: dict[str, str] = MODEL, **spec: Any
    ) -> str:
        chosen = protocol(split, f"toy/{split}{len(known)}", **spec)
        known[chosen.ref] = chosen
        rid = run_id({"model": model, "protocol": chosen.ref})
        store = RunStore()
        work = store.partial(rid)
        text = "".join(json.dumps(r) + "\n" for r in rows)
        (work / "predictions" / "d.jsonl").write_text(text, encoding="utf-8")
        write_json(work / "metrics.json", {})
        store.complete(
            rid,
            {
                "run": "run/1",
                "identity": {"model": model, "protocol": chosen.ref},
                "protocol": chosen.ref,
                "leak_check": {"d": {"status": "unknown", "reasons": ["the model has no card"]}},
            },
        )
        return rid

    return make


def single(seed: int, n: int, prefix: str, sharp: float = 3.0) -> list[dict[str, Any]]:
    """Probabilities of three classes that are too sure: the logits are `sharp` times too large."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 3))
    y = [int(rng.choice(3, p=q)) for q in np.exp(z) / np.exp(z).sum(1, keepdims=True)]
    p = np.exp(sharp * z) / np.exp(sharp * z).sum(1, keepdims=True)
    return [
        {"sample_id": f"{prefix}{i // 2}_{i}", "prediction": p[i].tolist(), "label": y[i]}
        for i in range(n)
    ]


def _search(s: np.ndarray, y: np.ndarray, rule: str) -> float:
    """The rule read literally, over every threshold."""
    best: list[tuple[float, float]] = []
    name, _, target = rule.partition("=")
    for t in [*np.unique(s), np.nextafter(s.max(), np.inf)]:
        said = s >= t
        tp, fp, fn = np.sum(said & y), np.sum(said & ~y), np.sum(~said & y)
        if name == "f1":
            best.append((2 * tp / (2 * tp + fp + fn), t))
        elif name == "sensitivity" and tp / y.sum() >= float(target):
            best.append((t, t))
        elif name == "specificity" and np.sum(~said & ~y) / (~y).sum() >= float(target):
            best.append((-t, t))
    return max(best)[1]


@pytest.mark.parametrize("decimals", [1, 8])  # 1: many ties
@pytest.mark.parametrize(
    "rule", ["f1", "sensitivity=0.9", "sensitivity=1", "specificity=.95", "specificity=1.0"]
)
def test_the_rules_equal_a_direct_search(rule: str, decimals: int) -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.random(80) < 0.3
        s = np.round(rng.random(80) * 0.7 + 0.3 * y, decimals)
        labels = y.astype(float)
        labels[:5] = np.nan  # not scored
        assert _choose(s, labels, rule)[0] == _search(s[5:], y[5:], rule)


def test_a_threshold_goes_from_the_validation_run_to_the_test_run(
    runs: Any, tmp_path: Path
) -> None:
    metrics = pytest.importorskip("sklearn.metrics")
    val, test = records(0, 400, "v"), records(1, 400, "t")
    test[0]["prediction"] = None
    test[1]["label"][0] = -1
    a, b = runs("val", val), runs("test", test)
    out = tmp_path / "fit.json"
    made = service.fit_scores(a, out, "sensitivity=0.9")
    assert made == json.loads(out.read_text(encoding="utf-8")) and made["fit"] == "fit/1"
    assert made["threshold"]["values"]["Hernia"] is None  # no positive sample
    assert all(made["threshold"]["reached"][c] >= 0.9 for c in CLASSES[:2])
    assert made["n"]["Edema"] == {
        "positives": sum(r["label"][0] for r in val),
        "negatives": sum(1 - r["label"][0] for r in val),
    }
    assert made["leak_check"]["status"] == "unknown"
    names = ["sensitivity_edema", "specificity_edema", "f1_edema", "f1_pleural_effusion",
             "f1_mean", "f1_hernia"]  # fmt: skip
    found = service.runs_score(b, names, out)
    scores = found["datasets"]["d"]
    limit = made["threshold"]["values"]["Edema"]
    rows = [r for r in test if r["label"][0] in (0, 1)]
    truth = [r["label"][0] for r in rows]
    said = [1 - r["label"][0] if r["prediction"] is None else int(r["prediction"][0] >= limit)
            for r in rows]  # fmt: skip
    assert scores["sensitivity_edema"] == pytest.approx(metrics.recall_score(truth, said))
    assert scores["specificity_edema"] == pytest.approx(
        metrics.recall_score(truth, said, pos_label=0)
    )
    assert scores["f1_edema"] == pytest.approx(metrics.f1_score(truth, said))
    assert scores["f1_mean"] == pytest.approx(
        (scores["f1_edema"] + scores["f1_pleural_effusion"]) / 2
    )
    assert scores["f1_hernia"] is None and "f1_hernia_interval" not in scores
    assert scores["f1_mean_interval"][0] < scores["f1_mean"] < scores["f1_mean_interval"][1]
    assert (scores["n"], scores["total"], scores["failures"]) == (399, 400, 1)
    assert scores["resample_unit"] == "patient"
    assert scores["reached"]["Edema"] == {
        "validation": made["threshold"]["reached"]["Edema"], "here": scores["sensitivity_edema"],
    }  # fmt: skip
    assert found["fit"]["run"] == a and len(found["fit"]["sha256"]) == 64


def test_a_test_split_or_another_model_is_refused(runs: Any, tmp_path: Path) -> None:
    val = records(0, 60, "v")
    out = tmp_path / "fit.json"
    for split, why in (("test", "named as a test split"), ("held_out", "scored by toy/official")):
        with pytest.raises(service.UsageError, match=why):
            service.fit_scores(runs(split, val), out, "f1")
    for rule in ("0.5", "sensitivity=2", "sensitivity=", "youden"):
        with pytest.raises(service.UsageError, match="expected f1"):
            service.fit_scores(runs("val", val), out, rule)
    with pytest.raises(service.UsageError, match="no class has"):
        nothing = [r | {"label": [0, 0, 0]} for r in val]
        service.fit_scores(runs("val", nothing), out, "f1")
    assert not out.exists()
    a = runs("val", val)
    service.fit_scores(a, out, "f1")
    with pytest.raises(service.UsageError, match="exists"):
        service.fit_scores(a, out, "f1")
    test = records(1, 60, "t")
    with pytest.raises(service.UsageError, match="other weights"):
        service.runs_score(runs("test", test, MODEL | {"weights": "z"}), ["f1_mean"], out)
    with pytest.raises(service.UsageError, match="has the classes"):
        turned = runs("test", test, classes=CLASSES[::-1])
        service.runs_score(turned, ["f1_mean"], out)
    with pytest.raises(service.UsageError, match="1 samples are also in the validation run"):
        service.runs_score(runs("test", [*test, val[0]]), ["f1_mean"], out)
    b = runs("test", test)
    with pytest.raises(service.UsageError, match="name no class"):
        service.runs_score(b, ["f1_blue"], out)
    with pytest.raises(service.UsageError, match="take no threshold"):
        service.runs_score(b, ["auroc_mean", "f1_mean"], out)
    with pytest.raises(service.UsageError, match="fit-scores"):  # never 0.5 without a word
        service.runs_score(b, ["f1_mean"])
    changed = json.loads(out.read_text(encoding="utf-8")) | {"run": "0" * 16}
    out.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(service.UsageError, match="not in the run store"):
        service.runs_score(b, ["f1_mean"], out)


def test_a_protocol_does_not_list_a_threshold_metric() -> None:
    data = protocol("val").model_dump(mode="json", exclude_unset=True)
    data["metrics"] = ["auroc_mean", "sensitivity_edema"]
    with pytest.raises(ProtocolError, match="needs a threshold from a validation run"):
        Protocol.parse(data)


def test_a_missing_answer_is_wrong_at_every_threshold() -> None:
    n = {"A": {"positives": 1, "negatives": 1}, "B": {"positives": 1, "negatives": 1}}
    for limit in (-1.0, 0.5, 2.0):
        fit = Fit.model_validate(
            {
                "run": "r", "protocol": "p", "model": MODEL, "data": [], "n": n, "leak_check": {},
                "threshold": {"rule": "f1", "values": {"A": limit, "B": limit},
                              "reached": {"A": 1.0, "B": 1.0}},
            }
        )  # fmt: skip
        rows = [{"sample_id": "a", "prediction": None, "label": [1, 0]}]
        found = score_with_fit(rows, fit, ["sensitivity_a", "specificity_b"])
        assert found["sensitivity_a"] == 0 and found["specificity_b"] == 0


def test_the_temperature_equals_the_one_of_scikit_learn(runs: Any) -> None:
    pytest.importorskip("sklearn", minversion="1.8")
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(3)
    x = rng.normal(size=(900, 5))
    y = np.argmax(x[:, :3] + rng.normal(size=(900, 3)), axis=1)
    model = FrozenEstimator(LogisticRegression().fit(x[:60], y[:60]))  # too sure
    p, unseen = model.predict_proba(x[60:600]), model.predict_proba(x[600:])
    theirs = CalibratedClassifierCV(model, method="temperature", ensemble=False).fit(
        x[60:600], y[60:600]
    )
    rows = [
        {"sample_id": f"v{i}", "prediction": q.tolist(), "label": int(c)}
        for i, (q, c) in enumerate(zip(p, y[60:600], strict=True))
    ]
    rid = runs("val", rows, single=True)
    found = fit_temperature(RunStore().get(rid), protocol("val", single=True)).temperature
    assert found is not None and found.value > 1.1
    np.testing.assert_allclose(
        _scaled(unseen, found.value), theirs.predict_proba(x[600:]), atol=1e-6
    )
    log_loss = pytest.importorskip("sklearn.metrics").log_loss
    assert found.nll_before == pytest.approx(log_loss(y[60:600], p))
    assert found.nll == pytest.approx(log_loss(y[60:600], _scaled(p, found.value)))
    steps = np.linspace(found.value - 0.2, found.value + 0.2, 41)
    assert min(_nll(p, y[60:600], t) for t in steps) >= found.nll - 1e-12


def test_a_temperature_goes_from_the_validation_run_to_the_test_run(
    runs: Any, tmp_path: Path
) -> None:
    val, test = single(0, 2000, "v"), single(1, 1000, "t")
    val[0]["prediction"] = test[0]["prediction"] = None
    a, b = runs("val", val, single=True), runs("test", test, single=True)
    out = tmp_path / "t.json"
    made = service.fit_scores(a, out, temperature=True)
    assert made == json.loads(out.read_text(encoding="utf-8")) and "threshold" not in made
    assert made["temperature"]["value"] == pytest.approx(3, rel=0.1)  # `sharp`
    assert sum(c["positives"] for c in made["n"].values()) == 1999
    found = service.runs_score(b, ["ece", "brier"], out)
    scores = found["datasets"]["d"]
    plain = service.runs_score(b, ["ece", "brier"])["datasets"]["d"]
    assert scores["before"] == {"ece": plain["ece"], "brier": plain["brier"]}
    assert scores["ece"] < plain["ece"] / 2 and scores["brier"] < plain["brier"]
    for m in ("ece", "brier"):
        assert scores[f"{m}_interval"][0] < scores[f"{m}_interval"][1]
    assert (scores["n"], scores["total"], scores["failures"]) == (999, 1000, 1)
    assert found["fit"]["temperature"] == made["temperature"] and "threshold" not in found["fit"]


def test_a_temperature_is_refused(runs: Any, tmp_path: Path) -> None:
    val, out = single(0, 300, "v"), tmp_path / "t.json"
    a = runs("val", val, single=True)
    for given in ({}, {"threshold": "f1", "temperature": True}):
        with pytest.raises(service.UsageError, match="one of them"):
            service.fit_scores(a, out, **given)
    with pytest.raises(service.UsageError, match="not a multi-label protocol"):
        service.fit_scores(a, out, "f1")
    with pytest.raises(service.UsageError, match="not a single-label protocol"):
        service.fit_scores(runs("val", records(0, 50, "v")), out, temperature=True)
    with pytest.raises(service.UsageError, match="scored by toy/official"):
        service.fit_scores(runs("held_out", val, single=True), out, temperature=True)
    right = [r | {"label": int(np.argmax(r["prediction"]))} for r in val]
    with pytest.raises(service.UsageError, match="no temperature fits"):
        service.fit_scores(runs("val", right, single=True), out, temperature=True)
    logits = [r | {"prediction": [3.0, -1.0, 0.5]} for r in val]
    with pytest.raises(service.ServiceError, match="not probabilities"):
        service.fit_scores(runs("val", logits, single=True), out, temperature=True)
    assert not out.exists()
    service.fit_scores(a, out, temperature=True)
    b = runs("test", single(1, 300, "t"), single=True)
    with pytest.raises(service.UsageError, match="ece and brier only"):
        service.runs_score(b, ["accuracy"], out)
    with pytest.raises(service.UsageError, match="not a single-label protocol"):
        service.runs_score(runs("test", records(1, 50, "t")), ["ece"], out)
    with pytest.raises(service.UsageError, match="also in the validation run"):
        service.runs_score(runs("test", val, single=True), ["ece"], out)
