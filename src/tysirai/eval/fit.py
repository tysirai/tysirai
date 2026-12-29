"""Decision thresholds or a temperature from a validation run, applied to a test run (#921).

A multi-label model gives one score per class. `fit_thresholds` chooses, on the stored predictions
of a validation run, the threshold of each class, and gives a `Fit` (`fit/1`), a small JSON file.
`score_with_fit` applies it, unchanged, to the stored predictions of a test run of the same model.
The model does not run again. The threshold is never chosen on the samples that are scored:
`fit_thresholds` refuses a test split, and `score_with_fit` another model, other classes and runs
that share a sample.

Thresholds. A class is positive when its score is at or above the threshold. The rules:

- `f1`: the threshold with the highest F1;
- `sensitivity=x`: the highest threshold with a sensitivity of at least `x`;
- `specificity=x`: the lowest threshold with a specificity of at least `x`.

The candidates are the scores of the class, and one value above them all, which refuses every
sample; of two thresholds with the same F1 the higher one is taken. A sample without a prediction
is a wrong decision at every threshold (metric cards, `missing: wrong`). A label other than 0 and 1
is not scored. A class without a positive or without a negative sample gets no threshold.

The intervals are percentile bootstraps (2,000 resamples of the test samples, or of their clusters,
NumPy `default_rng(0)`, 95%). They take the threshold as known, so they do not hold its own
uncertainty: `n` in the file says from how many samples it comes.

Temperature (Guo et al., 2017), for the probabilities `p` of a single-label model: `fit_temperature`
finds the `T` with the lowest mean negative log-likelihood of `softmax(log(p + 1e-12) / T)` on the
validation run, and `score_with_fit` gives `ece` and `brier` of these probabilities. The predicted
class does not change. A sample without a prediction is not fitted, and is scored as the metric
card says. The fit in scikit-learn (`CalibratedClassifierCV`, `method="temperature"`) needs an
estimator and not its stored probabilities, so the search is made here with SciPy, in the same
range and with the same `1e-12`; a test compares the two.

Built on: numpy, pydantic, scipy (the search of the temperature).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tysirai.eval.metrics.multilabel import THRESHOLD_METRICS, is_threshold_metric, metric_name

__all__ = [
    "RULES",
    "Fit",
    "FitError",
    "check_fit",
    "fit_temperature",
    "fit_thresholds",
    "score_with_fit",
]

RULES = re.compile(r"f1|(sensitivity|specificity)=(0?\.\d+|1(\.0+)?)")
RESAMPLES = 2000
TEMPERATURE_METRICS = ("ece", "brier")
LOG_RANGE = 10.0
"""The temperature is searched from exp(-10) to exp(10), as in scikit-learn."""


class FitError(ValueError):
    """A fit that may not be made, or not be applied to this run."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Split(_Strict):
    dataset: str
    split: str


class Counts(_Strict):
    positives: int
    negatives: int


class Threshold(_Strict):
    rule: str = Field(pattern=f"^({RULES.pattern})$")
    values: dict[str, float | None]
    """Class to its threshold; null for a class without both label values."""
    reached: dict[str, float | None]
    """Class to the value of the metric of the rule on the validation run."""


class Temperature(_Strict):
    value: float = Field(gt=0)
    nll: float
    """Mean negative log-likelihood on the validation run with this temperature."""
    nll_before: float
    """The same with the probabilities as they were."""


class Fit(_Strict):
    """The file `fit/1`: thresholds or a temperature."""

    fit: Literal["fit/1"] = "fit/1"
    run: str
    """Id of the validation run."""
    protocol: str
    model: dict[str, str]
    """Hashes of the graph and the weights, as in the identity of the run."""
    data: list[Split]
    threshold: Threshold | None = None
    temperature: Temperature | None = None
    n: dict[str, Counts]
    """Class to the samples that the fit comes from, of this class and of the others."""
    leak_check: dict[str, Any]
    """What the validation run knows of the training data of the model: a fit on samples that the
    model was trained on is wrong. `unknown` means that this was not checked."""

    @model_validator(mode="after")
    def _one(self) -> Fit:
        if (self.threshold is None) == (self.temperature is None):
            raise ValueError("a fit has `threshold` or `temperature`")
        if self.threshold is not None and list(self.threshold.values) != list(self.n):
            raise ValueError("`threshold` and `n` have other classes")
        return self


def _arrays(records: Iterable[dict[str, Any]], k: int) -> tuple[np.ndarray, np.ndarray]:
    """Scores and labels, `(N, K)`; a row of NaN for a sample without a prediction, and NaN for
    a label that is not 0 or 1."""
    scores, labels = [], []
    for r in records:
        p = r["prediction"]
        ok = p is not None and np.isfinite(np.asarray(p, float)).all()
        if len(r["label"]) != k or (ok and len(p) != k):
            raise FitError(f"expected {k} scores and {k} labels per sample, one per class")
        scores.append(p if ok else [np.nan] * k)
        labels.append([v if v in (0, 1) else np.nan for v in r["label"]])
    return np.array(scores, float).reshape(-1, k), np.array(labels, float).reshape(-1, k)


def _rates(tp: Any, fn: Any, tn: Any, fp: Any) -> dict[str, np.ndarray]:
    """The metrics of counts; NaN without a positive (specificity: without a negative) sample."""
    tp, fn, tn, fp = (np.asarray(x, float) for x in (tp, fn, tn, fp))
    with np.errstate(invalid="ignore", divide="ignore"):
        return {
            "sensitivity": tp / (tp + fn),
            "specificity": tn / (tn + fp),
            "f1": np.where(tp + fn > 0, 2 * tp / (2 * tp + fp + fn), np.nan),
        }


def _choose(scores: np.ndarray, labels: np.ndarray, rule: str) -> tuple[float, float]:
    """The threshold of one class and the value of the metric of the rule there."""
    scored = ~np.isnan(labels)
    s, y = scores[scored], labels[scored] == 1
    answered = ~np.isnan(s)
    if not answered.any():
        raise FitError("the run has no prediction to fit on")
    top = np.nextafter(s[answered].max(), np.inf)
    thresholds = np.r_[np.unique(s[answered]), top]
    pos, neg = np.sort(s[answered & y]), np.sort(s[answered & ~y])
    tp = len(pos) - np.searchsorted(pos, thresholds, side="left")
    fp = len(neg) - np.searchsorted(neg, thresholds, side="left") + np.sum(~answered & ~y)
    rates = _rates(tp, y.sum() - tp, (~y).sum() - fp, fp)
    name, _, target = rule.partition("=")
    values = rates[name]
    if name == "f1":
        i = np.flatnonzero(values == values.max())[-1]
    else:
        reached = np.flatnonzero(values >= float(target))
        if not len(reached):  # missing answers are wrong at every threshold
            raise FitError(f"no threshold reaches {rule}: samples without a prediction")
        i = reached[-1] if name == "sensitivity" else reached[0]
    return float(thresholds[i]), float(values[i])


def _test_split(dataset: str, split: str) -> str | None:
    """Why nothing may be fitted on a split; None: it may."""
    from tysirai.catalog.benchmarks import test_parts
    from tysirai.eval.protocol import scored_by

    if refs := test_parts(dataset, split):
        return f"is the test part of {', '.join(refs)}"
    if refs := scored_by(dataset, split):
        return f"is scored by {', '.join(refs)}"
    return "is named as a test split" if split.lower().startswith("test") else None


def _validation_entry(protocol: Any) -> Any:
    """The one dataset of a protocol, refused when a split of it is a test split."""
    if len(protocol.datasets) != 1:
        raise FitError(f"{protocol.ref} has {len(protocol.datasets)} datasets: fit on one")
    (entry,) = protocol.datasets
    for split in entry.splits:
        if why := _test_split(entry.dataset, split):
            raise FitError(f"{entry.dataset} {split} {why}: fit on another split")
    return entry


def _about(run: Any, protocol: Any, entry: Any) -> dict[str, Any]:
    """Where a fit comes from: the fields that both kinds have."""
    return {
        "run": run.id,
        "protocol": protocol.ref,
        "model": run.record["identity"]["model"],
        "data": [Split(dataset=entry.dataset, split=s) for s in entry.splits],
        "leak_check": run.record.get("leak_check", {}).get(entry.name, {"status": "unknown"}),
    }


def fit_thresholds(run: Any, protocol: Any, rule: str) -> Fit:
    """The thresholds of a validation run (`tysirai.runs.store.Run`) of `protocol`."""
    if not RULES.fullmatch(rule):
        raise FitError(f"threshold {rule!r}: expected f1, sensitivity=0.95 or specificity=0.9")
    if protocol.multilabel is None:
        raise FitError(f"{protocol.ref} is not a multi-label protocol")
    entry = _validation_entry(protocol)
    classes = protocol.multilabel.classes
    scores, labels = _arrays(run.predictions(entry.name), len(classes))
    values: dict[str, float | None] = {}
    reached: dict[str, float | None] = {}
    n = {}
    for k, name in enumerate(classes):
        n[name] = Counts(positives=int(np.sum(labels[:, k] == 1)),
                         negatives=int(np.sum(labels[:, k] == 0)))  # fmt: skip
        values[name] = reached[name] = None
        if n[name].positives and n[name].negatives:
            try:
                values[name], reached[name] = _choose(scores[:, k], labels[:, k], rule)
            except FitError as exc:
                raise FitError(f"{name}: {exc}") from None
    if all(v is None for v in values.values()):
        raise FitError("no class has positive and negative samples")
    threshold = Threshold(rule=rule, values=values, reached=reached)
    return Fit(threshold=threshold, n=n, **_about(run, protocol, entry))


def _scaled(probs: np.ndarray, temperature: float) -> np.ndarray:
    """`softmax(log(p + 1e-12) / temperature)` of `(N, K)` probabilities."""
    z = np.log(probs + 1e-12) / temperature
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return np.asarray(z / z.sum(axis=1, keepdims=True))


def _nll(probs: np.ndarray, labels: np.ndarray, temperature: float) -> float:
    z = np.log(probs + 1e-12) / temperature
    top = z.max(axis=1)
    total = top + np.log(np.exp(z - top[:, None]).sum(axis=1))
    return float(np.mean(total - z[np.arange(len(z)), labels]))


def _answered(records: Sequence[dict[str, Any]]) -> list[bool]:
    return [r["prediction"] is not None and bool(np.isfinite(r["prediction"]).all())
            for r in records]  # fmt: skip


def fit_temperature(run: Any, protocol: Any) -> Fit:
    """The temperature of a validation run (`tysirai.runs.store.Run`) of `protocol`."""
    from tysirai.eval.metrics.multiclass import check_probabilities

    if protocol.multiclass is None:
        raise FitError(f"{protocol.ref} is not a single-label protocol")
    entry = _validation_entry(protocol)
    try:
        from scipy.optimize import minimize_scalar
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("the temperature needs scipy: pip install 'tysirai[report]'") from exc

    classes = protocol.multiclass.classes
    records = run.predictions(entry.name)
    kept = [r for r, ok in zip(records, _answered(records), strict=True) if ok]
    if not kept:
        raise FitError("the run has no prediction to fit on")
    if any(len(r["prediction"]) != len(classes) for r in kept):
        raise FitError(f"expected {len(classes)} probabilities per sample, one per class")
    p, y = check_probabilities(np.array([r["prediction"] for r in kept], float),
                               np.array([r["label"] for r in kept]))  # fmt: skip
    found = minimize_scalar(lambda x: _nll(p, y, float(np.exp(x))), method="bounded",
                            bounds=(-LOG_RANGE, LOG_RANGE), options={"xatol": 1e-10})  # fmt: skip
    # at a limit, or as good there: the curve is flat when every prediction is right
    ends = min(_nll(p, y, float(np.exp(x))) for x in (-LOG_RANGE, LOG_RANGE))
    if abs(found.x) > LOG_RANGE - 0.01 or ends <= found.fun + 1e-12:
        raise FitError(
            "no temperature fits: the likelihood does not fall before the limit of the search, "
            "as when every prediction is right or none says more than chance"
        )
    value = float(np.exp(found.x))
    count = np.bincount(y, minlength=len(classes)).tolist()
    return Fit(
        temperature=Temperature(value=value, nll=_nll(p, y, value), nll_before=_nll(p, y, 1.0)),
        n={c: Counts(positives=m, negatives=len(y) - m)
           for c, m in zip(classes, count, strict=True)},
        **_about(run, protocol, entry),
    )  # fmt: skip


def check_fit(fit: Fit, run: Any, protocol: Any, fitted: Any) -> None:
    """Refuse a fit for another model or other classes than those of `run`, or when a sample of
    `run` is in `fitted`, the validation run of the fit."""
    from tysirai.catalog.names import load_names

    kind, section = (("multi-label", protocol.multilabel) if fit.threshold
                     else ("single-label", protocol.multiclass))  # fmt: skip
    if section is None:
        raise FitError(f"{protocol.ref} is not a {kind} protocol")
    if list(fit.n) != list(section.classes):
        raise FitError(f"the fit has the classes {list(fit.n)}, "
                       f"{protocol.ref} has {section.classes}")  # fmt: skip
    if run.record["identity"]["model"] != fit.model:
        raise FitError(f"run {run.id} is of another graph or other weights than run {fit.run}")
    names = load_names()
    used = {r["sample_id"] for path in (fitted.path / "predictions").glob("*.jsonl")
            for r in fitted.predictions(path.stem)}  # fmt: skip
    for entry in protocol.datasets:
        if not any(names.same(s.dataset, entry.dataset) for s in fit.data):
            continue  # ids are unique within a dataset only
        shared = used & {r["sample_id"] for r in run.predictions(entry.name)}
        if shared:
            raise FitError(f"{entry.name}: {len(shared)} samples are also in the validation run "
                           f"{fit.run}, for example {min(shared)}")  # fmt: skip


def score_with_fit(
    records: Sequence[dict[str, Any]],
    fit: Fit,
    metrics: Sequence[str],
    clusters: np.ndarray | None = None,
) -> dict[str, Any]:
    """The metrics of the records of one dataset with the fit applied, each with its interval. With
    thresholds also `reached`: per class the metric of the rule on the validation run and here. With
    a temperature also `before`: the metrics of the probabilities as they were."""
    if fit.temperature is not None:
        return _score_scaled(records, fit, fit.temperature.value, metrics, clusters)
    assert fit.threshold is not None
    if others := [m for m in metrics if not is_threshold_metric(m)]:
        raise FitError(f"{others} take no threshold: score them without a fit")
    return _score_at(records, fit.threshold, metrics, clusters)


def _score_scaled(
    records: Sequence[dict[str, Any]],
    fit: Fit,
    temperature: float,
    metrics: Sequence[str],
    clusters: np.ndarray | None,
) -> dict[str, Any]:
    from tysirai.eval.metrics.multiclass import score_multiclass

    if others := [m for m in metrics if m not in TEMPERATURE_METRICS]:
        raise FitError(f"{others}: a temperature is applied to ece and brier only")
    labels = [r["label"] for r in records]
    given = [r["prediction"] if ok else None
             for r, ok in zip(records, _answered(records), strict=True)]  # fmt: skip
    k = len(fit.n)
    # scored first: it refuses scores that are not probabilities, which cannot be scaled
    before = score_multiclass(given, labels, k=k, metrics=metrics, primary=metrics[0], resamples=0)
    scaled = [None if p is None else _scaled(np.array([p], float), temperature)[0] for p in given]
    out: dict[str, Any] = {}
    for m in metrics:  # one call per metric: each gets its interval
        one = score_multiclass(scaled, labels, k=k, metrics=[m], primary=m, clusters=clusters)
        if one.interval is not None and one.interval[0] == one.interval[1]:
            one.interval = None  # the same value in every resample: the error is unknown
        out |= one.as_dict()
    return out | {"before": before.values}


def _score_at(
    records: Sequence[dict[str, Any]],
    threshold: Threshold,
    metrics: Sequence[str],
    clusters: np.ndarray | None,
) -> dict[str, Any]:
    from tysirai.eval.stats import resampled_ci, row_resamples

    classes = list(threshold.values)
    names = {metric_name(c, m): (m, k) for m in THRESHOLD_METRICS for k, c in enumerate(classes)}
    means = {f"{m}_mean": m for m in THRESHOLD_METRICS}
    if unknown := sorted(set(metrics) - set(names) - set(means)):
        raise FitError(f"{unknown} name no class of the fit")
    scores, labels = _arrays(records, len(classes))
    limits = np.array([np.nan if v is None else v for v in threshold.values.values()])
    scored = ~np.isnan(labels) & ~np.isnan(limits)
    y = labels == 1
    with np.errstate(invalid="ignore"):
        said = np.where(np.isnan(scores), ~y, scores >= limits)  # no answer: the wrong decision
    # one column per class of each count, so that a resample is a sum over its rows
    cells = np.hstack([scored & y & said, scored & y & ~said, scored & ~y & ~said,
                       scored & ~y & said]).astype(np.float32)  # fmt: skip

    def values(counts: np.ndarray) -> dict[str, np.ndarray]:
        """Every metric, one value per row of counts."""
        rates = _rates(*np.split(counts, 4, axis=-1))
        found = {name: rates[m][..., k] for name, (m, k) in names.items()}
        for name, m in means.items():
            defined = ~np.isnan(rates[m])
            with np.errstate(invalid="ignore"):
                found[name] = np.where(defined, rates[m], 0).sum(-1) / defined.sum(-1)
        return found

    def shown(value: Any) -> float | None:
        return None if np.isnan(value) else float(value)

    whole = values(cells.sum(0, dtype=np.float64))
    out: dict[str, Any] = {"n": int((~np.isnan(scores).any(1)).sum()), "total": len(records)}
    out["failures"] = out["total"] - out["n"]
    out |= {m: shown(whole[m]) for m in metrics}
    if len(records) and (clusters is None or np.unique(clusters).size > 1):
        rng = np.random.default_rng(0)
        drawn = row_resamples(len(cells), clusters, RESAMPLES, rng)
        times = (np.bincount(rows, minlength=len(cells)).astype(np.float32) for rows in drawn)
        draws = values(np.array([t @ cells for t in times], dtype=np.float64))
        for m in metrics:
            if not np.isnan(draws[m]).all():
                low, high = resampled_ci(draws[m])
                if low != high:  # the same value in every resample: the error is unknown
                    out[f"{m}_interval"] = [low, high]
    rule = threshold.rule.partition("=")[0]
    out["reached"] = {
        c: {"validation": threshold.reached[c], "here": shown(whole[metric_name(c, rule)])}
        for c in classes
    }
    return out
