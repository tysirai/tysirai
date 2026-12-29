"""Decision thresholds fitted on a validation run and applied to a test run (#921).

A multi-label model gives one score per class. `fit_thresholds` chooses, on the stored predictions
of a validation run, the threshold of each class, and gives a `Fit` (`fit/1`), a small JSON file.
`score_with_fit` applies it, unchanged, to the stored predictions of a test run of the same model.
The model does not run again. The threshold is never chosen on the samples that are scored:
`fit_thresholds` refuses a test split, and `score_with_fit` another model, other classes and runs
that share a sample.

A class is positive when its score is at or above the threshold. The rules:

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

Built on: numpy, pydantic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from tysirai.eval.metrics.multilabel import THRESHOLD_METRICS, metric_name

__all__ = ["RULES", "Fit", "FitError", "check_fit", "fit_thresholds", "score_with_fit"]

RULES = re.compile(r"f1|(sensitivity|specificity)=(0?\.\d+|1(\.0+)?)")
RESAMPLES = 2000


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


class Fit(_Strict):
    """The file `fit/1`."""

    fit: Literal["fit/1"] = "fit/1"
    run: str
    """Id of the validation run."""
    protocol: str
    model: dict[str, str]
    """Hashes of the graph and the weights, as in the identity of the run."""
    data: list[Split]
    threshold: Threshold
    n: dict[str, Counts]
    """Class to the scored samples that the threshold comes from."""
    leak_check: dict[str, Any]
    """What the validation run knows of the training data of the model: a threshold from samples
    that the model was trained on is wrong. `unknown` means that this was not checked."""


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
    """Why no threshold may be chosen on a split; None: it may."""
    from tysirai.catalog.benchmarks import test_parts
    from tysirai.eval.protocol import scored_by

    if refs := test_parts(dataset, split):
        return f"is the test part of {', '.join(refs)}"
    if refs := scored_by(dataset, split):
        return f"is scored by {', '.join(refs)}"
    return "is named as a test split" if split.lower().startswith("test") else None


def fit_thresholds(run: Any, protocol: Any, rule: str) -> Fit:
    """The thresholds of a validation run (`tysirai.runs.store.Run`) of `protocol`."""
    if not RULES.fullmatch(rule):
        raise FitError(f"threshold {rule!r}: expected f1, sensitivity=0.95 or specificity=0.9")
    if protocol.multilabel is None:
        raise FitError(f"{protocol.ref} is not a multi-label protocol")
    if len(protocol.datasets) != 1:
        raise FitError(f"{protocol.ref} has {len(protocol.datasets)} datasets: fit on one")
    (entry,) = protocol.datasets
    for split in entry.splits:
        if why := _test_split(entry.dataset, split):
            raise FitError(f"{entry.dataset} {split} {why}: choose the threshold on another split")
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
    return Fit(
        run=run.id,
        protocol=protocol.ref,
        model=run.record["identity"]["model"],
        data=[Split(dataset=entry.dataset, split=s) for s in entry.splits],
        threshold=Threshold(rule=rule, values=values, reached=reached),
        n=n,
        leak_check=run.record.get("leak_check", {}).get(entry.name, {"status": "unknown"}),
    )


def check_fit(fit: Fit, run: Any, protocol: Any, fitted: Any) -> None:
    """Refuse a fit for another model or other classes than those of `run`, or when a sample of
    `run` is in `fitted`, the validation run of the fit."""
    from tysirai.catalog.names import load_names

    if protocol.multilabel is None:
        raise FitError(f"{protocol.ref} is not a multi-label protocol")
    if list(fit.threshold.values) != list(protocol.multilabel.classes):
        raise FitError(f"the fit has the classes {list(fit.threshold.values)}, "
                       f"{protocol.ref} has {protocol.multilabel.classes}")  # fmt: skip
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
    """The threshold metrics of the records of one dataset, each with its interval, and `reached`:
    per class the metric of the rule on the validation run and here."""
    from tysirai.eval.stats import resampled_ci, row_resamples

    classes = list(fit.threshold.values)
    names = {metric_name(c, m): (m, k) for m in THRESHOLD_METRICS for k, c in enumerate(classes)}
    means = {f"{m}_mean": m for m in THRESHOLD_METRICS}
    if unknown := sorted(set(metrics) - set(names) - set(means)):
        raise FitError(f"{unknown} name no class of the fit")
    scores, labels = _arrays(records, len(classes))
    limits = np.array([np.nan if v is None else v for v in fit.threshold.values.values()])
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
    rule = fit.threshold.rule.partition("=")[0]
    out["reached"] = {
        c: {"validation": fit.threshold.reached[c], "here": shown(whole[metric_name(c, rule)])}
        for c in classes
    }
    return out
