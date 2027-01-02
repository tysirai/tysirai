"""The mean of the predictions of several runs, scored as a run of its own (#961).

`combine_runs` takes two or more runs of one protocol, checks them as `compare` does (the same
protocol, data and samples, and here also the same labels), takes the weighted mean of the
predictions of each sample, and scores it with the protocol. No model runs, so the runs are the
only input. `summary` compares the result with its best member.

1. Families: single-label and multi-label classification (the mean of the probabilities) and
   numbers (the mean of the predictions; `clip` bounds the mean, as it bounds a prediction).
   Class numbers, binary answers, texts, boxes and pairs have no such mean and are refused, and
   so are multi-label scores out of [0, 1]: the logits of two models may have another scale.
2. A sample that a member did not answer has no answer (`missing="none"`), or the mean of the
   members that answered it (`"others"`).
3. The run records its members with their weights (`combined`), and no model. A board never
   takes it (`tysirai.runs.leaderboard`).

The members are sorted by their id and the weights divided by the smallest, so the order of the
runs and the scale of the weights change nothing, not even the id of the result.

Built on: `tysirai.eval.scorers`, `tysirai.runs.compare`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal, get_args

from tysirai.eval.metrics.card import card_for
from tysirai.eval.protocol import Protocol, load_protocol
from tysirai.eval.scorers import pooled_scores, score_records
from tysirai.runs.compare import CompareError, _averaged, _check, _value, compare_runs, prefix_of
from tysirai.runs.renamed import protocol_hashes
from tysirai.runs.store import RUN_SCHEMA, Run, RunStore, canonical_hash, run_id, write_json

__all__ = ["CombineError", "Missing", "combine_runs", "join_folds", "summary"]

Missing = Literal["none", "others"]
"""What a sample gets that a member did not answer: no answer, or the mean of the others."""
MOST = 1e9
"""The largest ratio of two weights: above it, a run changes nothing in the mean."""
Records = list[dict[str, Any]]


class CombineError(ValueError):
    """Runs that cannot be combined; `errors` lists every problem."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


def combine_runs(
    runs: Sequence[Run],
    *,
    weights: Sequence[float] | None = None,
    name: str | None = None,
    missing: Missing | str = "none",
    store: RunStore | None = None,
) -> Run:
    """The run of the mean predictions of `runs`, in `store` (reused when it exists). `name`
    labels it in the record; it is not a model of the catalog."""
    from tysirai import __version__

    if problems := _wrong_call(runs, weights, missing):
        raise CombineError(problems)
    given = weights if weights is not None else [1.0] * len(runs)
    ordered = sorted(zip(runs, given, strict=True), key=lambda pair: pair[0].id)
    members = [r for r, _ in ordered]
    share = [float(f"{w / min(given):.12g}") for _, w in ordered]  # 0.3 / 0.1 is 3
    first = runs[0]  # the problems name the runs in the given order
    if problems := _check(runs):
        raise CombineError(problems)
    if first.record.get("corruptions"):
        raise CombineError(["runs on changed images (corruptions) are not combined"])
    protocol = load_protocol(first.record["protocol"])
    if problem := _no_mean(protocol):
        raise CombineError([problem])
    made = list(first.metrics["datasets"])
    if len(made) < len(protocol.datasets):  # `evaluate --datasets`
        protocol = protocol.subset(made)
    if first.record["identity"]["protocol"]["sha256"] not in protocol_hashes(protocol):
        raise CombineError([f"the catalog has another content of {protocol.ref} than the runs"])
    records: dict[str, Records] = {}
    counts: dict[str, dict[str, int]] = {}
    for entry in protocol.datasets:
        own = {r.id: r.predictions(entry.name) for r in runs}
        if found := _different(runs, list(own.values()), entry.name, protocol):
            problems += found
            continue
        tables = [own[r.id] for r in members]
        records[entry.name], counts[entry.name] = _mean_records(tables, share, missing)
    if problems:
        raise CombineError(problems)
    listed: list[dict[str, Any]] = [
        {"id": r.id, "weight": w} for r, w in zip(members, share, strict=True)
    ]
    identity = {
        "model": None,
        "name": name,
        "combined": {"members": listed, "missing": missing},
        "protocol": _with_prefix(first.record["identity"]["protocol"], runs),
        "data": first.record["identity"]["data"],
        "limit": first.record["identity"].get("limit"),
        "tysirai": __version__,
    }
    about = {
        "combined": {
            "members": [{**member, **_about(r)} for r, member in zip(members, listed, strict=True)],
            "missing": missing,
            "datasets": counts,
        }
    }
    return _save(protocol, first, identity, name, records, about, store)


def join_folds(
    runs: Sequence[Run], *, name: str | None = None, store: RunStore | None = None
) -> Run:
    """One result of a cross-validation: `runs` has the run of the model of each fold, each on its
    own fold of the protocol (`evaluate(model, protocol, datasets=["fold0"])`). The result has the
    mean and the standard deviation over the folds, or with `folds: pooled` the score of all
    predictions together. Every fold is needed, each once."""
    from tysirai import __version__

    if not runs:
        raise CombineError(["give the run of each fold"])
    first = runs[0]
    if other := [r.id for r in runs if r.record["protocol"] != first.record["protocol"]]:
        raise CombineError([f"{other} are of another protocol than {first.record['protocol']}"])
    if any(r.record.get("corruptions") for r in runs):
        raise CombineError(["runs on changed images (corruptions) are not joined"])
    protocol = load_protocol(first.record["protocol"])
    problems: list[str] = []
    by_fold: dict[str, Run] = {}
    for run in runs:
        own = list(run.metrics["datasets"])
        if run.record["identity"].get("limit"):
            problems.append(f"run {run.id} has a limit, so it is not the whole fold")
        if set(own) - {e.name for e in protocol.datasets}:
            problems.append(f"run {run.id} has {own}, which are no folds of {protocol.ref}")
        elif run.record["identity"]["protocol"]["sha256"] not in protocol_hashes(
            protocol.subset(own) if len(own) < len(protocol.datasets) else protocol
        ):
            problems.append(f"the catalog has another content of {protocol.ref} than run {run.id}")
        for fold in own:
            if by_fold.setdefault(fold, run) is not run:
                problems.append(f"{fold} is in the runs {by_fold[fold].id} and {run.id}")
    if absent := [e.name for e in protocol.datasets if e.name not in by_fold]:
        problems.append(f"incomplete: no run of {absent}; it needs every fold of {protocol.ref}")
    if len(graphs := {p: r.id for r in runs if (p := prefix_of(r)) is not None}) > 1:
        problems.append(f"the runs {[*graphs.values()]} were made with different prefix graphs")
    if problems:
        raise CombineError(problems)
    folds = [{"fold": e.name, "id": by_fold[e.name].id} for e in protocol.datasets]
    identity = {
        "model": None,
        "name": name,
        "folds": folds,
        "protocol": _with_prefix(
            {"ref": protocol.ref, "sha256": canonical_hash(protocol.identity())}, runs
        ),
        "data": [
            data
            for e in protocol.datasets
            for data in by_fold[e.name].record["identity"]["data"]
            if data["name"] == e.name
        ],
        "limit": None,
        "tysirai": __version__,
    }  # fmt: skip
    records = {e.name: by_fold[e.name].predictions(e.name) for e in protocol.datasets}
    about = {"folds": [{**f, **_about(by_fold[f["fold"]])} for f in folds]}
    return _save(protocol, first, identity, name, records, about, store)


def _with_prefix(protocol: dict[str, Any], runs: Sequence[Run]) -> dict[str, Any]:
    """`protocol` with the prefix graph of the runs, or without one when a run has none that is
    known (the predictions of a file)."""
    found = {prefix_of(r) for r in runs}
    known = {k: v for k, v in protocol.items() if k != "prefix"}
    return known if None in found else {**known, "prefix": found.pop()}


def _about(run: Run) -> dict[str, Any]:
    """What the record of a run made of others says of one of them."""
    found = run.record.get("oracles")
    return {
        "model": (run.record.get("model") or {}).get("name"),
        "leak_check": run.record.get("leak_check"),
        **({"oracles": found} if found else {}),
    }


def _save(
    protocol: Protocol, first: Run, identity: dict[str, Any], name: str | None,
    records: dict[str, Records], about: dict[str, Any], store: RunStore | None,
) -> Run:  # fmt: skip
    """Score the records as a run without a model, and keep it in `store`."""
    from tysirai.runs.plugins import plugins
    from tysirai.runs.provenance import code, environment

    rid = run_id(identity)
    store = store if store is not None else RunStore()
    with store.lock(rid):
        if (existing := store.get(rid)) is not None:
            return existing
        started = datetime.now(UTC).isoformat(timespec="seconds")
        work = store.partial(rid)
        scores = {}
        for entry in protocol.datasets:
            (work / "predictions" / f"{entry.name}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in records[entry.name]),
                encoding="utf-8",
                newline="\n",
            )
            scores[entry.name], _ = score_records(protocol, entry, records[entry.name])
        write_json(
            work / "metrics.json",
            {
                "protocol": protocol.ref,
                "datasets": {n: s.as_dict() for n, s in scores.items()},
                "averages": protocol.averages(
                    scores, pooled_scores(protocol, work / "predictions")
                ),
            },
        )
        outside = plugins(metrics=[(protocol.family, m) for m in protocol.metrics])
        record = {
            "run": RUN_SCHEMA,
            "identity": identity,
            "model": {"name": name},
            **about,
            "protocol": protocol.ref,
            "catalog": first.record.get("catalog"),
            "catalog_revision": first.record.get("catalog_revision"),
            "settings": {"device": "none", "batch_size": None},
            "metric_cards": {
                m: f"{(card := card_for(protocol.family, m)).name}@{card.version}"
                for m in protocol.metrics
            },
            "terms": first.record.get("terms"),
            "environment": environment("cpu"),
            "code": code(),
            **({"plugins": outside} if outside else {}),
            "leak_check": None,  # that of each member is in `about`
            "complexity": None,
            "started": started,
            "finished": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        return store.complete(rid, record)


def _wrong_call(runs: Sequence[Run], weights: Sequence[float] | None, missing: str) -> list[str]:
    if len(runs) < 2:
        return ["give two or more runs"]
    if len({r.id for r in runs}) != len(runs):
        return ["a run is given twice; give it a weight"]
    problems = []
    if weights is not None and len(weights) != len(runs):
        problems.append(f"{len(runs)} runs and {len(weights)} weights: give one for each run")
    if weights is not None and not all(math.isfinite(w) and w > 0 for w in weights):
        problems.append("the weights are finite numbers above 0")
    elif weights and max(weights) / MOST > min(weights):
        problems.append(f"a weight is at most {MOST:g} times another: leave that run out")
    if missing not in get_args(Missing):
        problems.append(f"missing: {missing!r} is not one of {', '.join(get_args(Missing))}")
    return problems


def _no_mean(protocol: Protocol) -> str | None:
    """Why the predictions of the protocol have no mean, or None."""
    if protocol.family not in ("multiclass", "multilabel", "number"):
        return (
            f"{protocol.ref} is a {protocol.family} protocol; only single-label and multi-label "
            "probabilities and numbers are combined"
        )
    if protocol.classes:
        return f"{protocol.ref} scores class numbers, which have no mean"
    return None


def _different(
    runs: Sequence[Run], tables: list[Records], name: str, protocol: Protocol
) -> list[str]:
    """The runs whose records of the dataset `name` cannot be joined to those of the first."""
    problems = []
    labels = [{str(r["sample_id"]): r["label"] for r in table} for table in tables]
    for run, table, own in zip(runs, tables, labels, strict=True):
        if len(own) != len(table):
            problems.append(f"run {run.id} repeats sample ids in {name}")
        elif own.keys() != labels[0].keys():
            problems.append(f"run {run.id} has other samples than run {runs[0].id} on {name}")
        elif own != labels[0]:
            problems.append(f"run {run.id} has other labels than run {runs[0].id} on {name}")
        if protocol.family != "number" and any(
            not 0 <= v <= 1 for r in table for v in r["prediction"] or ()
        ):
            problems.append(f"run {run.id} has scores on {name} that are not probabilities")
    return problems


def _mean_records(
    tables: list[Records], weights: Sequence[float], missing: str
) -> tuple[Records, dict[str, int]]:
    """One record per sample, with the fields of the first run and the mean of the predictions;
    and the samples, those that a run did not answer, and those left without an answer."""
    # shortcut: every prediction is in memory (about 1.6 GB a run for ImageNet-1k); read the
    # files side by side if it matters
    by_id = [{str(r["sample_id"]): r for r in table} for table in tables]
    out: Records = []
    incomplete = 0
    for record in tables[0]:
        same = [own[str(record["sample_id"])] for own in by_id]
        answers = [
            (w, r["prediction"])
            for w, r in zip(weights, same, strict=True)
            if r["prediction"] is not None and r.get("found", True)
        ]
        whole = len(answers) == len(same)
        incomplete += not whole
        # of the answer of one model
        made = {k: v for k, v in record.items() if k not in ("cut", "mass", "first")}
        made["prediction"] = _mean(answers) if whole or (answers and missing == "others") else None
        if seen := [r["found"] for r in same if "found" in r]:  # a prediction file has none
            # not found by a run: no answer of a model is missing there, so it is no failure
            made["found"] = any(seen) if missing == "others" else all(seen)
        out.append(made)
    left = sum(r["prediction"] is None for r in out)
    return out, {"samples": len(out), "incomplete": incomplete, "missing": left}


def _mean(answers: list[tuple[float, Any]]) -> Any:
    total = sum(w for w, _ in answers)
    if isinstance(answers[0][1], list):
        columns = zip(*(p for _, p in answers), strict=True)
        return [
            sum(w * v for (w, _), v in zip(answers, column, strict=True)) / total
            for column in columns
        ]
    return sum(w * p for w, p in answers) / total


def summary(run: Run, members: Sequence[Run]) -> dict[str, Any]:
    """The primary metric of a combined run and of its members, and the paired difference to the
    best member (`compare_runs`), or in `to_best_missing` why there is none. The best member is
    chosen on the data of the comparison, so its own value is a little too good."""
    protocol = load_protocol(run.record["protocol"])
    metric = protocol.primary
    averaged = _averaged(protocol, run)
    out: dict[str, Any] = {
        "id": run.id,
        "name": run.record["model"]["name"],
        "protocol": protocol.ref,
        "metric": metric,
        "value": None,
        "interval": None,
        "datasets": run.metrics["datasets"],
        "missing": run.record["combined"]["datasets"],
        "members": [
            {**{k: m[k] for k in ("id", "weight", "model")}, "value": None, "interval": None}
            for m in run.record["combined"]["members"]
        ],
        "best": None,
        "to_best": None,
    }

    def interval(own: Run) -> list[float] | None:
        """That of the record: only a value of one dataset has one."""
        if len(averaged) != 1:
            return None
        found: list[float] | None = own.metrics["datasets"][averaged[0]].get(f"{metric}_interval")
        return found

    try:
        if not averaged:
            raise CompareError([f"no dataset of the run is averaged by {protocol.ref}"])
        out |= {"value": _value(run, protocol, averaged, metric), "interval": interval(run)}
        by_id = {r.id: r for r in members}
        for m in out["members"]:
            own = by_id[m["id"]]
            m |= {"value": _value(own, protocol, averaged, metric), "interval": interval(own)}
        lower = card_for(protocol.family, metric).direction == "lower"
        best = (min if lower else max)(out["members"], key=lambda m: m["value"])
        out["best"] = best["id"]
        (pair,) = compare_runs([run, by_id[best["id"]]])["pairs"]
        out["to_best"] = {k: v for k, v in pair.items() if k not in ("a", "b", "p_holm")}
    except CompareError as exc:
        out["to_best_missing"] = str(exc)
    return out
