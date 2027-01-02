"""Paired comparison of runs of one protocol: differences, intervals and tests (#695).

`compare_runs` takes two or more runs of the same protocol and gives, for each pair:

1. `difference`: the value of the first run minus the value of the second, on the metric (the
   primary of the protocol by default), as the mean over the averaged datasets. It is the effect
   size, in the unit of the metric. For a metric that is a mean of per-sample values, it is the
   mean of the paired differences over the samples that both runs score.
2. `interval`: its percentile interval by paired bootstrap, the same resamples for both runs;
   a dataset whose card names a cluster (the patient of an X-ray) is resampled by whole
   clusters, as on the boards, and samples that two averaged datasets share are drawn once.
3. `p_value`: the two-sided bootstrap p-value of a difference of 0, `2 (1 + k) / (resamples + 1)`
   with `k` the resamples on the rarer side of 0, and `p_holm` the p-value corrected with Holm's
   method over the pairs of the call. A warning says when `resamples` is too low for any `p_holm`
   to reach 0.05.
4. `mcnemar`: for a metric that is right or wrong per sample (word accuracy, exact match, the
   single-label accuracy), McNemar's exact test over the samples of the averaged datasets:
   `b` the samples the first run gets right and the second wrong, `c` the reverse, the p-value
   of the binomial test of `b` in `b + c` at 0.5, and `p_holm` over the pairs. It treats the
   samples as independent, also on a dataset with clusters.

Missing answers are treated as on the boards: a per-sample metric leaves the sample out (a
text metric scores it), and a single-label or multi-label metric fills it or leaves it out, as its
card says. A sample that the prefix of the protocol dropped is not scored. The runs must have the
same protocol, read the same data and have the same sample ids; the values are scored again from
the predictions and must equal the metrics of each run.

`differences` lists the versions and settings that are not the same in all the runs (#735). It
refuses nothing and changes no number.

`latex` writes the pairs as the rows of a LaTeX table.

Built on: the board build (`tysirai.runs.leaderboard.build`), `tysirai.eval.stats`, scipy.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from itertools import combinations
from types import SimpleNamespace
from typing import Any

import numpy as np

from tysirai.eval.metrics.card import card_for
from tysirai.eval.protocol import Protocol, load_protocol
from tysirai.runs.renamed import current_data, protocol_hashes
from tysirai.runs.store import Run

__all__ = ["CompareError", "compare_runs", "differences", "holm", "latex", "mcnemar"]

RIGHT_OR_WRONG = {"word_accuracy", "exact_match", "exact_match_closed", "exact_match_open"}
"""Per-sample metrics whose value is 1 or 0; with the single-label `accuracy`, McNemar's test."""


class CompareError(ValueError):
    """Runs that cannot be compared; `errors` lists every problem."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


def holm(ps: Sequence[float]) -> list[float]:
    """Holm's adjusted p-values: the i-th smallest times (m - i), kept increasing, at most 1."""
    order = sorted(range(len(ps)), key=lambda j: ps[j])
    out = [1.0] * len(ps)
    running = 0.0
    for step, j in enumerate(order):
        running = max(running, min(1.0, (len(ps) - step) * ps[j]))
        out[j] = running
    return out


def mcnemar(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    """McNemar's exact test of two paired right (1) or wrong (0) lists; a pair with a NaN is
    left out."""
    from scipy.stats import binomtest

    x, y = np.asarray(a, np.float64), np.asarray(b, np.float64)
    kept = ~(np.isnan(x) | np.isnan(y))
    only_a = int(((x == 1) & (y == 0) & kept).sum())
    only_b = int(((x == 0) & (y == 1) & kept).sum())
    p = 1.0 if only_a + only_b == 0 else float(binomtest(only_a, only_a + only_b, 0.5).pvalue)
    return {"b": only_a, "c": only_b, "p_value": p}


def _averaged(protocol: Protocol, run: Run) -> list[str]:
    made = run.metrics["datasets"]  # `evaluate --datasets` makes some of them only
    return [
        d.name for d in protocol.datasets if protocol.groups[d.group].average and d.name in made
    ]


def _pooled(protocol: Protocol, averaged: list[str]) -> bool:
    """The value is the score of all folds together, not the mean of their scores."""
    return protocol.folds == "pooled" and len(averaged) > 1


def _value(run: Run, protocol: Protocol, averaged: list[str], metric: str) -> float:
    if _pooled(protocol, averaged):  # of one group, `test`
        found = [values.get(metric) for values in run.metrics["averages"].values()]
    else:
        found = [run.metrics["datasets"][d].get(metric) for d in averaged]
    if any(v is None for v in found):
        raise CompareError([f"run {run.id} has no {metric} on every averaged dataset"])
    return float(sum(found)) / len(found)


def _cluster_index(
    protocol: Protocol, averaged: list[str], run: Run, ids: list[list[str]] | None = None
) -> list[Any] | None:
    """What the bootstrap draws of each averaged dataset (`dataset_clusters`); `ids` are the
    samples of each, when they are not all those of the run."""
    from tysirai.eval.stats import dataset_clusters
    from tysirai.runs.leaderboard.build import dataset_card

    entries = [next(d for d in protocol.datasets if d.name == name) for name in averaged]
    try:
        return dataset_clusters(
            entries,
            [dataset_card(e.dataset).cluster for e in entries],
            lambda d: (
                sorted(str(r["sample_id"]) for r in run.predictions(averaged[d]))
                if ids is None
                else ids[d]
            ),
        )
    except ValueError as exc:
        raise CompareError([str(exc)]) from None


def _same_protocol(a: Any, b: Any) -> bool:
    """The same content, or content that differs in the old names of its datasets only."""
    if a == b:
        return True
    try:
        if {**a, "sha256": None} != {**b, "sha256": None}:  # for example another prefix graph
            return False
        hashes = protocol_hashes(load_protocol(a["ref"]))
    except (LookupError, OSError, RuntimeError, TypeError, ValueError):  # no catalog or no record
        return False
    return a["sha256"] in hashes and b["sha256"] in hashes


def prefix_of(run: Run) -> str | None:
    """The hash of the prefix graph of the protocol; None without one, or when it is not known."""
    protocol = run.record["identity"].get("protocol")
    return protocol.get("prefix") if isinstance(protocol, dict) else None


def _protocol_of(run: Run, prefix: str | None) -> Any:
    """The protocol in the identity of a run. A run that no model made (from a prediction file, or
    from runs of which one is such a run) does not know its prefix: it gets `prefix`."""
    protocol = run.record["identity"].get("protocol")
    made = any(run.record.get(k) for k in ("scored_from_file", "folds", "combined"))
    if prefix is None or not made or prefix_of(run) is not None:
        return protocol
    return {**protocol, "prefix": prefix}


def _check(runs: Sequence[Run]) -> list[str]:
    first = runs[0]
    prefix = next((found for r in runs if (found := prefix_of(r)) is not None), None)
    problems = []
    for run in runs[1:]:
        if run.record["protocol"] != first.record["protocol"]:
            problems.append(
                f"run {run.id} is of {run.record['protocol']}, run {first.id} of "
                f"{first.record['protocol']}: runs of one protocol only"
            )
        elif not _same_protocol(_protocol_of(run, prefix), _protocol_of(first, prefix)):
            problems.append(f"run {run.id} was scored under another copy of the protocol")
        elif current_data(run.record["identity"].get("data")) != current_data(
            first.record["identity"].get("data")
        ):
            problems.append(f"run {run.id} read other data than run {first.id}")
    return problems


UNKNOWN = "unknown"
"""A value that the record of a run does not have, for example in an older record."""


def differences(runs: Sequence[Run], metric: str, *, prefix: bool = False) -> list[dict[str, Any]]:
    """The versions and settings that are not the same in all the runs: `field`, and in `values`
    the values of each run by its id. A run made in shards or in several attempts can have
    several values. `unknown` is never equal to another value, or to itself. `prefix` says that
    the protocol has a prefix graph: a run from a prediction file does not know which one."""
    records = [r.record for r in runs]
    # each part has its own settings, environment and code; those of the record are the last
    parts = [[{**r, **p} for p in r.get("shards") or r.get("attempts") or [r]] for r in records]
    environments = [p.get("environment") or {} for own in parts for p in own]
    # an older record has no full package list: the short list, which every record has, is compared
    listed = "packages" if all("packages" in e for e in environments) else "libraries"
    # `tysirai` is compared by the version of the run identity
    names = {n for e in environments for n in e.get(listed) or {}} - {"tysirai"}
    # what is not in an environment is null: no GPU on a CPU run
    # a weights file from a folder has the SHA-256 of the graph, so it explains no difference
    about = {k for e in environments for k in e} - {
        "libraries", "dependencies", "packages", "weights_from_folders",
    }  # fmt: skip

    def of(part: dict[str, Any], section: str, key: str) -> Any:
        found = part.get(section)
        return found.get(key, UNKNOWN) if isinstance(found, dict) else UNKNOWN

    def optional(part: dict[str, Any], key: str, inside: str | None = None) -> Any:
        found = part.get("environment") or {}
        if inside is not None:
            found = found.get(inside) or {}
        return found.get(key) if found else UNKNOWN

    fields: dict[str, list[list[Any]]] = {
        "tysirai": [[of(r, "identity", "tysirai")] for r in records],
        "limit": [[of(r, "identity", "limit")] for r in records],
        f"metric_cards.{metric}": [[of(r, "metric_cards", metric)] for r in records],
        "model.overrides": [[(r.get("model") or {}).get("overrides")] for r in records],
        "oracles": [[r.get("oracles")] for r in records],
    }
    if prefix:
        fields["protocol.prefix"] = [[prefix_of(r) or UNKNOWN] for r in runs]
    for section, keys in {
        "settings": ("device", "batch_size", "dtype", "autocast"),
        "code": ("commit", "dirty"),
    }.items():
        for key in keys:
            fields[f"{section}.{key}"] = [[of(p, section, key) for p in own] for own in parts]
    for key in sorted(about - {"device"}):  # the device is in the settings
        fields[f"environment.{key}"] = [[optional(p, key) for p in own] for own in parts]
    for name in sorted(names):
        fields[f"{listed}.{name}"] = [[optional(p, name, listed) for p in own] for own in parts]
    out = []
    for field, values in fields.items():
        kept = [[v for i, v in enumerate(own) if v not in own[:i]] for own in values]
        if len(kept[0]) > 1 or UNKNOWN in kept[0] or any(k != kept[0] for k in kept[1:]):
            out.append(
                {"field": field, "values": {r.id: v for r, v in zip(runs, kept, strict=True)}}
            )
    return out


def compare_runs(
    runs: Sequence[Run],
    *,
    metric: str | None = None,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """The pairs of `runs` (in the given order, the first of a pair minus the second)."""
    from tysirai.eval.stats import _cluster_draws, _p_value, resampled_ci
    from tysirai.runs.leaderboard import build

    if len(runs) < 2:
        raise CompareError(["give two or more runs"])
    if len({r.id for r in runs}) != len(runs):
        raise CompareError(["a run is given twice"])
    if problems := _check(runs):
        raise CompareError(problems)
    protocol = load_protocol(runs[0].record["protocol"])
    metric = metric or protocol.primary
    if metric not in protocol.metrics:
        raise CompareError([f"{metric} is not a metric of {protocol.ref}"])
    averaged = _averaged(protocol, runs[0])
    if not averaged:
        raise CompareError([f"the runs have no dataset that {protocol.ref} averages"])
    if _pooled(protocol, averaged):
        # shortcut: no resampling of a pooled score yet; add it when a paper compares such runs
        raise CompareError([f"{protocol.ref} pools its folds: only a mean is compared"])
    kind = build._statistic(protocol, metric)
    if kind is None:
        raise CompareError([f"{metric} has no per-sample values and no resampling: no pairing"])
    values = [_value(r, protocol, averaged, metric) for r in runs]
    scored: list[tuple[list[list[str]], list[Any]]]
    try:
        if kind == "per_sample":
            # the board reads each dataset from the run of its protocol: here one run, one protocol
            where: Any = {d: SimpleNamespace(ref="", protocol=protocol) for d in averaged}
            weights = dict.fromkeys(averaged, 1.0)
            scored = [
                build._per_sample(r.id, {"": r}, where, averaged, weights, metric, v)
                for r, v in zip(runs, values, strict=True)
            ]
        else:
            fn, score, _ = build._RESAMPLED[kind]
            scored = [
                fn(r.id, r, protocol, averaged, metric, v)
                for r, v in zip(runs, values, strict=True)
            ]
    except build.BoardError as exc:
        raise CompareError(exc.errors) from None
    differ = [
        f"run {r.id} has other samples than run {runs[0].id} on {d}"
        for r, (ids, _) in zip(runs, scored, strict=True)
        for d, own, first in zip(averaged, ids, scored[0][0], strict=True)
        if own != first
    ]
    if differ:
        raise CompareError(differ)
    if kind == "multiclass":
        scored = build.without_dropped(scored)
    # a per-sample metric may pair the rows by other keys (VQA)
    own = None if kind == "per_sample" else scored[0][0]
    clusters = _cluster_index(protocol, averaged, runs[0], own)
    samples = [s for _, s in scored]
    draws: dict[tuple[int, int], np.ndarray] = {}
    estimate: dict[tuple[int, int], float] = {}
    pairs = list(combinations(range(len(runs)), 2))
    if resamples < (needed := 40 * len(pairs) - 1):  # 2 * pairs / (resamples + 1) <= 0.05
        warnings.warn(
            f"{resamples} resamples are too few for {len(pairs)} pairs: no p_holm of the bootstrap "
            f"can reach 0.05; use {needed} or more",
            stacklevel=2,
        )
    if kind == "per_sample":
        for i, j in pairs:
            diff = [
                np.asarray(a, np.float64) - np.asarray(b, np.float64)
                for a, b in zip(samples[i], samples[j], strict=True)
            ]
            if any(np.isnan(d).all() for d in diff):
                raise CompareError([f"runs {runs[i].id} and {runs[j].id} share no scored sample"])
            ids = [None] * len(diff) if clusters is None else clusters
            draws[(i, j)] = _cluster_draws(diff, ids, None, resamples, seed)
            estimate[(i, j)] = float(np.mean([np.nanmean(d) for d in diff]))
    else:
        resampled = build._resampled(samples, resamples, seed, averaged, score, clusters)
        for i, j in pairs:
            draws[(i, j)] = resampled[i] - resampled[j]
            estimate[(i, j)] = values[i] - values[j]
    right = _right_or_wrong(kind, metric, samples)
    rows: list[dict[str, Any]] = []
    for i, j in pairs:
        row: dict[str, Any] = {
            "a": runs[i].id,
            "b": runs[j].id,
            "difference": estimate[(i, j)],
            "interval": list(resampled_ci(draws[(i, j)], confidence=confidence)),
            "p_value": _p_value(draws[(i, j)]),
        }
        if right is not None:
            row["mcnemar"] = mcnemar(right[i], right[j])
        rows.append(row)
    for p, row in zip(holm([r["p_value"] for r in rows]), rows, strict=True):
        row["p_holm"] = p
    if right is not None:
        tests = [r["mcnemar"] for r in rows]
        for p, test in zip(holm([t["p_value"] for t in tests]), tests, strict=True):
            test["p_holm"] = p
    return {
        "protocol": protocol.ref,
        "metric": metric,
        "direction": card_for(protocol.family, metric).direction,
        "datasets": averaged,
        "resample_unit": "cluster" if clusters is not None else "sample",
        "confidence": confidence,
        "resamples": resamples,
        "seed": seed,
        "runs": [
            {"id": r.id, "model": (r.record.get("model") or {}).get("name"), "value": v}
            for r, v in zip(runs, values, strict=True)
        ],
        "differences": differences(runs, metric, prefix=protocol.prefix is not None),
        "pairs": rows,
    }


def _right_or_wrong(kind: str, metric: str, samples: list[list[Any]]) -> list[list[float]] | None:
    """Per run, 1 or 0 per sample over the averaged datasets, for McNemar's test; None for a
    metric that is not right or wrong per sample."""
    if kind == "per_sample" and metric in RIGHT_OR_WRONG:
        return [[float(x) for d in row for x in d] for row in samples]
    if kind == "multiclass" and metric == "accuracy":  # probs filled as the card says
        from tysirai.runs.leaderboard.build import right_answers

        return [[float(x) for part in row for x in right_answers(part)] for row in samples]
    return None


_ESCAPES = {c: f"\\{c}" for c in "&%$#_{}"} | {
    "\\": r"\textbackslash{}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def _tex(text: str) -> str:
    return "".join(_ESCAPES.get(c, c) for c in text)


def _p(value: float) -> str:
    return "$<$0.001" if value < 0.001 else f"{value:.3f}"


def latex(result: dict[str, Any], digits: int = 4) -> str:
    """The pairs of `compare_runs` as a LaTeX table (booktabs rules)."""
    names = {r["id"]: _tex(r["model"] or r["id"]) for r in result["runs"]}
    mcnemar_col = any("mcnemar" in r for r in result["pairs"])
    level = round(100 * result["confidence"])
    head = ["A", "B", f"{_tex(result['metric'])} A $-$ B", f"{level}\\% interval", "$p$ (Holm)"]
    if mcnemar_col:
        head.append("McNemar $p$ (Holm)")
    lines = [
        f"% tysirai compare: {_tex(result['protocol'])}, {result['resamples']} paired resamples "
        f"by {result['resample_unit']}, seed {result['seed']}",
        "\\begin{tabular}{ll" + "r" * (len(head) - 2) + "}",
        "\\toprule",
        " & ".join(head) + " \\\\",
        "\\midrule",
    ]
    for r in result["pairs"]:
        low, high = r["interval"]
        cells = [
            names[r["a"]],
            names[r["b"]],
            f"{r['difference']:.{digits}f}",
            f"[{low:.{digits}f}, {high:.{digits}f}]",
            _p(r["p_holm"]),
        ]
        if mcnemar_col:
            cells.append(_p(r["mcnemar"]["p_holm"]) if "mcnemar" in r else "")
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(lines)
