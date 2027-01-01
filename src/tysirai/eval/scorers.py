"""Scorers: one per family of metrics, the kind of a protocol (`Protocol.family`).

A scorer scores one dataset of a protocol from its prediction records, the lines of
`predictions/<dataset>.jsonl` of a run, and words the line of the log. The evaluator calls the
scorer of the protocol and holds no branch per kind of protocol for scoring; the arithmetic
stays in `tysirai.eval.metrics`, unchanged.

The records are made from the outputs of the model by the evaluator, which runs the model
(device, prefix, oracles): one function per family, in its table `_RECORDS` (batch by batch)
or `_DATASET_RECORDS` (from a whole dataset: the trials of a verification protocol, the
sets of a generation protocol).

A metric of a pack (its card names a scorer, decision 62, item 12) is scored after the family:
its value is the mean of the values of the records under the scorer of the card, a missing
answer scored as the card says, and it joins the scores of the dataset (`PackScores`).

The 95% interval of a dataset whose card names a cluster (the patient of an X-ray) draws whole
clusters, as the boards and `compare` do (#919). The scores say what was drawn (`Drawn`).

shortcut: the per-sample values of the boards are still branches of the board build (issue
#485, step 3).

Built on: the metric modules of `tysirai.eval.metrics`.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from tysirai.catalog.cards import Cluster, ClusterList
    from tysirai.eval.protocol import DatasetEntry, Protocol

__all__ = ["SCORERS", "PackScores", "RecordFile", "Scorer", "count_records", "score_records"]

Records = Collection[dict[str, Any]]
"""The records of one dataset: a list, or a `RecordFile`."""
Clusters = np.ndarray | None
"""The cluster number of each record (of the two samples of a trial), or None: the samples are drawn
one by one."""


def count_records(path: Path) -> int:
    """The records of a predictions file, counted without parsing them."""
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


class RecordFile(Collection[dict[str, Any]]):
    """The records of a predictions file, read again at each pass: a scorer builds only the
    columns it needs, and no list of records of the dataset is kept (#621)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._len: int | None = None

    def __iter__(self) -> Iterator[dict[str, Any]]:
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    def __len__(self) -> int:
        if self._len is None:
            self._len = count_records(self.path)
        return self._len

    def __contains__(self, record: object) -> bool:
        return any(r == record for r in self)


@dataclass(frozen=True)
class Scorer:
    family: str
    score: Callable[..., Any]
    """The scores of one dataset: an object with `n`, `get(metric)` and `as_dict()`."""
    counted: Callable[[Any, Records], str]
    """What was scored, for the log: `12 of 16 scored`."""
    digits: str = ".4f"
    interval: bool = False
    """The scores hold a bootstrap interval: `score` also takes `clusters`."""


def _column(records: Records, key: str) -> list[Any]:
    return [r[key] for r in records]


def _text(p: Protocol, e: DatasetEntry, r: Records) -> Any:
    return p.score(e, _column(r, "prediction"), _column(r, "label"))


def _number(p: Protocol, e: DatasetEntry, r: Records) -> Any:
    return p.score_numbers(
        _column(r, "prediction"),
        [float(x["label"]) for x in r],
        found=_column(r, "found") if p.prefix_found else None,
        layers={k: [x.get("layers", {}).get(k) for x in r] for k in p.by_layers} or None,
    )


def _binary(p: Protocol, e: DatasetEntry, r: Records, clusters: Clusters = None) -> Any:
    assert p.binary is not None
    by = _column(r, "by") if p.binary.by is not None else None
    return p.score_binary(_column(r, "prediction"), _column(r, "label"), by, clusters)


def _multilabel(p: Protocol, e: DatasetEntry, r: Records, clusters: Clusters = None) -> Any:
    return p.score_multilabel(_column(r, "prediction"), _column(r, "label"), clusters)


def _multiclass(p: Protocol, e: DatasetEntry, r: Records, clusters: Clusters = None) -> Any:
    if not p.prefix_found:
        return p.score_multiclass(_column(r, "prediction"), _column(r, "label"), clusters)
    kept = np.array([x.get("found", True) for x in r], dtype=bool)
    rows = [x for x, keep in zip(r, kept, strict=True) if keep]
    if clusters is not None:  # numbered again: the interval counts the clusters that are left
        clusters = np.unique(clusters[kept], return_inverse=True)[1]
    scores = p.score_multiclass(_column(rows, "prediction"), _column(rows, "label"), clusters)
    scores.total, scores.no_face = len(kept), int((~kept).sum())
    return scores


def _detection(p: Protocol, e: DatasetEntry, r: Records) -> Any:
    subsets = {s: [x["subsets"][s] for x in r] for s in p.subsets}
    return p.score_detections(_column(r, "prediction"), _column(r, "label"), subsets)


def _verification(p: Protocol, e: DatasetEntry, r: Records, clusters: Clusters = None) -> Any:
    return p.score_trials(_column(r, "prediction"), _column(r, "label"), clusters)


def _segmentation(p: Protocol, e: DatasetEntry, r: Records) -> Any:
    return p.score_images(r)


def _vqa(p: Protocol, e: DatasetEntry, r: Records) -> Any:
    assert p.vqa is not None
    kinds = _column(r, "kind") if p.vqa.kind is not None else None
    return p.score_vqa(_column(r, "prediction"), _column(r, "label"), kinds)


def _generation(p: Protocol, e: DatasetEntry, r: Records) -> Any:
    return p.score_sets(r)


def _of_total(scores: Any, records: Records) -> str:
    return f"{scores.n} of {scores.total} scored"


def _of_images(scores: Any, records: Records) -> str:
    left = scores.predictions_without_face
    if not left or not any(m.partition("@")[0] == "ap" for m in scores.values):
        return f"{scores.n} images"
    return (
        f"{scores.n} images; {left} predictions on {scores.images_without_face} images without a "
        "face are not in ap"
    )


def _of_trials(scores: Any, records: Records) -> str:
    left = f"; {scores.left_out} resamples left out of the interval" if scores.left_out else ""
    return f"{scores.n} of {len(records)} trials{left}"


SCORERS: dict[str, Scorer] = {
    s.family: s
    for s in (
        Scorer("text", _text, lambda s, r: str(s.n)),
        Scorer("number", _number, _of_total, digits=".4g"),
        Scorer("binary", _binary, _of_total, interval=True),
        Scorer("multilabel", _multilabel, _of_total, interval=True),
        Scorer("multiclass", _multiclass, _of_total, interval=True),
        Scorer("detection", _detection, _of_images),
        Scorer("verification", _verification, _of_trials, interval=True),
        Scorer("segmentation", _segmentation, lambda s, r: f"{s.n} images"),
        Scorer("vqa", _vqa, lambda s, r: f"{s.n} questions"),
        Scorer(
            "generation",
            _generation,
            digits=".4g",
            counted=lambda s, r: f"{s.sets} x {s.n} samples, {s.reference} of the reference",
        ),
    )
}
"""The scorer of each family of `tysirai.eval.metrics.card.FAMILIES`."""


@dataclass(frozen=True)
class Drawn:
    """Scores with a bootstrap interval, and what a resample draws: the unit of the dataset card
    (`patient`) with the number of clusters, or `sample` (`trial` for a verification protocol)."""

    scores: Any
    unit: str
    clusters: int | None

    def as_dict(self) -> dict[str, object]:
        out = {**self.scores.as_dict(), "resample_unit": self.unit}
        return out if self.clusters is None else {**out, "clusters": self.clusters}

    def __getattr__(self, name: str) -> Any:  # `get`, `n` and the rest of the family scores
        return getattr(self.scores, name)


@dataclass(frozen=True)
class PackScores:
    """The scores of the family of a dataset, and the values of its pack metrics."""

    scores: Any
    values: dict[str, float | None]
    order: list[str]  # the metrics of the protocol

    def get(self, metric: str) -> float | None:
        return self.values[metric] if metric in self.values else self.scores.get(metric)

    def as_dict(self) -> dict[str, object]:
        """The family scores with the pack values among the metrics, in the order of the
        protocol, so a run record keeps the key order it had when the metric was in the core."""
        base = self.scores.as_dict()
        if not all(m in base for m in self.order if m not in self.values):
            return {**base, **self.values}
        out: dict[str, object] = {}
        for key, value in base.items():
            if key not in self.order:
                out[key] = value
            elif not out.keys() & set(self.order):
                out |= {m: self.values[m] if m in self.values else base[m] for m in self.order}
        return out

    def __getattr__(self, name: str) -> Any:  # `n`, `total` and the rest of the family scores
        return getattr(self.scores, name)


def _pack_value(protocol: Protocol, metric: str, records: Records) -> float | None:
    from tysirai.eval.metrics.card import pack_values
    from tysirai.eval.protocol import pack_card

    card = pack_card(protocol.family, metric)
    assert card is not None  # the protocol checked it
    # a scorer of a pack takes a list (decision 62, item 12): made here, for its pass only
    kept = [v for v in pack_values(card, protocol, list(records)) if not math.isnan(v)]
    return float(np.mean(kept)) if kept else None


def _clusters(
    entry: DatasetEntry, records: Records, cluster: Cluster | ClusterList | Literal["card"] | None
) -> tuple[str, Clusters]:
    """What the interval draws: its unit, and the cluster number of each record."""
    from tysirai.catalog.tiers import find_card
    from tysirai.eval.stats import cluster_index

    if cluster == "card":
        try:
            cluster = find_card(entry.dataset).card.cluster
        except LookupError as exc:  # without the card, the unit of the interval is unknown
            raise ValueError(f"{entry.name}: {exc}") from exc
    trials = entry.trials is not None
    if cluster is None:
        return "trial" if trials else "sample", None
    try:
        if trials:
            both = [i for pair in _column(records, "samples") for i in pair]
            return cluster.unit, cluster_index(cluster, both).reshape(-1, 2)
        return cluster.unit, cluster_index(cluster, _column(records, "sample_id"))
    except ValueError as exc:
        raise ValueError(f"{entry.name}: {exc}") from None


def pooled_scores(protocol: Protocol, predictions: Path) -> Any:
    """The scores of all folds together, from the files of the folder `predictions`, of a protocol
    with `folds: pooled`; None of others, and of a single fold."""
    names = [entry.name for entry in protocol.datasets]
    if protocol.folds != "pooled" or len(names) < 2:
        return None
    together = [record for name in names for record in RecordFile(predictions / f"{name}.jsonl")]
    return score_records(protocol, protocol.datasets[0], together)[0]


def score_records(
    protocol: Protocol,
    entry: DatasetEntry,
    records: Records,
    *,
    cluster: Cluster | ClusterList | Literal["card"] | None = "card",
) -> tuple[Any, str]:
    """The scores of one dataset from its prediction records, and the line of the log. `cluster` is
    the cluster of the dataset card, for the interval; by default the card is read from the
    catalogs."""
    scorer = SCORERS[protocol.family]
    if scorer.interval:
        unit, clusters = _clusters(entry, records, cluster)
        scores = scorer.score(protocol, entry, records, clusters)
        if scores.interval is not None and scores.interval[0] == scores.interval[1]:
            scores.interval = None  # every resample gives the same value: the error is unknown
        if scores.interval is not None:
            scores = Drawn(scores, unit, None if clusters is None else int(clusters.max()) + 1)
    else:
        scores = scorer.score(protocol, entry, records)
    if protocol.pack_metrics:
        if clash := sorted(set(protocol.pack_metrics) & scores.as_dict().keys()):
            raise ValueError(f"metrics: {clash} are fields of the {protocol.family} scores")
        values = {m: _pack_value(protocol, m, records) for m in protocol.pack_metrics}
        scores = PackScores(scores, values, list(protocol.metrics))
    if protocol.family == "text":  # the line of the STR runs since 0.1.0, kept as it is
        return scores, f"word accuracy {100 * scores.word_accuracy:.2f} ({scores.n})"
    value = scores.get(protocol.primary)
    shown = "none" if value is None else format(value, scorer.digits)
    return scores, f"{protocol.primary} {shown} ({scorer.counted(scores, records)})"
