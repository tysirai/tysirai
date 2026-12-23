"""Scorers: one per family of metrics, the kind of a protocol (`Protocol.family`).

A scorer scores one dataset of a protocol from its prediction records, the lines of
`predictions/<dataset>.jsonl` of a run, and words the line of the log. The evaluator calls the
scorer of the protocol and holds no branch per kind of protocol for scoring; the arithmetic
stays in `tysirai.eval.metrics`, unchanged.

The records are made from the outputs of the model by the evaluator, which runs the model
(device, prefix, oracles): one function per family, in its table `_RECORDS` (batch by batch)
or `_DATASET_RECORDS` (from a whole dataset: the trials of a verification protocol).

shortcut: the per-sample values of the boards are still branches of the board build (issue
#485, step 3).

Built on: the metric modules of `tysirai.eval.metrics`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tysirai.eval.protocol import DatasetEntry, Protocol

__all__ = ["SCORERS", "Scorer", "score_records"]

Records = list[dict[str, Any]]


@dataclass(frozen=True)
class Scorer:
    family: str
    score: Callable[[Protocol, DatasetEntry, Records], Any]
    """The scores of one dataset: an object with `n`, `get(metric)` and `as_dict()`."""
    counted: Callable[[Any, Records], str]
    """What was scored, for the log: `12 of 16 scored`."""
    digits: str = ".4f"


def _column(records: Records, key: str) -> list[Any]:
    return [r[key] for r in records]


def _text(p: Protocol, e: DatasetEntry, r: Records) -> Any:
    return p.score(e, _column(r, "prediction"), _column(r, "label"))


def _number(p: Protocol, e: DatasetEntry, r: Records) -> Any:
    return p.score_numbers(
        _column(r, "prediction"),
        [float(x["label"]) for x in r],
        found=_column(r, "found") if p.prefix_found else None,
        stds=[float(x["label_std"]) for x in r] if p.target_std else None,
        layers={k: [x.get("layers", {}).get(k) for x in r] for k in p.by_layers} or None,
    )


def _binary(p: Protocol, e: DatasetEntry, r: Records) -> Any:
    assert p.binary is not None
    by = _column(r, "by") if p.binary.by is not None else None
    return p.score_binary(_column(r, "prediction"), _column(r, "label"), by)


def _multilabel(p: Protocol, e: DatasetEntry, r: Records) -> Any:
    return p.score_multilabel(_column(r, "prediction"), _column(r, "label"))


def _multiclass(p: Protocol, e: DatasetEntry, r: Records) -> Any:
    return p.score_multiclass(_column(r, "prediction"), _column(r, "label"))


def _detection(p: Protocol, e: DatasetEntry, r: Records) -> Any:
    subsets = {s: [x["subsets"][s] for x in r] for s in p.subsets}
    return p.score_detections(_column(r, "prediction"), _column(r, "label"), subsets)


def _verification(p: Protocol, e: DatasetEntry, r: Records) -> Any:
    return p.score_trials(_column(r, "prediction"), _column(r, "label"))


def _segmentation(p: Protocol, e: DatasetEntry, r: Records) -> Any:
    return p.score_images(r)


def _vqa(p: Protocol, e: DatasetEntry, r: Records) -> Any:
    assert p.vqa is not None
    kinds = _column(r, "kind") if p.vqa.kind is not None else None
    return p.score_vqa(_column(r, "prediction"), _column(r, "label"), kinds)


def _of_total(scores: Any, records: Records) -> str:
    return f"{scores.n} of {scores.total} scored"


SCORERS: dict[str, Scorer] = {
    s.family: s
    for s in (
        Scorer("text", _text, lambda s, r: str(s.n)),
        Scorer("number", _number, _of_total, digits=".4g"),
        Scorer("binary", _binary, _of_total),
        Scorer("multilabel", _multilabel, _of_total),
        Scorer("multiclass", _multiclass, _of_total),
        Scorer("detection", _detection, lambda s, r: f"{s.n} images"),
        Scorer("verification", _verification, lambda s, r: f"{s.n} of {len(r)} trials"),
        Scorer("segmentation", _segmentation, lambda s, r: f"{s.n} images"),
        Scorer("vqa", _vqa, lambda s, r: f"{s.n} questions"),
    )
}
"""The scorer of each family of `tysirai.eval.metrics.card.FAMILIES`."""


def score_records(protocol: Protocol, entry: DatasetEntry, records: Records) -> tuple[Any, str]:
    """The scores of one dataset from its prediction records, and the line of the log."""
    scorer = SCORERS[protocol.family]
    scores = scorer.score(protocol, entry, records)
    if protocol.family == "text":  # the line of the STR runs since 0.1.0, kept as it is
        return scores, f"word accuracy {100 * scores.word_accuracy:.2f} ({scores.n})"
    value = scores.get(protocol.primary)
    shown = "none" if value is None else format(value, scorer.digits)
    return scores, f"{protocol.primary} {shown} ({scorer.counted(scores, records)})"
