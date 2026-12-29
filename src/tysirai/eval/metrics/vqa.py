"""Metrics of visual question answering: one free-text answer per question.

Answers and labels are normalized first (`normalize_answer`): composed Unicode form (NFC), lower
case, spaces collapsed, punctuation at both ends removed. Then, per question:

- `exact_match`: 1 when the normalized answer equals the normalized label, else 0.
- `token_recall`: the share of the label words (split on spaces and punctuation) found in the
  answer: partial credit for the open questions, whose answers are often longer than the
  label.

Each metric is also given over the closed questions (`_closed`) and the open ones (`_open`).
A question is closed when its kind (a layer of the card, mapped by the protocol) says so, or,
without a kind, when its label is `yes` or `no`. A metric over no question is `None`.
`VqaScores.samples` keeps the value of each question (NaN for a question outside the part of
the metric), from which the boards compute their intervals.

Built on: the standard library (re, unicodedata).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field

__all__ = ["VQA_METRICS", "VqaScores", "normalize_answer", "score_answers", "token_recall"]

VQA_METRICS = tuple(
    f"{m}{part}" for m in ("exact_match", "token_recall") for part in ("", "_closed", "_open")
)
_EDGES = " \t\r\n.,;:!?\"'`()[]{}*\u201c\u201d\u2018\u2019"  # with curved quotes
_WORDS = re.compile(r"[^\W_]+")
CLOSED, OPEN = "closed", "open"


def normalize_answer(text: str) -> str:
    """The composed Unicode form (NFC), lower case, spaces collapsed, punctuation at both ends
    removed: `" Yes."` gives `yes`."""
    return " ".join(unicodedata.normalize("NFC", text).lower().split()).strip(_EDGES)


def token_recall(answer: str, label: str) -> float:
    """The share of the words of `label` found in `answer`, both normalized; 1 for an empty
    label only when the answer is empty too."""
    want = _WORDS.findall(normalize_answer(label))
    if not want:
        return float(not _WORDS.findall(normalize_answer(answer)))
    have = set(_WORDS.findall(normalize_answer(answer)))
    return sum(w in have for w in want) / len(want)


@dataclass
class VqaScores:
    """Scores of one dataset of answers."""

    n: int
    """Questions scored (every question: an empty answer is wrong)."""
    closed: int
    """Closed questions."""
    values: dict[str, float | None] = field(default_factory=dict)
    samples: dict[str, list[float]] = field(default_factory=dict, repr=False)
    """Metric to the value of each question; NaN for a question outside its part."""

    @property
    def total(self) -> int:
        return self.n

    def get(self, metric: str) -> float | None:
        return self.values[metric]

    def as_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"n": self.n, "closed": self.closed, "open": self.n - self.closed}
        return out | self.values


def score_answers(
    answers: Sequence[str],
    labels: Sequence[str],
    *,
    metrics: Sequence[str],
    kinds: Sequence[str] | None = None,
) -> VqaScores:
    """Score one dataset: `kinds[i]` is `closed` or `open`; without kinds, a question is
    closed when its label is `yes` or `no`."""
    if len(answers) != len(labels) or (kinds is not None and len(kinds) != len(labels)):
        raise ValueError(f"{len(answers)} answers for {len(labels)} labels")
    if kinds is None:
        kinds = [CLOSED if normalize_answer(y) in ("yes", "no") else OPEN for y in labels]
    unknown = sorted(set(kinds) - {CLOSED, OPEN})
    if unknown:
        raise ValueError(f"question kinds {unknown}: expected {CLOSED!r} or {OPEN!r}")
    exact = [
        float(normalize_answer(a) == normalize_answer(y))
        for a, y in zip(answers, labels, strict=True)
    ]
    recall = [token_recall(a, y) for a, y in zip(answers, labels, strict=True)]
    found: dict[str, float | None] = {}
    samples: dict[str, list[float]] = {}
    for part, keep in (("", None), ("_closed", CLOSED), ("_open", OPEN)):
        rows = [i for i, k in enumerate(kinds) if keep is None or k == keep]
        for name, per in (("exact_match", exact), ("token_recall", recall)):
            found[name + part] = sum(per[i] for i in rows) / len(rows) if rows else None
            samples[name + part] = [
                v if keep is None or k == keep else math.nan
                for v, k in zip(per, kinds, strict=True)
            ]
    return VqaScores(
        len(labels),
        kinds.count(CLOSED),
        {m: found[m] for m in metrics},
        {m: samples[m] for m in metrics},
    )
