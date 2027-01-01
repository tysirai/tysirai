"""Text recognition metrics: word accuracy and 1 - NED, after a normalization.

The normalization of a protocol is applied to the prediction and to the label before any
metric. The STR benchmark uses lowercase and keeps `[a-z0-9]` only, as the DTR study did:

    normalize("Molly's", lowercase=True, keep="a-z0-9") == "mollys"

Both texts are first brought to the composed Unicode form (NFC), so an `é` stored as `e` and an
accent equals an `é` stored as one character. Labels that `keep` removes altogether are refused
(`score_texts`).

1 - NED of one pair is `1 - d / max(len(prediction), len(label))`, with `d` the Levenshtein
distance (insertion, deletion and substitution cost 1). Two empty strings give 1 (a
punctuation-only label read as nothing is correct), one empty string gives 0. The values are
equal to those of the DTR study on the same pairs (tests/fixtures/str/metrics.json).

Built on: rapidfuzz.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "LabelsRemoved",
    "TextScores",
    "normalize",
    "one_minus_ned",
    "score_texts",
    "word_correct",
]


class LabelsRemoved(ValueError):
    """The normalization leaves nothing of any label. The message quotes one of them; `reason`
    does not, for a text that is published."""

    def __init__(self, message: str, *, reason: str) -> None:
        super().__init__(message)
        self.reason = reason


@lru_cache(maxsize=32)
def _drop(keep: str) -> re.Pattern[str]:
    return re.compile(f"[^{keep}]")


def normalize(text: str, *, lowercase: bool = True, keep: str | None = "a-z0-9") -> str:
    """The composed Unicode form (NFC), lowercase (optional), then without every character outside
    the class `[keep]`."""
    text = unicodedata.normalize("NFC", text)
    if lowercase:
        text = text.lower()
    if keep is not None:
        text = _drop(keep).sub("", text)
    return text


def word_correct(prediction: str, label: str) -> bool:
    """True if the normalized strings are equal."""
    return prediction == label


def one_minus_ned(prediction: str, label: str) -> float:
    """1 - normalized edit distance of two normalized strings."""
    from rapidfuzz.distance import Levenshtein

    if not prediction and not label:
        return 1.0
    if not prediction or not label:
        return 0.0
    return 1.0 - Levenshtein.distance(prediction, label) / max(len(prediction), len(label))


@dataclass(frozen=True)
class TextScores:
    """Scores of one set of predictions, as fractions in [0, 1]."""

    n: int
    word_accuracy: float
    one_minus_ned: float
    correct: tuple[bool, ...]
    """Per sample: the normalized prediction equals the normalized label."""
    ned: tuple[float, ...]
    """Per sample: 1 - NED."""

    def get(self, metric: str) -> float | None:
        return {"word_accuracy": self.word_accuracy, "one_minus_ned": self.one_minus_ned}[metric]

    def as_dict(self) -> dict[str, float | int]:
        return {
            "n": self.n,
            "word_accuracy": self.word_accuracy,
            "one_minus_ned": self.one_minus_ned,
        }


def score_texts(
    predictions: Sequence[str],
    labels: Sequence[str],
    *,
    lowercase: bool = True,
    keep: str | None = "a-z0-9",
) -> TextScores:
    """Word accuracy and mean 1 - NED of predictions against labels, after normalization.

    When `keep` removes every character of every label, any prediction in that script would be
    right: this is refused, unless the labels hold punctuation only."""
    if len(predictions) != len(labels):
        raise ValueError(f"{len(predictions)} predictions for {len(labels)} labels")
    if not labels:
        raise ValueError("no sample to score")
    pairs = [
        (normalize(p, lowercase=lowercase, keep=keep), normalize(t, lowercase=lowercase, keep=keep))
        for p, t in zip(predictions, labels, strict=True)
    ]
    if not any(t for _, t in pairs) and any(c.isalnum() for t in labels for c in t):
        reason = (
            f"the normalization keep: {keep!r} removes every character of all {len(labels)} labels"
        )
        example = next(t for t in labels if any(c.isalnum() for c in t))
        raise LabelsRemoved(
            f"{reason} (for example {example!r}); choose characters of their script, or keep: null",
            reason=reason,
        )
    correct = tuple(word_correct(p, t) for p, t in pairs)
    ned = tuple(one_minus_ned(p, t) for p, t in pairs)
    n = len(pairs)
    return TextScores(n, sum(correct) / n, sum(ned) / n, correct, ned)
