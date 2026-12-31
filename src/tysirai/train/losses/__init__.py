"""Losses on a graph output: `ctc` for STR models with a CTC decoder, `cross_entropy` for
classes, `l1` and `mse` for one number per sample (an age, for example), `bce` for several
labels per sample (multi-label: one logit per class, `(B, K)`).

The targets of `bce` are one list of K labels per sample: 1 positive, 0 negative, -1
uncertain (counted as `uncertain` says), and `None` or NaN missing (skipped). The loss is the
binary cross-entropy averaged over the labels that count.

A loss reads the scores of one graph output (`node:port`, from the recipe) and the target
column of the batch. The CTC loss takes its alphabet from the node that decodes those scores
(`str.CTCTokenizer`: class 0 is the blank), so the labels are encoded as the model decodes them.

Built on: numpy, torch.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from tysirai.core.model import GraphModel


class LossError(ValueError):
    """The loss does not fit the model or the data."""


def make_loss(
    kind: str,
    model: GraphModel,
    logits: str,
    uncertain: str | None = None,
    label_smoothing: float = 0.0,
    class_weight: Sequence[float] | None = None,
) -> Any:
    """The loss function `(scores, targets) -> loss` of the recipe. `class_weight`: one number
    per class; for `bce`, that of the positives of the class."""
    weight = None if class_weight is None else torch.tensor(class_weight, dtype=torch.float32)
    if kind == "bce":
        return functools.partial(_bce, uncertain=uncertain or "ignore", weight=weight)
    if kind == "cross_entropy" and weight is not None:
        return lambda scores, targets: F.cross_entropy(
            scores.float(),
            torch.as_tensor(targets, device=scores.device),
            weight=weight.to(scores.device),
            label_smoothing=label_smoothing,
        )
    if kind == "cross_entropy":
        return lambda scores, targets: F.cross_entropy(
            scores,
            torch.as_tensor(targets, device=scores.device),
            label_smoothing=label_smoothing,
        )
    if kind == "ctc":
        return _ctc(_alphabet(model, logits))
    if kind in ("l1", "mse"):
        f = F.l1_loss if kind == "l1" else F.mse_loss
        return lambda scores, targets: f(
            values(scores), torch.as_tensor(targets, dtype=torch.float32, device=scores.device)
        )
    raise LossError(f"unknown loss {kind!r}")


def counted(
    kind: str,
    targets: Any,
    uncertain: str | None = None,
    class_weight: Sequence[float] | None = None,
) -> float:
    """What the loss of a batch averages over: the labels that count for `bce`, the samples
    for the others, or the sum of their weights for `cross_entropy` with `class_weight`. The
    trainer weights each part of a split step by it, so the step gives the mean over the whole
    step, however it is split."""
    if kind == "cross_entropy" and class_weight is not None:
        return math.fsum(class_weight[int(y)] for y in targets)
    if kind == "bce":
        return int((~torch.isnan(multilabel_targets(targets, uncertain or "ignore"))).sum())
    return len(targets)


def multilabel_targets(targets: Any, uncertain: str = "ignore") -> torch.Tensor:
    """The targets of `bce` as a float `(B, K)` tensor: 1, 0, and NaN for a label that is
    skipped (missing, or uncertain with `ignore`)."""
    rows = [[float("nan") if v is None else float(v) for v in row] for row in targets]
    if not rows or len({len(r) for r in rows}) != 1:
        raise LossError("bce reads one list of labels per sample, all of one length")
    if wrong := {v for row in rows for v in row if not (v in (0, 1, -1) or math.isnan(v))}:
        raise LossError(f"bce reads the labels 1, 0, -1 and null, got {sorted(wrong)[:5]}")
    t = torch.tensor(rows, dtype=torch.float32)
    if uncertain != "ignore":
        t[t == -1] = 1.0 if uncertain == "ones" else 0.0
    t[t == -1] = float("nan")
    return t


def _bce(
    scores: torch.Tensor, targets: Any, uncertain: str, weight: torch.Tensor | None = None
) -> torch.Tensor:
    t = multilabel_targets(targets, uncertain).to(scores.device)
    if scores.shape != t.shape:
        raise LossError(f"bce: scores {tuple(scores.shape)} for targets {tuple(t.shape)}")
    counted = ~torch.isnan(t)
    if not counted.any():  # no label counts in this batch: no gradient, the step goes on
        return scores.sum() * 0.0
    if weight is not None:
        weight = weight.to(scores.device).expand_as(t)[counted]
    return F.binary_cross_entropy_with_logits(
        scores[counted].float(), t[counted], pos_weight=weight
    )


def target_fault(
    kind: str, model: GraphModel, logits: str, shape: Sequence[int]
) -> Callable[[Any], str | None]:
    """Why one target does not fit the loss, or None when it does. `shape` is that of the scores
    of a batch: it gives the classes, and for `ctc` the frames."""
    if kind == "cross_entropy":
        said = f"{logits} has {shape[-1]} classes, so the labels are 0 to {shape[-1] - 1}"
        return lambda v: (
            None if isinstance(v, int) and not isinstance(v, bool) and 0 <= v < shape[-1] else said
        )
    if kind == "ctc":
        encode = _encoder(_alphabet(model, logits))

        def fits_frames(text: Any) -> str | None:
            if not isinstance(text, str):
                return "the target is not a text"
            need = _frames(encode(text))
            return (
                None if need <= shape[1] else f"it needs {need} frames; the model gives {shape[1]}"
            )

        return fits_frames

    def number(v: Any) -> float | None:
        """`v` as a number, None when it is something else."""
        if isinstance(v, str) or np.ndim(v) != 0:
            return None
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    if kind == "bce":

        def labels(row: Any) -> str | None:
            if isinstance(row, str) or np.ndim(row) != 1 or len(row) != shape[-1]:
                return f"{logits} has {shape[-1]} classes, so a sample has a list of as many labels"
            given = [float("nan") if v is None else number(v) for v in row]
            if all(v is not None and (v in (0, 1, -1) or math.isnan(v)) for v in given):
                return None
            return "a label is 1, 0, -1 (uncertain) or null (missing)"

        return labels

    def finite(v: Any) -> str | None:
        found = number(v)
        fits = found is not None and math.isfinite(found)
        return None if fits else "it is not one finite number"

    return finite


def values(scores: torch.Tensor) -> torch.Tensor:
    """One number per sample, `(B,)`, from scores `(B,)` or `(B, 1)`."""
    if scores.ndim == 2 and scores.shape[1] == 1:
        scores = scores[:, 0]
    if scores.ndim != 1:
        raise LossError(f"l1 and mse read one number per sample, got scores {tuple(scores.shape)}")
    return scores.float()


def _decoder(model: GraphModel, logits: str) -> Any:
    """The CTC decoder that reads `logits`: a node with `character` (class 0 the blank)."""
    for name, bound in model.graph.nodes.items():
        if name in model.executor.keys and logits in bound.inputs.values():  # built nodes only
            module = model.executor.node(name)
            characters = getattr(module, "character", None)
            if characters is not None and characters[0] == "[blank]":
                return module
    raise LossError(f"no CTC decoder (str.CTCTokenizer) reads {logits!r}")


def _alphabet(model: GraphModel, logits: str) -> list[str]:
    """The classes of the CTC decoder that reads `logits` (class 0 the blank)."""
    return list(_decoder(model, logits).character)


def target_filter(
    kind: str, model: GraphModel, logits: str, frames: int | None = None
) -> Callable[[str], bool]:
    """For `data.filter_targets`: True for a target the CTC decoder can read (every character
    in its alphabet once case folded as the loss does, at most its `max_length` characters)
    and that the CTC loss can align to `frames` frames (one per character, plus a blank
    between two equal characters)."""
    if kind != "ctc":
        raise LossError("data.filter_targets applies to the ctc loss only")
    decoder = _decoder(model, logits)
    known = set(decoder.character[1:])
    cased = any(c != c.lower() for c in known)
    limit = getattr(decoder, "max_length", None)

    def fits(text: str) -> bool:
        text = text if cased else text.lower()
        if (limit is not None and len(text) > limit) or any(c not in known for c in text):
            return False
        need = len(text) + sum(a == b for a, b in pairwise(text))
        return frames is None or need <= frames

    return fits


def _encoder(alphabet: list[str]) -> Callable[[str], list[int]]:
    index = {c: i for i, c in enumerate(alphabet) if i > 0}
    cased = any(c != c.lower() for c in index)

    def encode(text: str) -> list[int]:
        # as DTR: a model without upper case reads lower case; other characters are dropped
        text = text if cased else text.lower()
        return [index[c] for c in text if c in index]

    return encode


def _frames(code: Sequence[int]) -> int:
    """The frames that a code needs: each repeat of a character needs a blank between."""
    return len(code) + sum(a == b for a, b in pairwise(code))


def lost_characters(model: GraphModel, logits: str, texts: Sequence[str]) -> int:
    """The targets with a character that is not in the alphabet of the CTC decoder, which the
    loss leaves out."""
    encode = _encoder(_alphabet(model, logits))
    return sum(len(encode(t)) < len(t) for t in texts)


def _ctc(alphabet: list[str]) -> Any:
    encode = _encoder(alphabet)

    def loss(scores: torch.Tensor, targets: Sequence[str]) -> torch.Tensor:
        codes = [encode(t) for t in targets]
        log_probs = scores.float().log_softmax(2).permute(1, 0, 2)  # (T, B, K)
        steps, batch = log_probs.shape[:2]
        for text, code in zip(targets, codes, strict=True):
            if (need := _frames(code)) > steps:  # zero_infinity would hide it
                raise LossError(f"the target {text!r} needs {need} frames; the model gives {steps}")
        flat = torch.tensor([c for code in codes for c in code], dtype=torch.long)
        return F.ctc_loss(
            log_probs,
            flat.to(scores.device),
            input_lengths=torch.full((batch,), steps, dtype=torch.long),
            target_lengths=torch.tensor([len(c) for c in codes], dtype=torch.long),
            blank=0,
            zero_infinity=True,
        )

    return loss
