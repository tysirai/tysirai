"""Losses on a graph output: `ctc` for STR models with a CTC decoder, `cross_entropy` for
classes, `l1` and `mse` for one number per sample (an age, for example).

A loss reads the scores of one graph output (`node:port`, from the recipe) and the target
column of the batch. The CTC loss takes its alphabet from the node that decodes those scores
(`str.CTCTokenizer`: class 0 is the blank), so the labels are encoded as the model decodes them.

Built on: torch.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any

import torch
from torch.nn import functional as F

from tysirai.core.model import GraphModel


class LossError(ValueError):
    """The loss does not fit the model or the data."""


def make_loss(kind: str, model: GraphModel, logits: str) -> Any:
    """The loss function `(scores, targets) -> loss` of the recipe."""
    if kind == "cross_entropy":
        return lambda scores, targets: F.cross_entropy(
            scores, torch.as_tensor(targets, device=scores.device)
        )
    if kind == "ctc":
        return _ctc(_alphabet(model, logits))
    if kind in ("l1", "mse"):
        f = F.l1_loss if kind == "l1" else F.mse_loss
        return lambda scores, targets: f(
            values(scores), torch.as_tensor(targets, dtype=torch.float32, device=scores.device)
        )
    raise LossError(f"unknown loss {kind!r}")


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


def _ctc(alphabet: list[str]) -> Any:
    index = {c: i for i, c in enumerate(alphabet) if i > 0}
    cased = any(c != c.lower() for c in index)

    def encode(text: str) -> list[int]:
        # as DTR: a model without upper case reads lower case; other characters are dropped
        text = text if cased else text.lower()
        return [index[c] for c in text if c in index]

    def loss(scores: torch.Tensor, targets: Sequence[str]) -> torch.Tensor:
        codes = [encode(t) for t in targets]
        log_probs = scores.float().log_softmax(2).permute(1, 0, 2)  # (T, B, K)
        steps, batch = log_probs.shape[:2]
        for text, code in zip(targets, codes, strict=True):
            # each repeat of a character needs a blank between: zero_infinity would hide it
            need = len(code) + sum(a == b for a, b in pairwise(code))
            if need > steps:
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
