"""Decoders of the DTR STR models: from per-step scores to strings.

Sources: DTR `tokenizers/ctc.py` and `tokenizers/attn.py` (Apache-2.0), from the
`CTCLabelConverter` and `AttnLabelConverter` of clovaai/deep-text-recognition-benchmark
(Apache-2.0, Copyright (c) 2019-present NAVER Corp.).

Built on: torch, itertools.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import groupby
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, Text

_SCORES = Tensor("B", "T", "K")
_LABELS = Text("B", semantic="text")
END = 1
"""Class index of the end token `[s]` of the attention tokenizer."""


@register_node("str.CTCTokenizer@1")
class CTCTokenizer(Node):
    """Greedy CTC decoding: the best class at each step, repeats merged, blanks removed.

    Class 0 is the blank and class `i` is `characters[i - 1]`. `characters` is a string or a
    list of characters. `max_length` is the label length used to encode labels for training
    (not ported yet); decoding does not use it.

    Source: DTR `CTCTokenizer` (Apache-2.0), from clovaai/deep-text-recognition-benchmark
    (Apache-2.0).
    """

    inputs: ClassVar[dict[str, Port]] = {"logits": _SCORES}
    outputs: ClassVar[dict[str, Port]] = {"labels": _LABELS}

    def __init__(self, characters: str | Sequence[str], max_length: int) -> None:
        super().__init__()
        self.character = ["[blank]", *characters]
        self.max_length = max_length

    def forward(self, **inputs: Any) -> dict[str, Any]:
        indices = torch.argmax(inputs["logits"], dim=-1)
        texts = [
            "".join(self.character[k] for k, _ in groupby(seq) if k != 0)
            for seq in indices.tolist()
        ]
        return {"labels": texts}


@register_node("str.AttentionTokenizer@1")
class AttentionTokenizer(Node):
    """Decoding of attention scores: the best class at each of the first `max_length + 1`
    steps, cut at the first end token `[s]`.

    Class 0 is `[GO]`, class 1 is `[s]` and class `i` is `characters[i - 2]`. As in DTR, a
    predicted `[GO]` is written as the text `[GO]`.

    Source: DTR `AttentionTokenizer` (Apache-2.0), from clovaai/deep-text-recognition-benchmark
    (Apache-2.0).
    """

    inputs: ClassVar[dict[str, Port]] = {"logits": _SCORES}
    outputs: ClassVar[dict[str, Port]] = {"labels": _LABELS}

    def __init__(self, characters: str | Sequence[str], max_length: int = 25) -> None:
        super().__init__()
        self.character = ["[GO]", "[s]", *characters]
        self.max_length = max_length

    def forward(self, **inputs: Any) -> dict[str, Any]:
        _, indices = inputs["logits"].max(2)
        texts = []
        for row in indices[:, : self.max_length + 1].tolist():
            end = row.index(END) if END in row else len(row)  # the end class, not its text
            texts.append("".join(self.character[i] for i in row[:end]))
        return {"labels": texts}
