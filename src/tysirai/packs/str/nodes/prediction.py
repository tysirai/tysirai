"""Attention decoder of deep-text-recognition-benchmark (inference).

Source: DTR `models/attn.py`, default variant (Apache-2.0), from
clovaai/deep-text-recognition-benchmark (Apache-2.0, Copyright (c) 2019-present NAVER Corp.).

Built on: torch (`nn.LSTMCell`).
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch import nn
from torch.nn import functional

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor


class AttentionCell(nn.Module):
    """One decoding step: additive attention over `batch_H`, then an LSTM cell fed with the
    context and the one-hot previous character."""

    def __init__(self, input_size: int, hidden_size: int, num_embeddings: int) -> None:
        super().__init__()
        self.i2h = nn.Linear(input_size, hidden_size, bias=False)
        self.h2h = nn.Linear(hidden_size, hidden_size)
        self.score = nn.Linear(hidden_size, 1, bias=False)
        self.rnn = nn.LSTMCell(input_size + num_embeddings, hidden_size)
        self.hidden_size = hidden_size

    def forward(
        self,
        prev_hidden: tuple[torch.Tensor, torch.Tensor],
        batch_H: torch.Tensor,
        char_onehots: torch.Tensor,
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        batch_H_proj = self.i2h(batch_H)
        prev_hidden_proj = self.h2h(prev_hidden[0]).unsqueeze(1)
        e = self.score(torch.tanh(batch_H_proj + prev_hidden_proj))
        alpha = functional.softmax(e, dim=1)
        context = torch.bmm(alpha.permute(0, 2, 1), batch_H).squeeze(1)
        hidden = self.rnn(torch.cat([context, char_onehots], 1), prev_hidden)
        return hidden, alpha


@register_node("str.TextRecognitionAttentionModel@1", roles={"prediction": "attention"})
class TextRecognitionAttentionModel(Node):
    """Attention decoder with greedy decoding, as DTR ran it at evaluation.

    Starts from the index 0 (`[GO]`) and runs `max_length + 1` steps; at each step the
    character with the largest score is fed to the next one. Outputs the scores of every
    step, `(B, max_length + 1, num_classes)`. DTR always ran 26 steps, the default
    `max_length=25`. Training with teacher forcing and DTR's `ASTER` variant are not ported.

    Source: DTR `TextRecognitionAttentionModel` (Apache-2.0), from
    clovaai/deep-text-recognition-benchmark (Apache-2.0).
    """

    inputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "T", "D")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", "S", "K", semantic="text.logits")}
    sizes: ClassVar[dict[str, str]] = {"D": "input_size", "K": "num_classes"}

    def __init__(
        self, input_size: int, hidden_size: int, num_classes: int, max_length: int = 25
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.max_length = max_length
        self.attention_cell = AttentionCell(input_size, hidden_size, num_classes)
        self.generator = nn.Linear(hidden_size, num_classes)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        batch_H: torch.Tensor = inputs["features"]
        batch_size = batch_H.size(0)
        zeros = batch_H.new_zeros(batch_size, self.hidden_size)
        hidden = (zeros, zeros.clone())
        targets = torch.zeros(batch_size, dtype=torch.long, device=batch_H.device)
        steps = []
        for _ in range(self.max_length + 1):
            onehots = functional.one_hot(targets, self.num_classes).to(batch_H.dtype)
            hidden, _alpha = self.attention_cell(hidden, batch_H, onehots)
            scores = self.generator(hidden[0])
            steps.append(scores)
            targets = scores.max(1)[1]
        return {"logits": torch.stack(steps, dim=1)}
