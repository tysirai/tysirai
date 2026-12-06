"""Sequence modeling of the DTR STR models: stacked bidirectional LSTMs.

Source: DTR `models/bilstm.py` (Apache-2.0); `BidirectionalLSTM` is from
clovaai/deep-text-recognition-benchmark (Apache-2.0, Copyright (c) 2019-present NAVER Corp.),
whose version adds the sequence-first layout of meijieru/crnn.pytorch (MIT, Copyright (c)
2017 Jieru Mei).

Built on: torch (`nn.LSTM`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import torch
from torch import nn

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor


class BidirectionalLSTM(nn.Module):
    """One bidirectional LSTM followed by a linear projection of its `2 * hidden_size`
    output."""

    def __init__(
        self, input_size: int, hidden_size: int, output_size: int, use_sequence_first: bool
    ) -> None:
        super().__init__()
        self.rnn = nn.LSTM(
            input_size, hidden_size, bidirectional=True, batch_first=not use_sequence_first
        )
        self.linear = nn.Linear(hidden_size * 2, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        recurrent, _ = self.rnn(x)
        return self.linear(recurrent)


@register_node("str.BiLSTMModel@1", roles={"sequence": "bilstm"})
class BiLSTMModel(Node):
    """Stacked `BidirectionalLSTM` layers: `input_size` to each of `hidden_sizes`, then to
    `output_size`; with no hidden sizes, one layer of hidden size `input_size`.

    The input is `(B, T, input_size)`, or `(T, B, input_size)` with `use_sequence_first`
    (CRNN), and the output has the same layout with `output_size` features.

    `bidirectional`, `dropout` and `num_layers` are accepted for compatibility with DTR
    configurations (LMIM) and are not used, as in DTR: every layer is one bidirectional LSTM,
    and dropout has no effect in inference.

    Source: DTR `BiLSTMModel` (Apache-2.0), from clovaai/deep-text-recognition-benchmark
    (Apache-2.0) and meijieru/crnn.pytorch (MIT).
    """

    inputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "T", "D")}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "T", "E", semantic="features")}
    sizes: ClassVar[dict[str, str]] = {"D": "input_size", "E": "output_size"}

    def __init__(
        self,
        input_size: int,
        hidden_sizes: Sequence[int],
        output_size: int,
        use_sequence_first: bool = False,
        bidirectional: bool = True,
        dropout: float = 0.0,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        hidden = list(hidden_sizes)
        sizes = [input_size, *hidden] if hidden else [input_size]
        outs = [*hidden, output_size]
        hid = [*hidden, hidden[-1]] if hidden else [input_size]
        self.lstms = nn.ModuleList(
            BidirectionalLSTM(i, h, o, use_sequence_first)
            for i, h, o in zip(sizes, hid, outs, strict=True)
        )

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = inputs["features"]
        for lstm in self.lstms:
            x = lstm(x)
        return {"features": x}
