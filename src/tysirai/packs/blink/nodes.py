"""Temporal nodes of the blink pack, over one token per time step `(B, T, D)`.

- `blink.TDM@1`: temporal difference modelling. `d_t = h_{t+1} - h_t` for `t < T`, the last
  difference repeated for `t = T`, and the output `h + Linear(d)`. With `T = 1` there is no
  difference and `h` is given unchanged.
- `blink.TDM@2`: the same differences, and the output `h + Linear(GELU(Linear(d)))`, both
  layers `D x D`. After the mean over the steps, the term `TDM@1` adds depends only on the first
  and the last two steps; with the GELU between the layers, every difference counts.
- `blink.TemporalEncoder@1`: `nn.TransformerEncoder` over the steps, post-norm layers with ReLU
  (the defaults of `nn.TransformerEncoderLayer`).

Built on: torch.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch import nn

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.nodes.video import TOKENS

__all__ = ["TDM", "TDMNonlinear", "TemporalEncoder"]

_STEPS = Tensor("B", "T", "D", semantic=TOKENS)


def _differences(h: torch.Tensor) -> torch.Tensor:
    """`h_{t+1} - h_t`, the last difference repeated; `h` has at least two steps."""
    d = h[:, 1:] - h[:, :-1]
    return torch.cat([d, d[:, -1:]], dim=1)


@register_node("blink.TDM@1", roles={"temporal": "temporal_difference"})
class TDM(Node):
    """`h + Linear(d)`, `d` the differences of consecutive steps (see the module docstring)."""

    inputs: ClassVar[dict[str, Port]] = {"tokens": _STEPS}
    outputs: ClassVar[dict[str, Port]] = {"tokens": _STEPS}
    sizes: ClassVar[dict[str, str]] = {"D": "dim"}
    rowwise: ClassVar[bool] = True

    def __init__(self, dim: int = 768) -> None:
        super().__init__()
        self.diff_proj = nn.Linear(dim, dim)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        h = inputs["tokens"]
        if h.shape[1] < 2:
            return {"tokens": h}
        return {"tokens": h + self.diff_proj(_differences(h))}


@register_node("blink.TDM@2", roles={"temporal": "temporal_difference"})
class TDMNonlinear(Node):
    """`h + W2 GELU(W1 d + b1) + b2`, `d` as in `blink.TDM@1` (see the module docstring)."""

    inputs: ClassVar[dict[str, Port]] = {"tokens": _STEPS}
    outputs: ClassVar[dict[str, Port]] = {"tokens": _STEPS}
    sizes: ClassVar[dict[str, str]] = {"D": "dim"}
    rowwise: ClassVar[bool] = True

    def __init__(self, dim: int = 768) -> None:
        super().__init__()
        self.diff_mlp = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        h = inputs["tokens"]
        if h.shape[1] < 2:
            return {"tokens": h}
        return {"tokens": h + self.diff_mlp(_differences(h))}


@register_node("blink.TemporalEncoder@1", roles={"temporal": "transformer_encoder"})
class TemporalEncoder(Node):
    """A transformer encoder over the steps: `layers` post-norm layers of `heads` heads, a
    feed-forward of `ffn` units with ReLU, and `dropout`."""

    inputs: ClassVar[dict[str, Port]] = {"tokens": _STEPS}
    outputs: ClassVar[dict[str, Port]] = {"tokens": _STEPS}
    sizes: ClassVar[dict[str, str]] = {"D": "dim"}
    rowwise: ClassVar[bool] = True

    def __init__(
        self, dim: int = 768, layers: int = 2, heads: int = 8, ffn: int = 3072, dropout: float = 0.1
    ) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=ffn, dropout=dropout, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"tokens": self.encoder(inputs["tokens"])}
