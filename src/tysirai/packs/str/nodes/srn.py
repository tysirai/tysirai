"""SRN: the transformer encoder and the decoder (PVAM, GSRM, VSFD) of the semantic reasoning
network.

This module is a rewrite, not a port. DTR took these modules from chenjun2hao/SRN.pytorch,
which has no license (all rights reserved), so neither that code nor DTR's copy of it is used.
The modules are written from the SRN paper (Yu et al., "Towards Accurate Scene Text
Recognition with Semantic Reasoning Networks", CVPR 2020, arXiv:2003.12294) and the standard
Transformer encoder layer (Vaswani et al., "Attention Is All You Need", NeurIPS 2017), with
PyTorch building blocks. The parameter names and shapes follow the published checkpoint
`Bekhouche/ResNet-TEncoder-SRN-STR`, so that its weights load one to one; the remaining
details (the order of the layer normalizations and their epsilons, the fusion) were fixed by
comparing outputs with DTR's modules run as a black box.

Built on: torch (`nn.Linear`, `nn.Conv1d`, `nn.LayerNorm`, `nn.Embedding`).
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

import torch
from torch import nn
from torch.nn import functional

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor

ENCODER_EPS = 1e-6
"""Epsilon of the layer normalization at the end of a transformer stack (the layer
normalizations inside a layer keep PyTorch's default, 1e-5)."""


def sinusoid_table(n_position: int, d_model: int) -> torch.Tensor:
    """Sinusoidal position encoding of "Attention Is All You Need", `(1, n_position,
    d_model)`: `sin(p / 10000^(2i / d))` at even features `2i`, `cos` of the same angle at
    odd features `2i + 1`. Computed in float64, stored as float32."""
    position = torch.arange(n_position, dtype=torch.float64).unsqueeze(1)
    pair = torch.div(torch.arange(d_model), 2, rounding_mode="floor").to(torch.float64)
    angle = position / torch.pow(10000.0, 2 * pair / d_model)
    table = torch.empty_like(angle)
    table[:, 0::2] = torch.sin(angle[:, 0::2])
    table[:, 1::2] = torch.cos(angle[:, 1::2])
    return table.float().unsqueeze(0)


class PositionalEncoding(nn.Module):
    """Adds the fixed sinusoidal table (a buffer, saved with the weights) to `(B, T, D)`."""

    def __init__(self, d_model: int, n_position: int) -> None:
        super().__init__()
        self.register_buffer("pos_table", sinusoid_table(n_position, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        table: torch.Tensor = self.pos_table  # type: ignore[assignment]
        return x + table[:, : x.size(1)]


class MultiHeadAttention(nn.Module):
    """Scaled dot-product self-attention with `n_head` heads, then a residual connection and
    a layer normalization (post-norm)."""

    def __init__(self, n_head: int, d_model: int, d_k: int, d_v: int) -> None:
        super().__init__()
        self.n_head, self.d_k, self.d_v = n_head, d_k, d_v
        self.w_qs = nn.Linear(d_model, n_head * d_k)
        self.w_ks = nn.Linear(d_model, n_head * d_k)
        self.w_vs = nn.Linear(d_model, n_head * d_v)
        self.layer_norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(n_head * d_v, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        q = self.w_qs(x).view(b, n, self.n_head, self.d_k).transpose(1, 2)
        k = self.w_ks(x).view(b, n, self.n_head, self.d_k).transpose(1, 2)
        v = self.w_vs(x).view(b, n, self.n_head, self.d_v).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.d_k)
        heads = torch.matmul(functional.softmax(scores, dim=-1), v)
        out = self.fc(heads.transpose(1, 2).reshape(b, n, self.n_head * self.d_v))
        return self.layer_norm(out + x)


class PositionwiseFeedForward(nn.Module):
    """Two position-wise layers (1x1 convolutions) with a ReLU, then a residual connection
    and a layer normalization."""

    def __init__(self, d_model: int, d_inner: int) -> None:
        super().__init__()
        self.w_1 = nn.Conv1d(d_model, d_inner, 1)
        self.w_2 = nn.Conv1d(d_inner, d_model, 1)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.w_2(functional.relu(self.w_1(x.transpose(1, 2)))).transpose(1, 2)
        return self.layer_norm(y + x)


class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, d_inner: int, n_head: int, d_k: int, d_v: int) -> None:
        super().__init__()
        self.slf_attn = MultiHeadAttention(n_head, d_model, d_k, d_v)
        self.pos_ffn = PositionwiseFeedForward(d_model, d_inner)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pos_ffn(self.slf_attn(x))


class TransformerStack(nn.Module):
    """Position encoding, `n_layers` encoder layers, then a layer normalization."""

    def __init__(
        self,
        n_layers: int,
        n_head: int,
        d_k: int,
        d_v: int,
        d_model: int,
        d_inner: int,
        n_position: int,
    ) -> None:
        super().__init__()
        self.position_enc = PositionalEncoding(d_model, n_position)
        self.layer_stack = nn.ModuleList(
            EncoderLayer(d_model, d_inner, n_head, d_k, d_v) for _ in range(n_layers)
        )
        self.layer_norm = nn.LayerNorm(d_model, eps=ENCODER_EPS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.position_enc(x)
        for layer in self.layer_stack:
            x = layer(x)
        return self.layer_norm(x)


@register_node(
    "str.TransformerEncoderv1@1", roles={"sequence": "transformer_encoder"}, method="srn"
)
class TransformerEncoderv1(Node):
    """Transformer units of the SRN backbone over a sequence of visual features `(B, T,
    d_model)`, `T <= n_position`: sinusoidal positions, `n_layers` post-norm encoder layers
    (`n_head` heads of sizes `d_k`, `d_v`; feed-forward size `d_inner`), a final layer
    normalization. `dropout` is accepted for compatibility with DTR configurations and has no
    effect in inference.

    Rewritten from the SRN paper and the Transformer definition (see the module docstring);
    DTR's version came from chenjun2hao/SRN.pytorch, which has no license.
    """

    inputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "T", "D")}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "T", "D", semantic="features")}
    sizes: ClassVar[dict[str, str]] = {"D": "d_model"}

    def __init__(
        self,
        n_layers: int = 2,
        n_head: int = 8,
        d_k: int = 64,
        d_v: int = 64,
        d_model: int = 512,
        d_inner: int = 1024,
        dropout: float = 0.1,
        n_position: int = 26,
    ) -> None:
        super().__init__()
        self.dropout = dropout
        stack = TransformerStack(n_layers, n_head, d_k, d_v, d_model, d_inner, n_position)
        # The checkpoint keys are the stack's own (position_enc, layer_stack, layer_norm).
        self.position_enc = stack.position_enc
        self.layer_stack = stack.layer_stack
        self.layer_norm = stack.layer_norm

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = self.position_enc(inputs["features"])
        for layer in self.layer_stack:
            x = layer(x)
        return {"features": self.layer_norm(x)}


class PVAM(nn.Module):
    """Parallel visual attention (paper, Eq. 1 and 2): the reading order `t` is embedded
    (`f0_embedding`) and projected to the `n_position` visual positions (`w0`), added to the
    projected visual features (`wv`), passed through `tanh` and scored for each reading
    order (`we`); a softmax over the visual positions weights the features."""

    def __init__(self, d_model: int, n_position: int, n_max_character: int) -> None:
        super().__init__()
        self.f0_embedding = nn.Embedding(n_max_character, d_model)
        self.w0 = nn.Linear(n_max_character, n_position)
        self.wv = nn.Linear(d_model, d_model)
        self.we = nn.Linear(d_model, n_max_character)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        order = self.f0_embedding.weight.unsqueeze(0)  # (1, N, D): orders 0 .. N - 1
        order = self.w0(order.transpose(1, 2)).transpose(1, 2)  # (1, T, D)
        scores = self.we(torch.tanh(order + self.wv(features)))  # (B, T, N)
        alpha = functional.softmax(scores.transpose(1, 2), dim=-1)  # (B, N, T)
        return torch.bmm(alpha, features)  # (B, N, D)


class GSRM(nn.Module):
    """Global semantic reasoning (paper, Section 3.3): the most likely class of each aligned
    feature is embedded (`argmax_embed`) and reasoned over by 4 transformer units."""

    def __init__(self, d_model: int, n_class: int, n_max_character: int) -> None:
        super().__init__()
        self.argmax_embed = nn.Embedding(n_class, d_model)
        self.transformer_units = TransformerStack(
            n_layers=4,
            n_head=8,
            d_k=64,
            d_v=64,
            d_model=d_model,
            d_inner=1024,
            n_position=n_max_character,
        )

    def forward(self, visual_logits: torch.Tensor) -> torch.Tensor:
        return self.transformer_units(self.argmax_embed(visual_logits.argmax(dim=-1)))


@register_node("str.SRNDecoder@1", roles={"prediction": "srn"}, method="srn")
class SRNDecoder(Node):
    """SRN decoder: PVAM aligns `N_max_character` features `g` from the `n_position` visual
    features; GSRM reasons over the embedding of their best classes and gives semantic
    features `s`; the decoder classifies `g + s`. Outputs three score tensors `(B, N, K)`:
    from `g` (`w_e`), from `s` (`w_s`) and from `g + s` (`w_f`). Inference only.

    The fusion is the sum `g + s`; the checkpoint has no weights for the gated fusion of the
    paper (Eq. 8), and this is what DTR computed.

    Differences from DTR: DTR, given a batch of more than one image, reasoned over the
    semantic features of the first image of the batch for every image, and returned the
    `w_s` scores of the first image only, `(N, K)`. This node computes each image on its own;
    its outputs equal DTR's run on one image at a time.

    Rewritten from the SRN paper (see the module docstring); DTR's version came from
    chenjun2hao/SRN.pytorch, which has no license.
    """

    inputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "T", "D")}
    outputs: ClassVar[dict[str, Port]] = {
        "visual_logits": Tensor("B", "N", "K", semantic="text.logits"),
        "semantic_logits": Tensor("B", "N", "K", semantic="text.logits"),
        "logits": Tensor("B", "N", "K", semantic="text.logits"),
    }
    sizes: ClassVar[dict[str, str]] = {"N": "N_max_character", "K": "n_class"}

    def __init__(self, n_position: int, N_max_character: int, n_class: int) -> None:
        super().__init__()
        d_model = 512
        self.pvam = PVAM(d_model, n_position, N_max_character)
        self.w_e = nn.Linear(d_model, n_class)
        self.GSRM = GSRM(d_model, n_class, N_max_character)
        self.w_s = nn.Linear(d_model, n_class)
        self.w_f = nn.Linear(d_model, n_class)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        g = self.pvam(inputs["features"])
        visual = self.w_e(g)
        s = self.GSRM(visual)
        return {"visual_logits": visual, "semantic_logits": self.w_s(s), "logits": self.w_f(g + s)}
