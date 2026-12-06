"""MAERec: a ViT encoder and the autoregressive Transformer decoder of MMOCR.

Ported from Mountchicken/Union14M (MIT), which builds MAERec on MMOCR 1.x (Apache-2.0):
`MAERecDecoder` (`mmocr/models/textrecog/decoders/maerec_decoder.py`), its
`TFDecoderLayer`, `MultiHeadAttention`, `PositionwiseFeedForward` and `PositionalEncoding`
(`mmocr/models/common`), and the `AttentionPostprocessor` with the dictionary
`english_digits_symbols_space.txt`. The encoder of the original is timm's `VisionTransformer`
with its class token; it is built here with timm directly (`parseq.vit_encoder`).

Built on: torch, timm (`VisionTransformer`).
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch import Tensor as T
from torch import nn

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, Text
from tysirai.packs.str.nodes.parseq import vit_encoder
from tysirai.packs.str.nodes.srn import sinusoid_table
from tysirai.packs.str.nodes.tokenizers import CONFIDENCE

MAEREC_CHARACTERS = (
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]_`~ "
)
"""The 91 characters of `dicts/english_digits_symbols_space.txt`, in its order (space last)."""


class MultiHeadAttention(nn.Module):
    """MMOCR's `MultiHeadAttention` without bias in the projections (`qkv_bias=False`): scores
    `q k^T / sqrt(d_k)`, masked where `mask` is false."""

    def __init__(self, n_head: int, d_model: int, d_k: int, d_v: int) -> None:
        super().__init__()
        self.n_head, self.d_k, self.d_v = n_head, d_k, d_v
        self.linear_q = nn.Linear(n_head * d_k, n_head * d_k, bias=False)
        self.linear_k = nn.Linear(n_head * d_k, n_head * d_k, bias=False)
        self.linear_v = nn.Linear(n_head * d_v, n_head * d_v, bias=False)
        self.fc = nn.Linear(n_head * d_v, d_model, bias=False)

    def forward(self, q: T, k: T, v: T, mask: T | None = None) -> T:
        b, len_q, len_k = q.shape[0], q.shape[1], k.shape[1]
        q = self.linear_q(q).view(b, len_q, self.n_head, self.d_k).transpose(1, 2)
        k = self.linear_k(k).view(b, len_k, self.n_head, self.d_k).transpose(1, 2)
        v = self.linear_v(v).view(b, len_k, self.n_head, self.d_v).transpose(1, 2)
        attn = torch.matmul(q / self.d_k**0.5, k.transpose(2, 3))
        if mask is not None:
            attn = attn.masked_fill(mask.unsqueeze(1) == 0, float("-inf"))
        out = torch.matmul(torch.softmax(attn, dim=-1), v)
        return self.fc(out.transpose(1, 2).reshape(b, len_q, self.n_head * self.d_v))


class FeedForward(nn.Module):
    """MMOCR's `PositionwiseFeedForward` with GELU (the default of `TFDecoderLayer`)."""

    def __init__(self, d_model: int, d_inner: int) -> None:
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_inner)
        self.w_2 = nn.Linear(d_inner, d_model)

    def forward(self, x: T) -> T:
        return self.w_2(nn.functional.gelu(self.w_1(x)))


class DecoderLayer(nn.Module):
    """MMOCR's `TFDecoderLayer` in its default order: norm, self-attention, norm,
    encoder-decoder attention, norm, feed-forward, each with a residual."""

    def __init__(self, d_model: int, d_inner: int, n_head: int, d_k: int, d_v: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttention(n_head, d_model, d_k, d_v)
        self.enc_attn = MultiHeadAttention(n_head, d_model, d_k, d_v)
        self.mlp = FeedForward(d_model, d_inner)

    def forward(self, x: T, memory: T, mask: T) -> T:
        h = self.norm1(x)
        x = x + self.self_attn(h, h, h, mask)
        x = x + self.enc_attn(self.norm2(x), memory, memory)
        return x + self.mlp(self.norm3(x))


class MAERecDecoding(nn.Module):
    """MMOCR's `MAERecDecoder` at test time: `forward(memory)` gives the logits of each step
    `(B, steps, num_classes)`."""

    def __init__(
        self, num_classes: int, start_id: int, padding_id: int, end_id: int,
        n_layers: int, d_model: int, d_inner: int, n_head: int, d_k: int, d_v: int,
        max_seq_len: int, n_position: int,
    ) -> None:  # fmt: skip
        super().__init__()
        self.start_id, self.padding_id, self.end_id = start_id, padding_id, end_id
        self.max_seq_len = max_seq_len
        self.trg_word_emb = nn.Embedding(num_classes, d_model, padding_idx=padding_id)
        self.position_enc = nn.Module()
        self.position_enc.register_buffer("position_table", sinusoid_table(n_position, d_model))
        self.layer_stack = nn.ModuleList(
            DecoderLayer(d_model, d_inner, n_head, d_k, d_v) for _ in range(n_layers)
        )
        self.layer_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.classifier = nn.Linear(d_model, num_classes)

    def attend(self, tokens: T, memory: T) -> T:
        table: T = self.position_enc.position_table  # type: ignore[assignment]
        x = self.trg_word_emb(tokens) + table[:, : tokens.shape[1]]
        n = tokens.shape[1]
        causal = torch.ones(n, n, dtype=torch.bool, device=tokens.device).tril()
        mask = (tokens != self.padding_id).unsqueeze(-2) & causal  # keys: not padding, not later
        for layer in self.layer_stack:
            x = layer(x, memory, mask)
        return self.layer_norm(x)

    def forward(self, memory: T) -> T:
        bs = memory.shape[0]
        tokens = torch.full(
            (bs, self.max_seq_len + 1), self.padding_id, dtype=torch.long, device=memory.device
        )
        tokens[:, 0] = self.start_id
        steps = []
        for step in range(self.max_seq_len):
            # the original attends over the whole padded sequence at each step; the causal
            # mask hides the later positions, so the sequence up to the step gives the same
            out = self.classifier(self.attend(tokens[:, : step + 1], memory)[:, step])
            steps.append(out)
            tokens[:, step + 1] = out.argmax(-1)
            # the original runs every step; the later ones change no earlier step and the
            # postprocessor stops at the first end
            if (tokens[:, 1 : step + 2] == self.end_id).any(dim=-1).all():
                break
        return torch.stack(steps, dim=1)


@register_node(
    "str.MAERecModel@1", roles={"backbone": "vit", "prediction": "attention"}, method="maerec"
)
class MAERecModel(Node):
    """MAERec: images `(B, 3, 32, 128)`, BGR and normalized with the ImageNet statistics as
    the MMOCR data preprocessor of the original, to the logits of each decoding step
    `(B, steps, num_classes)`. The defaults are MAERec-B of the release."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", "T", "K")}

    def __init__(
        self,
        img_size: tuple[int, int] = (32, 128),
        patch_size: tuple[int, int] = (4, 4),
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        characters: str = MAEREC_CHARACTERS,
        n_layers: int = 6,
        n_head: int = 8,
        d_inner: int = 3072,
        d_k: int = 96,
        d_v: int = 96,
        max_seq_len: int = 48,
        n_position: int = 200,
    ) -> None:
        super().__init__()
        if n_head * d_k != embed_dim or n_head * d_v != embed_dim:
            raise ValueError("n_head * d_k and n_head * d_v must equal embed_dim")
        if not 1 <= max_seq_len < n_position:
            raise ValueError("max_seq_len must be at least 1 and below n_position")
        self.encoder = vit_encoder(
            img_size, patch_size, embed_dim, depth, num_heads, mlp_ratio, class_token=True
        )
        n = len(characters)  # then the start/end token, the padding token, the unknown token
        self.decoder = MAERecDecoding(
            n + 3, n, n + 1, n, n_layers, embed_dim, d_inner, n_head, d_k, d_v, max_seq_len,
            n_position,
        )  # fmt: skip

    def forward(self, **inputs: Any) -> dict[str, Any]:
        memory = self.encoder.forward_features(inputs["images"])  # type: ignore[operator]
        return {"logits": self.decoder(memory)}


@register_node("str.MAERecTokenizer@1", roles={"decoder": "attention"}, method="maerec")
class MAERecTokenizer(Node):
    """The `AttentionPostprocessor` of MMOCR: at each step the most probable class; padding is
    skipped, the text stops at the first end, the unknown class is written `<UKN>`. The score
    is the mean of the character probabilities (as MMOCR's inferencer reports it), 0 for an
    empty text."""

    inputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", "T", "K")}
    outputs: ClassVar[dict[str, Port]] = {
        "labels": Text("B", semantic="text"),
        "scores": Tensor("B", semantic=CONFIDENCE),
    }

    def __init__(self, characters: str = MAEREC_CHARACTERS) -> None:
        super().__init__()
        self.characters = characters

    def forward(self, **inputs: Any) -> dict[str, Any]:
        logits: T = inputs["logits"]
        n = len(self.characters)
        if logits.shape[-1] != n + 3:
            raise ValueError(f"expected {n + 3} classes, got {logits.shape[-1]}")
        probs, ids = torch.softmax(logits, dim=-1).max(dim=-1)
        labels, scores = [], []
        for row, prob in zip(ids.tolist(), probs, strict=True):
            text, kept = [], []
            for t, k in enumerate(row):
                if k == n + 1:  # padding
                    continue
                if k == n:  # end
                    break
                text.append("<UKN>" if k == n + 2 else self.characters[k])
                kept.append(prob[t])
            labels.append("".join(text))
            scores.append(torch.stack(kept).mean() if kept else prob.new_zeros(()))
        return {"labels": labels, "scores": torch.stack(scores)}
