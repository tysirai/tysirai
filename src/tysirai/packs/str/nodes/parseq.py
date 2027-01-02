"""PARSeq: a ViT encoder and a permutation language model decoder, decoded greedily.

Ported from baudm/parseq, release v1.0.0 (`strhub/models/parseq/modules.py` and `system.py`,
Apache-2.0, Copyright 2022 Darwin Bautista; see NOTICE). The decoder layer, the decoder and the
test-time forward pass (autoregressive decoding, then `refine_iters` cloze refinements) follow
the original; training (permutations, the losses) is not ported. The encoder is timm's
`VisionTransformer` without class token, as in the original. The attribute names follow the
original, so the released checkpoints load after adding the node prefix.

The tokenizer of the original: class 0 is the end `<eos>`, classes 1 to N are the characters,
N + 1 is `<bos>` and N + 2 is `<pad>`; the head predicts neither `<bos>` nor `<pad>`.

Built on: torch, timm (`VisionTransformer`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, ClassVar

import torch
from torch import Tensor as T
from torch import nn
from torch.nn import functional as F

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, Text
from tysirai.packs.str.nodes.tokenizers import CONFIDENCE

PARSEQ_CHARACTERS = (
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
)
"""The 94 characters of the released PARSeq models (`configs/charset/94_full.yaml`)."""


class DecoderLayer(nn.Module):
    """A pre-LN transformer decoder layer with two streams (query and content), as in XLNet."""

    def __init__(
        self, d_model: int, nhead: int, dim_feedforward: int, layer_norm_eps: float = 1e-5
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm_q = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm_c = nn.LayerNorm(d_model, eps=layer_norm_eps)

    def forward_stream(
        self,
        tgt: T,
        tgt_norm: T,
        tgt_kv: T,
        memory: T,
        tgt_mask: T | None,
        tgt_key_padding_mask: T | None,
    ) -> T:
        tgt = (
            tgt
            + self.self_attn(
                tgt_norm, tgt_kv, tgt_kv, attn_mask=tgt_mask, key_padding_mask=tgt_key_padding_mask
            )[0]
        )
        tgt = tgt + self.cross_attn(self.norm1(tgt), memory, memory)[0]
        return tgt + self.linear2(F.gelu(self.linear1(self.norm2(tgt))))

    def forward(
        self,
        query: T,
        content: T,
        memory: T,
        query_mask: T | None = None,
        content_mask: T | None = None,
        content_key_padding_mask: T | None = None,
        update_content: bool = True,
    ) -> tuple[T, T]:
        query_norm = self.norm_q(query)
        content_norm = self.norm_c(content)
        query = self.forward_stream(
            query, query_norm, content_norm, memory, query_mask, content_key_padding_mask
        )
        if update_content:
            content = self.forward_stream(
                content, content_norm, content_norm, memory, content_mask, content_key_padding_mask
            )
        return query, content


class Decoder(nn.Module):
    def __init__(self, layers: list[DecoderLayer], norm: nn.LayerNorm) -> None:
        super().__init__()
        self.layers = nn.ModuleList(layers)
        self.norm = norm

    def forward(
        self,
        query: T,
        content: T,
        memory: T,
        query_mask: T | None = None,
        content_mask: T | None = None,
        content_key_padding_mask: T | None = None,
    ) -> T:
        for i, layer in enumerate(self.layers):
            last = i == len(self.layers) - 1
            query, content = layer(
                query, content, memory, query_mask, content_mask, content_key_padding_mask,
                update_content=not last,
            )  # fmt: skip
        return self.norm(query)


class TokenEmbedding(nn.Module):
    def __init__(self, charset_size: int, embed_dim: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(charset_size, embed_dim)
        self.embed_dim = embed_dim

    def forward(self, tokens: T) -> T:
        return math.sqrt(self.embed_dim) * self.embedding(tokens)


def vit_encoder(
    img_size: Sequence[int], patch_size: Sequence[int], embed_dim: int, depth: int,
    num_heads: int, mlp_ratio: float, class_token: bool = False,
) -> nn.Module:  # fmt: skip
    """timm's ViT without head (and without class token, unless `class_token`):
    `forward_features` gives the normalized tokens, as the encoder of the original."""
    try:
        from timm.models.vision_transformer import VisionTransformer
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("the PARSeq nodes need timm: pip install 'tysirai[vision]'") from exc
    return VisionTransformer(
        img_size=(img_size[0], img_size[1]), patch_size=(patch_size[0], patch_size[1]),
        embed_dim=embed_dim, depth=depth, num_heads=num_heads, mlp_ratio=mlp_ratio,
        qkv_bias=True, class_token=class_token, global_pool="", num_classes=0,
    )  # fmt: skip


class PARSeqDecoding(nn.Module):
    """The decoder side of PARSeq and its test-time forward pass, shared by the models built on
    it (PARSeq, CLIP4STR): `forward(memory)` gives the logits `(B, steps, num_classes)`."""

    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        max_label_length: int,
        dec_num_heads: int,
        dec_mlp_ratio: int,
        dec_depth: int,
        decode_ar: bool,
        refine_iters: int,
    ) -> None:
        super().__init__()
        self.max_label_length = max_label_length
        self.decode_ar = decode_ar
        self.refine_iters = refine_iters
        # eos = 0, the characters, then bos and pad (not predicted by the head)
        self.eos_id, self.bos_id, self.pad_id = 0, num_classes, num_classes + 1
        layers = [
            DecoderLayer(embed_dim, dec_num_heads, embed_dim * dec_mlp_ratio)
            for _ in range(dec_depth)
        ]
        self.decoder = Decoder(layers, norm=nn.LayerNorm(embed_dim))
        self.head = nn.Linear(embed_dim, num_classes)
        self.text_embed = TokenEmbedding(num_classes + 2, embed_dim)
        self.pos_queries = nn.Parameter(torch.zeros(1, max_label_length + 1, embed_dim))

    def decode(
        self,
        tgt: T,
        memory: T,
        tgt_mask: T | None = None,
        tgt_padding_mask: T | None = None,
        tgt_query: T | None = None,
        tgt_query_mask: T | None = None,
    ) -> T:
        n, length = tgt.shape
        null_ctx = self.text_embed(tgt[:, :1])
        tgt_emb = self.pos_queries[:, : length - 1] + self.text_embed(tgt[:, 1:])
        tgt_emb = torch.cat([null_ctx, tgt_emb], dim=1)
        if tgt_query is None:
            tgt_query = self.pos_queries[:, :length].expand(n, -1, -1)
        return self.decoder(tgt_query, tgt_emb, memory, tgt_query_mask, tgt_mask, tgt_padding_mask)

    def forward(self, memory: T) -> T:
        bs, device = memory.shape[0], memory.device
        num_steps = self.max_label_length + 1
        pos_queries = self.pos_queries[:, :num_steps].expand(bs, -1, -1)
        tgt_mask = query_mask = torch.triu(
            torch.full((num_steps, num_steps), float("-inf"), device=device), 1
        )
        if self.decode_ar:
            tgt_in = torch.full((bs, num_steps), self.pad_id, dtype=torch.long, device=device)
            tgt_in[:, 0] = self.bos_id
            steps = []
            for i in range(num_steps):
                j = i + 1
                tgt_out = self.decode(
                    tgt_in[:, :j], memory, tgt_mask[:j, :j], tgt_query=pos_queries[:, i:j],
                    tgt_query_mask=query_mask[i:j, :j],
                )  # fmt: skip
                p_i = self.head(tgt_out)
                steps.append(p_i)
                if j < num_steps:
                    tgt_in[:, j] = p_i[:, 0].argmax(-1)
                    # the original stops when every image has an end; the earlier steps do
                    # not depend on the later ones, and the refinement masks the tokens from
                    # the end on, so this changes no output. An export has every step, since it
                    # cannot follow a stop that depends on the data; `torch.compile` is slower so
                    if (
                        not torch.compiler.is_compiling()
                        and (tgt_in == self.eos_id).any(dim=-1).all()
                    ):
                        break
            logits = torch.cat(steps, dim=1)
        else:
            tgt_in = torch.full((bs, 1), self.bos_id, dtype=torch.long, device=device)
            logits = self.head(self.decode(tgt_in, memory, tgt_query=pos_queries))
        if self.refine_iters:
            # the cloze mask: the context to the right is visible too; as in the original,
            # tgt_mask is the same tensor, so the content stream sees it as well
            query_mask[torch.triu(torch.ones_like(query_mask, dtype=torch.bool), 2)] = 0
            bos = torch.full((bs, 1), self.bos_id, dtype=torch.long, device=device)
            for _ in range(self.refine_iters):
                tgt_in = torch.cat([bos, logits[:, :-1].argmax(-1)], dim=1)
                # tokens after the first end are masked; as an additive float mask, the form
                # PyTorch turns the original's boolean mask into
                pad = (tgt_in == self.eos_id).cumsum(-1) > 0
                tgt_padding_mask = torch.zeros(pad.shape, device=device).masked_fill(
                    pad, float("-inf")
                )
                n = tgt_in.shape[1]  # fewer than num_steps after an early stop
                tgt_out = self.decode(
                    tgt_in, memory, tgt_mask[:n, :n], tgt_padding_mask, tgt_query=pos_queries,
                    tgt_query_mask=query_mask[:, :n],
                )  # fmt: skip
                logits = self.head(tgt_out)
        return logits


@register_node(
    "str.PARSeqModel@1", roles={"backbone": "vit", "prediction": "parallel_lm"}, method="parseq"
)
class PARSeqModel(Node):
    """PARSeq: images `(B, 3, H, W)`, normalized to [-1, 1], to the logits of each decoding
    step `(B, steps, num_classes)`. The defaults are PARSeq (base) of the release: 32 x 128
    images, patches of 4 x 8, 94 characters, labels of at most 25 characters, autoregressive
    decoding and one refinement."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", "T", "K")}

    def __init__(
        self,
        img_size: Sequence[int] = (32, 128),
        patch_size: Sequence[int] = (4, 8),
        num_classes: int = len(PARSEQ_CHARACTERS) + 1,
        max_label_length: int = 25,
        embed_dim: int = 384,
        enc_num_heads: int = 6,
        enc_mlp_ratio: int = 4,
        enc_depth: int = 12,
        dec_num_heads: int = 12,
        dec_mlp_ratio: int = 4,
        dec_depth: int = 1,
        decode_ar: bool = True,
        refine_iters: int = 1,
    ) -> None:
        super().__init__()
        if refine_iters < 0 or max_label_length < 1 or dec_depth < 1:
            raise ValueError("refine_iters must be >= 0, max_label_length and dec_depth >= 1")
        self.encoder = vit_encoder(
            img_size, patch_size, embed_dim, enc_depth, enc_num_heads, enc_mlp_ratio
        )
        self.parseq = PARSeqDecoding(
            embed_dim, num_classes, max_label_length, dec_num_heads, dec_mlp_ratio, dec_depth,
            decode_ar, refine_iters,
        )  # fmt: skip

    def forward(self, **inputs: Any) -> dict[str, Any]:
        memory = self.encoder.forward_features(inputs["images"])  # type: ignore[operator]
        return {"logits": self.parseq(memory)}


@register_node("str.PARSeqTokenizer@1", roles={"decoder": "parallel_lm"})
class PARSeqTokenizer(Node):
    """Greedy decoding of the PARSeq tokenizer: the best class at each step, cut at the first
    end (class 0); class `i` is `characters[i - 1]`. The confidence multiplies the step
    probabilities up to the end, included (as `Tokenizer.decode` of the original)."""

    inputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", "T", "K")}
    outputs: ClassVar[dict[str, Port]] = {
        "labels": Text("B", semantic="text"),
        "scores": Tensor("B", semantic=CONFIDENCE),
    }

    def __init__(self, characters: str | Sequence[str] = PARSEQ_CHARACTERS) -> None:
        super().__init__()
        self.characters = list(characters)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        logits = inputs["logits"]
        if logits.shape[-1] != len(self.characters) + 1:
            raise ValueError(
                f"logits have {logits.shape[-1]} classes; expected {len(self.characters) + 1} "
                "(the end and the characters)"
            )
        probs, ids = torch.softmax(logits.float(), dim=-1).max(-1)
        labels, scores = [], []
        for p, row in zip(probs, ids.tolist(), strict=True):
            end = row.index(0) if 0 in row else len(row)
            labels.append("".join(self.characters[i - 1] for i in row[:end]))
            scores.append(p[: end + 1].prod())
        return {"labels": labels, "scores": torch.stack(scores) if scores else probs.new_zeros(0)}
