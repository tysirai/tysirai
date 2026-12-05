"""MGP-STR: the ViT recognizer with three heads (characters, BPE, WordPiece) and their fusion.

Sources:

- The model is `MgpstrForSceneTextRecognition` of `transformers` (Apache-2.0), the port of
  AlibabaResearch/AdvancedLiterateMachinery, OCR/MGP-STR (Apache-2.0, Copyright (c) Alibaba
  Group). The original checkpoints load into it after renaming (`configs/str/<name>/`); the
  final `norm` and the `head` of the original backbone are not used by its forward pass and
  are dropped.
- The decoders and the fusion follow `MgpstrProcessor.batch_decode` of `transformers`
  (Apache-2.0): per head, the best token at each step after the first, cut at the end token;
  the confidence is the product of the step probabilities up to the end token (0 when the
  head never emits it); the fused answer is the one of the most confident head, the first on
  ties (characters, BPE, WordPiece).

The BPE (GPT-2) and WordPiece (BERT) heads are decoded with the tokenizers of their own
repositories, loaded at a pinned commit by `str.MGPSTRSubwordDecoder@1` (an `external` node):
the graph identifies them by repository and commit, as `vlm.External@1` does for VLMs.

Built on: transformers (`MgpstrConfig`, `MgpstrForSceneTextRecognition`, `AutoTokenizer`),
torch.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, Text
from tysirai.packs.str.nodes.tokenizers import CONFIDENCE
from tysirai.vlm.generate import COMMIT

MGP_CHARACTERS = "0123456789abcdefghijklmnopqrstuvwxyz"
"""The 36 characters of the released MGP-STR models, after `[GO]` and `[s]`."""
_LOGITS = Tensor("B", "T", "K")
_LABELS = Text("B", semantic="text")
_SCORES = Tensor("B", semantic=CONFIDENCE)


def _transformers() -> Any:
    try:
        import transformers
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "the MGP-STR nodes need transformers: pip install 'tysirai[vlm]'"
        ) from exc
    return transformers


@register_node("str.MGPSTRModel@1")
class MGPSTRModel(Node):
    """The MGP-STR network: images `(B, C, 32, 128)` in [0, 1] to the logits of its three
    heads, each `(B, max_token_length, labels)`.

    The arguments are those of `MgpstrConfig`; the defaults are MGP-STR-Base. The weights are
    the state of `model`, a `MgpstrForSceneTextRecognition`. `transformers` uses one epsilon,
    `layer_norm_eps`, for every layer normalization; the original uses timm's 1e-6 in the
    transformer blocks and PyTorch's 1e-5 in the A3 modules, so `block_norm_eps` sets the
    epsilon of the blocks (with it, the logits of the original and of this node agree within
    3e-4 on MGP-STR-Base).
    """

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {
        "char_logits": _LOGITS,
        "bpe_logits": _LOGITS,
        "wp_logits": _LOGITS,
    }
    sizes: ClassVar[dict[str, str]] = {"C": "num_channels"}

    def __init__(
        self,
        image_size: Sequence[int] = (32, 128),
        patch_size: int = 4,
        num_channels: int = 3,
        max_token_length: int = 27,
        num_character_labels: int = 38,
        num_bpe_labels: int = 50257,
        num_wordpiece_labels: int = 30522,
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        num_attention_heads: int = 12,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        layer_norm_eps: float = 1e-5,
        block_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        tf = _transformers()
        config = tf.MgpstrConfig(
            image_size=list(image_size),
            patch_size=patch_size,
            num_channels=num_channels,
            max_token_length=max_token_length,
            num_character_labels=num_character_labels,
            num_bpe_labels=num_bpe_labels,
            num_wordpiece_labels=num_wordpiece_labels,
            hidden_size=hidden_size,
            num_hidden_layers=num_hidden_layers,
            num_attention_heads=num_attention_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            layer_norm_eps=layer_norm_eps,
        )
        self.model = tf.MgpstrForSceneTextRecognition(config)
        self.block_norm_eps = block_norm_eps
        for block in self.model.mgp_str.encoder.blocks:
            block.norm1.eps = block.norm2.eps = block_norm_eps

    def forward(self, **inputs: Any) -> dict[str, Any]:
        char, bpe, wp = self.model(pixel_values=inputs["images"]).logits
        return {"char_logits": char, "bpe_logits": bpe, "wp_logits": wp}


def decode_head(
    logits: torch.Tensor, decode: Callable[[list[list[int]]], list[str]], end_id: int, end: str
) -> tuple[list[str], torch.Tensor]:
    """The strings and confidences of one head, as `MgpstrProcessor._decode_helper` computes
    them: `decode` turns token ids (the steps after the first) into strings, which are cut at
    the end string `end`; the confidence multiplies the step probabilities up to the end token
    `end_id`, included, and is 0 when the head never emits it."""
    ids = logits.argmax(dim=-1)[:, 1:]
    probs = torch.softmax(logits.float(), dim=-1).amax(dim=-1)[:, 1:]
    texts, scores = [], []
    for text, row, prob in zip(decode(ids.tolist()), ids.tolist(), probs, strict=True):
        cut = text.find(end)
        texts.append(text[:cut])  # as the original: -1 (no end) drops the last character
        last = row.index(end_id) if end_id in row else -1
        kept = prob[: last + 1]
        scores.append(kept.prod() if kept.numel() else prob.new_zeros(()))
    return texts, torch.stack(scores) if scores else logits.new_zeros((0,))


@register_node("str.MGPSTRCharDecoder@1")
class MGPSTRCharDecoder(Node):
    """Decodes the character head: class 0 is `[GO]`, 1 is the end `[s]`, then `characters`."""

    inputs: ClassVar[dict[str, Port]] = {"logits": _LOGITS}
    outputs: ClassVar[dict[str, Port]] = {"labels": _LABELS, "scores": _SCORES}

    def __init__(self, characters: str | Sequence[str] = MGP_CHARACTERS) -> None:
        super().__init__()
        self.characters = list(characters)
        self.vocab = ["[GO]", "[s]", *self.characters]

    def forward(self, **inputs: Any) -> dict[str, Any]:
        def decode(rows: list[list[int]]) -> list[str]:
            return ["".join(self.vocab[i] for i in row) for row in rows]

        texts, scores = decode_head(inputs["logits"], decode, 1, "[s]")
        return {"labels": texts, "scores": scores}


@register_node("str.MGPSTRSubwordDecoder@1")
class MGPSTRSubwordDecoder(Node):
    """Decodes a subword head with the tokenizer of `model` at the commit `revision`: the BPE
    head with GPT-2's (`end_id` 2) and the WordPiece head with BERT's (`end_id` 102). The end
    string is the tokenizer's text of `end_id`. The tokenizer is loaded on the first call;
    no code of the repository is run.
    """

    kind: ClassVar[str] = "external"
    inputs: ClassVar[dict[str, Port]] = {"logits": _LOGITS}
    outputs: ClassVar[dict[str, Port]] = {"labels": _LABELS, "scores": _SCORES}

    def __init__(self, model: str, revision: str, end_id: int) -> None:
        super().__init__()
        if not COMMIT.match(revision):
            raise ValueError(
                f"revision must be a full commit SHA (40 hex characters), got {revision!r}"
            )
        if end_id < 0:
            raise ValueError("end_id must not be negative")
        self.model_id = model
        self.revision = revision
        self.end_id = end_id
        self._tokenizer: Any = None

    def load(self) -> Any:
        """The tokenizer, loaded once."""
        if self._tokenizer is None:
            if Path(self.model_id).exists():
                raise ValueError(
                    f"{self.model_id!r} is a local path; the tokenizer is loaded from a "
                    "repository at a pinned commit only"
                )
            self._tokenizer = _transformers().AutoTokenizer.from_pretrained(
                self.model_id, revision=self.revision, trust_remote_code=False
            )
        return self._tokenizer

    def external_size(self) -> dict[str, int]:
        """A tokenizer has no weights."""
        return {"parameters": 0, "weights_bytes": 0}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        tokenizer = self.load()
        end = tokenizer.decode([self.end_id])
        texts, scores = decode_head(inputs["logits"], tokenizer.batch_decode, self.end_id, end)
        return {"labels": texts, "scores": scores}


@register_node("str.MGPSTRFusion@1")
class MGPSTRFusion(Node):
    """The answer of the most confident head, per image; on ties the first of characters,
    BPE, WordPiece. `scores` is the confidence of the chosen answer."""

    inputs: ClassVar[dict[str, Port]] = {
        "char_labels": _LABELS,
        "char_scores": _SCORES,
        "bpe_labels": _LABELS,
        "bpe_scores": _SCORES,
        "wp_labels": _LABELS,
        "wp_scores": _SCORES,
    }
    outputs: ClassVar[dict[str, Port]] = {"labels": _LABELS, "scores": _SCORES}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        heads = ("char", "bpe", "wp")
        scores = torch.stack([inputs[f"{h}_scores"].float() for h in heads], dim=1)
        best = scores.argmax(dim=1)  # the first maximum on ties
        labels = [inputs[f"{heads[k]}_labels"][i] for i, k in enumerate(best.tolist())]
        return {"labels": labels, "scores": scores.gather(1, best[:, None]).squeeze(1)}
