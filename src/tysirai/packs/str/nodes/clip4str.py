"""CLIP4STR: a CLIP image encoder, a PARSeq decoder on the image, and a cross-modal decoder that
reads the image and the CLIP text features of the first decoder's answer.

Ported from VamosC/CLIP4STR, release 1.0.0 (`strhub/models/vl_str/system.py`, the test-time
`forward` of `VL4STR`, Apache-2.0): autoregressive decoding with the visual decoder, then with
the cross-modal decoder, then `refine_iters` refinements of both. The decoders are those of
PARSeq (`parseq.PARSeqDecoding`); the CLIP encoders are `CLIPModel` of `transformers`, with the
changes of CLIP4STR: the image features are every token after the final norm and the
projection, and the text features are every token of a 16-token context after the final norm
and the projection.

The captions are the visual decoder's answers cut at the end, in lower case and without the
characters outside `caption_charset` (the `CharsetAdapter` of the original), tokenized with
the CLIP tokenizer of `model` at the commit `revision` (slow, as the original's
`SimpleTokenizer`) and padded with zeros. The node is `external`: it loads that tokenizer.

Built on: torch, transformers (`CLIPConfig`, `CLIPModel`, `CLIPTokenizer`).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, ClassVar

import torch
from torch import Tensor as T

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.packs.str.nodes.parseq import PARSEQ_CHARACTERS, PARSeqDecoding
from tysirai.vlm.generate import COMMIT


def _transformers() -> Any:
    try:
        import transformers
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "the CLIP4STR node needs transformers: pip install 'tysirai[vlm]'"
        ) from exc
    return transformers


@register_node(
    "str.CLIP4STRModel@1",
    roles={"backbone": "foundation_encoder", "prediction": "parallel_lm"},
    method="clip4str",
)
class CLIP4STRModel(Node):
    """CLIP4STR: images `(B, 3, 224, 224)` normalized with the CLIP statistics, to the logits of
    the cross-modal decoder `(B, steps, num_classes)`. The defaults are CLIP4STR-B (CLIP
    ViT-B/16) of the release."""

    fetches: ClassVar[bool] = True  # loads files of a repository by itself
    kind: ClassVar[str] = "external"
    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", "T", "K")}

    def __init__(
        self,
        model: str,
        revision: str,
        image_size: int = 224,
        patch_size: int = 16,
        vision_width: int = 768,
        vision_layers: int = 12,
        vision_heads: int = 12,
        embed_dim: int = 512,
        text_width: int = 512,
        text_layers: int = 12,
        text_heads: int = 8,
        vocab_size: int = 49408,
        text_positions: int = 77,
        context_length: int = 16,
        characters: str = PARSEQ_CHARACTERS,
        caption_charset: str = "0123456789abcdefghijklmnopqrstuvwxyz",
        max_label_length: int = 25,
        dec_num_heads: int = 8,
        dec_mlp_ratio: int = 4,
        dec_depth: int = 1,
        refine_iters: int = 1,
    ) -> None:
        super().__init__()
        if not COMMIT.match(revision):
            raise ValueError(
                f"revision must be a full commit SHA (40 hex characters), got {revision!r}"
            )
        if refine_iters < 0 or not 2 <= context_length <= text_positions:
            raise ValueError("refine_iters must be >= 0 and 2 <= context_length <= text_positions")
        tf = _transformers()
        config = tf.CLIPConfig(
            text_config={
                "vocab_size": vocab_size, "hidden_size": text_width,
                "intermediate_size": text_width * 4, "num_hidden_layers": text_layers,
                "num_attention_heads": text_heads, "max_position_embeddings": text_positions,
                "hidden_act": "quick_gelu", "layer_norm_eps": 1e-5,
            },
            vision_config={
                "hidden_size": vision_width, "intermediate_size": vision_width * 4,
                "num_hidden_layers": vision_layers, "num_attention_heads": vision_heads,
                "image_size": image_size, "patch_size": patch_size,
                "hidden_act": "quick_gelu", "layer_norm_eps": 1e-5,
            },
            projection_dim=embed_dim,
        )  # fmt: skip
        self.clip = tf.CLIPModel(config)
        num_classes = len(characters) + 1
        self.visual_decoder = PARSeqDecoding(
            embed_dim, num_classes, max_label_length, dec_num_heads, dec_mlp_ratio, dec_depth,
            True, refine_iters,
        )  # fmt: skip
        self.cross_decoder = PARSeqDecoding(
            embed_dim, num_classes, max_label_length, dec_num_heads, dec_mlp_ratio, dec_depth,
            True, refine_iters,
        )  # fmt: skip
        self.model_id = model
        self.revision = revision
        self.context_length = context_length
        self.refine_iters = refine_iters
        self.max_label_length = max_label_length
        # the strings of the original tokenizer: "[E]", the characters, "[B]", "[P]"
        self.itos = ["[E]", *characters]
        lower = caption_charset == caption_charset.lower()
        upper = caption_charset == caption_charset.upper()
        self.case = "lower" if lower else "upper" if upper else None
        self.unsupported = re.compile(f"[^{re.escape(caption_charset)}]")
        self._tokenizer: Any = None

    def load(self) -> Any:
        """The CLIP tokenizer, loaded once."""
        if self._tokenizer is None:
            if Path(self.model_id).exists():
                raise ValueError(
                    f"{self.model_id!r} is a local path; the tokenizer is loaded from a "
                    "repository at a pinned commit only"
                )
            self._tokenizer = _transformers().CLIPTokenizer.from_pretrained(
                self.model_id, revision=self.revision
            )
        return self._tokenizer

    def external_size(self) -> dict[str, int]:
        """The external part is a tokenizer: no weights."""
        return {"parameters": 0, "weights_bytes": 0}

    # CLIP features ---------------------------------------------------------------------

    def encode_image(self, images: T) -> T:
        vision = self.clip.vision_model
        hidden = vision(pixel_values=images).last_hidden_state  # after pre_layrnorm, no post
        return self.clip.visual_projection(vision.post_layernorm(hidden))

    def captions(self, logits: T) -> list[str]:
        """`decode_fast` of the original with its charset adapter."""
        out = []
        for row in logits.argmax(-1).tolist():
            text = "".join(self.itos[i] for i in row).partition("[E]")[0]
            if self.case == "lower":
                text = text.lower()
            elif self.case == "upper":
                text = text.upper()
            out.append(self.unsupported.sub("", text))
        return out

    def encode_text(self, captions: list[str], device: torch.device) -> T:
        tokenizer = self.load()
        sot, eot = tokenizer.bos_token_id, tokenizer.eos_token_id
        ids = torch.zeros(len(captions), self.context_length, dtype=torch.long)
        for i, caption in enumerate(captions):
            tokens = [sot, *tokenizer.encode(caption, add_special_tokens=False), eot]
            if len(tokens) > self.context_length:  # clip.tokenize(truncate=True)
                tokens = tokens[: self.context_length]
                tokens[-1] = eot
            ids[i, : len(tokens)] = torch.tensor(tokens)
        hidden = self.clip.text_model(input_ids=ids.to(device)).last_hidden_state
        return self.clip.text_projection(hidden)  # every token, padding included

    def cross_memory(self, logits: T, memory: T) -> T:
        return torch.cat([memory, self.encode_text(self.captions(logits), memory.device)], dim=1)

    # decoding --------------------------------------------------------------------------

    def forward(self, **inputs: Any) -> dict[str, Any]:
        images = inputs["images"]
        vis, crs = self.visual_decoder, self.cross_decoder
        memory = self.encode_image(images)
        bs, device = images.shape[0], images.device
        num_steps = self.max_label_length + 1
        vis_pos = vis.pos_queries[:, :num_steps].expand(bs, -1, -1)
        crs_pos = crs.pos_queries[:, :num_steps].expand(bs, -1, -1)
        content_mask = query_mask = torch.triu(
            torch.full((num_steps, num_steps), float("-inf"), device=device), 1
        )
        tgt_in = torch.full((bs, num_steps), vis.pad_id, dtype=torch.long, device=device)
        tgt_in[:, 0] = vis.bos_id
        steps = []
        for i in range(num_steps):
            j = i + 1
            p_i = vis.head(
                vis.decode(
                    tgt_in[:, :j], memory, content_mask[:j, :j], tgt_query=vis_pos[:, i:j],
                    tgt_query_mask=query_mask[i:j, :j],
                )
            )  # fmt: skip
            steps.append(p_i)
            if j < num_steps:
                tgt_in[:, j] = p_i[:, 0].argmax(-1)
                if (tgt_in == vis.eos_id).any(dim=-1).all():
                    break
        logits = torch.cat(steps, dim=1)
        # the cross-modal decoder, for as many steps as the visual one, without early stop
        crs_steps = logits.shape[1]
        memory_x = self.cross_memory(logits, memory)
        cross = []
        for i in range(crs_steps):
            j = i + 1
            p_i = crs.head(
                crs.decode(
                    tgt_in[:, :j], memory_x, content_mask[:j, :j], tgt_query=crs_pos[:, i:j],
                    tgt_query_mask=query_mask[i:j, :j],
                )
            )  # fmt: skip
            cross.append(p_i)
            if j < crs_steps:
                tgt_in[:, j] = p_i[:, 0].argmax(-1)
        cross_logits = torch.cat(cross, dim=1)
        # an image decoded alone stops at its own end: in a longer batch, the cross tokens after
        # that step are hidden from the first refinement and replaced by the end in the output
        ends = logits.argmax(-1) == vis.eos_id
        alone = torch.where(ends.any(-1), ends.int().argmax(-1) + 1, logits.shape[1])
        if self.refine_iters:
            # the cloze mask; as in the original, content_mask is the same tensor
            query_mask[torch.triu(torch.ones_like(query_mask, dtype=torch.bool), 2)] = 0
            bos = torch.full((bs, 1), vis.bos_id, dtype=torch.long, device=device)
            for i in range(self.refine_iters):
                tgt_in = torch.cat([bos, logits[:, :-1].argmax(-1)], dim=1)
                n = tgt_in.shape[1]  # the decoded steps, then num_steps after a refinement
                content = content_mask[:n, :n]
                logits = vis.head(
                    vis.decode(
                        tgt_in, memory, content, _padding(tgt_in, vis.eos_id),
                        tgt_query=vis_pos, tgt_query_mask=query_mask[:, : tgt_in.shape[1]],
                    )
                )  # fmt: skip
                tgt_in = torch.cat([bos, cross_logits[:, :-1].argmax(-1)], dim=1)
                padding = _padding(tgt_in, crs.eos_id)
                if i == 0:
                    after = torch.arange(n, device=device)[None] >= alone[:, None]
                    padding = padding.masked_fill(after, float("-inf"))
                cross_logits = crs.head(
                    crs.decode(
                        tgt_in, self.cross_memory(logits, memory), content, padding,
                        tgt_query=crs_pos,
                        tgt_query_mask=query_mask[:, : tgt_in.shape[1]],
                    )
                )  # fmt: skip
        after = torch.arange(cross_logits.shape[1], device=device)[None] >= alone[:, None]
        end = torch.full_like(cross_logits[0, 0], float("-inf"))
        end[crs.eos_id] = 0
        return {"logits": torch.where(after[..., None], end, cross_logits)}


def _padding(tgt_in: T, eos_id: int) -> T:
    """The tokens after the first end, as an additive float mask (the form PyTorch turns the
    original's boolean mask into)."""
    pad = (tgt_in == eos_id).cumsum(-1) > 0
    return torch.zeros(pad.shape, device=tgt_in.device).masked_fill(pad, float("-inf"))
