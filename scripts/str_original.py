"""Runners of the original code, for the `reference` stage of `str_models.py`.

A runner is `run(src, checkpoint, images) -> {output: list}`: `src` is the folder of the original
code (`ORIGINAL_SRC`, never stored), `checkpoint` the original weight file, `images` the fidelity
inputs (`(B, 3, H, W)`, values in [0, 255]). It returns the graph outputs that the fidelity set
compares, computed by the original model and decoding. Only the resizing comes from TysirAI
(`str.ImageProcessor@1`), so the check covers the network and the decoding.

Built on: torch, transformers (the slow GPT-2 and BERT tokenizers of the original), the original
code.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import torch

GPT2 = ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e")
BERT = ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594")


def _cumprod_last(p: torch.Tensor) -> float:
    return float(p.cumprod(dim=0)[-1]) if p.numel() else 0.0


def mgp_str(src: Path, checkpoint: Path, images: torch.Tensor) -> dict[str, Any]:
    """MGP-STR-Base: `modules/mgp_str.py` of OCR/MGP-STR, and the fused decoding of its
    `test_final.py` (the answer of the most confident head, strictly above the previous one)."""
    from transformers import BertTokenizer, GPT2Tokenizer

    from tysirai.models.safety import load_checkpoint
    from tysirai.packs.str.nodes.processing import ImageProcessor

    sys.path.insert(0, str(src))
    mgp = importlib.import_module("modules.mgp_str")
    model = mgp.MGPSTR(
        batch_max_length=27, img_size=(32, 128), patch_size=4, embed_dim=768, depth=12,
        num_heads=12, mlp_ratio=4, qkv_bias=True, num_classes=38, in_chans=3,
    )  # fmt: skip
    model.reset_classifier(38)
    state = load_checkpoint(checkpoint)
    model.load_state_dict({k.removeprefix("module.mgp_str."): v for k, v in state.items()})
    model.eval()
    bpe = GPT2Tokenizer.from_pretrained(GPT2[0], revision=GPT2[1])
    wp = BertTokenizer.from_pretrained(BERT[0], revision=BERT[1])
    character = ["[GO]", "[s]", *"0123456789abcdefghijklmnopqrstuvwxyz"]
    pixels = ImageProcessor(image_size=(32, 128), channels_size=3, resize_method="bicubic")(
        images=images
    )["pixels"]
    with torch.inference_mode():
        _, char, bpe_logits, wp_logits = model(pixels, is_eval=True)

    def head(logits: torch.Tensor) -> tuple[list[list[int]], torch.Tensor]:
        return logits.argmax(-1)[:, 1:].tolist(), torch.softmax(logits, 2).amax(2)[:, 1:]

    (ci, cp), (bi, bp), (wi, wpp) = head(char), head(bpe_logits), head(wp_logits)
    labels = []
    for n in range(len(ci)):
        best, answer = 0.0, ""
        c = "".join(character[i] for i in ci[n])
        cut = c.find("[s]")
        candidates = [(c[:cut], cp[n][: cut + 1])]
        b = bpe.decode(bi[n])
        k = bi[n].index(2) if 2 in bi[n] else -1
        candidates.append((b[: b.find("#")], bp[n][: k + 1]))
        w = "".join(wp.decode(wi[n]).split())
        k = wi[n].index(102) if 102 in wi[n] else -1
        candidates.append((w[: w.find("[SEP]")], wpp[n][: k + 1]))
        for text, probs in candidates:
            score = _cumprod_last(probs)
            if score > best:
                best, answer = score, text
        labels.append(answer)
    return {"text:labels": labels}
