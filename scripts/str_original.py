"""Runners of the original code, for the `reference` stage of `str_models.py`.

A runner is `runner(src, checkpoint, device) -> predict`: `src` is the folder of the original
code (`ORIGINAL_SRC`, never stored), `checkpoint` the original weight file, `device` where the
model runs (CPU for the fidelity sets). `predict(images)` takes a batch `(B, 3, H, W)`, or a
list of `(3, H, W)`, with values in [0, 255] (the fidelity inputs, or benchmark images), and
returns the graph outputs that the fidelity set compares, `{output: list}`, computed by the
original model and decoding.
Only the resizing comes from TysirAI (`str.ImageProcessor@1`), so the check covers the network
and the decoding.

The PARSeq code needs timm 0.4.12 (its requirements.txt), first on the path; its training
libraries are replaced by stand-ins (`_training_stubs`).

Built on: torch, transformers (the slow GPT-2 and BERT tokenizers of MGP-STR), timm 0.4.12
(PARSeq), the original code.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

GPT2 = ("openai-community/gpt2", "607a30d783dfa663caf39e06633721c8d4cfcd7e")
BERT = ("google-bert/bert-base-uncased", "86b5e0934494bd15c9632b12f734a8a67f723594")


def _cumprod_last(p: torch.Tensor) -> float:
    return float(p.cumprod(dim=0)[-1]) if p.numel() else 0.0


Predict = Callable[[torch.Tensor | list[torch.Tensor]], dict[str, Any]]


def _pixels(process: Any, images: torch.Tensor | list[torch.Tensor], device: str) -> torch.Tensor:
    """The processed batch; a list of images of different sizes is processed image by image."""
    if isinstance(images, list):
        return torch.cat([process(images=t[None])["pixels"] for t in images]).to(device)
    return process(images=images)["pixels"].to(device)


def mgp_str(src: Path, checkpoint: Path, device: str = "cpu") -> Predict:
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
    model.eval().to(device)
    bpe = GPT2Tokenizer.from_pretrained(GPT2[0], revision=GPT2[1])
    wp = BertTokenizer.from_pretrained(BERT[0], revision=BERT[1])
    character = ["[GO]", "[s]", *"0123456789abcdefghijklmnopqrstuvwxyz"]
    process = ImageProcessor(image_size=(32, 128), channels_size=3, resize_method="bicubic")

    def predict(images: torch.Tensor | list[torch.Tensor]) -> dict[str, Any]:
        with torch.inference_mode():
            pixels = _pixels(process, images, device)
            _, char, bpe_logits, wp_logits = model(pixels, is_eval=True)
        return {"text:labels": _mgp_fuse(character, bpe, wp, char, bpe_logits, wp_logits)}

    return predict


def _mgp_fuse(
    character: list[str], bpe: Any, wp: Any, char: torch.Tensor, bpe_logits: torch.Tensor,
    wp_logits: torch.Tensor,
) -> list[str]:  # fmt: skip
    """The fused answers of `test_final.py` (most confident head, strictly above the last)."""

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
    return labels


def _missing(module: str) -> bool:
    """Neither installed nor already replaced by a stand-in (a second runner in one process)."""
    return module not in sys.modules and importlib.util.find_spec(module) is None


def _training_stubs() -> None:
    """Stand-ins for the training libraries that the PARSeq code imports at module level
    (pytorch_lightning 1.4, nltk): the test-time forward pass uses only `save_hyperparameters`
    and `device` of `LightningModule`, so they replace any installed version (pytorch_lightning
    2 no longer has the names the code imports)."""
    import types

    from torch import nn

    if True:  # one block, so the stand-ins stay together

        class LightningModule(nn.Module):
            def save_hyperparameters(self, *args: Any, **kwargs: Any) -> None:
                pass

            @property
            def device(self) -> torch.device:
                return next(self.parameters()).device

        pl = types.ModuleType("pytorch_lightning")
        pl.LightningModule = LightningModule  # type: ignore[attr-defined]
        pl.__path__ = []  # a package, so its submodules import
        types_ = types.ModuleType("pytorch_lightning.utilities.types")
        types_.EPOCH_OUTPUT = types_.STEP_OUTPUT = Any  # type: ignore[attr-defined]
        saving = types.ModuleType("pytorch_lightning.core.saving")
        saving.ModelIO = object  # type: ignore[attr-defined]  # Lightning checkpoints only
        sys.modules.update(
            {
                "pytorch_lightning": pl,
                "pytorch_lightning.utilities": types.ModuleType("pytorch_lightning.utilities"),
                "pytorch_lightning.utilities.types": types_,
                "pytorch_lightning.core": types.ModuleType("pytorch_lightning.core"),
                "pytorch_lightning.core.saving": saving,
            }
        )
    if _missing("nltk"):
        nltk = types.ModuleType("nltk")
        nltk.edit_distance = None  # type: ignore[attr-defined]  # used for metrics only
        sys.modules["nltk"] = nltk


def _strhub_model(src: Path, checkpoint: Path, model: str, experiment: str | None = None) -> Any:
    """A model of baudm/parseq built as its `hubconf.py` does, with the released weights; needs
    timm 0.4.12 (the version of its requirements.txt)."""
    import yaml

    from tysirai.models.safety import load_checkpoint

    _training_stubs()
    sys.path.insert(0, str(src))
    config = yaml.safe_load((src / "configs" / "main.yaml").read_text())["model"]
    config.update(yaml.safe_load((src / "configs/charset/94_full.yaml").read_text())["model"])
    config.update(yaml.safe_load((src / f"configs/model/{model}.yaml").read_text()))
    if experiment:
        path = src / f"configs/experiment/{experiment}.yaml"
        config.update(yaml.safe_load(path.read_text())["model"])
    module, _, name = config.pop("_target_").rpartition(".")
    system = getattr(importlib.import_module(module), name)(**config)
    system.load_state_dict(load_checkpoint(checkpoint))
    return system.eval()


def parseq(src: Path, checkpoint: Path, device: str = "cpu") -> Predict:
    """PARSeq of baudm/parseq v1.0.0, decoded as its `read.py`: bicubic 32 x 128, normalized
    to [-1, 1], autoregressive decoding with one refinement, `tokenizer.decode` of the softmax."""
    from tysirai.packs.str.nodes.processing import ImageProcessor

    model = _strhub_model(src, checkpoint, "parseq").to(device)
    process = ImageProcessor(
        image_size=(32, 128), channels_size=3, resize_method="bicubic", normalize=[0.5, 0.5]
    )

    def predict(images: torch.Tensor | list[torch.Tensor]) -> dict[str, Any]:
        with torch.inference_mode():
            pixels = _pixels(process, images, device)
            labels, _ = model.tokenizer.decode(model(pixels).softmax(-1))
        return {"text:labels": labels}

    return predict
