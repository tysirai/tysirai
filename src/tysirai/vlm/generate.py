"""External generation node: a VLM from its own repository answers chat conversations.

    "generate": {"type": "vlm.External@1",
                 "args": {"model": "Qwen/Qwen2.5-VL-7B-Instruct", "revision": "<commit>",
                          "max_new_tokens": 32, "dtype": "bfloat16"},
                 "inputs": {"chat": "prompt:chat"}}

The weights stay in the repository of the model: the node loads them from the Hub at a pinned
commit, so the graph (repository, commit, settings) identifies them and the weights are not
part of the graph's own state dict. Loading is lazy (first call), on the device the node was
moved to. Decoding is greedy. Only safetensors weights are loaded and no code of the
repository is run (`trust_remote_code=False`).

Built on: transformers (`AutoModelForImageTextToText`, `AutoProcessor`, `generate`).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Chat, Port, Text

__all__ = ["External"]

COMMIT = re.compile(r"^[0-9a-f]{40}$")
"""A full commit SHA: the only revision that fixes the files of a repository."""
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
ENGINES = frozenset({"transformers"})


@register_node("vlm.External@1")
class External(Node):
    """Greedy generation with a `transformers` image-text-to-text model.

    `model` is a repository id and `revision` a full commit SHA of it. `max_new_tokens` bounds
    the answer; `dtype` is the dtype of the weights (`float32`, `bfloat16`, `float16`);
    `padding_side` is the side the processor pads a batch on (`left` for generation).
    `engine` is `transformers`; serving engines (vLLM, SGLang) come later through the
    `runtime` section (TYSIR.md 7.6).
    """

    kind: ClassVar[str] = "external"
    inputs: ClassVar[dict[str, Port]] = {"chat": Chat("B", semantic="chat")}
    outputs: ClassVar[dict[str, Port]] = {"text": Text("B", semantic="text")}

    def __init__(
        self,
        model: str,
        revision: str,
        engine: str = "transformers",
        max_new_tokens: int = 32,
        dtype: str = "float32",
        padding_side: str = "left",
    ) -> None:
        super().__init__()
        if not COMMIT.match(revision):
            raise ValueError(
                f"revision must be a full commit SHA (40 hex characters), got {revision!r}"
            )
        if engine not in ENGINES:
            raise ValueError(f"unknown engine {engine!r}; known: {sorted(ENGINES)}")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if dtype not in DTYPES:
            raise ValueError(f"unknown dtype {dtype!r}; known: {sorted(DTYPES)}")
        if padding_side not in ("left", "right"):
            raise ValueError("padding_side must be 'left' or 'right'")
        self.model_id = model
        self.revision = revision
        self.engine = engine
        self.max_new_tokens = max_new_tokens
        self.dtype = dtype
        self.padding_side = padding_side
        # Follows `.to(device)` of the graph and is not saved: it tells the lazy loader where
        # the model goes.
        self.register_buffer("anchor", torch.empty(0), persistent=False)
        self._loaded: tuple[Any, Any] | None = None  # (model, processor), kept out of modules

    def load(self) -> tuple[Any, Any]:
        """The model and the processor, loaded once and kept on the node's device."""
        device = self.anchor.device
        if self._loaded is None:
            if Path(self.model_id).exists():
                # transformers reads a local folder before the Hub, and ignores `revision` then
                raise ValueError(
                    f"{self.model_id!r} is a local path; vlm.External loads a repository at a "
                    "pinned commit only, so that the graph identifies the weights"
                )
            from transformers import AutoModelForImageTextToText, AutoProcessor

            with torch.inference_mode(False):  # normal tensors, even when called for inference
                processor = AutoProcessor.from_pretrained(
                    self.model_id, revision=self.revision, trust_remote_code=False
                )
                model = AutoModelForImageTextToText.from_pretrained(
                    self.model_id,
                    revision=self.revision,
                    dtype=DTYPES[self.dtype],
                    use_safetensors=True,
                    trust_remote_code=False,
                )
            tokenizer = getattr(processor, "tokenizer", None)
            if tokenizer is not None:
                tokenizer.padding_side = self.padding_side
            self._loaded = (model.eval(), processor)
        model, processor = self._loaded
        if model.device != device:
            model.to(device)
        return model, processor

    def external_size(self) -> dict[str, int]:
        """Parameters and bytes of the weights of the loaded model, for complexity reports."""
        model, _ = self.load()
        tensors = {id(t): t for t in [*model.parameters(), *model.buffers()]}
        return {
            "parameters": sum(p.numel() for p in model.parameters()),
            "weights_bytes": sum(t.numel() * t.element_size() for t in tensors.values()),
        }

    def forward(self, **inputs: Any) -> dict[str, Any]:
        chats = list(inputs["chat"])
        if not chats:
            return {"text": []}
        model, processor = self.load()
        batch = processor.apply_chat_template(
            chats,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs={"padding": True},
        ).to(model.device)
        out = model.generate(
            **batch,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            num_beams=1,
            return_dict_in_generate=False,  # a tensor, whatever the repository's configuration
        )
        # A decoder-only model returns the prompt and the answer; an encoder-decoder model
        # returns the answer only.
        start = (
            0 if getattr(model.config, "is_encoder_decoder", False) else batch["input_ids"].shape[1]
        )
        answers = out[:, start:]
        return {"text": processor.batch_decode(answers, skip_special_tokens=True)}
