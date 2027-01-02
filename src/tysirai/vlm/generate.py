"""External generation node: a VLM from its own repository answers chat conversations.

    "generate": {"type": "vlm.External@1",
                 "args": {"model": "Qwen/Qwen2.5-VL-7B-Instruct", "revision": "<commit>",
                          "max_new_tokens": 32, "dtype": "bfloat16"},
                 "inputs": {"chat": "prompt:chat"}}

The weights stay in the repository of the model: the node loads them from the Hub at a pinned
commit, so the graph (repository, commit, settings) identifies them and the weights are not
part of the graph's own state dict. Loading is lazy (first call), on the device the node was
moved to. Decoding is greedy. Only safetensors weights are loaded and no code of the
repository is run (`trust_remote_code=False`). A pre-quantized repository (FP8) loads
quantized, as its own configuration says; `device_map` places a model too large for one GPU
over all visible GPUs.

Built on: transformers (`AutoModelForImageTextToText`, `AutoProcessor`, `generate`).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Chat, Port, Tensor, Text, register_tag

__all__ = ["External", "External2", "External3"]

CUT = register_tag("text.cut")

COMMIT = re.compile(r"^[0-9a-f]{40}$")
"""A full commit SHA: the only revision that fixes the files of a repository."""
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
ENGINES = frozenset({"transformers"})
INPUT_MODES = frozenset({"chat", "prompt", "image_only"})
DEVICE_MAPS = frozenset({"auto", "balanced", "balanced_low_0", "sequential"})
"""Placements of `transformers` (`from_pretrained(device_map=...)`) over the visible devices."""


@register_node("vlm.External@1", roles={"generate": "vlm"})
class External(Node):
    """Greedy generation with a `transformers` image-text-to-text model.

    `model` is a repository id and `revision` a full commit SHA of it. `max_new_tokens` bounds
    the answer; `dtype` is the dtype of the weights (`float32`, `bfloat16`, `float16`);
    `padding_side` is the side the processor pads a batch on (`left` for generation).
    `engine` is `transformers`; serving engines (vLLM, SGLang) come later through the
    `runtime` section.

    `input_mode` says how the conversations reach the model:

    - `chat`: the processor's chat template (general VLMs: Qwen, LLaVA, InternVL);
    - `prompt`: the text of the user message as a plain prompt with the image, no template
      (task tokens such as Florence-2's `<OCR>`);
    - `image_only`: the image alone; the processor builds the prompt (GOT-OCR 2.0).

    `max_batch` is the most conversations generated at once (the batch is split in order);
    none for all at once. It bounds the memory, and since batch composition can change the
    numerics, it is part of the graph like the other settings.

    `device_map` (`auto`, `balanced`, `balanced_low_0`, `sequential`) places the model over
    all visible devices with `transformers`, for a model too large for one GPU; the node's own
    device is then ignored. None (the default) loads it on the node's device.

    A pre-quantized repository (for example FP8, `Qwen/Qwen3-VL-32B-Instruct-FP8`) loads
    quantized as its configuration at the pinned commit says; `dtype` is then the dtype of the
    layers left unquantized.

    `stop_strings` stops generation at a string (GOT-OCR 2.0: `<|im_end|>`); when it is one
    known token, that token becomes the end token (and the padding token if there is none)
    instead, so a batch gives the same answers as single images.
    """

    kind: ClassVar[str] = "external"
    fetches: ClassVar[bool] = True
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
        input_mode: str = "chat",
        stop_strings: str | None = None,
        max_batch: int | None = None,
        device_map: str | None = None,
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
        if input_mode not in INPUT_MODES:
            raise ValueError(f"unknown input_mode {input_mode!r}; known: {sorted(INPUT_MODES)}")
        if max_batch is not None and max_batch < 1:
            raise ValueError("max_batch must be positive")
        if stop_strings is not None and not stop_strings:
            raise ValueError("stop_strings is empty; leave it out instead")
        if device_map is not None and device_map not in DEVICE_MAPS:
            raise ValueError(f"unknown device_map {device_map!r}; known: {sorted(DEVICE_MAPS)}")
        self.model_id = model
        self.revision = revision
        self.engine = engine
        self.max_new_tokens = max_new_tokens
        self.dtype = dtype
        self.padding_side = padding_side
        self.input_mode = input_mode
        self.stop_strings = stop_strings
        self.max_batch = max_batch
        self.device_map = device_map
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
                    use_kernels=False,  # layers from other repositories of the Hub (#1230)
                    **({} if self.device_map is None else {"device_map": self.device_map}),
                )
            tokenizer = getattr(processor, "tokenizer", None)
            if tokenizer is not None:
                tokenizer.padding_side = self.padding_side
            self._loaded = (model.eval(), processor)
        model, processor = self._loaded
        if self.device_map is None and model.device != device:  # a placed model stays put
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

    def _batch(self, processor: Any, chats: list[Any]) -> Any:
        if self.input_mode == "chat":
            return processor.apply_chat_template(
                chats,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                processor_kwargs={"padding": True},
            )
        parts = [_image_and_text(chat) for chat in chats]
        images = [image for image, _ in parts]
        if self.input_mode == "prompt":
            texts = [text for _, text in parts]
            return processor(text=texts, images=images, return_tensors="pt", padding=True)
        return processor(images, return_tensors="pt")

    def _stop(self, model: Any, processor: Any) -> dict[str, Any]:
        """Generation arguments for `stop_strings`."""
        if self.stop_strings is None:
            return {}
        tokenizer = processor.tokenizer
        kwargs: dict[str, Any] = {"tokenizer": tokenizer}
        stop_id = tokenizer.convert_tokens_to_ids(self.stop_strings)
        if isinstance(stop_id, int) and stop_id != tokenizer.unk_token_id:
            # One known token becomes the end token. Without it, a sequence that already
            # stopped would keep generating while the rest of the batch runs.
            kwargs["eos_token_id"] = stop_id
            pad = tokenizer.pad_token_id
            kwargs["pad_token_id"] = pad if pad is not None else stop_id
        configured = getattr(getattr(model, "generation_config", None), "stop_strings", None)
        if "eos_token_id" not in kwargs or configured is not None:
            # The stop-string criteria are only needed when the string is not one token, or to
            # replace stop strings of the repository's generation configuration (None does not
            # clear them). Otherwise they are left out: transformers rebuilds them over the
            # whole vocabulary at every call (GOT-OCR 2.0: 5x slower). The end token stops at
            # that token; a spelling of the string split over other tokens is not caught.
            kwargs["stop_strings"] = self.stop_strings
        return kwargs

    def forward(self, **inputs: Any) -> dict[str, Any]:
        chats = list(inputs["chat"])
        if not chats:
            return self._joined([])
        model, processor = self.load()
        size = self.max_batch or len(chats)
        parts = [
            self._generate(model, processor, chats[start : start + size])
            for start in range(0, len(chats), size)
        ]
        return self._joined(parts)

    def _joined(self, parts: list[tuple[list[str], list[bool]]]) -> dict[str, Any]:
        return {"text": [text for texts, _ in parts for text in texts]}

    def _generate(
        self, model: Any, processor: Any, chats: list[Any]
    ) -> tuple[list[str], list[bool]]:
        """The answers, and whether each one was cut by `max_new_tokens`."""
        batch = self._batch(processor, chats).to(model.device)
        if self.input_mode != "chat":
            batch["pixel_values"] = batch["pixel_values"].to(model.dtype)
        stop = self._stop(model, processor)
        out = model.generate(
            **batch,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            num_beams=1,
            return_dict_in_generate=False,  # a tensor, whatever the repository's configuration
            **stop,
        )
        # A decoder-only model returns the prompt and the answer; an encoder-decoder model
        # returns the answer only.
        seq2seq = getattr(model.config, "is_encoder_decoder", False)
        answers = out[:, 0 if seq2seq else batch["input_ids"].shape[1] :]
        texts = list(processor.batch_decode(answers, skip_special_tokens=True))
        # the first decoder token is given, not generated; it can be the end token (BART)
        return texts, self._cut(model, processor, answers[:, int(seq2seq) :], stop)

    def _cut(
        self, model: Any, processor: Any, new: torch.Tensor, stop: dict[str, Any]
    ) -> list[bool]:
        """Whether each answer of `new` tokens ended without an end token or a stop string. In a
        batch, an answer that ended early holds its end token before the padding."""
        config = getattr(model, "generation_config", None)
        end = stop.get("eos_token_id", getattr(config, "eos_token_id", None))
        ends = torch.as_tensor([] if end is None else end, device=new.device).reshape(-1)
        seen = new
        if getattr(config, "forced_eos_token_id", None) is not None:
            # written at the limit whatever the model gives (Florence-2): not a sign of an end
            seen = new[:, : self.max_new_tokens - 1]
        done: list[bool] = torch.isin(seen, ends).any(1).tolist()
        if (string := stop.get("stop_strings")) is not None:
            whole = processor.batch_decode(new, skip_special_tokens=False)
            done = [d or string in text for d, text in zip(done, whole, strict=True)]
        return [not d for d in done]


@register_node("vlm.External@2", roles={"generate": "vlm"})
class External2(External):
    """`vlm.External@1` with one more output, `cut`: true for an answer that reached
    `max_new_tokens` before its end. The answers are the same."""

    outputs: ClassVar[dict[str, Port]] = {
        "text": Text("B", semantic="text"),
        "cut": Tensor("B", dtype="bool", semantic=CUT),
    }

    def _joined(self, parts: list[tuple[list[str], list[bool]]]) -> dict[str, Any]:
        cut = [c for _, cuts in parts for c in cuts]
        return {**super()._joined(parts), "cut": torch.tensor(cut, dtype=torch.bool)}


@register_node("vlm.External@3", roles={"generate": "vlm"})
class External3(External2):
    """`vlm.External@2` whose files come through the hosts of TysirAI, not through `transformers`.

    `source` has the `host`, the `repository`, the full `commit` and, in `files`, the SHA-256 of
    every file that is read: the weights, the settings, the tokenizer and the chat template. A
    changed file is refused. The source of a local folder has the host `folder` and no repository:
    such a node has its files from `take`, and cannot be loaded again from its graph.

    A processor that pads a batch on the other side than `padding_side` is refused: some have a side
    of their own, and the answer would then start after the padding."""

    library = "transformers"

    def __init__(
        self,
        source: dict[str, Any],
        engine: str = "transformers",
        max_new_tokens: int = 32,
        dtype: str = "float32",
        padding_side: str = "left",
        input_mode: str = "chat",
        stop_strings: str | None = None,
        max_batch: int | None = None,
        device_map: str | None = None,
    ) -> None:
        local = source.get("host") == "folder"
        if not local and source.get("host") != "huggingface":
            raise ValueError(f"source.host must be 'huggingface', not {source.get('host')!r}")
        if missing := {"files", *(() if local else ("repository", "commit"))} - set(source):
            raise ValueError(f"source needs {sorted(missing)}")
        super().__init__(
            model="folder" if local else source["repository"],
            revision="0" * 40 if local else source["commit"],
            engine=engine,
            max_new_tokens=max_new_tokens,
            dtype=dtype,
            padding_side=padding_side,
            input_mode=input_mode,
            stop_strings=stop_strings,
            max_batch=max_batch,
            device_map=device_map,
        )
        self.source = dict(source)

    def load(self) -> tuple[Any, Any]:
        if self._loaded is None:
            if self.source["host"] == "folder":
                raise ValueError(
                    "this model comes from a local folder, which its graph does not name: load the "
                    "folder again with tysirai.load"
                )
            from tysirai.hosts.outside import fetch_source

            self.take(fetch_source(self.source))
        return super().load()

    def take(self, folder: Path) -> None:
        """Read the model from `folder`, which is known to hold the files of `source`."""
        from transformers import AutoModelForImageTextToText, AutoProcessor

        from tysirai.nodes.library import MissingWeightsError

        with torch.inference_mode(False):  # normal tensors, even when called for inference
            processor = AutoProcessor.from_pretrained(
                str(folder), local_files_only=True, trust_remote_code=False
            )
            tokenizer = getattr(processor, "tokenizer", None)
            if tokenizer is not None:
                tokenizer.padding_side = self.padding_side
            read: Any = AutoModelForImageTextToText.from_pretrained(
                str(folder),
                dtype=DTYPES[self.dtype],
                local_files_only=True,
                use_safetensors=True,
                trust_remote_code=False,
                use_kernels=False,
                output_loading_info=True,
                **({} if self.device_map is None else {"device_map": self.device_map}),
            )
        model, about = read
        if lost := sorted([*about["missing_keys"], *(str(k[0]) for k in about["mismatched_keys"])]):
            raise MissingWeightsError(lost)
        if not getattr(model.config, "is_encoder_decoder", False):
            self._check_padding(processor)
        self._loaded = (model.eval(), processor)

    def with_weights(self) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        raise ValueError(
            "a vision-language model is saved without its weights: load it by the name of its "
            "repository, and save it without full=True"
        )

    def _check_padding(self, processor: Any) -> None:
        """Pad a short and a long question, and see on which side the padding is."""
        from PIL import Image

        if self.input_mode == "image_only":  # equal prompts: nothing is padded
            return
        image = Image.new("RGB", (224, 224))
        chats = [
            [{"role": "user", "content": [{"type": "image", "image": image}, text]}]
            for text in ({"type": "text", "text": t} for t in ("a", "a b c d e f g h i j"))
        ]
        mask = self._batch(processor, chats)["attention_mask"][0]
        padded = [side for side, i in (("left", 0), ("right", -1)) if not mask[i]]
        if padded != [self.padding_side]:
            raise ValueError(
                f"{type(processor).__name__} pads a batch on the {' and '.join(padded) or 'no'} "
                f"side, and not on the {self.padding_side}, whatever its tokenizer says: its "
                "answers in a batch would be wrong"
            )


def _image_and_text(chat: list[dict[str, Any]]) -> tuple[Any, str]:
    """The image and the text of the last user message of a conversation."""
    user = [m for m in chat if m.get("role") == "user"]
    if not user:
        raise ValueError("the conversation has no user message")
    image, text = None, ""
    for part in user[-1]["content"]:
        if part.get("type") == "image":
            image = part["image"]
        elif part.get("type") == "text":
            text = part["text"]
    if image is None:
        raise ValueError("the user message has no image")
    return image, text
