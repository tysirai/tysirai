"""A model of `transformers` or `timm` as a graph, from the folder of its repository (#1158).

`load_outside` reads the settings files of a local folder, recognizes the library and the task, and
builds a `graph/1` model with two nodes: the preparation of the images and the network
(`tysirai.nodes.library`). It asks no host and runs no code of the repository. Before it returns, it
runs the model once on a random image, so a model that does not fit fails here.

Built on: transformers, timm, torch.
"""

from __future__ import annotations

import inspect
import json
import math
import typing
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import torch

from tysirai.core.model import CONFIG_NAME, META_NAME, GraphModel

__all__ = ["TASKS", "OutsideModelError", "is_outside", "load_outside", "plan", "write_draft"]

TASKS = ("classification", "features", "generation")
IMAGES = "preprocessor_config.json"


class OutsideModelError(ValueError):
    """A model of another library that cannot be loaded, with the reason."""


def is_outside(folder: Path) -> bool:
    """Whether a folder holds a model of another library and not one of TysirAI."""
    if (folder / META_NAME).exists() or not (folder / CONFIG_NAME).is_file():
        return False
    settings = _read(folder / CONFIG_NAME)
    return "nodes" not in settings and ("model_type" in settings or "architecture" in settings)


def plan(
    folder: Path, task: str | None = None, weights: Collection[str] = ()
) -> tuple[str, str, dict[str, Any], dict[str, Any]]:
    """The library, the task, the settings and the node that prepares the images, from the settings
    files and the names of the files with the `weights`. A model that is not supported is an error
    here, before its weights are needed."""
    from tysirai.hosts.outside import PICKLE
    from tysirai.nodes.library import check_settings

    settings = _read(folder / CONFIG_NAME)
    if (folder / "adapter_config.json").exists():  # transformers would fetch its base model
        raise OutsideModelError(
            "the folder also has an adapter (LoRA): merge it with peft and save the result"
        )
    library = "timm" if "architecture" in settings else "transformers"
    task = _task(library, settings, task)
    if task == "generation":
        if PICKLE in weights:
            raise OutsideModelError(
                f"its weights are a pickle file ({PICKLE}), which is read for image models only"
            )
        if not _has_template(folder):
            raise OutsideModelError(
                "the repository has no chat template, so its prompt is not known: write a graph "
                "with vlm.External@3 (https://tysirai.com/docs/guides/vlm/)"
            )
        return library, task, settings, {"type": "vlm.QuestionPrompt@1"}
    try:
        check_settings(library, settings)
    except ValueError as exc:
        raise OutsideModelError(str(exc)) from exc
    images = _images(library, settings, folder)
    settings.pop("auto_map", None)  # names code of the repository, which is never read
    return library, task, settings, images


def load_outside(
    folder: Path,
    source: Mapping[str, Any],
    task: str | None = None,
    *,
    inside: bool = False,
    texts: Mapping[str, str] | None = None,
) -> GraphModel:
    """The model in `folder`. `source` is what its network node records about where it comes from;
    with `inside` the weights become weights of the graph. `texts` has the SHA-256 of the settings
    files, which a model that reads texts needs beside its weights."""
    from tysirai.hosts.outside import INDEX
    from tysirai.nodes.library import IMAGE_TEXT

    library, task, settings, images = plan(folder, task, source["files"])
    if task == "generation":
        return _generation(folder, source, settings, images, texts or {})
    if task == "features" and settings.get("model_type") in IMAGE_TEXT:
        read = {k: v for k, v in (texts or {}).items() if k not in (IMAGES, INDEX)}
        source = {**source, "files": {**read, **source["files"]}}
        args = {"library": library, "settings": settings, "source": source}
        return _built("cls.LibraryImageText@1", args, images, folder, inside)
    args = {"library": library, "settings": settings, "source": dict(source)}
    if task == "classification":
        return _built("cls.LibraryClassifier@1", args, images, folder, inside)
    for pool in ("pooler",) if library == "timm" else ("pooler", "token"):
        try:
            given = {**args, "pool": pool}
            return _built("cls.LibraryEncoder@1", given, images, folder, inside)
        except _Pooler:  # the files have no pooled output: the class token is taken
            continue
    raise OutsideModelError(
        "this model gives neither a pooled output nor a class token, so it has no features"
    )


def write_draft(folder: Path, about: Mapping[str, Any]) -> Path:
    """Write the draft card of a saved model: its source, commit and license, and `unknown` for what
    its repository does not say."""
    from tysirai.hosts.integrity import DRAFT_NAME
    from tysirai.models.cards import CARD_NAME, make_card

    repo, license_ = about.get("repository"), about.get("license") or "unknown"
    source = json.loads((folder / CONFIG_NAME).read_text(encoding="utf-8"))["nodes"]["model"]
    light = repo is not None and source["args"].get("weights") != "inside"
    external = {"repository": repo, "revision": about.get("commit"), "license": license_}
    origin = f"{repo} at {about.get('commit')} ({about.get('host')})"
    card = make_card(
        folder,
        name=f"unknown/{str(repo).partition('/')[2] or 'unknown'}",
        version="v1",
        task="unknown",
        licenses={"code": "unknown", "weights": license_, "training_data": "unknown"},
        lineage=None if repo is None else {"original_weights": origin},
        external=[external] if light else None,
    )
    path = folder / DRAFT_NAME
    head = f"# A draft: complete it, then rename it to {CARD_NAME}. A folder with it is refused\n"
    head += "# by `publish`.\n"
    path.write_text(head + card.to_yaml(), encoding="utf-8", newline="\n")
    return path


ANSWER = 128
"""Tokens of an answer at most; the output `cut` marks one that reached them before it
ended."""


def _has_template(folder: Path) -> bool:
    if any((folder / name).is_file() for name in ("chat_template.json", "chat_template.jinja")):
        return True
    return any(
        (folder / name).is_file() and "chat_template" in _read(folder / name)
        for name in ("processor_config.json", "tokenizer_config.json")
    )


def _generation(
    folder: Path,
    source: Mapping[str, Any],
    settings: Mapping[str, Any],
    prompt: dict[str, Any],
    texts: Mapping[str, str],
) -> GraphModel:
    """A vision-language model: one question for each image, answered by greedy decoding."""
    from tysirai.nodes.library import MissingWeightsError
    from tysirai.vlm.generate import DTYPES

    text = settings.get("text_config")
    given = [
        c.get("dtype") or c.get("torch_dtype") for c in (settings, text) if isinstance(c, dict)
    ]
    made = GraphModel(
        {
            "schema": "graph/1",
            "inputs": {"images": "image", "questions": "text"},
            "nodes": {
                "prompt": {"inputs": {"images": "images", "questions": "questions"}, **prompt},
                "model": {
                    "type": "vlm.External@3",
                    "args": {
                        "source": {**source, "files": {**texts, **source["files"]}},
                        "dtype": next((d for d in given if d in DTYPES), "float32"),
                        "max_new_tokens": ANSWER,
                    },
                    "inputs": {"chat": "prompt:chat"},
                },
            },
            "outputs": {"text": "model:text", "cut": "model:cut"},
        }
    )
    node: Any = made.executor.node("model")
    try:
        node.take(folder)
    except (MissingWeightsError, ValueError) as exc:
        raise OutsideModelError(str(exc)) from exc
    return made.eval()


class _Pooler(Exception):
    """The network has no pooled output of its own."""


def _built(
    kind: str, args: dict[str, Any], images: dict[str, Any], folder: Path, inside: bool
) -> GraphModel:
    from tysirai.models.safety import UnsafeCheckpointError
    from tysirai.nodes.library import LibraryEncoder, MissingWeightsError

    inputs, reads = {"images": "image"}, {"pixels": "prepare:pixels"}
    outputs = {"features": "model:features"}
    if kind == "cls.LibraryImageText@1":
        inputs["texts"], reads["texts"] = "text", "texts"
        outputs = {"images": "model:images", "texts": "model:texts"}
    elif kind != "cls.LibraryEncoder@1":
        outputs = {f"cls:{name}": f"model:{name}" for name in ("logits", "probs", "label")}
    made = GraphModel(
        {
            "schema": "graph/1",
            "inputs": inputs,
            "nodes": {
                "prepare": {"inputs": {"images": "images"}, **images},
                "model": {
                    "type": kind,
                    "args": {**args, "weights": "inside" if inside else "source"},
                    "inputs": reads,
                },
            },
            "outputs": outputs,
        }
    )
    node: Any = made.executor.node("model")
    try:
        node.take(folder)
    except MissingWeightsError as exc:
        if isinstance(node, LibraryEncoder) and all("pooler" in name for name in exc.names):
            raise _Pooler from exc
        raise OutsideModelError(str(exc)) from exc
    except UnsafeCheckpointError as exc:
        raise OutsideModelError(str(exc)) from exc
    made.eval()
    if isinstance(node, LibraryEncoder) and not node.has_pool():
        raise _Pooler
    with torch.inference_mode():  # one image that is not square, as most are
        image = torch.randint(0, 256, (1, 3, 120, 160), dtype=torch.uint8)
        made(images=image, **({"texts": ["a", "a b"]} if "texts" in inputs else {}))
    return made


def _read(path: Path) -> dict[str, Any]:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise OutsideModelError(f"{path.name} cannot be read: {exc}") from None
    if not isinstance(found, dict):
        raise OutsideModelError(f"{path.name} does not hold settings")
    return found


def _task(library: str, settings: Mapping[str, Any], wanted: str | None) -> str:
    """The task of the model: the one that the user names, if the model has it, else the one that
    its settings say."""
    if wanted is not None and wanted not in TASKS:
        raise ValueError(f"task must be one of {list(TASKS)}, not {wanted!r}")
    fits = _tasks(library, settings)
    if wanted is None:
        return fits[0]
    if wanted not in fits:
        raise OutsideModelError(f"task {wanted!r} does not fit this model; it has {fits}")
    return wanted


def _tasks(library: str, settings: Mapping[str, Any]) -> list[str]:
    """What the model can do, the task that its settings name first."""
    if library == "timm":
        import timm

        name = settings.get("architecture")
        if not isinstance(name, str) or not timm.is_model(name):
            raise OutsideModelError(f"the installed timm {timm.__version__} does not know {name!r}")
        return ["classification", "features"] if settings.get("num_classes") else ["features"]
    import transformers
    from transformers import (
        CONFIG_MAPPING,
        MODEL_FOR_IMAGE_CLASSIFICATION_MAPPING,
        MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING,
        MODEL_MAPPING,
    )

    from tysirai.nodes.library import IMAGE_TEXT

    kind = str(settings.get("model_type"))
    if kind not in CONFIG_MAPPING:
        own = " It needs the code of its repository, which is never run." * ("auto_map" in settings)
        raise OutsideModelError(
            f"the installed transformers {transformers.__version__} does not know the model type "
            f"{kind!r}.{own}"
        )
    config = CONFIG_MAPPING[kind]
    named = [str(a) for a in settings.get("architectures") or ()]
    if kind in IMAGE_TEXT and not any("ForImageClassification" in name for name in named):
        return ["features"]
    if config in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING:
        return ["generation"]
    fits = ["features"] if config in MODEL_MAPPING and _encodes(MODEL_MAPPING[config]) else []
    if config in MODEL_FOR_IMAGE_CLASSIFICATION_MAPPING and any(
        "ForImageClassification" in name for name in named
    ):
        fits.insert(0, "classification")
    if not fits:
        raise OutsideModelError(
            f"models of the type {kind!r} are not supported: this one gives neither classes nor "
            "one vector of features for an image"
        )
    return fits


def _encodes(made: Any) -> bool:
    """Whether the class `made` of `transformers` gives one vector for an image alone: its pooled
    output, or its class token. Read from the class, so that no weights are needed."""
    net = made[0] if isinstance(made, (list, tuple)) else made
    given = list(inspect.signature(net.forward).parameters.values())[1:]  # without self
    needed = {p.name for p in given if p.default is p.empty and p.kind is p.POSITIONAL_OR_KEYWORD}
    if net.main_input_name != "pixel_values" or needed - {"pixel_values"}:
        return False
    if "add_pooling_layer" in inspect.signature(net.__init__).parameters:
        return True
    found = typing.get_type_hints(net.forward).get("return")
    kinds = typing.get_args(found) or (found,)
    # without a type of the output, only the weights can tell
    return found is None or any(
        "pooler_output" in getattr(kind, "__dataclass_fields__", ()) for kind in kinds
    )


def _images(library: str, settings: Mapping[str, Any], folder: Path) -> dict[str, Any]:
    """The node that prepares the images, as the repository says."""
    if library == "timm":
        return _timm_images(settings)
    from tysirai.nodes.library import image_processor, plain_settings, processor_backend

    if not (folder / IMAGES).is_file():
        raise OutsideModelError(
            f"the repository has no {IMAGES}, so the preparation of the images is not known, or "
            "it is not a model for images"
        )
    given = _read(folder / IMAGES)
    try:
        processor = image_processor(given, "torchvision", str(settings["model_type"]))
    except (ImportError, OSError, ValueError, KeyError) as exc:
        raise OutsideModelError(f"{IMAGES} cannot be used: {str(exc).splitlines()[0]}") from exc
    return {
        "type": "cls.LibraryImages@1",
        "args": {
            "library": library,
            "settings": plain_settings(processor.to_dict()),
            "backend": processor_backend(processor),
        },
    }


def _timm_images(settings: Mapping[str, Any]) -> dict[str, Any]:
    """`cls.ImagePreprocess@1` where it does the same as the transforms of timm (a centered square
    crop), else the transforms of timm."""
    from timm.data import resolve_data_config

    from tysirai.nodes.library import plain_settings

    found = plain_settings(
        resolve_data_config({}, pretrained_cfg=dict(settings.get("pretrained_cfg") or {}))
    )
    _, height, width = found["input_size"]
    resize = math.floor(height / found["crop_pct"])  # as timm computes it
    if (
        height == width
        and found["crop_mode"] == "center"
        and found["interpolation"] in ("bilinear", "bicubic")
        and resize >= height
        and len(found["mean"]) == 3
    ):
        return {
            "type": "cls.ImagePreprocess@1",
            "args": {
                "resize": resize, "crop": height, "mean": found["mean"], "std": found["std"],
                "interpolation": found["interpolation"],
            },
        }  # fmt: skip
    return {
        "type": "cls.LibraryImages@1",
        "args": {"library": "timm", "settings": found, "backend": "pil"},
    }
