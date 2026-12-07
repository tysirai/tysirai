"""Graphs, model folders, fidelity sets and cards of the STR VLMs (issue 81).

The VLMs are listed in `catalog/configs/str/vlms.yaml`. A VLM model of TysirAI is a graph of three
nodes (`vlm.ChatPrompt@1`, `vlm.External@1`, `str.WordParser@1`); its weights stay in their
own repository, pinned to a commit, so the model folder holds no weights of its own.

    python scripts/str_vlms.py configs          # catalog/configs/str/<name>/config.json
    python scripts/str_vlms.py stage --staging DIR --device cuda   # folders, fidelity sets, cards

1. `configs` writes the graph of every VLM from `vlms.yaml`.
2. `stage` saves each graph as a model folder `DIR/<name>` (an empty `model.safetensors`),
   runs the model on the 16 rendered words of `str_models.py` (8 clean, 8 harder, as `uint8`
   RGB images of 48 x 160) and writes the fidelity set, then the card (`model_type: vlm`, the
   repository and commit in `external`) and checks it with `check_card`. The expected outputs
   are those of `--device`: a VLM is too large to make them on CPU, so the card notes the
   device. The folder is then ready to publish.

Built on: tysirai (GraphModel, make_fidelity_set, make_card), torch, pyyaml.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "catalog" / "configs" / "str"
VLMS_FILE = CONFIGS / "vlms.yaml"
ORG = "tysirai"
VERSION = "v1"
FIDELITY = "fidelity"
TASK = "str/recognition"
DTR = "https://github.com/Bekhouche/DeepTextRecognition"


def load_vlms() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    data = yaml.safe_load(VLMS_FILE.read_text(encoding="utf-8"))
    if data.get("schema") != "str-vlms/1":
        raise SystemExit(f"{VLMS_FILE}: unknown schema {data.get('schema')!r}")
    return data["defaults"], data["models"]


def select(models: dict[str, Any], names: list[str] | None) -> list[str]:
    unknown = sorted(set(names or []) - set(models))
    if unknown:
        raise SystemExit(f"unknown models: {unknown}")
    return names or list(models)


def graph(defaults: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """The `graph/1` document of one VLM."""
    prompt = spec.get("prompt", defaults["prompt"])
    mode = spec.get("input_mode", "chat")
    generate: dict[str, Any] = {
        "model": spec["repository"],
        "revision": spec["revision"],
        "max_new_tokens": spec.get("max_new_tokens", defaults["max_new_tokens"]),
        "dtype": spec.get("dtype", defaults["dtype"]),
        "input_mode": mode,
    }
    if spec.get("stop_strings"):
        generate["stop_strings"] = spec["stop_strings"]
    generate["max_batch"] = spec.get("max_batch", defaults["max_batch"])
    if spec.get("device_map"):
        generate["device_map"] = spec["device_map"]
    # image_only: the processor builds the prompt; the text below is not sent to the model.
    text = prompt if prompt else "(the processor builds the prompt)"
    return {
        "schema": "graph/1",
        "task": TASK,
        "inputs": {"images": "image"},
        "nodes": {
            "prompt": {
                "type": "vlm.ChatPrompt@1",
                "args": {"text": text},
                "inputs": {"images": "images"},
            },
            "generate": {
                "type": "vlm.External@1",
                "args": generate,
                "inputs": {"chat": "prompt:chat"},
            },
            "parse": {
                "type": "str.WordParser@1",
                "args": {"mode": spec.get("parser", defaults["parser"])},
                "inputs": {"text": "generate:text"},
            },
        },
        "outputs": {"text:labels": "parse:labels", "text:clean": "parse:clean"},
    }


def cmd_configs(options: argparse.Namespace) -> None:
    defaults, models = load_vlms()
    for name in select(models, options.model):
        folder = CONFIGS / name
        folder.mkdir(parents=True, exist_ok=True)
        text = json.dumps(graph(defaults, models[name]), indent=2) + "\n"
        (folder / "config.json").write_text(text, encoding="utf-8", newline="\n")
        print(f"{name}: config.json")


def _str_models() -> Any:
    """`scripts/str_models.py`, for its word renderer (the same fidelity words)."""
    spec = importlib.util.spec_from_file_location("str_models", ROOT / "scripts" / "str_models.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fidelity_images() -> torch.Tensor:
    """The 16 fidelity words of the STR models, cased (VLMs read case), as uint8 RGB."""
    words = _str_models()
    batch = words.render_words(words.WORDS_CASED * 2, [None] * 8 + list(words.HARD))
    return batch.round().clamp(0, 255).to(torch.uint8)


def cmd_stage(options: argparse.Namespace) -> None:
    from tysirai.core.model import GraphModel
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set

    defaults, models = load_vlms()
    staging = Path(options.staging)
    images = fidelity_images()
    for name in select(models, options.model):
        spec = models[name]
        config = json.loads((CONFIGS / name / "config.json").read_text(encoding="utf-8"))
        if config != graph(defaults, spec):
            raise SystemExit(f"{name}: config.json is not up to date; run the configs stage")
        folder = staging / name
        model = GraphModel(config)
        model.save_pretrained(folder)
        model = model.to(options.device).eval()
        make_fidelity_set(model, {"images": images}, folder / FIDELITY)
        labels = json.loads((folder / FIDELITY / "expected.json").read_text(encoding="utf-8"))
        card = make_card(
            folder,
            name=f"{ORG}/{name}",
            version=spec.get("version", VERSION),
            licenses={
                "code": "Apache-2.0",
                "weights": spec["license"],
                "training_data": "undisclosed",
            },
            lineage={
                "paper": spec["paper"],
                "original_weights": f"https://huggingface.co/{spec['repository']}",
            },
            fidelity={"set": FIDELITY, "tolerances": {"text:labels": {}}},
            model_type="vlm",
            external=[
                {
                    "repository": spec["repository"],
                    "revision": spec["revision"],
                    "license": spec["license"],
                }
            ],
            notes=[
                f"Zero-shot use of {spec['repository']} (commit {spec['revision'][:12]}) for "
                "scene text recognition; the weights are loaded from that repository and are "
                "not copied here.",
                "Settings of the DeepTextRecognition (DTR) study: greedy decoding, at most "
                f"{config['nodes']['generate']['args']['max_new_tokens']} new tokens, "
                f"{config['nodes']['generate']['args']['dtype']} weights, white space and the "
                "characters \"'.,!? removed at both ends of the answer.",
                f"The fidelity outputs were produced on {options.device_name or options.device}; "
                "a VLM can answer differently on another device or library version.",
                f"License of the weights: {spec['license']}, as stated by {spec['repository']}.",
            ],
        )
        card.save(folder)
        check_card(folder)
        print(f"{name}: {labels['text:labels']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("configs", "stage"):
        p = sub.add_parser(command)
        p.add_argument("--model", action="append", help="only this model (repeatable)")
        if command == "stage":
            p.add_argument("--staging", required=True, help="folder of the model folders")
            p.add_argument("--device", default="cuda", help="device of the fidelity outputs")
            p.add_argument("--device-name", help="name of the device for the card note")
    options = parser.parse_args()
    {"configs": cmd_configs, "stage": cmd_stage}[options.command](options)


if __name__ == "__main__":
    main()
