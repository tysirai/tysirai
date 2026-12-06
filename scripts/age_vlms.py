"""Graphs, model folders, fidelity sets and cards of the age VLMs (issue 115).

The VLMs are listed in `catalog/configs/age/vlms.yaml`; each comes from an entry of
`catalog/configs/str/vlms.yaml` (the same repository and commit as on the STR board). An age VLM
is a graph of three nodes: `vlm.ChatPrompt@1` with the prompt `age_integer_v1`, `vlm.External@1`,
and `age.IntegerParser@1`. Its weights stay in their own repository.

    python scripts/age_vlms.py configs          # catalog/configs/age/<name>/config.json
    python scripts/age_vlms.py stage --staging DIR --device cuda   # folders, fidelity sets, cards

1. `configs` writes the graph of every VLM.
2. `stage` saves each graph as a model folder `DIR/<name>`, runs it on 8 drawn faces (simple
   shapes, no photograph of a person) and writes the fidelity set and the card, checked with
   `check_card`. The expected outputs are those of `--device`, which the card notes.

Built on: tysirai (GraphModel, make_fidelity_set, make_card), torch, pyyaml, Pillow.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "catalog" / "configs" / "age"
VLMS_FILE = CONFIGS / "vlms.yaml"
ORG = "tysirai"
VERSION = "v1"
FIDELITY = "fidelity"
TASK = "face/age/real"


def _str_vlms() -> Any:
    """`scripts/str_vlms.py`, for the STR entries the age VLMs come from."""
    spec = importlib.util.spec_from_file_location("str_vlms", ROOT / "scripts" / "str_vlms.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_vlms() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """The defaults and, per age VLM, its entry: the STR entry, then the age fields."""
    data = yaml.safe_load(VLMS_FILE.read_text(encoding="utf-8"))
    if data.get("schema") != "age-vlms/1":
        raise SystemExit(f"{VLMS_FILE}: unknown schema {data.get('schema')!r}")
    str_defaults, str_models = _str_vlms().load_vlms()
    models = {}
    for name, entry in data["models"].items():
        source = entry.get("from")
        if source not in str_models:
            raise SystemExit(f"{name}: {source!r} is not an STR VLM")
        spec = {"max_batch": str_defaults["max_batch"], "dtype": str_defaults["dtype"]}
        spec |= {k: v for k, v in str_models[source].items() if k not in ("version", "prompt")}
        if spec.get("input_mode") == "image_only":
            raise SystemExit(f"{name}: {source} takes no instruction")
        models[name] = spec | {k: v for k, v in entry.items() if k != "from"}
    return data["defaults"], models


def graph(defaults: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """The `graph/1` document of one age VLM."""
    sys.path.insert(0, str(ROOT / "src"))
    from tysirai.packs.age.vlm import AGE_INTEGER_V1

    generate: dict[str, Any] = {
        "model": spec["repository"],
        "revision": spec["revision"],
        "max_new_tokens": defaults["max_new_tokens"],
        "dtype": spec["dtype"],
        "input_mode": spec.get("input_mode", "chat"),
    }
    if spec.get("stop_strings"):
        generate["stop_strings"] = spec["stop_strings"]
    generate["max_batch"] = spec["max_batch"]
    return {
        "schema": "graph/1",
        "task": TASK,
        "inputs": {"images": "face"},
        "nodes": {
            "prompt": {
                "type": "vlm.ChatPrompt@1",
                "args": {"text": AGE_INTEGER_V1, "name": defaults["prompt_name"]},
                "inputs": {"images": "images"},
            },
            "generate": {
                "type": "vlm.External@1",
                "args": generate,
                "inputs": {"chat": "prompt:chat"},
            },
            "parse": {"type": "age.IntegerParser@1", "inputs": {"text": "generate:text"}},
        },
        "outputs": {"age:years": "parse:years", "text:clean": "parse:clean"},
    }


def select(models: dict[str, Any], names: list[str] | None) -> list[str]:
    unknown = sorted(set(names or []) - set(models))
    if unknown:
        raise SystemExit(f"unknown models: {unknown}")
    return names or list(models)


def cmd_configs(options: argparse.Namespace) -> None:
    defaults, models = load_vlms()
    for name in select(models, options.model):
        folder = CONFIGS / name
        folder.mkdir(parents=True, exist_ok=True)
        text = json.dumps(graph(defaults, models[name]), indent=2) + "\n"
        (folder / "config.json").write_text(text, encoding="utf-8", newline="\n")
        print(f"{name}: config.json")


def drawn_faces() -> torch.Tensor:
    """8 drawn faces of 224 x 224 (an oval, eyes and a mouth on a plain background), as uint8
    RGB: inputs for the fidelity set that hold no photograph of a person."""
    from PIL import Image, ImageDraw
    from torchvision.transforms.functional import pil_to_tensor

    images = []
    for i in range(8):
        image = Image.new("RGB", (224, 224), (40 + 20 * i, 90, 160 - 10 * i))
        draw = ImageDraw.Draw(image)
        skin = (230 - 12 * i, 190 - 10 * i, 160 - 8 * i)
        draw.ellipse((52, 32, 172, 192), fill=skin)
        for x in (84, 124):
            draw.ellipse((x, 90, x + 16, 102), fill=(30, 30, 30))
        draw.arc((88, 130, 136, 160 + 2 * i), 0, 180, fill=(120, 40, 40), width=3)
        if i % 2:
            draw.rectangle((52, 24, 172, 60), fill=(60 + 10 * i, 50, 40))  # hair
        images.append(pil_to_tensor(image))
    return torch.stack(images)


def cmd_stage(options: argparse.Namespace) -> None:
    from tysirai.core.model import GraphModel
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set

    defaults, models = load_vlms()
    staging = Path(options.staging)
    images = drawn_faces()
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
        from safetensors.torch import load_file

        expected = load_file(str(folder / FIDELITY / "expected.safetensors"))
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
            fidelity={"set": FIDELITY, "tolerances": {"age:years": {}}},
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
                "age estimation; the weights are loaded from that repository and are not "
                "copied here.",
                f"Prompt {defaults['prompt_name']}; greedy decoding, at most "
                f"{defaults['max_new_tokens']} new tokens, {spec['dtype']} weights. The age is "
                "the first integer of the answer; an answer without a number is a failure, "
                "counted and not scored.",
                "The input is the aligned face crop of the protocol prefix.",
                f"The fidelity outputs were produced on {options.device_name or options.device} "
                "from drawn faces; a VLM can answer differently on another device or library "
                "version.",
                f"License of the weights: {spec['license']}, as stated by {spec['repository']}.",
            ],
        )
        card.save(folder)
        check_card(folder)
        print(f"{name}: {expected['age:years'].tolist()}")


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
