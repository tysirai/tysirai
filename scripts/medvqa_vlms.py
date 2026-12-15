"""Graphs, model folders, fidelity sets and cards of the medical VQA VLMs.

The VLMs are listed in `catalog/configs/medvqa/vlms.yaml`. A medical VQA VLM is a graph of
three nodes: `vlm.QuestionPrompt@1` (the question, then the instruction `medvqa_short_v1`),
`vlm.External@1` (greedy generation) and `medvqa.AnswerParser@1`; its output is
`text:answers`. Its weights stay in their own repository.

    python scripts/medvqa_vlms.py configs          # catalog/configs/medvqa/<name>/config.json
    python scripts/medvqa_vlms.py stage --staging DIR --device cuda   # folders, sets, cards

1. `configs` writes the graph of every VLM.
2. `stage` saves each graph as a model folder `DIR/<name>`, runs it on 8 synthetic grayscale
   images (`scripts/cxr_models.py`) with 8 fixed questions, and writes the fidelity set and the
   card, checked with `check_card`. The expected answers are those of `--device`, which the
   card notes.

Built on: tysirai (GraphModel, make_fidelity_set, make_card), torch, pyyaml.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "catalog" / "configs" / "medvqa"
VLMS_FILE = CONFIGS / "vlms.yaml"
ORG = "tysirai"
VERSION = "v1"
FIDELITY = "fidelity"
TASK = "medical/vqa"
QUESTIONS = [
    "Is this image normal?",
    "Which organ is shown?",
    "What modality is used to take this image?",
    "Is there a mass in the image?",
    "Where is the brightest region?",
    "Is the image taken in the axial plane?",
    "How many bright regions are there?",
    "Is there a fracture?",
]


def load_vlms() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """The defaults and the entry of each VLM."""
    data = yaml.safe_load(VLMS_FILE.read_text(encoding="utf-8"))
    if data.get("schema") != "medvqa-vlms/1":
        raise SystemExit(f"{VLMS_FILE}: unknown schema {data.get('schema')!r}")
    return data["defaults"], data["models"]


def graph(defaults: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """The `graph/1` document of one medical VQA VLM."""
    sys.path.insert(0, str(ROOT / "src"))
    from tysirai.packs.medvqa import MEDVQA_SHORT_V1

    return {
        "schema": "graph/1",
        "task": TASK,
        "inputs": {"images": "image", "questions": "text"},
        "nodes": {
            "prompt": {
                "type": "vlm.QuestionPrompt@1",
                "args": {"text": MEDVQA_SHORT_V1},
                "inputs": {"images": "images", "questions": "questions"},
            },
            "generate": {
                "type": "vlm.External@1",
                "args": {
                    "model": spec["repository"],
                    "revision": spec["revision"],
                    "max_new_tokens": defaults["max_new_tokens"],
                    "dtype": spec.get("dtype", defaults["dtype"]),
                    "input_mode": "chat",
                    "max_batch": spec.get("max_batch", defaults["max_batch"]),
                },
                "inputs": {"chat": "prompt:chat"},
            },
            "parse": {"type": "medvqa.AnswerParser@1", "inputs": {"text": "generate:text"}},
        },
        "outputs": {"text:answers": "parse:answers", "text:clean": "parse:clean"},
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


def cmd_stage(options: argparse.Namespace) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    from cxr_models import staged, synthetic_images  # scripts/cxr_models.py, next to this script

    import tysirai.packs.medvqa  # noqa: F401  (registers medvqa.AnswerParser@1)
    from tysirai.core.model import GraphModel

    defaults, models = load_vlms()
    staging = Path(options.staging)
    inputs = {"images": synthetic_images(len(QUESTIONS)), "questions": list(QUESTIONS)}
    for name in select(models, options.model):
        spec = models[name]
        config = json.loads((CONFIGS / name / "config.json").read_text(encoding="utf-8"))
        if config != graph(defaults, spec):
            raise SystemExit(f"{name}: config.json is not up to date; run the configs stage")
        with staged(staging / name) as partial:  # replaces the folder only once all is written
            _stage_one(GraphModel(config), partial, name, spec, defaults, inputs, options)
        print(f"{name}: staged")


def _stage_one(
    model: Any,
    folder: Path,
    name: str,
    spec: dict[str, Any],
    defaults: dict[str, Any],
    inputs: dict[str, Any],
    options: argparse.Namespace,
) -> None:
    """The folder of one VLM in `folder`: graph, fidelity set and checked card."""
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set

    device = options.device_name or options.device
    folder = model.save_pretrained(folder)
    model = model.to(options.device).eval()
    make_fidelity_set(model, inputs, folder / FIDELITY)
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
        fidelity={"set": FIDELITY, "tolerances": {"text:answers": {}}},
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
            "medical visual question answering; the weights are loaded from that repository "
            "and are not copied here.",
            f"Prompt {defaults['prompt_name']}: each image is asked its question, followed by "
            "'Answer with one word or a short phrase.'; greedy decoding, at most "
            f"{defaults['max_new_tokens']} new tokens, "
            f"{spec.get('dtype', defaults['dtype'])} weights; the answer is the first "
            "non-empty line (medvqa.AnswerParser@1).",
            "The training data of the model is not disclosed, so whether it holds the "
            "images or questions of VQA-RAD or SLAKE is not known.",
            f"The fidelity answers were produced on {device} from synthetic images; a VLM "
            "can answer differently on another device or library version.",
            f"License of the weights: {spec['license']}, as stated by {spec['repository']}.",
            "A research model, not a medical device: it must not be used for diagnosis.",
        ],
    )
    card.save(folder)
    check_card(folder)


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
