"""Graphs, model folders, fidelity sets and cards of the chest X-ray VLMs (#318).

The VLMs are listed in `catalog/configs/cxr/vlms.yaml`. A chest X-ray VLM is a graph of one
node, `vlm.YesNoScore@1`, with one question per finding of `cxr/nih14@v1` (prompt
`cxr_yesno_v1`); its output is `multilabel:probs`. Its weights stay in their own repository.

    python scripts/cxr_vlms.py configs          # catalog/configs/cxr/<name>/config.json
    python scripts/cxr_vlms.py stage --staging DIR --device cuda   # folders, fidelity sets, cards

1. `configs` writes the graph of every VLM.
2. `stage` saves each graph as a model folder `DIR/<name>`, runs it on 8 synthetic grayscale
   images (`scripts/cxr_models.py`) and writes the fidelity set and the card, checked with
   `check_card`. The expected outputs are those of `--device`, which the card notes.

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
CONFIGS = ROOT / "catalog" / "configs" / "cxr"
VLMS_FILE = CONFIGS / "vlms.yaml"
ORG = "tysirai"
VERSION = "v1"
FIDELITY = "fidelity"
TASK = "medical/classification/multilabel"


def load_vlms() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """The defaults and the entry of each VLM."""
    data = yaml.safe_load(VLMS_FILE.read_text(encoding="utf-8"))
    if data.get("schema") != "cxr-vlms/1":
        raise SystemExit(f"{VLMS_FILE}: unknown schema {data.get('schema')!r}")
    return data["defaults"], data["models"]


def graph(defaults: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """The `graph/1` document of one chest X-ray VLM."""
    sys.path.insert(0, str(ROOT / "src"))
    from tysirai.packs.cxr.vlm import yesno_questions

    return {
        "schema": "graph/1",
        "task": TASK,
        "inputs": {"images": "image"},
        "nodes": {
            "score": {
                "type": "vlm.YesNoScore@1",
                "args": {
                    "model": spec["repository"],
                    "revision": spec["revision"],
                    "questions": yesno_questions(),
                    "dtype": spec.get("dtype", defaults["dtype"]),
                    "image_size": defaults["image_size"],
                    "max_batch": spec.get("max_batch", defaults["max_batch"]),
                },
                "inputs": {"images": "images"},
            }
        },
        "outputs": {"multilabel:probs": "score:probs"},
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

    from tysirai.core.model import GraphModel

    defaults, models = load_vlms()
    staging = Path(options.staging)
    images = synthetic_images()
    for name in select(models, options.model):
        spec = models[name]
        config = json.loads((CONFIGS / name / "config.json").read_text(encoding="utf-8"))
        if config != graph(defaults, spec):
            raise SystemExit(f"{name}: config.json is not up to date; run the configs stage")
        with staged(staging / name) as partial:  # replaces the folder only once all is written
            _stage_one(GraphModel(config), partial, name, spec, defaults, images, options)
        print(f"{name}: staged")


def _stage_one(
    model: Any,
    folder: Path,
    name: str,
    spec: dict[str, Any],
    defaults: dict[str, Any],
    images: Any,
    options: argparse.Namespace,
) -> None:
    """The folder of one VLM in `folder`: graph, fidelity set and checked card."""
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set

    device = options.device_name or options.device
    folder = model.save_pretrained(folder)
    model = model.to(options.device).eval()
    make_fidelity_set(model, {"images": images}, folder / FIDELITY)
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
        fidelity={"set": FIDELITY, "tolerances": {"multilabel:probs": {"atol": 1e-2}}},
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
            "the 14 findings of NIH ChestX-ray14; the weights are loaded from that "
            "repository and are not copied here.",
            f"Prompt {defaults['prompt_name']}: each image, resized to "
            f"{defaults['image_size']} x {defaults['image_size']}, is asked 'Does this "
            "chest X-ray show <finding>? Answer with yes or no.' for each finding. The "
            "score of a finding is the probability of yes against no at the first answer "
            f"token (vlm.YesNoScore@1), with {spec.get('dtype', defaults['dtype'])} weights.",
            "The training data of the model is not disclosed, so whether it holds images "
            "of NIH ChestX-ray14 is not known.",
            f"The fidelity outputs were produced on {device} from synthetic images; a VLM "
            "can score differently on another device or library version.",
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
