"""Model folders, fidelity sets and cards of the existing age models (issue 116).

    python scripts/age_models.py stage --staging DIR [--device cuda]

Each model has its graph in `catalog/configs/age/<name>/config.json`. `stage` saves the graph as
a model folder `DIR/<name>`, runs it on the 8 drawn faces of `age_vlms.py` (no photograph of a
person) and writes the fidelity set, then the card, checked with `check_card`.

1. `MiVOLO-v2-Age`: MiVOLO v2 (`age.MiVOLO@1`), weights of `iitolstykh/mivolo_v2` at a pinned
   commit, CC BY-NC 4.0, loaded from that repository and not copied.
2. `FairFace-ViT-Groups-Age`: the 9 FairFace age groups (`age.ImageClassifier@1`), the ViT-B/16
   of `dima806/fairface_age_image_detection` at a pinned commit, Apache-2.0, loaded from that
   repository and not copied.

Built on: tysirai (GraphModel, make_fidelity_set, make_card), torch.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "catalog" / "configs" / "age"
FIDELITY = "fidelity"
MODELS: dict[str, dict[str, Any]] = {
    "MiVOLO-v2-Age": {
        "version": "v1",
        "repository": "iitolstykh/mivolo_v2",
        "license": "CC-BY-NC-4.0",
        "output": "age:years",
        "atol": 1e-3,
        "training_data": "undisclosed",
        "paper": (
            "Kuprashevich and Tolstykh, MiVOLO: Multi-input Transformer for Age and Gender "
            "Estimation, arXiv:2307.04616, 2023; Kuprashevich, Alekseenko and Tolstykh, Beyond "
            "Specialization: Assessing the Capabilities of MLLMs in Age and Gender Estimation, "
            "arXiv:2403.02302, 2024"
        ),
        "code": "https://github.com/WildChlamydia/MiVOLO",
        "notes": [
            "The network is ported from WildChlamydia/MiVOLO (Apache-2.0, commit 37475e3f) on "
            "the VOLO of timm; the weights of iitolstykh/mivolo_v2 are loaded from that "
            "repository at the pinned commit and are not copied here.",
            "The weights are under CC BY-NC 4.0: non-commercial use only.",
            "MiVOLO reads a face crop and a person crop. Here it gets the aligned face crop of "
            "the protocol prefix (YuNet and 5-point alignment), not the crops of its own YOLO "
            "detector, and the person crop is the zero image of the original preprocessing "
            "for a missing crop.",
            "Only the age output is used; the gender output of the network is not.",
        ],
    },
    "FairFace-ViT-Groups-Age": {
        "version": "v1",
        "repository": "dima806/fairface_age_image_detection",
        "license": "Apache-2.0",
        "output": "age:group",
        "atol": 0.0,
        "training_data": "CC-BY-4.0",
        "trained_on": [
            {"dataset": "ImageNet-21k", "role": "pretrain"},
            {"dataset": "FairFace", "role": "finetune"},
        ],
        "paper": (
            "Karkkainen and Joo, FairFace: Face Attribute Dataset for Balanced Race, Gender, and "
            "Age, WACV 2021, arXiv:1908.04913 (the training data)"
        ),
        "code": "https://www.kaggle.com/code/dima806/age-group-image-classification-vit",
        "notes": [
            "A ViT-B/16 (google/vit-base-patch16-224-in21k) fine-tuned on FairFace "
            "(nateraw/fairface, CC BY 4.0) by its author; the weights of "
            "dima806/fairface_age_image_detection (Apache-2.0) are loaded from that repository at "
            "the pinned commit and are not copied here.",
            "The output is the index of one of the 9 FairFace age groups: 0-2, 3-9, 10-19, 20-29, "
            "30-39, 40-49, 50-59, 60-69, 70 and more (numbered 0 to 8). It is scored by the "
            "protocols age/<dataset>-groups, which put the exact age of each label in its group.",
            "The input is the aligned face crop of the protocol prefix, preprocessed by the image "
            "processor of the repository (resize to 224 x 224, scaled to [-1, 1]).",
            "The README of the repository reports an accuracy of 58.92% on 10,000 FairFace "
            "images; it does not say which images, so that value is not compared here.",
            'It needs transformers, which the vlm extra installs: pip install "tysirai[vision,'
            'face,vlm]" for the face and age stack.',
        ],
    },
}


def _drawn_faces() -> Any:
    spec = importlib.util.spec_from_file_location("age_vlms", ROOT / "scripts" / "age_vlms.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.drawn_faces()


def cmd_stage(options: argparse.Namespace) -> None:
    import tysirai.packs.age  # noqa: F401  (the age nodes)
    from tysirai.core.model import GraphModel
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set

    staging = Path(options.staging)
    faces = _drawn_faces()
    names = options.model or list(MODELS)
    for name in names:
        spec = MODELS[name]
        config = json.loads((CONFIGS / name / "config.json").read_text(encoding="utf-8"))
        node = next(iter(config["nodes"].values()))["args"]
        folder = staging / name
        model = GraphModel(config)
        model.save_pretrained(folder)
        model = model.to(options.device).eval()
        make_fidelity_set(model, {"images": faces}, folder / FIDELITY)
        from safetensors.torch import load_file

        expected = load_file(str(folder / FIDELITY / "expected.safetensors"))
        card = make_card(
            folder,
            name=f"tysirai/{name}",
            version=spec["version"],
            licenses={
                "code": "Apache-2.0",
                "weights": spec["license"],
                "training_data": spec["training_data"],
            },
            lineage={
                "paper": spec["paper"],
                "original_code": spec["code"],
                "original_weights": f"https://huggingface.co/{spec['repository']}",
                "training_data": spec.get("trained_on", "undisclosed"),
            },
            fidelity={"set": FIDELITY, "tolerances": {spec["output"]: {"atol": spec["atol"]}}},
            external=[
                {
                    "repository": node["model"],
                    "revision": node["revision"],
                    "license": spec["license"],
                }
            ],
            notes=[
                *spec["notes"],
                f"The fidelity outputs were produced on {options.device_name or options.device} "
                "from drawn faces.",
            ],
        )
        card.save(folder)
        check_card(folder)
        print(f"{name}: {expected[spec['output']].tolist()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("stage")
    p.add_argument("--model", action="append", choices=sorted(MODELS), help="only this model")
    p.add_argument("--staging", required=True, help="folder of the model folders")
    p.add_argument("--device", default="cpu", help="device of the fidelity outputs")
    p.add_argument("--device-name", help="name of the device for the card note")
    options = parser.parse_args()
    {"stage": cmd_stage}[options.command](options)


if __name__ == "__main__":
    main()
