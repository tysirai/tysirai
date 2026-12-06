"""Model folders, fidelity sets and cards of the existing age models (issue 116).

    python scripts/age_models.py stage --staging DIR [--device cuda]

Each model has its graph in `catalog/configs/age/<name>/config.json`. `stage` saves the graph as
a model folder `DIR/<name>`, runs it on the 8 drawn faces of `age_vlms.py` (no photograph of a
person) and writes the fidelity set, then the card, checked with `check_card`.

1. `MiVOLO-v2-Age`: MiVOLO v2 (`age.MiVOLO@1`), weights of `iitolstykh/mivolo_v2` at a pinned
   commit, CC BY-NC 4.0, loaded from that repository and not copied.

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
                "training_data": "undisclosed",
            },
            lineage={
                "paper": spec["paper"],
                "original_code": spec["code"],
                "original_weights": f"https://huggingface.co/{spec['repository']}",
            },
            fidelity={"set": FIDELITY, "tolerances": {"age:years": {"atol": 1e-3}}},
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
        print(f"{name}: {expected['age:years'].tolist()}")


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
