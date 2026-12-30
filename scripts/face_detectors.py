"""Graphs, model folders, fidelity sets and cards of the four face detectors (issue 156) and of
the face crop made with one of them.

    python scripts/face_detectors.py configs          # catalog/configs/face/<name>/config.json
    python scripts/face_detectors.py stage --staging DIR   # folders, fidelity sets, cards

1. `configs` writes the graph of every detector: one node, the setting of the WIDER FACE
   comparison (a low score threshold, the image at its own size), outputs `DETECTIONS`. The graph
   of a crop (`CROPS`) is a stack: the detector with its own settings, the largest face, the
   alignment by its 5 landmarks.
2. `stage` saves each graph as a model folder `DIR/<name>`, runs it on 4 drawn scenes (1 to 4
   drawn faces each, no photograph of a person) and writes the fidelity set and the card,
   checked with `check_card`. A crop needs the folder of its detector in the same `DIR`.

The ONNX files are not copied into the model folders: each node downloads its file at a pinned
commit and checks its SHA-256.

Built on: tysirai (GraphModel, make_fidelity_set, make_card), torch, Pillow.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "catalog" / "configs" / "face"
FIDELITY = "fidelity"
TASK = "face/detection"
WIDER = "CC-BY-NC-ND-4.0"
TRAINED_ON = [{"dataset": "CUHK-CSE/wider_face", "role": "train"}]  # a Hub id: README metadata
MODELS: dict[str, dict[str, Any]] = {
    "YuNet-FaceDet": {
        "version": "v2",
        "params": ["score_threshold", "nms_threshold", "max_size"],
        "node": "face.YuNetDetector@2",
        "args": {
            "score_threshold": 0.3,
            "nms_threshold": 0.45,
            "max_size": 100000,
            "model": "opencv/opencv_zoo",
            "revision": "eb9f4f2d4b79b58e5513b5d25d5f0243a8357bf4",
        },
        "license": "MIT",
        "paper": (
            "Wu, Peng and Yu, YuNet: A Tiny Millisecond-level Face Detector, Machine "
            "Intelligence Research 20(5), 2023"
        ),
        "code": "https://github.com/ShiqiYu/libfacedetection.train",
        "weights": "https://github.com/opencv/opencv_zoo/tree/eb9f4f2d4b79b58e5513b5d25d5f0243a8357bf4/models/face_detection_yunet",
        "notes": [
            "The ONNX file of opencv_zoo (MIT) at commit eb9f4f2d, downloaded by the node and "
            "checked against its SHA-256; it is not copied here.",
            "The setting of the opencv_zoo evaluation: the image at its own size, score "
            "threshold 0.3, NMS threshold 0.45.",
            "v2: the graph, the weights and the outputs of v1; the score threshold, the NMS "
            "threshold and the largest size are parameters, so a stack can set them.",
        ],
    },
    "RetinaFace-MobileNet0.25-FaceDet": {
        "node": "face.RetinaFace@1",
        "args": {
            "score_threshold": 0.02,
            "model": "tysirai/RetinaFace-MobileNet0.25-ONNX",
            "revision": "4c01b57572d48cecc04cab22b99638469633773c",
        },
        "license": "MIT",
        "paper": (
            "Deng, Guo, Zhou, Yu, Kotsia and Zafeiriou, RetinaFace: Single-stage Dense Face "
            "Localisation in the Wild, arXiv:1905.00641, 2019"
        ),
        "code": "https://github.com/yakhyo/uniface",
        "weights": "https://huggingface.co/tysirai/RetinaFace-MobileNet0.25-ONNX",
        "notes": [
            "The ONNX file of the UniFace release `weights` (MIT), mirrored unchanged at "
            "tysirai/RetinaFace-MobileNet0.25-ONNX, downloaded by the node and checked against "
            "its SHA-256; it is not copied here.",
            "The image at its own size, score threshold 0.02, NMS threshold 0.4, at most 750 "
            "faces.",
        ],
    },
    "CenterFace-FaceDet": {
        "node": "face.CenterFace@1",
        "args": {
            "score_threshold": 0.05,
            "model": "Star-Clouds/CenterFace",
            "revision": "b82ec0c4844e89fd5a0305986aed9bdf33c72585",
        },
        "license": "MIT",
        "paper": (
            "Xu, Yan, Sun, Yang and Luo, CenterFace: Joint Face Detection and Alignment Using "
            "Face as Point, arXiv:1911.03599, 2019"
        ),
        "code": "https://github.com/Star-Clouds/CenterFace",
        "weights": "https://github.com/Star-Clouds/CenterFace/tree/b82ec0c4844e89fd5a0305986aed9bdf33c72585/models/onnx",
        "notes": [
            "The ONNX file of Star-Clouds/CenterFace (MIT) at commit b82ec0c4, downloaded by "
            "the node and checked against its SHA-256; it is not copied here.",
            "The image resized to the next multiple of 32 of its own size, score threshold "
            "0.05, NMS threshold 0.3.",
        ],
    },
    "UltraLight-RFB640-FaceDet": {
        "node": "face.UltraLight@1",
        "args": {
            "score_threshold": 0.1,
            "candidates": 800,
            "top_k": 400,
            "model": "Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB",
            "revision": "dffdddda9794a50607cba8f318507a28c1c27cab",
        },
        "license": "MIT",
        "paper": "Ultra-Light-Fast-Generic-Face-Detector-1MB (no paper)",
        "code": "https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB",
        "weights": "https://github.com/Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB/tree/dffdddda9794a50607cba8f318507a28c1c27cab/models/onnx",
        "notes": [
            "The ONNX file version-RFB-640 of Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB "
            "(MIT) at commit dffdddda, downloaded by the node and checked against its SHA-256; "
            "it is not copied here.",
            "The setting of the repository's WIDER FACE script: the image resized to 640 x 480, "
            "score threshold 0.1, 800 candidates, at most 400 faces.",
            "No landmarks: the landmark outputs are zeros.",
        ],
    },
}
PADDED = (
    "The outputs are padded to the largest number of faces in the batch, sorted by score, with a "
    "`valid` mask; boxes are x, y, w, h in pixels of the input image."
)
CROPS: dict[str, dict[str, Any]] = {
    "YuNet-FaceCrop": {
        "detector": "YuNet-FaceDet",
        "args": {"score_threshold": 0.6, "nms_threshold": 0.3, "max_size": 640},
        "align": {"crop_size": 224, "margin": 0.4},
        "notes": [
            "Three steps: tysirai/YuNet-FaceDet@v2 with score threshold 0.6, NMS threshold 0.3 "
            "and the longer side at most 640 pixels; the largest face; its alignment by 5 "
            "landmarks to a crop of 224 x 224 pixels with a margin of 0.4.",
            "The settings of the prefix graph of the age protocols (yunet-align5-v1.json).",
            "The largest face is not always the person that a label is about.",
            "An image without a face gives a black crop, zeros as landmarks, and `found` False.",
        ],
    }
}
"""One aligned face per image, made with a detector of `MODELS`."""


def graph(spec: dict[str, Any]) -> dict[str, Any]:
    """The `graph/1` document of one detector or crop."""
    if "detector" in spec:
        return _crop_graph(spec)
    outputs = ("boxes", "landmarks", "scores", "valid")
    return {
        "schema": "graph/1",
        "task": TASK,
        "inputs": {"images": "image"},
        "nodes": {
            "detect": {"type": spec["node"], "args": spec["args"], "inputs": {"images": "images"}}
        },
        "outputs": {name: f"detect:{name}" for name in outputs},
        **({"params": {p: f"detect.{p}" for p in spec["params"]}} if "params" in spec else {}),
    }


def _crop_graph(spec: dict[str, Any]) -> dict[str, Any]:
    detector = spec["detector"]
    kept = {name: f"det:{name}" for name in ("boxes", "landmarks", "valid")}
    return {
        "schema": "graph/1",
        "task": "face/alignment",
        "inputs": {"images": "image"},
        "slots": {"detector": f"tysirai/{detector}@{MODELS[detector].get('version', 'v1')}"},
        "nodes": {
            "det": {
                "type": "graph",
                "source": "${detector}",
                "args": spec["args"],
                "inputs": {"images": "images"},
            },
            "keep": {"type": "face.KeepOne@1", "inputs": kept},
            "align": {
                "type": "face.Align5@1",
                "args": spec["align"],
                "inputs": {
                    "images": "images",
                    "landmarks": "keep:landmarks",
                    "found": "keep:found",
                },
            },
        },
        "outputs": {"faces": "align:faces", "found": "keep:found", "landmarks": "keep:landmarks"},
    }


def _draw_face(draw: Any, x: float, y: float, s: float, k: int) -> None:
    """One drawn face of width `s` at `x, y`: hair, neck, an oval, brows, eyes, nose, mouth."""
    skin = (224 - 12 * k, 180 - 12 * k, 150 - 14 * k)
    hair = (50 + 20 * k, 35 + 10 * k, 25)
    draw.ellipse((x - s * 0.08, y - s * 0.12, x + s * 1.08, y + s * 0.7), fill=hair)
    draw.rectangle((x + s * 0.35, y + s * 1.1, x + s * 0.65, y + s * 1.5), fill=skin)
    draw.ellipse((x, y, x + s, y + s * 1.3), fill=skin)
    for ex in (0.22, 0.58):
        bx, by = x + s * ex, y + s * 0.48
        brow = (bx - s * 0.02, by - s * 0.09, bx + s * 0.22, by - s * 0.11)
        draw.line(brow, fill=hair, width=max(2, int(s * 0.04)))
        draw.ellipse((bx, by, bx + s * 0.2, by + s * 0.1), fill=(245, 245, 240))
        draw.ellipse(
            (bx + s * 0.06, by + s * 0.01, bx + s * 0.14, by + s * 0.09), fill=(40, 30, 25)
        )
    nose = [(x + s * 0.5, y + s * 0.62), (x + s * 0.43, y + s * 0.85), (x + s * 0.57, y + s * 0.85)]
    draw.polygon(nose, fill=tuple(c - 25 for c in skin))
    draw.chord((x + s * 0.32, y + s * 0.92, x + s * 0.68, y + s * 1.08), 0, 180, fill=(170, 70, 70))


def drawn_scenes() -> torch.Tensor:
    """4 drawn scenes of 480 x 640 with 1 to 4 faces, blurred (radius 5) so that all four
    detectors find them, as uint8 RGB: fidelity inputs that hold no photograph of a person."""
    from PIL import Image, ImageDraw, ImageFilter
    from torchvision.transforms.functional import pil_to_tensor

    scenes = []
    for i in range(4):
        image = Image.new("RGB", (640, 480), (70 + 30 * i, 110 + 10 * i, 140 - 20 * i))
        draw = ImageDraw.Draw(image)
        size = 260 // (i + 1) if i else 200
        for k in range(i + 1):
            _draw_face(draw, 20 + k * (size + 30), 80, size, k)
        scenes.append(pil_to_tensor(image.filter(ImageFilter.GaussianBlur(5))))
    return torch.stack(scenes)


def select(names: list[str] | None) -> list[str]:
    unknown = sorted(set(names or []) - set(MODELS | CROPS))
    if unknown:
        raise SystemExit(f"unknown models: {unknown}")
    return names or [*MODELS, *CROPS]


def cmd_configs(options: argparse.Namespace) -> None:
    for name in select(options.model):
        folder = CONFIGS / name
        folder.mkdir(parents=True, exist_ok=True)
        text = json.dumps(graph((MODELS | CROPS)[name]), indent=2) + "\n"
        (folder / "config.json").write_text(text, encoding="utf-8", newline="\n")
        print(f"{name}: config.json")


def cmd_stage(options: argparse.Namespace) -> None:
    import tysirai
    import tysirai.packs.face  # (the face nodes)
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set

    staging = Path(options.staging)
    scenes = drawn_scenes()
    for name in select(options.model):
        crop = CROPS.get(name)
        spec = MODELS[name if crop is None else crop["detector"]]
        config = json.loads((CONFIGS / name / "config.json").read_text(encoding="utf-8"))
        if config != graph(crop or spec):
            raise SystemExit(f"{name}: config.json is not up to date; run the configs stage")
        folder = staging / name
        slots = {} if crop is None else {"detector": f"file://{staging / crop['detector']}"}
        model = tysirai.build(config, slots=slots)
        model.save_pretrained(folder)
        make_fidelity_set(model.eval(), {"images": scenes}, folder / FIDELITY)
        card = make_card(
            folder,
            name=f"tysirai/{name}",
            version="v1" if crop is not None else spec.get("version", "v1"),
            licenses={"code": "Apache-2.0", "weights": spec["license"], "training_data": WIDER},
            lineage={
                "paper": spec["paper"],
                "original_code": spec["code"],
                "original_weights": spec["weights"],
                "training_data": TRAINED_ON,
            },
            fidelity={
                "set": FIDELITY,
                "tolerances": {
                    "faces": {"atol": 8},  # of 255; 4 measured between Windows and Linux
                    "found": {},
                    "landmarks": {"atol": 0.05},
                }
                if crop is not None
                else {k: {"atol": 0.05} for k in ("boxes", "landmarks")}
                | {"scores": {"atol": 1e-3}}
                | {"valid": {}},
            },
            notes=[
                *(spec["notes"] if crop is None else [spec["notes"][0], *crop["notes"]]),
                "Trained on WIDER FACE train (CC BY-NC-ND 4.0, per its Hugging Face card).",
                *([PADDED] if crop is None else []),
                f"The fidelity outputs were produced on {options.device_name} from drawn scenes.",
            ],
            external=[
                {
                    "repository": spec["args"]["model"],
                    "revision": spec["args"]["revision"],
                    "license": spec["license"],
                }
            ],
        )
        card.save(folder)
        check_card(folder)
        print(f"{name}: staged")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("configs", "stage"):
        p = sub.add_parser(command)
        p.add_argument(
            "--model", action="append", choices=sorted(MODELS | CROPS), help="only this model"
        )
        if command == "stage":
            p.add_argument("--staging", required=True, help="folder of the model folders")
            p.add_argument("--device-name", default="a CPU", help="device for the card note")
    options = parser.parse_args()
    {"configs": cmd_configs, "stage": cmd_stage}[options.command](options)


if __name__ == "__main__":
    main()
