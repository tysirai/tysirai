"""Stage the CheXNet reimplementation of arnoweng/CheXNet (#318) and check it.

    python scripts/cxr_chexnet.py stage CHECKPOINT STAGING_DIR
    python scripts/cxr_chexnet.py check CHECKPOINT FIDELITY_DIR

`CHECKPOINT` is `model.pth.tar` of arnoweng/CheXNet (commit 63c159f9), a DenseNet-121 with a
classifier of 14 outputs and a sigmoid, trained on NIH ChestX-ray14. It is a pickle of torch
before 0.4. Its bytes must have the SHA-256 `SHA256` of the file of that commit, so the staged
weights are the release the card names; they are then read with the shared loader
`tysirai.models.safety.load_checkpoint_bytes`: size bound, scan of its imports, then the
restricted unpickler of torch (`weights_only=True`; for this format before torch 1.6, the same
unpickler as the `pickle_module` of `torch.load`).

1. `stage` writes the model folder `CheXNet-DenseNet121-CXR`: the graph (`cxr.TenCrop@1`,
   `cxr.DenseNet121Crops@1` with three channels and 14 outputs, `cxr.CropMean@1`), a fidelity
   set of 8 synthetic images (the images of `scripts/cxr_models.py`) and the card. The keys of
   the checkpoint lose the `module.densenet121.` prefix of `DataParallel`, the layer names of
   torchvision before 0.4 (`norm.1`) become the current ones (`norm1`, the rule of
   torchvision), and `classifier.0` (the linear layer before the sigmoid) becomes `classifier`.
   The folder is a `rebuild` repository (docs/guides/rebuild.md): `RULES` are these renames as a
   weight map, the weights are not in it, and the script checks that `rebuild` on the
   checkpoint gives the staged weights, which it keeps in `<name>.rebuilt`.
2. `check` runs the test pipeline of `model.py` of arnoweng/CheXNet on the images of the fidelity
   set, written again with the same torchvision calls: the PIL image resized by
   `transforms.Resize(256)`, `transforms.TenCrop(224)`, `ToTensor` and `Normalize` (ImageNet)
   of each crop, the DenseNet-121 with `Sequential(Linear, Sigmoid)`, and the mean over the ten
   crops. It prints the largest difference with the expected outputs of our port.

The outputs are the 14 findings in the order of `CLASS_NAMES` of `model.py`, which is the order
of the protocol `cxr/nih14@v1`.

Built on: torch, torchvision, PIL, safetensors, and the nodes of `tysirai.packs.cxr`.
"""

from __future__ import annotations

import hashlib
import re
import sys
import tempfile
from pathlib import Path

import torch

NAME = "CheXNet-DenseNet121-CXR"
COMMIT = "63c159f973ecaef5c6de85597de60d6729fc87b4"
WEIGHTS = f"https://github.com/arnoweng/CheXNet/raw/{COMMIT}/model.pth.tar"
SHA256 = "3777d98828c693da2178650f91679deb9a1eb0f8a96f0f22f1c531d15df9b21d"
PAPER = (
    "Rajpurkar et al., CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep "
    "learning, arXiv:1711.05225; reimplementation by Weng, Zhuang, Tian and Liu "
    "(arnoweng/CheXNet)"
)
NET = "nodes.net.net."
RULES = [
    {"rename": {
        "match": r"module\.densenet121\.(.*denselayer\d+\.(?:norm|relu|conv))\.([12])\.(.*)",
        "to": NET + r"\1\2.\3",
    }},
    {"rename": {"match": r"module\.densenet121\.classifier\.0\.(.*)",
                "to": NET + r"classifier.\1"}},
    {"rename": {"match": r"module\.densenet121\.(.*)", "to": NET + r"\1"}},
]  # fmt: skip
_OLD = re.compile(
    r"^(.*denselayer\d+\.(?:norm|relu|conv))\.((?:[12])\.(?:weight|bias|running_mean|running_var))$"
)


def checkpoint_state(path: str) -> dict[str, torch.Tensor]:
    """The network of the checkpoint with the key names of `torchvision.models.densenet121`."""
    from tysirai.models.safety import load_checkpoint_bytes, read_limited

    name = Path(path).name
    raw = read_limited(path)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"{name}: SHA-256 {digest}, not that of {WEIGHTS} ({SHA256})")
    state = load_checkpoint_bytes(raw, name, key="state_dict")
    out = {}
    for key, value in state.items():
        key = key.removeprefix("module.densenet121.")
        key = _OLD.sub(r"\1\2", key)
        out[key.replace("classifier.0.", "classifier.")] = value
    return out


def graph() -> dict:
    return {
        "schema": "graph/1",
        "task": "medical/classification/multilabel",
        "inputs": {"images": "image"},
        "nodes": {
            "pre": {"type": "cxr.TenCrop@1", "args": {"size": 256, "crop": 224},
                    "inputs": {"images": "images"}},
            "net": {"type": "cxr.DenseNet121Crops@1",
                    "args": {"in_channels": 3, "num_classes": 14},
                    "inputs": {"crops": "pre:crops"}},
            "head": {"type": "cxr.CropMean@1", "inputs": {"logits": "net:logits"}},
        },
        "outputs": {"multilabel:probs": "head:probs"},
    }  # fmt: skip


def stage(checkpoint: str, staging: str) -> None:
    import json

    # scripts/cxr_models.py, next to this script
    from cxr_models import REBUILD_NOTE, check_rebuild, detach, keep, staged, synthetic_images

    from tysirai.core.model import GraphModel
    from tysirai.models.cards import make_card
    from tysirai.models.fidelity import make_fidelity_set
    from tysirai.models.remap import MAP_NAME
    from tysirai.packs.cxr import NIH14_FINDINGS

    model = GraphModel(graph())
    state = {f"executor.nodes.net.net.{k}": v for k, v in checkpoint_state(checkpoint).items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or missing:
        raise SystemExit(f"missing {missing}, unexpected {unexpected}")
    root = Path(staging)
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=f"{NAME}.run-") as work:
        with staged(root / NAME) as partial:
            folder = model.eval().save_pretrained(partial)
            make_fidelity_set(model, {"images": synthetic_images()}, folder / "fidelity")
            (folder / "fidelity" / "classes.json").write_text(json.dumps(list(NIH14_FINDINGS)))
            detach(folder, RULES, Path(work), key="state_dict")
            source = {"url": WEIGHTS, "sha256": SHA256}
            make_card(
                folder,
                name=f"tysirai/{NAME}",
                version="v1",
                licenses={
                    "code": "Apache-2.0",
                    "weights": "unknown",
                    "training_data": "NIH Clinical Center terms",
                },
                lineage={
                    "paper": PAPER,
                    "original_code": "https://github.com/arnoweng/CheXNet",
                    "original_weights": WEIGHTS,
                    "training_data": [{"dataset": "tysirai/NIH-ChestXray14-Cls"}],
                },
                fidelity={"set": "fidelity", "tolerances": {"multilabel:probs": {"atol": 1e-5}}},
                rebuild={"method": "remap", "sources": [source], "map": MAP_NAME},
                notes=[
                    "Trained on NIH ChestX-ray14 with a random 70/10/20 split of the images "
                    "(ChestX-ray14/labels of arnoweng/CheXNet), not the official split: images "
                    "of the official test split are likely in its training data.",
                    "The test is the ten-crop test of model.py: the probabilities of the ten "
                    "crops of each image are averaged.",
                    "arnoweng/CheXNet has no license; asked in arnoweng/CheXNet#50.",
                    REBUILD_NOTE,
                ],
            ).save(folder)
            # verified before `staged` promotes the folder: a failure keeps the previous one
            check_rebuild(folder, [Path(checkpoint)], Path(work))
        keep(Path(work), root / f"{NAME}.rebuilt")  # after the repository, like it
    print(NAME, root / NAME)


def check(checkpoint: str, fidelity: str) -> None:
    import torchvision
    from PIL import Image
    from safetensors.torch import load_file
    from torch import nn
    from torchvision import transforms

    net = torchvision.models.densenet121(weights=None)
    net.classifier = nn.Sequential(nn.Linear(1024, 14), nn.Sigmoid())
    state = {
        k.replace("classifier.", "classifier.0."): v
        for k, v in checkpoint_state(checkpoint).items()
    }
    net.load_state_dict(state)
    net.eval()
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    transform = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.TenCrop(224),
            transforms.Lambda(lambda crops: torch.stack([transforms.ToTensor()(c) for c in crops])),
            transforms.Lambda(lambda crops: torch.stack([normalize(c) for c in crops])),
        ]
    )
    images = next(iter(load_file(f"{fidelity}/inputs.safetensors").values()))
    expected = load_file(f"{fidelity}/expected.safetensors")["multilabel:probs"]
    with torch.no_grad():
        probs = torch.stack(
            [
                net(transform(Image.fromarray(image.permute(1, 2, 0).numpy()).convert("RGB"))).mean(
                    0
                )
                for image in images
            ]
        )
    diff = (probs.double() - expected.double()).abs().max().item()
    print(f"multilabel:probs: max abs difference {diff:.3g} over {len(images)} images")


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    {"stage": stage, "check": check}[command](*args)
