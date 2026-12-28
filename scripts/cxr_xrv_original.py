"""Run the original TorchXRayVision: export its weights, and check our port on a fidelity set.

    python scripts/cxr_xrv_original.py export WEIGHTS_DIR OUT_DIR
    python scripts/cxr_xrv_original.py check WEIGHTS_DIR FIDELITY_DIR WEIGHTS_NAME

The script runs in its own environment with `torchxrayvision` (1.5.7) and `safetensors`, not
with TysirAI. `WEIGHTS_DIR` holds the weight files of the release v1 of TorchXRayVision, read
through the library (`cache_dir`), so nothing is downloaded again.

1. `export` writes, per weights (the DenseNet-121 weights of `NAMES` and the ResNet-50 at 512
   px), `<name>.safetensors` (the state dict of the network without its `op_threshs` buffer;
   for the ResNet, without the `model.` prefix of its wrapper) and `<name>.json` (the output
   labels and the calibration thresholds), as the library loads them.
2. `check` runs the README pipeline of TorchXRayVision on the images of a fidelity set
   (`inputs.safetensors`, uint8 `(B, 3, H, W)`), resized to the native resolution of the model
   (224, or 512 for the ResNet, as `scripts/model_calibrate.py`), with the calibration on, as
   `model(img)` does by default, and prints the largest difference with the expected outputs
   of our port. It exits with 1 when it is above `ATOL`. `.github/workflows/original.yml` runs
   it each week with the latest torchxrayvision.

Built on: torchxrayvision, torch, safetensors.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torchxrayvision as xrv
from safetensors.torch import load_file, save_file
from torchvision.transforms import Compose

NAMES = ("all", "nih", "pc", "chex", "rsna", "mimic_nb", "mimic_ch", "resnet50-res512-all")

ATOL = 1e-5
"""Largest difference of a probability: the tolerance of the cards."""


def _model(weights: str, folder: str) -> torch.nn.Module:
    if weights.startswith("resnet"):
        return xrv.models.ResNet(weights=weights, cache_dir=folder).eval()
    return xrv.models.DenseNet(weights=f"densenet121-res224-{weights}", cache_dir=folder).eval()


def _size(weights: str) -> int:
    return 512 if weights.startswith("resnet") else 224


def export(folder: str, out: str) -> None:
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        model = _model(name, folder)
        state = {
            k.removeprefix("model.") if name.startswith("resnet") else k: v.contiguous()
            for k, v in model.state_dict().items()
            if k != "op_threshs"
        }
        save_file(state, str(target / f"{name}.safetensors"))
        thresholds = [None if t != t else float(t) for t in model.op_threshs.tolist()]
        info = {"labels": list(model.pathologies), "thresholds": thresholds,
                "file": Path(model.weights_filename_local).name}  # fmt: skip
        (target / f"{name}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        print(name, len(state), "tensors")


def check(folder: str, fidelity: str, weights: str) -> None:
    images = next(iter(load_file(f"{fidelity}/inputs.safetensors").values()))
    expected = load_file(f"{fidelity}/expected.safetensors")
    model = _model(weights, folder)
    resize = xrv.datasets.XRayResizer(_size(weights))
    transform = Compose([xrv.datasets.XRayCenterCrop(), resize])
    batch = []
    for image in images.numpy():
        x = xrv.datasets.normalize(image.transpose(1, 2, 0), 255)
        x = x.mean(2)[None, ...]  # as the README: the mean of the colour channels
        batch.append(torch.from_numpy(transform(x)))
    with torch.no_grad():
        probs = model(torch.stack(batch)).double()
    labels = list(model.pathologies)
    names = json.loads(Path(fidelity, "classes.json").read_text(encoding="utf-8"))
    original = probs[:, [labels.index(n) for n in names]]
    diff = (original - expected["multilabel:probs"].double()).abs().max().item()
    print(f"multilabel:probs: max abs difference {diff:.3g} over {len(images)} images")
    if not diff <= ATOL:  # NaN fails too
        raise SystemExit(f"the port differs from the original by more than {ATOL}")


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    {"export": export, "check": check}[command](*args)
