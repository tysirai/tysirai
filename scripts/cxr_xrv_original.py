"""Run the original TorchXRayVision: export its weights, and check our port on a fidelity set.

    python scripts/cxr_xrv_original.py export WEIGHTS_DIR OUT_DIR
    python scripts/cxr_xrv_original.py check WEIGHTS_DIR FIDELITY_DIR WEIGHTS_NAME

The script runs in its own environment with `torchxrayvision` (1.5.7) and `safetensors`, not
with TysirAI. `WEIGHTS_DIR` holds the weight files of the release v1 of TorchXRayVision, read
through the library (`cache_dir`), so nothing is downloaded again.

1. `export` writes, per DenseNet-121 weights, `<name>.safetensors` (the state dict of the
   network without its `op_threshs` buffer) and `<name>.json` (the output labels and the
   calibration thresholds), as the library loads them.
2. `check` runs the README pipeline of TorchXRayVision on the images of a fidelity set
   (`inputs.safetensors`, uint8 `(B, 3, H, W)`), with the calibration on, as `model(img)` does
   by default, and prints the largest difference with the expected outputs of our port.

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

NAMES = ("all", "nih", "pc", "chex", "rsna", "mimic_nb", "mimic_ch")


def _model(weights: str, folder: str) -> xrv.models.DenseNet:
    return xrv.models.DenseNet(weights=f"densenet121-res224-{weights}", cache_dir=folder).eval()


def export(folder: str, out: str) -> None:
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    for name in NAMES:
        model = _model(name, folder)
        state = {k: v.contiguous() for k, v in model.state_dict().items() if k != "op_threshs"}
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
    transform = Compose([xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224)])
    batch = []
    for image in images.numpy():
        x = xrv.datasets.normalize(image.transpose(1, 2, 0), 255)
        x = x.mean(2)[None, ...]  # as the README: the mean of the colour channels
        batch.append(torch.from_numpy(transform(x)))
    with torch.no_grad():
        probs = model(torch.stack(batch)).double()
    labels = list(model.pathologies)
    for key, ours in expected.items():
        if not key.endswith("probs"):
            continue
        names = json.loads(Path(fidelity, "classes.json").read_text(encoding="utf-8"))
        original = probs[:, [labels.index(n) for n in names]]
        diff = (original - ours.double()).abs().max().item()
        print(f"{key}: max abs difference {diff:.3g} over {len(images)} images")


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    {"export": export, "check": check}[command](*args)
