"""Run the original MiVOLO v2 code on the fidelity set of age.MiVOLO@1 and compare (issue 116).

    PYTHONPATH=MiVOLO python scripts/age_mivolo_original.py DIR/MiVOLO-v2-Age/fidelity

`DIR` is the staging folder of `scripts/age_models.py stage`. The script runs in its own
environment with the versions of the `requirements.txt` of `iitolstykh/mivolo_v2`: torch 2.5.1,
timm 0.8.13.dev0, transformers 4.51.0 and accelerate 1.8.1, with scipy, OpenCV and a clone of
WildChlamydia/MiVOLO at commit 37475e3f on `PYTHONPATH`. It loads the remote code of the weights
repository at the pinned commit (`trust_remote_code`), in float32, and fails when an age differs
from the fidelity set by more than the tolerance of the card.

Built on: transformers, torch, safetensors, and the code of MiVOLO.
"""

import sys

import torch
from safetensors.torch import load_file
from transformers import AutoImageProcessor, AutoModelForImageClassification

REPO, REV = "iitolstykh/mivolo_v2", "e8bdd8aec21ae468cbfe73b41f52550105ad8fbf"

inputs = load_file(f"{sys.argv[1]}/inputs.safetensors")
expected = load_file(f"{sys.argv[1]}/expected.safetensors")
print("inputs", {k: (tuple(v.shape), v.dtype) for k, v in inputs.items()})
print("expected", {k: tuple(v.shape) for k, v in expected.items()})
faces = next(iter(inputs.values()))
ours = next(iter(expected.values())).double()

model = AutoModelForImageClassification.from_pretrained(
    REPO, revision=REV, trust_remote_code=True, torch_dtype=torch.float32
).eval()
processor = AutoImageProcessor.from_pretrained(REPO, revision=REV, trust_remote_code=True)

# the original expects BGR crops (OpenCV order) and converts them to RGB itself
crops = [f.permute(1, 2, 0).numpy()[..., ::-1].copy() for f in faces]
faces_input = processor(images=crops)["pixel_values"]
body_input = processor(images=[None] * len(crops))["pixel_values"]
with torch.no_grad():
    original = model(faces_input=faces_input, body_input=body_input).age_output.double().flatten()

diff = (original - ours).abs()
print("original", [round(x, 4) for x in original.tolist()])
print("ours    ", [round(x, 4) for x in ours.tolist()])
print(f"max abs difference {diff.max().item():.6f} years; tolerance of the card 1e-3")
assert diff.max().item() <= 1e-3, "outside the tolerance"
print("PASS")
