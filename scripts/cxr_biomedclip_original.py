"""Run the original BiomedCLIP: export its image encoder and prompt embeddings, check our port.

    python scripts/cxr_biomedclip_original.py export MODEL_DIR OUT_DIR
    python scripts/cxr_biomedclip_original.py check MODEL_DIR EXPORT_DIR FIDELITY_DIR

The script runs in its own environment with `open_clip_torch` 2.23.0 and `transformers` 4.35.2
(the versions of the BiomedCLIP README), not with TysirAI. `MODEL_DIR` holds the files of
microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 (commit 9f341de2), loaded as the
README loads a local copy (`open_clip_config.json`, `open_clip_pytorch_model.bin`); open_clip
reads the configuration and tokenizer of its text encoder from the Hub. Before open_clip opens
the pickle checkpoint, both commands check that its SHA-256 is `SHA256`, that of the file of that
commit, and that torch is 2.6 or later, where `torch.load` uses the restricted unpickler by
default (CVE-2025-32434).

1. `export` writes `visual.safetensors` (the image encoder: the timm trunk and the projection),
   and `prompts.json`: for each finding of `cxr/nih14@v1`, the prompt pair of `PROMPTS` and the
   normalized embeddings of both prompts, with the logit scale of the model.
2. `check` scores the images of a fidelity set (`inputs.safetensors`, uint8 `(B, 3, H, W)`) with
   the original model: the preprocessing of open_clip on PIL images, `encode_image` and
   `encode_text`, then for each finding the softmax over its prompt pair, scaled by the logit
   scale. It prints the largest difference with the expected outputs of our port, and exits with
   1 when it is above `ATOL` or the exported prompt embeddings differ from the model.
   `.github/workflows/original.yml` runs it each week with the latest open_clip.

The prompt pairs are ours: BiomedCLIP is trained on single labels ("this is a photo of "
followed by a label in its README); a finding is scored by its pair, a positive and a negative
prompt, as CheXzero (Tiu et al., 2022) scores findings.

Built on: open_clip, transformers, torch, safetensors, PIL.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch

FINDINGS = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening",
    "Hernia",
]  # fmt: skip
CHECKPOINT = "open_clip_pytorch_model.bin"
SHA256 = "52cc993c5c5ff962bd0c60931874bc001e7e9b41666a385530f4a036294576be"
TEMPLATE = "this is a photo of "
CONTEXT = 256
ATOL = 1e-5
"""Largest difference of a probability: the tolerance of the card."""


def prompt_pair(finding: str) -> list[str]:
    name = finding.replace("_", " ").lower()
    return [f"{TEMPLATE}{name}", f"{TEMPLATE}no {name}"]


PROMPTS = [prompt_pair(f) for f in FINDINGS]


def _model(folder: str):
    from open_clip import create_model_and_transforms, get_tokenizer
    from open_clip.factory import _MODEL_CONFIGS

    checkpoint = Path(folder, CHECKPOINT)
    if tuple(int(x) for x in torch.__version__.split(".")[:2]) < (2, 6):
        raise SystemExit(f"torch 2.6 or later is needed to load {CHECKPOINT} safely")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"{CHECKPOINT}: SHA-256 {digest}, expected {SHA256}")
    config = json.loads(Path(folder, "open_clip_config.json").read_text(encoding="utf-8"))
    name = "biomedclip_local"
    _MODEL_CONFIGS[name] = config["model_cfg"]
    model, _, preprocess = create_model_and_transforms(
        model_name=name,
        pretrained=str(checkpoint),
        **{f"image_{k}": v for k, v in config["preprocess_cfg"].items()},
    )
    return model.eval(), preprocess, get_tokenizer(name)


def _text(model, tokenizer) -> torch.Tensor:
    texts = tokenizer([p for pair in PROMPTS for p in pair], context_length=CONTEXT)
    with torch.no_grad():
        embeddings = model.encode_text(texts, normalize=True)
    return embeddings.view(len(FINDINGS), 2, -1)


def export(folder: str, out: str) -> None:
    from safetensors.torch import save_file

    model, _, tokenizer = _model(folder)
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    visual = {k: v.contiguous() for k, v in model.visual.state_dict().items()}
    save_file(visual, str(target / "visual.safetensors"))
    info = {
        "findings": FINDINGS,
        "prompts": PROMPTS,
        "text": _text(model, tokenizer).tolist(),
        "logit_scale": float(model.logit_scale.detach().exp()),
    }
    (target / "prompts.json").write_text(json.dumps(info), encoding="utf-8")
    print(len(visual), "tensors of the image encoder;", len(PROMPTS), "prompt pairs")


def check(folder: str, exported: str, fidelity: str) -> None:
    from PIL import Image
    from safetensors.torch import load_file

    model, preprocess, tokenizer = _model(folder)
    images = next(iter(load_file(f"{fidelity}/inputs.safetensors").values()))
    expected = load_file(f"{fidelity}/expected.safetensors")["multilabel:probs"]
    pixels = torch.stack([preprocess(Image.fromarray(i.permute(1, 2, 0).numpy())) for i in images])
    with torch.no_grad():
        found = model.encode_image(pixels, normalize=True)
    text, scale = _text(model, tokenizer), model.logit_scale.exp()
    probs = (scale * torch.einsum("bd,kpd->bkp", found, text)).softmax(-1)[..., 0]
    diff = (probs.double() - expected.double()).abs().max().item()
    stored = json.loads(Path(exported, "prompts.json").read_text(encoding="utf-8"))
    same = torch.allclose(torch.tensor(stored["text"]), text, atol=1e-6)
    print(f"multilabel:probs: max abs difference {diff:.3g} over {len(images)} images")
    print("exported prompt embeddings match the model:", same)
    if not (diff <= ATOL and same):  # NaN fails too
        raise SystemExit(f"the port differs from the original by more than {ATOL}")


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    {"export": export, "check": check}[command](*args)
