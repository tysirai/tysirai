"""Stage BiomedCLIP, zero-shot, for the tumor type of the brain pack (#586).

    python scripts/brain_biomedclip.py export MODEL_DIR EXPORT_DIR      (open_clip environment)
    python scripts/brain_biomedclip.py stage EXPORT_DIR STAGING_DIR     (TysirAI environment)
    python scripts/brain_biomedclip.py check MODEL_DIR STAGED_DIR       (open_clip environment)

1. `export` loads the original model as `scripts/cxr_biomedclip_original.py` does (the files of
   microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 at its commit, SHA-256 checked, torch
   2.6 or later, open_clip_torch 2.23.0 and transformers 4.35.2) and writes `classes.json`: per
   class of `brain/figshare@v1`, the normalized mean of the normalized embeddings of its prompts,
   and the logit scale.
2. `stage` writes `BiomedCLIP-ZeroShot-Brain`: the encoder graph of `tysirai/BiomedCLIP@v1` (its
   weights, unchanged) and `histo.ZeroShot@1` over the three class embeddings, a fidelity set of
   8 synthetic images and the card.
3. `check` scores the fidelity images with the original model (the preprocessing of open_clip on
   PIL images, `encode_image`, `encode_text`) and stops unless the probabilities match ours.

The prompts are ours: the template of the BiomedCLIP README ("this is a photo of ") followed by
the class name. They were fixed before any score on Figshare was seen and are not tuned.

Built on: open_clip (export, check), torch, the nodes of `tysirai.packs.cxr` and
`tysirai.packs.histo`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))  # the other scripts, with -P or -I too

NAME = "BiomedCLIP-ZeroShot-Brain"
CLASSES = ["meningioma", "glioma", "pituitary tumor"]
"""The order of the protocol: labels 0, 1, 2 are the Figshare labels 1, 2, 3."""
TEMPLATES = ["this is a photo of {c}"]
ENCODER = "tysirai/BiomedCLIP@v1"
TOLERANCE = 1e-3
"""On the probabilities, between our port and open_clip (float32, other resize code)."""


def class_embeddings(model, tokenizer) -> torch.Tensor:
    from cxr_biomedclip_original import CONTEXT

    out = []
    for name in CLASSES:
        tokens = tokenizer([t.format(c=name) for t in TEMPLATES], context_length=CONTEXT)
        with torch.no_grad():
            embeds = model.encode_text(tokens, normalize=True)
        out.append(torch.nn.functional.normalize(embeds.mean(0), dim=-1))
    return torch.stack(out)


def export(folder: str, out: str) -> None:
    from cxr_biomedclip_original import _model

    model, _, tokenizer = _model(folder)
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    info = {
        "classes": CLASSES,
        "templates": TEMPLATES,
        "text": class_embeddings(model, tokenizer).tolist(),
        "logit_scale": float(model.logit_scale.detach().exp()),
    }
    (target / "classes.json").write_text(json.dumps(info), encoding="utf-8")
    print(len(CLASSES), "class embeddings, logit scale", info["logit_scale"])


def graph() -> dict:
    from brain_models import encoder_graph

    doc = encoder_graph()
    doc["task"] = "medical/classification/multiclass"
    doc["nodes"]["head"] = {
        "type": "histo.ZeroShot@1",
        "args": {"classes": CLASSES, "templates": TEMPLATES, "embed_dim": 512},
        "inputs": {"embeddings": "enc:embeddings"},
    }
    doc["outputs"] = {"cls:logits": "head:logits", "cls:probs": "head:probs",
                      "cls:label": "head:label"}  # fmt: skip
    return doc


def stage(exported: str, staging: str) -> None:
    from brain_models import FIDELITY, PROBE_TOLERANCES, RESEARCH
    from cxr_models import staged, synthetic_images

    import tysirai
    import tysirai.packs.brain
    import tysirai.packs.histo
    from tysirai.core.model import GraphModel
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set

    info = json.loads(Path(exported, "classes.json").read_text(encoding="utf-8"))
    if (info["classes"], info["templates"]) != (CLASSES, TEMPLATES):
        raise SystemExit("the export is of other classes or prompts")
    encoder = tysirai.load(ENCODER).eval()
    source = encoder.card
    model = GraphModel(graph())
    for node in ("pre", "enc"):
        model.executor.node(node).load_state_dict(encoder.executor.node(node).state_dict())
    head = model.executor.node("head")
    head.text.copy_(torch.tensor(info["text"]))
    head.logit_scale.copy_(torch.tensor(info["logit_scale"]))
    model.eval()
    images = synthetic_images()
    with torch.no_grad():
        features = encoder(images=images)["features"]
        want = (info["logit_scale"] * features @ torch.tensor(info["text"]).T).softmax(-1)
        if not torch.allclose(model(images=images)["cls:probs"], want, atol=1e-6):
            raise SystemExit(f"the graph does not score the features of {ENCODER}")
    with staged(Path(staging) / NAME) as partial:
        folder = model.save_pretrained(partial)
        make_fidelity_set(model, {"images": images}, folder / FIDELITY)
        make_card(
            folder,
            name=f"tysirai/{NAME}",
            version="v1",
            licenses=source.licenses.model_dump(),
            lineage={
                "paper": source.lineage.paper,
                "original_code": source.lineage.original_code,
                "original_weights": source.lineage.original_weights,
                "training_data": [{"dataset": "PMC-15M", "role": "pretrain"}],
            },
            fidelity={"set": FIDELITY, "tolerances": PROBE_TOLERANCES},
            notes=[
                f"Zero-shot: BiomedCLIP is not trained on the tumor types of Figshare. The "
                f"image encoder is that of {ENCODER} (unchanged); each class is scored by the "
                "cosine of the image embedding with the embedding of its prompt, scaled by "
                "the logit scale of the model, and the softmax over the three classes.",
                "Prompts (ours): 'this is a photo of ' (the template of the BiomedCLIP README) "
                "followed by meningioma, glioma or pituitary tumor; fixed before any score on "
                "Figshare was seen. The text encoder is not part of the model: the weights "
                "hold the three prompt embeddings, computed by open_clip 2.23.0.",
                "Fidelity: on 8 synthetic images the probabilities of the original model "
                f"(open_clip) differ from ours by less than {TOLERANCE:g} "
                "(scripts/brain_biomedclip.py check).",
                "Pretrained on PMC-15M, figure and caption pairs of PubMed Central articles; "
                "whether Figshare slices are among them is not known.",
                RESEARCH,
            ],
        ).save(folder)
        check_card(folder)
    print(NAME, Path(staging) / NAME)


def check(folder: str, staged_dir: str) -> None:
    from cxr_biomedclip_original import _model
    from PIL import Image
    from safetensors.torch import load_file

    model, preprocess, tokenizer = _model(folder)
    fidelity = Path(staged_dir, "fidelity")
    images = next(iter(load_file(fidelity / "inputs.safetensors").values()))
    expected = load_file(fidelity / "expected.safetensors")["cls:probs"]
    pixels = torch.stack([preprocess(Image.fromarray(i.permute(1, 2, 0).numpy())) for i in images])
    with torch.no_grad():
        found = model.encode_image(pixels, normalize=True)
    probs = (model.logit_scale.exp() * found @ class_embeddings(model, tokenizer).T).softmax(-1)
    diff = (probs.double() - expected.double()).abs().max().item()
    print(f"cls:probs: max abs difference {diff:.3g} over {len(images)} images")
    if diff > TOLERANCE:
        raise SystemExit(f"the port differs from open_clip by more than {TOLERANCE:g}")


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    {"export": export, "stage": stage, "check": check}[command](*args)
