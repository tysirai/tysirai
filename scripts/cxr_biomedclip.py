"""Stage BiomedCLIP, zero-shot, for the chest X-ray pack (#318).

    python scripts/cxr_biomedclip.py EXPORT_DIR STAGING_DIR

`EXPORT_DIR` is the output of `scripts/cxr_biomedclip_original.py export` (run in the environment
of open_clip): the image encoder of microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224 and,
for each finding of `cxr/nih14@v1`, the embeddings of its prompt pair. The script writes the
model folder `BiomedCLIP-ZeroShot-CXR` into `STAGING_DIR`: the graph (`cxr.CLIPPreprocess@1`,
`cxr.CLIPVision@1`, `cxr.PromptPairs@1`), the weights (the image encoder, the prompt embeddings
and the logit scale; no text encoder is needed to score), a fidelity set of 8 synthetic images
(the images of `scripts/cxr_models.py`) and the card. `scripts/cxr_biomedclip_original.py
check` then runs the original model on the same images.

Built on: torch, safetensors, and the nodes of `tysirai.packs.cxr`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

NAME = "BiomedCLIP-ZeroShot-CXR"
REPO = "microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
COMMIT = "9f341de24bfb00180f1b847274256e9b65a3a32e"
PAPER = (
    "Zhang et al., BiomedCLIP: a multimodal biomedical foundation model pretrained from fifteen "
    "million scientific image-text pairs, arXiv:2303.00915"
)


def graph(prompts: list[list[str]]) -> dict:
    return {
        "schema": "graph/1",
        "task": "medical/classification/multilabel",
        "inputs": {"images": "image"},
        "nodes": {
            "pre": {"type": "cxr.CLIPPreprocess@1", "args": {"size": 224},
                    "inputs": {"images": "images"}},
            "vis": {"type": "cxr.CLIPVision@1",
                    "args": {"model": "vit_base_patch16_224", "embed_dim": 512},
                    "inputs": {"pixels": "pre:pixels"}},
            "head": {"type": "cxr.PromptPairs@1", "args": {"prompts": prompts, "embed_dim": 512},
                     "inputs": {"embeddings": "vis:embeddings"}},
        },
        "outputs": {"multilabel:probs": "head:probs", "multilabel:logits": "head:logits"},
    }  # fmt: skip


def stage(export: Path, staging: Path) -> None:
    from cxr_models import staged, synthetic_images  # scripts/cxr_models.py, next to this script

    from tysirai.core.model import GraphModel
    from tysirai.models.cards import make_card
    from tysirai.models.fidelity import make_fidelity_set
    from tysirai.packs.cxr import NIH14_FINDINGS

    info = json.loads((export / "prompts.json").read_text(encoding="utf-8"))
    if info["findings"] != list(NIH14_FINDINGS):
        raise SystemExit("the prompts are not in the order of the protocol")
    model = GraphModel(graph(info["prompts"]))
    state = {
        f"executor.nodes.vis.{k}": v for k, v in load_file(export / "visual.safetensors").items()
    }
    state["executor.nodes.head.text"] = torch.tensor(info["text"])
    state["executor.nodes.head.logit_scale"] = torch.tensor(info["logit_scale"])
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or missing:
        raise SystemExit(f"missing {missing}, unexpected {unexpected}")
    with staged(Path(staging) / NAME) as partial:
        folder = model.eval().save_pretrained(partial)
        make_fidelity_set(model, {"images": synthetic_images()}, folder / "fidelity")
        (folder / "fidelity" / "classes.json").write_text(json.dumps(list(NIH14_FINDINGS)))
        make_card(
            folder,
            name=f"tysirai/{NAME}",
            version="v1",
            licenses={"code": "Apache-2.0", "weights": "MIT", "training_data": "unknown"},
            lineage={
                "paper": PAPER,
                "original_code": f"https://huggingface.co/{REPO}",
                "original_weights": f"https://huggingface.co/{REPO}/resolve/{COMMIT}/"
                "open_clip_pytorch_model.bin",
                "training_data": [{"dataset": "PMC-15M"}],
            },
            fidelity={"set": "fidelity", "tolerances": {"multilabel:probs": {"atol": 1e-5}}},
            notes=[
                "Zero-shot: BiomedCLIP is not trained on the findings of NIH ChestX-ray14. Each "
                "finding is scored by a pair of prompts, 'this is a photo of <finding>' and "
                "'this is a photo of no <finding>' (the template of the BiomedCLIP README), and "
                "the softmax over the pair, as CheXzero (Tiu et al., 2022) scores findings; the "
                "pairs are ours, not those of the authors.",
                "The weights hold the image encoder of BiomedCLIP and the embeddings of the prompt "
                "pairs computed by its text encoder (open_clip 2.23.0); the text encoder itself is "
                "not part of the model.",
                "Trained on PMC-15M, figure and caption pairs of PubMed Central articles; whether "
                "images of NIH ChestX-ray14 are among them is not known.",
            ],
        ).save(folder)
    print(NAME, Path(staging) / NAME)


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
