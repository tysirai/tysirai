"""Stage QuiltNet-B-32, zero-shot, for the histopathology pack (#362).

    python scripts/histo_quiltnet.py SNAPSHOT_DIR STAGING_DIR

`SNAPSHOT_DIR` is the Hub snapshot of `REPO` at `COMMIT` (`config.json`, `pytorch_model.bin`,
the tokenizer files and `preprocessor_config.json`). For each protocol of `TASKS` the script
writes a model folder into `STAGING_DIR`: the graph (`histo.Preprocess@1`, `histo.CLIPVision@1`,
`histo.ZeroShot@1`), the weights (the image encoder, one text embedding per class and the logit
scale; no text encoder is needed to score), a fidelity set of 8 synthetic patches and the card.

The text embedding of a class is the mean of the normalized embeddings of its prompts, the
`TEMPLATES` of the paper (Table 10) filled with its name, normalized again: the zero-shot
classifier of CLIP_benchmark, which the authors used. The class names are those of
`eval/en_classnames.json` of the authors (commit `NAMES_COMMIT`), in the order of the protocol;
they have no name for the background class of NCT-CRC-HE, so `background` is ours.

The script then runs the original model (transformers `CLIPModel` and `CLIPProcessor`) on the
same patches, with the text encoder, and stops if the probabilities differ by more than the
tolerance.

Built on: torch, transformers, and the nodes of `tysirai.packs.histo`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO = "wisdomik/QuiltNet-B-32"
COMMIT = "8ce77289ce35a90b2f1db1137dfa4bc2df175e33"
NAMES_COMMIT = "0ca843fb167fa02d43efd27b05a61a8ad39dd145"
PAPER = (
    "Ikezogwo et al., Quilt-1M: One million image-text pairs for histopathology, NeurIPS 2023 "
    "Datasets and Benchmarks, arXiv:2306.11207"
)
TEMPLATES = [
    "a histopathology slide showing {c}",
    "histopathology image of {c}",
    "pathology tissue showing {c}",
    "presence of {c} tissue on image",
]
TASKS = {  # name: (protocol, class names in the order of the protocol)
    "QuiltNet-B-32-ZeroShot-NCT-CRC": ("histo/crc@v1", [
        "adipose", "background", "debris", "lymphocytes", "mucus", "smooth muscle",
        "normal colon mucosa", "cancer-associated stroma", "colorectal adenocarcinoma epithelium",
    ]),
    "QuiltNet-B-32-ZeroShot-PCam": ("histo/pcam@v1", [
        "lymph node", "lymph node containing metastatic tumor tissue",
    ]),
}  # fmt: skip
TOLERANCES = {"cls:logits": {"atol": 1e-3}, "cls:probs": {"atol": 1e-4}}
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
OURS = (
    ", except background, which is ours: the authors leave out the background class of NCT-CRC-HE."
)
META = {"architectures", "model_type", "torch_dtype", "transformers_version", "dtype"}


def graph(vision: dict, projection_dim: int, classes: list[str]) -> dict:
    return {
        "schema": "graph/1",
        "task": "medical/classification/multiclass",
        "inputs": {"images": "image"},
        "nodes": {
            "pre": {"type": "histo.Preprocess@1",
                    "args": {"size": 224, "mean": CLIP_MEAN, "std": CLIP_STD,
                             "interpolation": "bicubic"},
                    "inputs": {"images": "images"}},
            "enc": {"type": "histo.CLIPVision@1",
                    "args": {"config": vision, "projection_dim": projection_dim},
                    "inputs": {"pixels": "pre:pixels"}},
            "head": {"type": "histo.ZeroShot@1",
                     "args": {"classes": classes, "templates": TEMPLATES,
                              "embed_dim": projection_dim},
                     "inputs": {"embeddings": "enc:embeddings"}},
        },
        "outputs": {"cls:logits": "head:logits", "cls:probs": "head:probs",
                    "cls:label": "head:label"},
    }  # fmt: skip


def class_embeddings(model, tokenizer, classes: list[str]) -> torch.Tensor:
    """The zero-shot classifier of CLIP_benchmark: per class, the normalized mean of the
    normalized embeddings of its prompts."""
    out = []
    for name in classes:
        tokens = tokenizer([t.format(c=name) for t in TEMPLATES], padding=True, return_tensors="pt")
        with torch.inference_mode():
            embeds = model.get_text_features(**tokens)
        embeds = getattr(embeds, "pooler_output", embeds)  # transformers 5 may wrap the output
        mean = torch.nn.functional.normalize(embeds, dim=-1).mean(0)
        out.append(torch.nn.functional.normalize(mean, dim=-1))
    return torch.stack(out)


def checked(snapshot: Path, scan) -> None:
    """Stops unless the one checkpoint `pytorch_model.bin` of the snapshot passes `scan`, or
    when the snapshot holds a file transformers could load instead (an index or safetensors)."""
    others = [
        f.name for f in snapshot.iterdir() if f.suffix == ".safetensors" or ".index" in f.name
    ]
    if others:
        raise SystemExit(f"expected only pytorch_model.bin, found {others}")
    scan(snapshot / "pytorch_model.bin")  # raises when missing or unsafe


def original(snapshot: Path, classes: list[str], images: torch.Tensor) -> torch.Tensor:
    """The probabilities of the original model, computed with its processor and text encoder."""
    from transformers import CLIPModel, CLIPProcessor

    model = CLIPModel.from_pretrained(snapshot, use_safetensors=False).eval()
    processor = CLIPProcessor.from_pretrained(snapshot)
    text = class_embeddings(model, processor.tokenizer, classes)
    pixels = processor(images=list(images.permute(0, 2, 3, 1).numpy()), return_tensors="pt")
    with torch.inference_mode():
        embeds = model.get_image_features(**pixels)
        embeds = getattr(embeds, "pooler_output", embeds)
        image = torch.nn.functional.normalize(embeds, dim=-1)
        return (model.logit_scale.exp() * image @ text.T).softmax(-1)


def check_probs(ours: torch.Tensor, want: torch.Tensor) -> float:
    """The largest difference of the probabilities; stops unless both are finite and the
    difference is within the tolerance."""
    diff = float((ours - want).abs().max())
    finite = bool(ours.isfinite().all() and want.isfinite().all())
    if not finite or not diff <= TOLERANCES["cls:probs"]["atol"]:
        raise SystemExit("the probabilities differ from the original model, or are not finite")
    return diff


def stage(snapshot: Path, staging: Path) -> None:
    from cxr_models import staged  # scripts/cxr_models.py, next to this script
    from histo_midnight import synthetic_patches  # scripts/histo_midnight.py
    from transformers import CLIPModel, CLIPTokenizer

    from tysirai.core.model import GraphModel
    from tysirai.models.cards import make_card
    from tysirai.models.fidelity import make_fidelity_set
    from tysirai.models.safety import scan_checkpoint
    from tysirai.packs import histo  # noqa: F401  (registers the nodes)

    checked(snapshot, scan_checkpoint)
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    vision = {k: v for k, v in config["vision_config"].items() if k not in META}
    dim = int(config["projection_dim"])
    clip = CLIPModel.from_pretrained(snapshot, use_safetensors=False).eval()
    tokenizer = CLIPTokenizer.from_pretrained(snapshot)
    tower = {
        **{f"vision_model.{k}": v for k, v in clip.vision_model.state_dict().items()},
        **{f"visual_projection.{k}": v for k, v in clip.visual_projection.state_dict().items()},
    }
    images = synthetic_patches(size=224)
    small = synthetic_patches(size=96)  # PCam patches: checks the resize to 224 as well
    staging.mkdir(parents=True, exist_ok=True)
    for name, (protocol, classes) in TASKS.items():
        model = GraphModel(graph(vision, dim, classes))
        state = {f"executor.nodes.enc.net.{k}": v for k, v in tower.items()}
        state["executor.nodes.head.text"] = class_embeddings(clip, tokenizer, classes)
        state["executor.nodes.head.logit_scale"] = clip.logit_scale.detach().exp()
        missing, unexpected = model.load_state_dict(state, strict=False)
        if unexpected or missing:
            raise SystemExit(f"{name}: missing {missing}, unexpected {unexpected}")
        with torch.inference_mode():
            ours = model.eval()(images=images)["cls:probs"]
            resized = model(images=small)["cls:probs"]
        diff = check_probs(ours, original(snapshot, classes, images))
        diff = max(diff, check_probs(resized, original(snapshot, classes, small)))
        print(f"{name}: probabilities {tuple(ours.shape)}, max difference {diff:.2e}")
        with staged(staging / name) as partial:
            folder = model.save_pretrained(partial)
            make_fidelity_set(model, {"images": images}, folder / "fidelity")
            make_card(
                folder,
                name=f"tysirai/{name}",
                version="v1",
                licenses={"code": "Apache-2.0", "weights": "MIT", "training_data": "unknown"},
                lineage={
                    "paper": PAPER,
                    "original_code": "https://github.com/wisdomikezogwo/quilt1m",
                    "original_weights": f"https://huggingface.co/{REPO}/resolve/{COMMIT}/"
                    "pytorch_model.bin",
                    "training_data": [{"dataset": "Quilt-1M"}],
                },
                fidelity={"set": "fidelity", "tolerances": TOLERANCES},
                model_type="foundation",
                notes=[
                    f"Zero-shot, for the protocol {protocol}: QuiltNet-B-32 (CLIP ViT-B/32 "
                    "trained on Quilt-1M) scores each patch against one text embedding per "
                    "class; it was not trained on the data of the protocol.",
                    "Prompts: the four templates of the paper (Table 10), "
                    + "; ".join(f'"{t}"' for t in TEMPLATES)
                    + ", filled with the class names "
                    + ", ".join(classes)
                    + ". The embeddings of the prompts of a class are averaged, as the zero-shot "
                    "classifier of CLIP_benchmark that the authors used. The class names are "
                    f"those of eval/en_classnames.json of the authors (commit {NAMES_COMMIT[:8]})"
                    + (OURS if "background" in classes else "."),
                    "The weights hold the image encoder, the text embeddings of the classes and "
                    "the logit scale; the text encoder is not needed to score.",
                    "Input: resized (bicubic) and center cropped to 224, normalized with the CLIP "
                    "mean and std, as the processor of the model.",
                    f"Fidelity: the probabilities match the original model (transformers "
                    f"CLIPModel, {REPO} at {COMMIT[:8]}, with its text encoder) within "
                    f"{diff:.1e} on the fidelity set.",
                    "The model card of the authors states that the model is for research only "
                    "and that any deployed use is out of scope. Not for diagnosis.",
                ],
            ).save(folder)
        print(name, staging / name)


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
