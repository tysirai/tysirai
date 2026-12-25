"""Stage MedSigLIP for the tumor type of the brain pack (#586): an encoder for a linear probe, and
a zero-shot model.

    python scripts/brain_medsiglip.py encoder STAGING_DIR
    python scripts/brain_medsiglip.py zeroshot STAGING_DIR

The weights stay on the Hub: `brain.HubSigLIPVision@1` reads `model.safetensors` of
google/medsiglip-448 at `REVISION` and checks its SHA-256. The repository is gated by the Health
AI Developer Foundations terms, so the files must be in the Hub cache, or the token of a user who
accepted the terms must be set.

1. `encoder` writes `MedSigLIP-448`: `histo.Preprocess@1` (448 x 448, bicubic, `(x - 127.5) /
   127.5`) and the vision tower. On square images this is the `SiglipImageProcessor` of the
   repository; on others `histo.Preprocess@1` crops the center and the processor does not (the
   slices of Figshare are square). The pixels of 8
   synthetic square images must agree with those of the processor within `PIXELS` (the two
   bicubic resizes round differently), and the features must equal `get_image_features` of
   `SiglipModel` (transformers) on our pixels.
2. `zeroshot` writes `MedSigLIP-ZeroShot-Brain`: the encoder and `histo.ZeroShot@1` over one
   normalized text embedding per class, with the logit scale of the model (the softmax of the
   README does not depend on the logit bias). The probabilities must equal the softmax of
   `logits_per_image` of `SiglipModel`. The prompts are those of
   `scripts/brain_biomedclip.py`: "this is a photo of " followed by the class name, padded to 64
   tokens as the README does; they were not tuned.

The README of the repository resizes with `tf.image.resize` to reproduce its own results and
names the resize of the processor as the other way; TysirAI has no TensorFlow, so the graph uses
the resize of the processor.

Built on: transformers (SigLIP, check), sentencepiece (the prompts), torch, the nodes of
`tysirai.packs.brain` and `tysirai.packs.histo`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).parent))  # the other scripts, with -P or -I too

REPO = "google/medsiglip-448"
REVISION = "9cea28a1a1195f665105faa6e8544c112fd960a4"
FILE = "model.safetensors"
SHA256 = "3e1722b8100cca8b87cfe16e42140737aa6d312854e9e6bc24dff6db70e21d72"
ENCODER = "MedSigLIP-448"
ZERO_SHOT = "MedSigLIP-ZeroShot-Brain"
SIZE = 448
TOKENS = 64
TOLERANCE = 1e-4
"""On the features and the probabilities, against transformers (float32, same pixels)."""
PIXELS = 2 / 127.5 + 1e-6
"""Two gray levels: on the 8 images, 0.3% of the values differ from the processor, by 1 or 2."""
LICENSES = {
    "code": "Apache-2.0 (transformers)",
    "weights": "Health AI Developer Foundations terms of use",
    "training_data": "not published (de-identified medical image and text pairs, and natural "
    "image and text pairs; the README of the repository)",
}
LINEAGE = {
    "paper": 'Sellergren et al., "MedGemma Technical Report", arXiv:2507.05201, 2025',
    "original_code": "https://huggingface.co/google/medsiglip-448",
    "original_weights": f"https://huggingface.co/{REPO} (commit {REVISION})",
    "training_data": [{"dataset": "MedSigLIP training data", "role": "pretrain"}],
}
EXTERNAL = {"repository": REPO, "revision": REVISION, "license": LICENSES["weights"]}
PRETRAIN_NOTE = (
    "Pretrained by Google on de-identified medical image and text pairs, among them slices of "
    "CT and MRI volumes, and on natural image and text pairs (the README of the repository). "
    "Whether images of a test set of TysirAI are among them is not known."
)


def _files() -> tuple[dict[str, Any], Path]:
    """The vision config and the folder of the repository at `REVISION` in the Hub cache."""
    import json

    from huggingface_hub import snapshot_download

    folder = Path(snapshot_download(REPO, revision=REVISION))
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    return config["vision_config"], folder


def encoder_graph(vision: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "graph/1",
        "task": "medical/brain/embedding",
        "inputs": {"images": "image"},
        "nodes": {
            "pre": {"type": "histo.Preprocess@1",
                    "args": {"size": SIZE, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5],
                             "interpolation": "bicubic"},
                    "inputs": {"images": "images"}},
            "enc": {"type": "brain.HubSigLIPVision@1",
                    "args": {"model": REPO, "revision": REVISION, "file": FILE, "sha256": SHA256,
                             "config": vision},
                    "inputs": {"pixels": "pre:pixels"}},
        },
        "outputs": {"features": "enc:features"},
    }  # fmt: skip


def zeroshot_graph(vision: dict[str, Any], dim: int) -> dict[str, Any]:
    from brain_biomedclip import CLASSES, TEMPLATES

    doc = encoder_graph(vision)
    doc["task"] = "medical/classification/multiclass"
    doc["nodes"]["enc"]["args"]["normalize"] = True  # the cosine of the README
    doc["nodes"]["head"] = {
        "type": "histo.ZeroShot@1",
        "args": {"classes": CLASSES, "templates": TEMPLATES, "embed_dim": dim},
        "inputs": {"embeddings": "enc:features"},
    }
    doc["outputs"] = {"cls:logits": "head:logits", "cls:probs": "head:probs",
                      "cls:label": "head:label"}  # fmt: skip
    return doc


def _embedding(output: Any) -> torch.Tensor:
    """The embedding of `get_image_features` or `get_text_features`: a tensor before
    transformers 5, the `pooler_output` of an output since."""
    return getattr(output, "pooler_output", output)


def _reference(folder: Path, text: bool = False) -> tuple[Any, Any]:
    """SiglipModel and its processor; the image processor alone unless `text` (the tokenizer of
    SigLIP needs sentencepiece, which only the zero-shot staging uses)."""
    from transformers import AutoImageProcessor, AutoProcessor, SiglipModel

    processor = (AutoProcessor if text else AutoImageProcessor).from_pretrained(folder)
    return SiglipModel.from_pretrained(folder).eval(), processor


def _square_images() -> torch.Tensor:
    from cxr_models import synthetic_images

    images = synthetic_images()
    side = min(images.shape[-2:])
    return images[..., :side, :side].contiguous()  # the processor resizes without a crop


def _check_pixels(model: Any, processor: Any, images: torch.Tensor) -> torch.Tensor:
    pixels = model.executor.node("pre")(images=images)["pixels"]
    theirs = processor(images=[i.permute(1, 2, 0).numpy() for i in images],
                       return_tensors="pt")["pixel_values"]  # fmt: skip
    gap = float((pixels - theirs).abs().max())
    if gap > PIXELS:
        raise SystemExit(f"the pixels differ from the processor of {REPO}: {gap * 127.5} levels")
    return pixels


def stage_encoder(staging: str) -> None:
    from brain_models import FIDELITY, RESEARCH
    from cxr_models import staged

    import tysirai.packs.brain
    import tysirai.packs.histo  # noqa: F401  (the preprocessing node)
    from tysirai.core.model import GraphModel
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set

    vision, folder = _files()
    reference, processor = _reference(folder)
    model = GraphModel(encoder_graph(vision)).eval()
    images = _square_images()
    with torch.no_grad():
        pixels = _check_pixels(model, processor, images)
        ours = model(images=images)["features"]
        theirs = _embedding(reference.get_image_features(pixel_values=pixels))
    gap = float((ours - theirs).abs().max())
    if gap > TOLERANCE:
        raise SystemExit(f"the features differ from SiglipModel.get_image_features: {gap}")
    with staged(Path(staging) / ENCODER) as partial:
        target = model.save_pretrained(partial)
        make_fidelity_set(model, {"images": images}, target / FIDELITY)
        make_card(
            target,
            name=f"tysirai/{ENCODER}",
            version="v1",
            licenses=LICENSES,
            lineage=LINEAGE,
            fidelity={"set": FIDELITY, "tolerances": {"features": {"atol": TOLERANCE}}},
            external=[EXTERNAL],
            notes=[
                "An encoder: `features` is the image embedding of MedSigLIP before "
                f"normalization (pooler_output, {vision['hidden_size']} values). A linear probe "
                "(recipe probe/1) adds the classifier.",
                "The weights are not hosted by TysirAI: the graph reads model.safetensors of "
                f"{REPO} at commit {REVISION} and checks its SHA-256. The repository is gated: "
                "each user accepts the Health AI Developer Foundations terms on the Hub.",
                f"Input: the shorter side resized to {SIZE} (bicubic, Pillow), the center "
                f"{SIZE} x {SIZE} cropped, and scaled as (x - 127.5) / 127.5. On a square image "
                "this is what the SiglipImageProcessor of the repository does; on another image "
                "the processor resizes the whole image to a square instead, without a crop. The "
                "slices of Figshare are square. The README "
                "resizes with tf.image.resize (bilinear, no antialiasing) to reproduce its own "
                "results; TysirAI has no TensorFlow and uses the resize of the processor, which "
                "the README names as the other way.",
                "Fidelity: on 8 synthetic square images the pixels agree with those of the "
                "processor within 2 gray levels (0.3% of the values differ, by 1 or 2: the two "
                "bicubic resizes round differently), and on those pixels the features equal "
                "SiglipModel.get_image_features of transformers within "
                f"{TOLERANCE:g} (scripts/brain_medsiglip.py).",
                PRETRAIN_NOTE,
                RESEARCH,
            ],
        ).save(target)
        check_card(target)
    print(ENCODER, Path(staging) / ENCODER)


def stage_zeroshot(staging: str) -> None:
    from brain_biomedclip import CLASSES, TEMPLATES
    from brain_models import FIDELITY, PROBE_TOLERANCES, RESEARCH
    from cxr_models import staged

    import tysirai.packs.brain
    import tysirai.packs.histo  # noqa: F401
    from tysirai.core.model import GraphModel
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set

    vision, folder = _files()
    reference, processor = _reference(folder, text=True)
    text = []
    for name in CLASSES:
        prompts = [t.format(c=name) for t in TEMPLATES]
        tokens = processor(text=prompts, padding="max_length", max_length=TOKENS,
                           return_tensors="pt")  # fmt: skip
        with torch.no_grad():
            embeds = _embedding(reference.get_text_features(**tokens))
            embeds = torch.nn.functional.normalize(embeds, dim=-1)
        text.append(torch.nn.functional.normalize(embeds.mean(0), dim=-1))
    text_t = torch.stack(text)
    scale = reference.logit_scale.detach().exp().reshape(())  # stored as one value, (1,)
    model = GraphModel(zeroshot_graph(vision, text_t.shape[1]))
    head = model.executor.node("head")
    head.text.copy_(text_t)
    head.logit_scale.copy_(scale)
    model.eval()
    images = _square_images()
    with torch.no_grad():
        pixels = _check_pixels(model, processor, images)
        ours = model(images=images)["cls:probs"]
        prompts = [TEMPLATES[0].format(c=c) for c in CLASSES]
        tokens = processor(
            text=prompts, padding="max_length", max_length=TOKENS, return_tensors="pt"
        )
        theirs = reference(pixel_values=pixels, **tokens).logits_per_image.softmax(-1)
    gap = float((ours - theirs).abs().max())
    if len(TEMPLATES) == 1 and gap > TOLERANCE:  # one prompt per class: the README's softmax
        raise SystemExit(f"the probabilities differ from SiglipModel: {gap}")
    with staged(Path(staging) / ZERO_SHOT) as partial:
        target = model.save_pretrained(partial)
        make_fidelity_set(model, {"images": images}, target / FIDELITY)
        make_card(
            target,
            name=f"tysirai/{ZERO_SHOT}",
            version="v1",
            licenses=LICENSES,
            lineage=LINEAGE,
            fidelity={"set": FIDELITY, "tolerances": PROBE_TOLERANCES},
            external=[EXTERNAL],
            notes=[
                "Zero-shot: MedSigLIP is not trained on the tumor types of Figshare. Each class "
                "is scored by the cosine of the normalized image embedding with the embedding "
                "of its prompt, times the logit scale of the model, and the softmax over the "
                "three classes, as the README scores its labels (the logit bias does not change "
                "a softmax).",
                "Prompts (ours, those of tysirai/BiomedCLIP-ZeroShot-Brain@v1): 'this is a photo "
                "of ' followed by meningioma, glioma or pituitary tumor, padded to 64 tokens as "
                "the README does; not tuned. The text tower is not part of the model: the "
                "weights hold the three prompt embeddings, computed by transformers.",
                "The weights of the vision tower are not hosted by TysirAI: the graph reads "
                f"model.safetensors of {REPO} at commit {REVISION} and checks its SHA-256; each "
                "user accepts the Health AI Developer Foundations terms on the Hub.",
                "Fidelity: on 8 synthetic square images the probabilities equal the softmax of "
                f"logits_per_image of SiglipModel (transformers) within {TOLERANCE:g}.",
                PRETRAIN_NOTE,
                RESEARCH,
            ],
        ).save(target)
        check_card(target)
    print(ZERO_SHOT, Path(staging) / ZERO_SHOT)


if __name__ == "__main__":
    command, staging = sys.argv[1:]
    {"encoder": stage_encoder, "zeroshot": stage_zeroshot}[command](staging)
