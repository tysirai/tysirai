"""Stage the models of the brain pack (#586).

    python scripts/brain_models.py encoder STAGING_DIR [--radimagenet CHECKPOINT]
    python scripts/brain_models.py probe FIT_DIR EVAL_JSON STAGING_DIR

1. `encoder` writes `BiomedCLIP`: the image encoder of tysirai/BiomedCLIP-ZeroShot-CXR@v2
   (`cxr.CLIPPreprocess@1`, `cxr.CLIPVision@1`, the weights of microsoft/BiomedCLIP at the
   commit of that card) without its prompt head, so a linear probe reads its normalized image
   embedding (512) as `features`. The features of 8 synthetic images must equal the
   `vis:embeddings` of the zero-shot model, which was checked against open_clip (its card).
   With `--radimagenet`, it writes `RadImageNet-ResNet50` instead: `histo.Preprocess@1` (224 x
   224, `(x - 127.5) / 127.5`, the scaling of `pytorch_example.ipynb` of BMEII-AI/RadImageNet)
   and `brain.ResNetEncoder@1` with the weights of `ResNet50.pt` of the PyTorch release of
   RadImageNet (its SHA-256 is checked). The features of 8 synthetic images must equal those of
   the `Backbone` of that notebook (`resnet50` up to the pooling) with the same weights.
2. `probe` stages a probe fitted by a recipe of `src/tysirai/packs/brain/recipes/`
   (`FIT_DIR/model`, `FIT_DIR/probe.json`) as `<encoder>-Figshare`: the model folder, a
   fidelity set of the same 8 images, and its card, with the scores of `tysirai evaluate --json`
   on `brain/figshare@v1` (a run of the run store, of this model and of this content of the
   protocol). The lineage, the licenses and the external weights come from the card of the
   encoder; the card names the Figshare folds of the training data by the benchmark
   `brain/figshare-folds@v1`, so a run on one of them is refused.

Built on: torch, the nodes of `tysirai.packs.cxr`, `scripts/cxr_models.py` (staging, images).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import torch

PROTOCOL = "brain/figshare@v1"
DATASET = "tysirai/Figshare-Brain-Tumor-Cls@v1"
BENCHMARK = "brain/figshare-folds@v1"
TRAIN = ["fold2", "fold3", "fold4", "fold5"]
"""The training splits of a probe: fold k of the benchmark tests on split fold(k+1)."""
FIDELITY = "fidelity"
PROBE_TOLERANCES = {
    "cls:probs": {"atol": 1e-4},
    "cls:logits": {"atol": 1e-3},
    "cls:label": {"atol": 0},
}  # float32: the device changes the last digits; a label flips only at a near tie
ZERO_SHOT = "tysirai/BiomedCLIP-ZeroShot-CXR@v2"
RECIPES = {"DINOv2-ViT-L": "dinov2-vitl", "ViT-L-IN21k": "vitl-in21k", "RAD-DINO": "rad-dino",
           "BiomedCLIP": "biomedclip", "RadImageNet-ResNet50": "radimagenet-resnet50",
           "MedSigLIP-448": "medsiglip-448"}  # fmt: skip
RADIMAGENET_SHA256 = "08629f7e7bd3e29b8ee9522ca3f65ce4d010a7ddf74f0ea3c7e3f3d0bbab0734"
"""`RadImageNet_pytorch/ResNet50.pt` of the PyTorch release of BMEII-AI/RadImageNet (the Google
Drive file of its README, checked on 2026-12-25; the same bytes as `ResNet50.pt` of
Lab-Rasool/RadImageNet on the Hub)."""
RADIMAGENET_LAYERS = {"0": "conv1", "1": "bn1", "4": "layer1", "5": "layer2", "6": "layer3",
                      "7": "layer4"}  # fmt: skip
"""`backbone.<i>` of the checkpoint (the children of a torchvision resnet50) to its names."""
RESEARCH = "Research use only; not for diagnosis."
METRIC_NAMES = {"balanced_accuracy": "balanced accuracy", "accuracy": "accuracy",
                "f1_macro": "macro F1"}  # fmt: skip


def encoder_graph() -> dict[str, Any]:
    return {
        "schema": "graph/1",
        "task": "medical/brain/embedding",
        "inputs": {"images": "image"},
        "nodes": {
            "pre": {"type": "cxr.CLIPPreprocess@1", "args": {"size": 224},
                    "inputs": {"images": "images"}},
            "enc": {"type": "cxr.CLIPVision@1",
                    "args": {"model": "vit_base_patch16_224", "embed_dim": 512},
                    "inputs": {"pixels": "pre:pixels"}},
        },
        "outputs": {"features": "enc:embeddings"},
    }  # fmt: skip


def radimagenet_graph() -> dict[str, Any]:
    return {
        "schema": "graph/1",
        "task": "medical/brain/embedding",
        "inputs": {"images": "image"},
        "nodes": {
            "pre": {"type": "histo.Preprocess@1",
                    "args": {"size": 224, "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5],
                             "interpolation": "bilinear"},
                    "inputs": {"images": "images"}},
            "enc": {"type": "brain.ResNetEncoder@1", "args": {"arch": "resnet50"},
                    "inputs": {"pixels": "pre:pixels"}},
        },
        "outputs": {"features": "enc:features"},
    }  # fmt: skip


def radimagenet_weights(checkpoint: Path) -> dict[str, torch.Tensor]:
    """The state dict of `ResNet50.pt`, its keys renamed to those of a torchvision resnet50."""
    import hashlib

    from tysirai.models.safety import load_checkpoint

    digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    if digest != RADIMAGENET_SHA256:
        raise SystemExit(f"{checkpoint}: SHA-256 {digest}, not that of ResNet50.pt")
    state = load_checkpoint(checkpoint)
    out = {}
    for key, value in state.items():
        head, index, rest = [*key.split(".", 2), "", ""][:3]
        if head != "backbone" or index not in RADIMAGENET_LAYERS or not rest:
            raise SystemExit(f"{checkpoint}: unexpected key {key}")
        out[f"{RADIMAGENET_LAYERS[index]}.{rest}"] = value
    return out


def stage_radimagenet(checkpoint: Path, staging: Path) -> None:
    import torchvision
    from cxr_models import staged, synthetic_images

    import tysirai.packs.brain
    import tysirai.packs.histo  # noqa: F401  (the preprocessing node)
    from tysirai.core.model import GraphModel
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set

    weights = radimagenet_weights(checkpoint)
    model = GraphModel(radimagenet_graph())
    model.executor.node("enc").net.load_state_dict(weights, strict=True)
    model.eval()
    # the Backbone of pytorch_example.ipynb: the first 9 children of resnet50, pooling included
    reference = torchvision.models.resnet50(weights=None)
    reference.load_state_dict({**reference.state_dict(), **weights})
    backbone = torch.nn.Sequential(*list(reference.children())[:9]).eval()
    images = synthetic_images()
    with torch.no_grad():
        pixels = model.executor.node("pre")(images=images)["pixels"]
        ours = model(images=images)["features"]
        theirs = backbone(pixels).flatten(1)
    if not torch.equal(ours, theirs):
        gap = float((ours - theirs).abs().max())
        raise SystemExit(f"the features differ from the Backbone of the notebook: {gap}")
    with staged(Path(staging) / "RadImageNet-ResNet50") as partial:
        folder = model.save_pretrained(partial)
        make_fidelity_set(model, {"images": images}, folder / FIDELITY)
        make_card(
            folder,
            name="tysirai/RadImageNet-ResNet50",
            version="v1",
            licenses={
                "code": "MIT",
                "weights": "MIT",
                "training_data": "RadImageNet (available on request; terms not stated in the "
                "repository)",
            },
            lineage={
                "paper": 'Mei et al., "RadImageNet: An Open Radiologic Deep Learning Research '
                'Dataset for Effective Transfer Learning", Radiology: Artificial Intelligence '
                "4(5): e210315, 2022, https://doi.org/10.1148/ryai.210315",
                "original_code": "https://github.com/BMEII-AI/RadImageNet",
                "original_weights": "https://github.com/BMEII-AI/RadImageNet (the PyTorch "
                "release linked from its README, RadImageNet_pytorch/ResNet50.pt)",
                "training_data": [{"dataset": "RadImageNet", "role": "pretrain"}],
            },
            fidelity={"set": FIDELITY, "tolerances": {"features": {"atol": 1e-4}}},
            notes=[
                "An encoder: `features` is the output of the global average pooling of the "
                "RadImageNet ResNet-50 (2048 values). A linear probe (recipe probe/1) adds the "
                "classifier.",
                "Weights: ResNet50.pt of the PyTorch release of RadImageNet (SHA-256 "
                f"{RADIMAGENET_SHA256}), the keys backbone.0 to backbone.7 renamed to those of a "
                "torchvision resnet50. License: MIT, the license of the repository "
                "BMEII-AI/RadImageNet; its README names no other license for the weights.",
                "Input: the image resized to 224 x 224 (bilinear) and scaled as (x - 127.5) / "
                "127.5, the scaling of pytorch_example.ipynb of the repository. That notebook "
                "reads the images with OpenCV (BGR) and resizes them with cv2.resize; this graph "
                "takes RGB and resizes with Pillow. For gray slices (the same value in the three "
                "channels) the channel order makes no difference. The model card of "
                "Lab-Rasool/RadImageNet gives the ImageNet mean and std instead; this graph "
                "follows the code of the authors.",
                "Fidelity: on 8 synthetic images the features equal those of the Backbone of "
                "pytorch_example.ipynb (the first 9 children of a torchvision resnet50) with "
                "the same weights.",
                "Pretrained on RadImageNet: 1.35 million annotated CT, MRI and ultrasound images "
                "(3 modalities, 11 anatomies, 165 pathologic labels, neurologic pathology among "
                "them; the README of the repository). Whether images of a test set of TysirAI "
                "are among them is not known.",
                RESEARCH,
            ],
        ).save(folder)
        check_card(folder)
    print("RadImageNet-ResNet50", Path(staging) / "RadImageNet-ResNet50")


def stage_encoder(staging: Path) -> None:
    from cxr_models import staged, synthetic_images

    import tysirai
    import tysirai.packs.brain
    from tysirai.core.model import GraphModel
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set

    zero = tysirai.load(ZERO_SHOT).eval()
    source = zero.card
    model = GraphModel(encoder_graph())
    model.executor.node("pre").load_state_dict(zero.executor.node("pre").state_dict())
    model.executor.node("enc").load_state_dict(zero.executor.node("vis").state_dict())
    model.eval()
    images = synthetic_images()
    with torch.no_grad():
        ours = model(images=images)["features"]
        pixels = zero.executor.node("pre")(images=images)["pixels"]
        theirs = zero.executor.node("vis")(pixels=pixels)["embeddings"]
    if not torch.equal(ours, theirs):
        raise SystemExit(
            f"the features differ from {ZERO_SHOT}: {float((ours - theirs).abs().max())}"
        )
    with staged(Path(staging) / "BiomedCLIP") as partial:
        folder = model.save_pretrained(partial)
        make_fidelity_set(model, {"images": images}, folder / FIDELITY)
        make_card(
            folder,
            name="tysirai/BiomedCLIP",
            version="v1",
            licenses=source.licenses.model_dump(),
            lineage={
                "paper": source.lineage.paper,
                "original_code": source.lineage.original_code,
                "original_weights": source.lineage.original_weights,
                "training_data": [{"dataset": "PMC-15M", "role": "pretrain"}],
            },
            fidelity={"set": FIDELITY, "tolerances": {"features": {"atol": 1e-4}}},
            notes=[
                "An encoder: `features` is the L2-normalized image embedding of BiomedCLIP "
                "(512 values), the image encoder of tysirai/BiomedCLIP-ZeroShot-CXR@v2 without "
                "its prompt head. A linear probe (recipe probe/1) adds the classifier.",
                "Input: the image resized to 224 x 224 (bicubic) and normalized with the mean and "
                "std of open_clip, as tysirai/BiomedCLIP-ZeroShot-CXR@v2.",
                "Fidelity: on 8 synthetic images the features equal the vis:embeddings of "
                "tysirai/BiomedCLIP-ZeroShot-CXR@v2, whose fidelity set was checked against "
                "open_clip (its card).",
                "Pretrained on PMC-15M, figure and caption pairs of PubMed Central articles; "
                "whether images of a test set of TysirAI are among them is not known.",
                RESEARCH,
            ],
        ).save(folder)
        check_card(folder)
    print("BiomedCLIP", Path(staging) / "BiomedCLIP")


def check_fit(record: dict[str, Any]) -> None:
    """Stop unless the fit is of a brain recipe: the four training folds, no val split, the
    holdout by patient, the target and the three classes."""
    recipe = record["recipe"]
    train = [(s["dataset"], s["split"]) for s in recipe["data"]["train"]]
    if (
        train != [(DATASET, s) for s in TRAIN]
        or recipe["data"]["val"]
        or recipe.get("holdout_group") != "^([^/]+)/"
        or recipe["data"].get("target") != "tumor"
        or recipe["classes"] != 3
    ):
        raise SystemExit(f"the fit is not of a brain/figshare recipe: {train}")


def scores_note(result: dict[str, Any]) -> str:
    row = result["datasets"]["Figshare"]
    low, high = row["balanced_accuracy_interval"]
    rest = "".join(
        f", {METRIC_NAMES[m]} {row[m]:.3f}" for m in ("accuracy", "f1_macro") if m in row
    )
    return (
        f"Fold 1 (protocol {PROTOCOL}): balanced accuracy {row['balanced_accuracy']:.3f} (95% "
        f"interval {low:.3f} to {high:.3f}, by patient){rest}."
    )


def stage_probe(fit: Path, scores: Path, staging: Path, encoder_card: Path | None = None) -> None:
    from cxr_models import staged, synthetic_images
    from huggingface_hub import hf_hub_download

    import tysirai.packs.brain  # noqa: F401  (the label reader and the taxonomy)
    from tysirai.core.model import GraphModel
    from tysirai.eval.evaluator import model_identity
    from tysirai.eval.protocol import load_protocol
    from tysirai.hosts.names import parse_ref
    from tysirai.models.cards import ModelCard, check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set
    from tysirai.runs.store import RunStore, canonical_hash

    record = json.loads((fit / "probe.json").read_text(encoding="utf-8"))
    check_fit(record)
    result = json.loads(scores.read_text(encoding="utf-8"))
    if result.get("protocol") != PROTOCOL:
        raise SystemExit(f"{scores} is not a run of {PROTOCOL}")
    run = RunStore().get(str(result.get("id")))
    if run is None:
        raise SystemExit(f"the run {result.get('id')} of {scores} is not in the run store")
    if run.record["identity"].get("limit") is not None:
        raise SystemExit(f"the run {run.id} scored only the first samples")
    if run.record["identity"]["protocol"].get("sha256") != canonical_hash(
        load_protocol(PROTOCOL).identity()
    ):
        raise SystemExit(f"the run {run.id} scored another content of {PROTOCOL}")
    model_ref = record["recipe"]["model"]
    if encoder_card is None:
        ref = parse_ref(model_ref)
        source = ModelCard.load(
            hf_hub_download(ref.repo, "tysirai_card.yaml", revision=ref.version)
        )
        if (source.name, source.version) != (ref.repo, ref.version):
            raise SystemExit(f"the card of {ref} is that of {source.name}@{source.version}")
    elif model_ref.startswith("file://"):
        # an encoder staged but not yet published (BiomedCLIP): the fit read its folder
        source = ModelCard.load(encoder_card)
    else:
        raise SystemExit(f"--encoder-card is for a fit of a staged encoder, not of {model_ref}")
    encoder = source.name.split("/", 1)[1]
    if encoder not in RECIPES:
        raise SystemExit(f"{source.name} is not an encoder of the brain recipes")
    name = f"{encoder}-Figshare"
    folds = [
        {"dataset": DATASET, "role": "train", "benchmark": BENCHMARK, "fold": TRAIN.index(s) + 1,
         "part": "test"}
        for s in TRAIN
    ]  # fmt: skip
    pretrain = [d.model_dump(exclude_none=True) for d in source.lineage.training_data or []]
    external = [e.model_dump() for e in source.external] or None
    with staged(Path(staging) / name) as partial:
        shutil.copytree(fit / "model", partial, ignore=shutil.ignore_patterns("training.json"))
        model = GraphModel.from_pretrained(partial).eval()
        if run.record["identity"]["model"] != model_identity(model):
            raise SystemExit(f"the run {run.id} scored another model than {fit / 'model'}")
        make_fidelity_set(model, {"images": synthetic_images()}, partial / FIDELITY)
        make_card(
            partial,
            name=f"tysirai/{name}",
            version="v1",
            licenses={
                "code": source.licenses.code,
                "weights": source.licenses.weights,
                "training_data": f"{source.licenses.training_data}; CC-BY-4.0 (Figshare)",
            },
            lineage={
                "paper": source.lineage.paper,
                "original_code": source.lineage.original_code,
                "original_weights": source.lineage.original_weights,
                "training_data": [*pretrain, *folds],
            },
            fidelity={
                "set": FIDELITY,
                "tolerances": {
                    k: v for k, v in PROBE_TOLERANCES.items() if k in model.document.outputs
                },
            },
            external=external,
            notes=[
                f"The encoder {source.name}@{source.version} (unchanged) and a linear head for "
                "the tumor type (meningioma, glioma, pituitary tumor), fitted by the recipe "
                f"probe/1: src/tysirai/packs/brain/recipes/{RECIPES[encoder]}-figshare-v1.yaml.",
                "Head: scikit-learn logistic regression on standardized features (the "
                f"standardization folded into the head), C = {record['C']:g}, chosen by "
                f"{METRIC_NAMES[record['select']['metric']]} on {record['select']['rows']} rows of "
                "10% of the patients of folds 2 to 5 (seed "
                f"{record['recipe']['seed']}), then fitted on all {record['train_rows']} rows of "
                "the four folds. The encoder is frozen.",
                scores_note(result),
                *(
                    [
                        "The weights of the encoder are not hosted by TysirAI: the graph loads "
                        f"them from {', '.join(e['repository'] for e in external)} at a pinned "
                        "commit and checks their SHA-256. The model folder holds the linear head."
                    ]
                    if external
                    else ["The weights of the encoder are in the model folder."]
                ),
                RESEARCH,
            ],
        ).save(partial)
        check_card(partial)
    print(name, Path(staging) / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    enc = sub.add_parser("encoder")
    enc.add_argument("staging", type=Path)
    enc.add_argument("--radimagenet", type=Path, help="ResNet50.pt of the PyTorch release")
    probe = sub.add_parser("probe")
    probe.add_argument("fit", type=Path)
    probe.add_argument("scores", type=Path)
    probe.add_argument("staging", type=Path)
    probe.add_argument("--encoder-card", type=Path, help="card of an unpublished encoder")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).parent))  # scripts/cxr_models.py
    if args.command == "encoder" and args.radimagenet:
        stage_radimagenet(args.radimagenet, args.staging)
    elif args.command == "encoder":
        stage_encoder(args.staging)
    else:
        stage_probe(args.fit, args.scores, args.staging, args.encoder_card)


if __name__ == "__main__":
    main()
