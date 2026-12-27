"""Stage RAD-DINO, a chest X-ray encoder, and its linear probe on NIH ChestX-ray14 (#363).

    python scripts/cxr_raddino.py encoder SNAPSHOT_DIR STAGING_DIR
    python scripts/cxr_raddino.py probe FIT_DIR SCORES_JSON ENCODER_DIR STAGING_DIR

`encoder`: `SNAPSHOT_DIR` is the Hub snapshot of microsoft/rad-dino at `COMMIT` (`config.json`,
`model.safetensors`, `preprocessor_config.json`). The script writes the model folder `RAD-DINO`
into `STAGING_DIR`: the graph (`cxr.CLIPPreprocess@1` at 518 with the mean and std of the
image processor of RAD-DINO, `cxr.DINOv2@1`), the weights (MIT), a fidelity set of 8 synthetic
chest X-ray images and the card. It first runs the original model (transformers
`AutoImageProcessor`, with its PIL backend, and `AutoModel`, the `pooler_output`, as the README
of RAD-DINO) on the same images and stops if the features differ by more than the tolerance.

`probe`: `FIT_DIR` is the output of `tysirai train` with
`src/tysirai/packs/cxr/recipes/rad-dino-nih14-v1.yaml` and `SCORES_JSON` the output of
`tysirai evaluate --protocol cxr/nih14@v1 --json` on `FIT_DIR/model`, and `ENCODER_DIR` the
staged `RAD-DINO` folder. The script checks that the fit is that of the recipe on the encoder
of `ENCODER_DIR` (same node, same weights) and that the run scored that model with the
protocol of the catalog on the whole test split, then writes the model folder
`RAD-DINO-NIH-CXR` with the scores of the run.

The pretraining set of RAD-DINO holds all 112,120 images of NIH ChestX-ray14 (the README, and
`training_images.csv` of the repository), the official test images included, without their
labels. The cards state it.

Built on: torch, transformers, and the nodes of `tysirai.packs.cxr`.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import torch

NAME = "RAD-DINO"
PROBE = "RAD-DINO-NIH-CXR"
REPO = "microsoft/rad-dino"
COMMIT = "110cbc18d5133582e320b43d53bf5c44e410c936"
PAPER = (
    "Perez-Garcia et al., Exploring scalable medical image encoders beyond text supervision, "
    "Nature Machine Intelligence, 2025, doi:10.1038/s42256-024-00965-w"
)
DATASET = "tysirai/NIH-ChestXray14-Cls@v1"
PROTOCOL = "cxr/nih14@v1"
PATIENT, HOLDOUT = r"(\d{8})_", 0.1  # the patient id of an NIH image name, and its share
RECIPE = "src/tysirai/packs/cxr/recipes/rad-dino-nih14-v1.yaml"
SIZE, MEAN, STD = 518, (0.5307,) * 3, (0.2583,) * 3
TOLERANCES = {"features": {"atol": 1e-3}}
PROBE_TOLERANCES = {"multilabel:logits": {"atol": 1e-3}, "multilabel:probs": {"atol": 1e-4}}
META = {  # keys of config.json that describe the file or the backbone API, not the network
    "architectures", "model_type", "out_features", "out_indices", "stage_names",
    "torch_dtype", "transformers_version", "reshape_hidden_states", "apply_layernorm",
}  # fmt: skip
PRETRAINING = (
    "Pretrained without labels (DINOv2) on 882,775 chest X-rays of MIMIC-CXR, CheXpert, "
    "NIH ChestX-ray14 (all 112,120 images, the official test split included), PadChest and "
    "BRAX (the README of microsoft/rad-dino). Scores on the NIH test split are therefore not "
    "those of an encoder that never saw the test images."
)
RESEARCH = "RAD-DINO is shared for research purposes only (its README); not for clinical use."
VERSION = "v2"  # v1: the same files; its card named the NIH pretraining images only in a note
NIH = "tysirai/NIH-ChestXray14-Cls"  # no version: all releases hold the 112,120 images
PRETRAIN = [  # the pretraining set of the README; NIH by its dataset name, so boards see it
    {"dataset": d, "role": "pretrain"} for d in ("MIMIC-CXR", "CheXpert", NIH, "PadChest", "BRAX")
]


def graph(config: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "graph/1",
        "task": "medical/chest_xray/embedding",
        "inputs": {"images": "image"},
        "nodes": {
            "pre": {"type": "cxr.CLIPPreprocess@1",
                    "args": {"size": SIZE, "mean": list(MEAN), "std": list(STD)},
                    "inputs": {"images": "images"}},
            "enc": {"type": "cxr.DINOv2@1", "args": {"config": config},
                    "inputs": {"pixels": "pre:pixels"}},
        },
        "outputs": {"features": "enc:features"},
    }  # fmt: skip


def check_processor(snapshot: Path) -> None:
    """Stop unless the image processor of the snapshot is the preprocessing of the graph."""
    p = json.loads((snapshot / "preprocessor_config.json").read_text(encoding="utf-8"))
    want = {
        "image_processor_type": "BitImageProcessor",
        "size": {"shortest_edge": SIZE},
        "crop_size": {"height": SIZE, "width": SIZE},
        "do_center_crop": True,
        "do_normalize": True,
        "image_mean": list(MEAN),
        "image_std": list(STD),
        "resample": 3,  # PIL bicubic
    }
    found = {k: p.get(k) for k in want}
    if found != want:
        raise SystemExit(f"the image processor is not the one of the graph: {found}")


def original(snapshot: Path, images: torch.Tensor) -> torch.Tensor:
    """The features of the original model, as its README computes them."""
    from torchvision.transforms.functional import to_pil_image
    from transformers import AutoImageProcessor, AutoModel

    # the PIL image processor, as with the transformers of the README (4.x); transformers 5
    # loads a torchvision one by default, whose bicubic resize differs by about 2 grey levels
    try:
        processor = AutoImageProcessor.from_pretrained(snapshot, backend="pil")
    except TypeError:  # transformers 4: no backend argument, and PIL is the default
        processor = AutoImageProcessor.from_pretrained(snapshot, use_fast=False)
    model = AutoModel.from_pretrained(snapshot).eval()
    batch = processor([to_pil_image(image) for image in images], return_tensors="pt")
    with torch.inference_mode():
        return model(**batch).pooler_output


def check_features(ours: torch.Tensor, want: torch.Tensor) -> float:
    diff = float((ours - want).abs().max())
    finite = bool(ours.isfinite().all() and want.isfinite().all())
    if not finite or not diff <= TOLERANCES["features"]["atol"]:
        raise SystemExit("the features differ from the original model, or are not finite")
    return diff


def stage_encoder(snapshot: Path, staging: Path) -> None:
    from cxr_models import staged, synthetic_images  # scripts/cxr_models.py, next to this one
    from transformers import Dinov2Model

    from tysirai.core.model import GraphModel
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set
    from tysirai.packs import cxr  # noqa: F401  (registers the nodes)

    if Path(snapshot).resolve().name != COMMIT:  # a Hub snapshot folder is named by its commit
        raise SystemExit(f"{snapshot} is not the snapshot of {REPO} at {COMMIT}")
    check_processor(snapshot)
    images = synthetic_images()
    want = original(snapshot, images)
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    model = GraphModel(graph({k: v for k, v in config.items() if k not in META}))
    loaded = Dinov2Model.from_pretrained(snapshot).state_dict()
    state = {f"executor.nodes.enc.net.{k}": v for k, v in loaded.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or missing:
        raise SystemExit(f"missing {missing}, unexpected {unexpected}")
    with torch.inference_mode():
        ours = model.eval()(images=images)["features"]
    diff = check_features(ours, want)
    print(f"features {tuple(ours.shape)}, max difference to the original {diff:.2e}")
    with staged(Path(staging) / NAME) as partial:
        folder = model.save_pretrained(partial)
        make_fidelity_set(model, {"images": images}, folder / "fidelity")
        make_card(
            folder,
            name=f"tysirai/{NAME}",
            version=VERSION,
            licenses={"code": "Apache-2.0", "weights": "MIT", "training_data": "mixed"},
            lineage={
                "paper": PAPER,
                "original_code": f"https://huggingface.co/{REPO}",
                "original_weights": f"https://huggingface.co/{REPO}/resolve/{COMMIT}/"
                "model.safetensors",
                "training_data": PRETRAIN,
            },
            fidelity={"set": "fidelity", "tolerances": TOLERANCES},
            notes=[
                "An encoder: `features` is the class token after the last layer norm (768 "
                "values), the image embedding that the README of microsoft/rad-dino recommends "
                "for a classifier. A linear probe (recipe probe/1) adds the classifier.",
                "Input: the image as RGB, its shorter side resized to 518 (PIL bicubic), "
                "center cropped to 518 x 518, normalized with mean 0.5307 and std 0.2583, as "
                "the image processor of the repository.",
                PRETRAINING,
                f"Fidelity: the features match the original model (transformers AutoModel and "
                f"AutoImageProcessor, {REPO} at {COMMIT[:8]}) within {diff:.1e} on the "
                "fidelity set.",
                "Weights: MIT, Copyright (c) Microsoft Corporation; hosted unchanged.",
                RESEARCH,
            ],
        ).save(folder)
        check_card(folder)
    print(NAME, Path(staging) / NAME)


def check_fit(record: dict[str, Any], graph_doc: dict[str, Any]) -> None:
    """Stop unless the fit is the one of the recipe: NIH train_val with a holdout by patient,
    the 14 findings as multi-label targets, and the RAD-DINO encoder."""
    recipe = record["recipe"]
    train = [(s["dataset"], s["split"]) for s in recipe["data"]["train"]]
    if train != [(DATASET, "train_val")] or recipe["data"]["val"]:
        raise SystemExit(f"the fit was trained on {train}, not on the train_val split of NIH")
    if recipe["labels"] != "multilabel" or recipe["classes"] != 14:
        raise SystemExit("the fit is not a probe of the 14 findings")
    if (recipe.get("holdout_group"), recipe.get("holdout")) != (PATIENT, HOLDOUT):
        raise SystemExit(f"the fit did not choose C on {HOLDOUT:.0%} of the patients")
    enc = graph_doc.get("nodes", {}).get("enc", {})
    if enc.get("type") != "cxr.DINOv2@1":
        raise SystemExit(f"the fit is of the encoder {enc.get('type')}, not {NAME}")


def check_encoder(fit: Any, encoder: Any) -> None:
    """Stop unless the encoder of the fit is the staged RAD-DINO: same node, same weights."""
    if fit.document.nodes["enc"] != encoder.document.nodes["enc"]:
        raise SystemExit(f"the encoder of the fit is not the staged {NAME}")
    prefix = "executor.nodes.enc."
    ours = {k: v for k, v in fit.state_dict().items() if k.startswith(prefix)}
    want = {k: v for k, v in encoder.state_dict().items() if k.startswith(prefix)}
    if ours.keys() != want.keys() or any(not torch.equal(ours[k], want[k]) for k in want):
        raise SystemExit(f"the encoder weights of the fit are not those of the staged {NAME}")


def scores_note(result: dict[str, Any]) -> str:
    rows = list(result["datasets"].values())
    if len(rows) != 1:
        raise SystemExit("expected the scores of one dataset")
    row = rows[0]
    low, high = row["auroc_mean_interval"]
    return (
        f"NIH ChestX-ray14 official test split (protocol {PROTOCOL}): mean AUROC of the 14 "
        f"findings {row['auroc_mean']:.3f} (95% interval {low:.3f} to {high:.3f})."
    )


def stage_probe(fit: Path, scores: Path, encoder: Path, staging: Path) -> None:
    from cxr_models import staged, synthetic_images

    from tysirai.core.model import GraphModel
    from tysirai.eval.evaluator import model_identity
    from tysirai.eval.protocol import load_protocol
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set
    from tysirai.packs import cxr  # noqa: F401  (registers the nodes)
    from tysirai.runs.store import RunStore, canonical_hash

    record = json.loads((fit / "probe.json").read_text(encoding="utf-8"))
    check_fit(record, json.loads((fit / "model" / "config.json").read_text(encoding="utf-8")))
    result = json.loads(scores.read_text(encoding="utf-8"))
    if result.get("protocol") != PROTOCOL:
        raise SystemExit(f"{scores} is not a run of {PROTOCOL}")
    run = RunStore().get(str(result.get("id")))
    if run is None:
        raise SystemExit(f"the run {result.get('id')} of {scores} is not in the run store")
    if run.record["identity"].get("limit") is not None:
        raise SystemExit(f"the run {run.id} scored only the first samples of each dataset")
    # the protocol of the catalog, whose datasets are the official test split
    if run.record["identity"]["protocol"]["sha256"] != canonical_hash(
        load_protocol(PROTOCOL).identity()
    ):
        raise SystemExit(f"the run {run.id} used another protocol than {PROTOCOL} of the catalog")
    with staged(Path(staging) / PROBE) as partial:
        shutil.copytree(fit / "model", partial, ignore=shutil.ignore_patterns("training.json"))
        model = GraphModel.from_pretrained(partial).eval()
        check_encoder(model, GraphModel.from_pretrained(encoder))
        if run.record["identity"]["model"] != model_identity(model):
            raise SystemExit(f"the run {run.id} scored another model than {fit / 'model'}")
        make_fidelity_set(model, {"images": synthetic_images()}, partial / "fidelity")
        make_card(
            partial,
            name=f"tysirai/{PROBE}",
            version=VERSION,
            licenses={
                "code": "Apache-2.0",
                "weights": "MIT",
                "training_data": "NIH Clinical Center terms",
            },
            lineage={
                "paper": PAPER,
                "original_code": f"https://huggingface.co/{REPO}",
                "original_weights": f"https://huggingface.co/{REPO}/resolve/{COMMIT}/"
                "model.safetensors",
                "training_data": [
                    *PRETRAIN,
                    {
                        "dataset": DATASET,
                        "role": "train",
                        "benchmark": "cxr/nih14-official@v1",
                        "part": "train",
                    },
                ],
            },
            fidelity={"set": "fidelity", "tolerances": PROBE_TOLERANCES},
            notes=[
                f"The encoder tysirai/{NAME}@{VERSION} (unchanged) and a linear head for the 14 "
                f"findings of NIH ChestX-ray14, fitted by the TysirAI recipe probe/1: {RECIPE}.",
                "Head: one scikit-learn logistic regression per finding on standardized "
                f"features (the standardization folded into the head), C = {record['C']:g}, "
                f"trained on the official train_val split ({record['train_rows']:,} images); "
                "C chosen by the mean AUROC on a holdout of 10% of the train_val images, drawn "
                "as whole patients. The encoder is frozen.",
                scores_note(run.metrics),  # the scores the run wrote, not those of the file
                PRETRAINING,
                RESEARCH,
            ],
        ).save(partial)
        check_card(partial)
    print(PROBE, Path(staging) / PROBE)


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "encoder":
        stage_encoder(Path(args[0]), Path(args[1]))
    elif command == "probe":
        stage_probe(Path(args[0]), Path(args[1]), Path(args[2]), Path(args[3]))
    else:
        raise SystemExit(__doc__)
