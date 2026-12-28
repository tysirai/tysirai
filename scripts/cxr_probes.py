"""Stage a linear probe on NIH ChestX-ray14 of an encoder of the Hub.

    python scripts/cxr_probes.py FIT_DIR EVAL_JSON STAGING_DIR

`FIT_DIR` is the output of `tysirai train` with one of the recipes of `RECIPES`, `EVAL_JSON` the
output of `tysirai evaluate --protocol cxr/nih14@v1 --json` on `FIT_DIR/model`. The script checks
that the fit is that of the recipe and that the run of the run store scored this model with this
content of the protocol on the whole test split, then writes `<encoder>-NIH-CXR`: the model
folder without the weights of the encoder (`scripts/brain_models.py`), a fidelity set of 8
synthetic images and the card, whose lineage, licenses and external weights come from the card of
the encoder. RAD-DINO has its own script, `scripts/cxr_raddino.py`.

Built on: torch, the nodes of `tysirai.packs.cxr`, `scripts/cxr_models.py` (staging, images) and
`scripts/brain_models.py` (a folder without the weights of its encoder).
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))  # the scripts next to this one

DATASET = "tysirai/NIH-ChestXray14-Cls@v1"
BENCHMARK = "cxr/nih14-official@v1"
PROTOCOL = "cxr/nih14@v1"
FOLDER = "src/tysirai/packs/cxr/recipes"
RECIPES = {"BiomedCLIP": "biomedclip", "DINOv2-ViT-L": "dinov2-vitl", "ViT-L-IN21k": "vitl-in21k"}
RESEARCH = "Research use only; not for diagnosis."


def check_fit(record: dict[str, Any]) -> tuple[str, str]:
    """The encoder and the recipe file of a fit. Stops unless the fit is of that recipe."""
    from tysirai.train.probe import load_probe_recipe

    encoder = record["recipe"]["model"].split("/", 1)[-1].split("@")[0]
    if encoder not in RECIPES:
        raise SystemExit(f"{encoder} is not an encoder of the recipes of this script")
    recipe = f"{FOLDER}/{RECIPES[encoder]}-nih14-v1.yaml"
    want = load_probe_recipe(Path(__file__).parents[1] / recipe).model_dump(mode="json")
    if record["recipe"] != want:
        keys = [k for k in want if record["recipe"].get(k) != want[k]]
        raise SystemExit(f"the fit is not of {recipe}: it differs in {', '.join(keys)}")
    return encoder, recipe


def stage(fit: Path, scores: Path, staging: Path) -> None:
    from brain_models import ENCODER_WEIGHTS, check_rebuild, without_encoder
    from cxr_models import staged, synthetic_images
    from cxr_raddino import PROBE_TOLERANCES, scores_note
    from huggingface_hub import hf_hub_download

    from tysirai.core.model import GraphModel
    from tysirai.eval.evaluator import model_identity
    from tysirai.eval.protocol import load_protocol
    from tysirai.hosts.names import parse_ref
    from tysirai.models.cards import ModelCard, check_card, make_card
    from tysirai.models.fidelity import make_fidelity_set
    from tysirai.packs import cxr  # noqa: F401  (registers the nodes)
    from tysirai.runs.store import RunStore, canonical_hash

    record = json.loads((fit / "probe.json").read_text(encoding="utf-8"))
    encoder, recipe = check_fit(record)
    result = json.loads(scores.read_text(encoding="utf-8"))
    run = RunStore().get(str(result.get("id")))
    if run is None:
        raise SystemExit(f"the run {result.get('id')} of {scores} is not in the run store")
    identity = run.record["identity"]
    if identity.get("limit") is not None:
        raise SystemExit(f"the run {run.id} scored only the first samples")
    if identity["protocol"].get("sha256") != canonical_hash(load_protocol(PROTOCOL).identity()):
        raise SystemExit(f"the run {run.id} did not score the content of {PROTOCOL}")
    ref = parse_ref(record["recipe"]["model"])
    source = ModelCard.load(hf_hub_download(ref.repo, "tysirai_card.yaml", revision=ref.version))
    external = [e.model_dump() for e in source.external] or None
    if external is None and encoder not in ENCODER_WEIGHTS:
        raise SystemExit(f"no source for the weights of {encoder}")
    pretrain = [d.model_dump(exclude_none=True) for d in source.lineage.training_data or []]
    train = {"dataset": DATASET, "role": "train", "benchmark": BENCHMARK, "part": "train"}
    name = f"{encoder}-NIH-CXR"
    with staged(Path(staging) / name) as partial:
        shutil.copytree(fit / "model", partial, ignore=shutil.ignore_patterns("training.json"))
        model = GraphModel.from_pretrained(partial).eval()
        if identity["model"] != model_identity(model):
            raise SystemExit(f"the run {run.id} scored another model than {fit / 'model'}")
        make_fidelity_set(model, {"images": synthetic_images()}, partial / "fidelity")
        remap = None if external else without_encoder(partial, encoder)
        if remap:
            weights = (
                "The weights of the encoder are not in this repository: the first load downloads "
                f"them from {remap['sources'][0]['url'].split('/resolve/')[0]} at a pinned "
                "commit, checks their SHA-256 and makes model.safetensors. head.safetensors "
                "holds the linear head. It needs TysirAI v0.1.7 or later."
            )
        else:
            weights = (
                "The weights of the encoder are not hosted by TysirAI: the graph loads them from "
                f"{', '.join(e['repository'] for e in external or [])} at a pinned commit and "
                "checks their SHA-256. The model folder holds the linear head."
            )
        make_card(
            partial,
            name=f"tysirai/{name}",
            version="v1",
            licenses={
                "code": source.licenses.code,
                "weights": source.licenses.weights,
                "training_data": f"{source.licenses.training_data}; NIH Clinical Center terms",
            },
            lineage={
                "paper": source.lineage.paper,
                "original_code": source.lineage.original_code,
                "original_weights": source.lineage.original_weights,
                "training_data": [*pretrain, train],
            },
            fidelity={"set": "fidelity", "tolerances": PROBE_TOLERANCES},
            external=external,
            rebuild=remap,
            notes=[
                f"The encoder {source.name}@{source.version} (unchanged) and a linear head for "
                "the 14 findings of NIH ChestX-ray14, fitted by the TysirAI recipe probe/1: "
                f"{recipe}.",
                "Head: one scikit-learn logistic regression per finding on standardized features "
                f"(the standardization folded into the head), C = {record['C']:g}, trained on "
                f"the official train_val split ({record['train_rows']:,} images); C chosen by "
                "the mean AUROC on a holdout of 10% of the train_val images, drawn as whole "
                "patients. The encoder is frozen.",
                scores_note(run.metrics)
                + " The interval resamples images; a board resamples whole patients, so its "
                "interval is wider.",
                weights,
                RESEARCH,
            ],
        ).save(partial)
        check_card(partial)
        if remap:
            check_rebuild(partial, encoder)
    print(name, Path(staging) / name)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    stage(*map(Path, sys.argv[1:]))
