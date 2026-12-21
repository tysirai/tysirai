"""RAD-DINO in the chest X-ray pack (#363), on a small DINOv2: the encoder node against
transformers, the recipe of its probe, and the checks of scripts/cxr_raddino.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch

from tysirai.core.model import GraphModel
from tysirai.packs import cxr  # noqa: F401  (registers the nodes)
from tysirai.train.probe import load_probe_recipe

pytest.importorskip("transformers")
pytest.importorskip("torchvision")

ROOT = Path(__file__).parents[2]
SCRIPT = ROOT / "scripts" / "cxr_raddino.py"
_spec = importlib.util.spec_from_file_location("cxr_raddino", SCRIPT)
assert _spec is not None and _spec.loader is not None
cxr_raddino = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cxr_raddino)

SMALL = {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
         "intermediate_size": 64, "image_size": 56, "patch_size": 14}  # fmt: skip


def test_the_encoder_gives_the_pooler_output_of_transformers() -> None:
    from transformers import Dinov2Config, Dinov2Model

    graph = cxr_raddino.graph(SMALL)
    graph["nodes"]["pre"]["args"]["size"] = 56
    model = GraphModel(graph).eval()
    original = Dinov2Model(Dinov2Config(**SMALL)).eval()
    state = {f"executor.nodes.enc.net.{k}": v for k, v in original.state_dict().items()}
    model.load_state_dict(state)
    images = torch.randint(0, 256, (2, 3, 70, 60), dtype=torch.uint8)
    with torch.inference_mode():
        ours = model(images=images)["features"]
        pixels = model.executor.node("pre")(images=images)["pixels"]
        want = original(pixel_values=pixels).pooler_output
    assert ours.shape == (2, 32) and torch.equal(ours, want)


def test_the_recipe_is_a_multilabel_probe_by_patient() -> None:
    recipe = load_probe_recipe(ROOT / cxr_raddino.RECIPE)
    assert recipe.model == f"tysirai/{cxr_raddino.NAME}@v1"
    assert (recipe.labels, recipe.select, recipe.classes) == ("multilabel", "auroc_mean", 14)
    assert recipe.data.train[0].dataset == cxr_raddino.DATASET
    assert recipe.data.train[0].split == "train_val" and not recipe.data.val


def test_a_probe_is_staged_only_with_the_fit_of_its_recipe() -> None:
    recipe: dict[str, Any] = load_probe_recipe(ROOT / cxr_raddino.RECIPE).model_dump(mode="json")
    graph = {"nodes": {"enc": {"type": "cxr.DINOv2@1"}}}
    cxr_raddino.check_fit({"recipe": recipe}, graph)
    bad: list[tuple[dict[str, Any], dict[str, Any]]] = [
        ({**recipe, "holdout_group": None}, graph),  # holdout by image
        ({**recipe, "holdout_group": "(.*)"}, graph),  # one group per image
        ({**recipe, "holdout": 0.5}, graph),
        ({**recipe, "classes": 13}, graph),
        (
            {
                **recipe,
                "data": {
                    **recipe["data"],
                    "train": [{**recipe["data"]["train"][0], "split": "test"}],
                },
            },
            graph,
        ),  # the test split
        (recipe, {"nodes": {"enc": {"type": "histo.DINOv2@1"}}}),  # another encoder
    ]
    for record, doc in bad:
        with pytest.raises(SystemExit):
            cxr_raddino.check_fit({"recipe": record}, doc)


def test_the_probe_needs_the_staged_encoder() -> None:
    from transformers import Dinov2Config, Dinov2Model

    encoder = GraphModel(cxr_raddino.graph(SMALL))
    same = GraphModel(cxr_raddino.graph(SMALL))
    same.load_state_dict(encoder.state_dict())
    cxr_raddino.check_encoder(same, encoder)
    other = GraphModel(cxr_raddino.graph(SMALL))  # the same node, other weights
    other.executor.node("enc").net = Dinov2Model(Dinov2Config(**SMALL))
    with pytest.raises(SystemExit):
        cxr_raddino.check_encoder(other, encoder)
    with pytest.raises(SystemExit):  # another configuration
        cxr_raddino.check_encoder(
            GraphModel(cxr_raddino.graph({**SMALL, "hidden_size": 64})), encoder
        )


def test_the_scores_note() -> None:
    result = {"datasets": {"NIH": {"auroc_mean": 0.8123, "auroc_mean_interval": [0.8, 0.82]}}}
    assert cxr_raddino.scores_note(result) == (
        "NIH ChestX-ray14 official test split (protocol cxr/nih14@v1): mean AUROC of the 14 "
        "findings 0.812 (95% interval 0.800 to 0.820)."
    )
