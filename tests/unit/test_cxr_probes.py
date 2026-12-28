"""The recipes of the probes on NIH ChestX-ray14 and the check of scripts/cxr_probes.py."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from tysirai.train.probe import load_probe_recipe

ROOT = Path(__file__).parents[2]
_spec = importlib.util.spec_from_file_location("cxr_probes", ROOT / "scripts" / "cxr_probes.py")
assert _spec is not None and _spec.loader is not None
cxr_probes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cxr_probes)


@pytest.mark.parametrize("encoder", cxr_probes.RECIPES)
def test_a_probe_is_staged_only_with_the_fit_of_its_recipe(encoder: str) -> None:
    path = f"{cxr_probes.FOLDER}/{cxr_probes.RECIPES[encoder]}-nih14-v1.yaml"
    recipe: dict[str, Any] = load_probe_recipe(ROOT / path).model_dump(mode="json")
    train = recipe["data"]["train"]
    assert [(s["dataset"], s["split"]) for s in train] == [(cxr_probes.DATASET, "train_val")]
    assert recipe["holdout_group"] and not recipe["data"]["val"]  # C is chosen by patient
    assert cxr_probes.check_fit({"recipe": recipe}) == (encoder, path)
    other = {**recipe, "data": {**recipe["data"], "train": [{**train[0], "split": "test"}]}}
    with pytest.raises(SystemExit, match="differs in data"):
        cxr_probes.check_fit({"recipe": other})
    with pytest.raises(SystemExit, match="not an encoder"):
        cxr_probes.check_fit({"recipe": {**recipe, "model": "tysirai/RAD-DINO@v1"}})
