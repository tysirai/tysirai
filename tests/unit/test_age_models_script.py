"""The cards of the classical age models name the benchmark parts of their recipes."""

import importlib.util
from pathlib import Path

import pytest
import yaml

from tysirai.catalog.benchmarks import load_benchmark

ROOT = Path(__file__).parents[2]
RECIPES = ROOT / "src" / "tysirai" / "packs" / "age" / "recipes"


@pytest.mark.parametrize("name", ["lbp-bsif-svr.yaml", "pml-svr.yaml"])
def test_every_training_split_has_its_part(name):
    spec = importlib.util.spec_from_file_location("age_models", ROOT / "scripts" / "age_models.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    splits = yaml.safe_load((RECIPES / name).read_text(encoding="utf-8"))["data"]["train"]
    for split, item in zip(splits, script.trained_on(splits), strict=True):
        benchmark = load_benchmark(item["benchmark"])
        assert benchmark.dataset == split["dataset"] == item["dataset"]
        assert benchmark.part(item["part"]).official == split["split"]
