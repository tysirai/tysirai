"""The STR model configurations of configs/str/ and their metadata, configs/str/models.yaml."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from tysirai.core.compat.dtr import from_dtr
from tysirai.core.graph import Graph
from tysirai.core.schema import load_document

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs" / "str"
FIXTURES = ROOT / "tests" / "fixtures" / "dtr"
MODELS: dict[str, dict[str, Any]] = yaml.safe_load(
    (CONFIGS / "models.yaml").read_text(encoding="utf-8")
)["models"]


def test_one_folder_per_model() -> None:
    folders = sorted(p.name for p in CONFIGS.iterdir() if p.is_dir())
    assert folders == sorted(MODELS)
    assert len(MODELS) == 10
    assert {"ASTER-STR", "LMIM-STR"}.isdisjoint(MODELS)
    for name in MODELS:
        files = {p.name for p in (CONFIGS / name).iterdir()}
        assert "config.json" in files and files <= {"config.json", "weight_map.yaml"}


@pytest.mark.parametrize("name", sorted(MODELS))
def test_config_is_the_converted_dtr_config(name: str) -> None:
    conversion = from_dtr(json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8")))
    text = (CONFIGS / name / "config.json").read_text(encoding="utf-8")
    assert text == conversion.document.to_json()
    assert conversion.notes == MODELS[name]["dtr_notes"]
    pytest.importorskip("torchvision")
    graph = Graph.build(load_document(CONFIGS / name / "config.json"))
    assert graph.document.task == "str/recognition"
    assert "text:labels" in graph.document.outputs


def test_dan_reads_its_training_range() -> None:
    doc = load_document(CONFIGS / "DAN-STR" / "config.json")
    assert doc.nodes["processing"].args["normalize"] is None
    assert any("[0, 1]" in note for note in MODELS["DAN-STR"]["notes"])


@pytest.mark.parametrize("name", sorted(MODELS))
def test_metadata(name: str) -> None:
    spec = MODELS[name]
    assert spec["hub"] == f"Bekhouche/{name}"
    assert spec["kind"] in ("hosted", "rebuild")
    assert spec["code"].startswith("https://github.com/")
    assert spec["download"] and all(d["url"].startswith("https://") for d in spec["download"])
    files = [o["file"] for o in spec["originals"]]
    assert files and len(set(files)) == len(files)
    prefixes = [o.get("prefix") for o in spec["originals"]]
    assert len(files) == 1 or len(set(prefixes)) == len(prefixes)
    assert spec["paper"] != "" and spec["training_data"]
    if spec["kind"] == "hosted":
        assert spec["code_license"] == spec["weights_license"]
        assert spec["weights_license"] in ("Apache-2.0", "MIT")
        assert spec["copyright"].startswith("Copyright (c) ")
    else:
        assert spec["weights_license"] == "unknown"


def test_only_srn_is_rebuilt() -> None:
    assert [n for n, s in MODELS.items() if s["kind"] == "rebuild"] == ["ResNet-TEncoder-SRN-STR"]
