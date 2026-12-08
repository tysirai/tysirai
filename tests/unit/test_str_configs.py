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
CONFIGS = ROOT / "catalog" / "configs" / "str"
FIXTURES = ROOT / "tests" / "fixtures" / "dtr"
MODELS: dict[str, dict[str, Any]] = yaml.safe_load(
    (CONFIGS / "models.yaml").read_text(encoding="utf-8")
)["models"]
DTR = sorted(n for n, s in MODELS.items() if "hub" in s)
"""Models converted from DTR; the others are converted from their original release."""
ORIGINAL = sorted(set(MODELS) - set(DTR))
CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


VLMS: dict[str, dict[str, Any]] = yaml.safe_load(
    (CONFIGS / "vlms.yaml").read_text(encoding="utf-8")
)["models"]


def test_one_folder_per_model() -> None:
    folders = sorted(p.name for p in CONFIGS.iterdir() if p.is_dir())
    assert folders == sorted([*MODELS, *VLMS])
    assert set(MODELS).isdisjoint(VLMS)
    assert len(MODELS) == 19 and len(DTR) == 11
    assert "ASTER-STR" in MODELS and "LMIM-STR" not in MODELS
    for name in MODELS:
        files = {p.name for p in (CONFIGS / name).iterdir()}
        assert "config.json" in files and files <= {"config.json", "weight_map.yaml"}


def fixed(name: str) -> dict[str, Any]:
    """The DTR configuration of `name` with the fixes of models.yaml."""
    config = json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))
    for target, value in MODELS[name]["fixes"].items():
        module, _, arg = target.partition(".")
        config["modules"][module]["config"]["args"][arg] = value
    return config


@pytest.mark.parametrize("name", DTR)
def test_config_is_the_converted_dtr_config(name: str) -> None:
    conversion = from_dtr(fixed(name))
    text = (CONFIGS / name / "config.json").read_text(encoding="utf-8")
    assert text == conversion.document.to_json()
    assert conversion.notes == MODELS[name]["dtr_notes"]
    pytest.importorskip("torchvision")
    graph = Graph.build(load_document(CONFIGS / name / "config.json"))
    assert graph.document.task == "str/recognition"
    assert "text:labels" in graph.document.outputs


@pytest.mark.parametrize("name", sorted(MODELS))
def test_models_read_their_training_range(name: str) -> None:
    doc = load_document(CONFIGS / name / "config.json")
    (processor,) = [n for n in doc.nodes.values() if n.type == "str.ImageProcessor@1"]
    normalize = processor.args.get("normalize")
    if name == "DAN-STR" or name.startswith("MGP-STR"):
        assert normalize is None  # trained on [0, 1]
        if name == "DAN-STR":
            assert any("[0, 1]" in note for note in MODELS[name]["notes"])
    elif name.startswith("MAERec"):
        assert normalize == [IMAGENET_MEAN, IMAGENET_STD]  # MMOCR's data preprocessor
    elif name == "ABINet-Synth-STR":
        assert normalize == [IMAGENET_MEAN, IMAGENET_STD]  # the test transform of its repository
    elif name.startswith("CLIP4STR"):
        assert normalize == [CLIP_MEAN, CLIP_STD]  # the CLIP statistics of its test.py
    else:
        assert normalize == [0.5, 0.5]  # trained on [-1, 1]
    if MODELS[name].get("fixes"):
        assert any(note.startswith("Input range") for note in MODELS[name]["card_notes"])


@pytest.mark.parametrize("name", sorted(MODELS))
def test_metadata(name: str) -> None:
    spec = MODELS[name]
    assert spec.get("hub", f"Bekhouche/{name}") == f"Bekhouche/{name}"
    assert spec["kind"] in ("hosted", "rebuild")
    assert spec["code"].startswith("https://github.com/")
    assert spec["download"] and all(d["url"].startswith("https://") for d in spec["download"])
    files = [o["file"] for o in spec["originals"]]
    assert files and len(set(files)) == len(files)
    prefixes = [o.get("prefix") for o in spec["originals"]]
    assert len(files) == 1 or len(set(prefixes)) == len(prefixes)
    assert spec["paper"] != "" and spec["training_data"]
    assert all(note.strip() and "\n" not in note for note in spec["card_notes"])
    academic = any("only free for academic research" in n for n in spec["card_notes"])
    assert academic == (name in ("MORAN-STR", "DAN-STR"))
    assert spec["code_license"] == spec["weights_license"]
    if spec["kind"] == "rebuild":  # a license that forbids hosting: the card says why
        assert any("not redistributed" in n for n in spec["card_notes"])
    elif spec["weights_license"] == "unknown":  # no license: the card says so (owner's decision)
        assert any("has no license" in n for n in spec["card_notes"])
    else:
        assert spec["weights_license"] in ("Apache-2.0", "MIT")
        assert spec["copyright"].startswith("Copyright ")


@pytest.mark.parametrize("name", ORIGINAL)
def test_model_outside_dtr_has_a_weight_map_and_a_reference(name: str) -> None:
    """A model that was never in DTR is converted from its original checkpoint with its weight
    map, and its fidelity set comes from the original code (scripts/str_original.py)."""
    import importlib.util

    from tysirai.models.remap import WeightMap

    WeightMap.parse(yaml.safe_load((CONFIGS / name / "weight_map.yaml").read_text("utf-8")))
    reference = MODELS[name]["reference"]
    assert len(reference["commit"]) == 40
    path = ROOT / "scripts" / "str_original.py"
    spec = importlib.util.spec_from_file_location("str_original", path)
    assert spec is not None and spec.loader is not None
    runners = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runners)
    assert callable(getattr(runners, reference["runner"]))
    pytest.importorskip("transformers")
    Graph.build(load_document(CONFIGS / name / "config.json"))


def test_only_abinet_synth_is_rebuilt() -> None:
    assert [n for n, s in MODELS.items() if s["kind"] != "hosted"] == ["ABINet-Synth-STR"]


def test_vlm_graphs_are_those_of_vlms_yaml() -> None:
    """Every VLM graph is the one `scripts/str_vlms.py configs` writes, and builds."""
    import importlib.util

    from tysirai.core.graph import Graph

    spec = importlib.util.spec_from_file_location("str_vlms", ROOT / "scripts" / "str_vlms.py")
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    defaults, models = script.load_vlms()
    assert len(models) == 8
    for name, entry in models.items():
        config = json.loads((CONFIGS / name / "config.json").read_text(encoding="utf-8"))
        assert config == script.graph(defaults, entry), name
        Graph.build(config)
        args = config["nodes"]["generate"]["args"]
        assert args["dtype"] == "bfloat16" and args["max_new_tokens"] == 16
        assert config["nodes"]["parse"]["args"] == {"mode": "trim"}
        # only the model too large for one GPU is placed over several
        assert ("device_map" in args) == (name == "Qwen3-VL-32B-FP8-STR"), name
