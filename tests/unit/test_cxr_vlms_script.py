"""scripts/cxr_vlms.py: the graphs of the chest X-ray VLMs and their configs in the catalog."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from tysirai.core.model import GraphModel

SCRIPT = Path(__file__).parents[2] / "scripts" / "cxr_vlms.py"
_spec = importlib.util.spec_from_file_location("cxr_vlms", SCRIPT)
assert _spec is not None and _spec.loader is not None
cxr_vlms = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cxr_vlms)


def test_every_config_is_the_graph_of_its_entry() -> None:
    if not cxr_vlms.VLMS_FILE.exists():
        pytest.skip("the catalog has no configs/cxr/vlms.yaml")
    defaults, models = cxr_vlms.load_vlms()
    assert models
    for name, spec in models.items():
        config = json.loads((cxr_vlms.CONFIGS / name / "config.json").read_text(encoding="utf-8"))
        assert config == cxr_vlms.graph(defaults, spec), name
        args = config["nodes"]["score"]["args"]
        assert len(args["questions"]) == 14 and args["image_size"] == 448
        GraphModel(config)  # a valid graph: the node is built lazily, nothing is downloaded
