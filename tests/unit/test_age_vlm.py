"""The age prompt and parser of VLM answers, and the graphs of the age VLMs."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

import tysirai.packs.age  # noqa: F401  (registers the parser)
from tysirai.core.graph import Graph
from tysirai.core.taxonomy import taxonomy_record
from tysirai.eval.evaluator import _numbers
from tysirai.packs.age.vlm import IntegerParser, parse_integer

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("answer", "value", "clean"),
    [
        ("35", 35.0, True),
        (" 35.\n", 35.0, True),
        ("The person is about 42 years old.", 42.0, False),
        ("25-30", 25.0, False),
        ("3.5", 3.0, False),
        ("I cannot tell.", math.nan, False),
        ("", math.nan, False),
    ],
)
def test_parse_integer(answer: str, value: float, clean: bool) -> None:
    got, ok = parse_integer(answer)
    assert (math.isnan(got) and math.isnan(value)) or got == value
    assert ok is clean


def test_parser_node_and_failures() -> None:
    out = IntegerParser()(text=["30", "no idea", "age: 7"])
    assert out["clean"].tolist() == [True, False, False]
    assert _numbers(out["years"], 3, "age:years") == [30.0, None, 7.0]  # NaN is a failure
    assert _numbers(torch.tensor([1.5]), 1, "x") == [1.5]


def _script():
    spec = importlib.util.spec_from_file_location("age_vlms", ROOT / "scripts" / "age_vlms.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_age_vlm_graphs_are_current_and_fit_the_vlm_blueprint() -> None:
    import tysirai.vlm.generate
    import tysirai.vlm.prompts  # noqa: F401

    script = _script()
    defaults, models = script.load_vlms()
    assert "GOT-OCR-2.0-Age" not in models  # it takes no instruction
    for name, spec in models.items():
        path = ROOT / "catalog" / "configs" / "age" / name / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        assert config == script.graph(defaults, spec), f"{name}: run age_vlms.py configs"
        record = taxonomy_record(Graph.build(config))
        assert record.task == "face/age/real" and record.blueprint == "vlm@1" and not record.misfit
    faces = script.drawn_faces()
    assert faces.shape == (8, 3, 224, 224) and faces.dtype == torch.uint8
