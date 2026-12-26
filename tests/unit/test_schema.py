"""Graph document: parsing, strictness, JSON Schema."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from tysirai.core.schema import GraphDocument, SchemaError, json_schema, load_document

ROOT = Path(__file__).resolve().parents[2]


def test_parse_json_and_yaml(tmp_path: Path, classifier_doc: dict) -> None:
    j = tmp_path / "g.json"
    y = tmp_path / "g.yaml"
    j.write_text(json.dumps(classifier_doc), encoding="utf-8")
    y.write_text(yaml.safe_dump(classifier_doc), encoding="utf-8")
    a, b = load_document(j), load_document(y)
    assert isinstance(a, GraphDocument)
    assert a == b
    assert a.nodes["head"].type == "cls.LinearHead@1"
    for path in (j, y):  # a byte order mark, as some Windows editors write
        path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
        assert load_document(path) == a


def test_roundtrip(classifier_doc: dict) -> None:
    doc = load_document(classifier_doc)
    assert load_document(json.loads(doc.to_json())) == doc
    assert doc.to_dict()["schema"] == "graph/1"


def test_unknown_field_names_node_and_field(classifier_doc: dict) -> None:
    classifier_doc["nodes"]["head"]["argz"] = {}
    with pytest.raises(SchemaError) as exc:
        load_document(classifier_doc)
    assert any("nodes.head.argz" in e for e in exc.value.errors)


def test_unknown_top_level_field(classifier_doc: dict) -> None:
    classifier_doc["order"] = ["proj", "head"]
    with pytest.raises(SchemaError, match="order"):
        load_document(classifier_doc)


def test_missing_schema(classifier_doc: dict) -> None:
    del classifier_doc["schema"]
    with pytest.raises(SchemaError, match="schema"):
        load_document(classifier_doc)


@pytest.mark.parametrize("ref", ["head:", ":x", "a b", "head:out:extra:"])
def test_malformed_binding(classifier_doc: dict, ref: str) -> None:
    classifier_doc["nodes"]["head"]["inputs"]["features"] = ref
    with pytest.raises(SchemaError, match=r"nodes\.head\.inputs"):
        load_document(classifier_doc)


def test_output_must_be_node_port(classifier_doc: dict) -> None:
    classifier_doc["outputs"]["cls:logits"] = "head"
    with pytest.raises(SchemaError, match="outputs"):
        load_document(classifier_doc)


def test_graph_node_needs_source(classifier_doc: dict) -> None:
    classifier_doc["nodes"]["sub"] = {"type": "graph"}
    with pytest.raises(SchemaError, match="source"):
        load_document(classifier_doc)


def test_param_must_name_a_node(classifier_doc: dict) -> None:
    classifier_doc["params"] = {"t": "nothere.threshold"}
    with pytest.raises(SchemaError, match="unknown node"):
        load_document(classifier_doc)


def test_runtime_section(classifier_doc: dict) -> None:
    classifier_doc["runtime"] = {
        "edges": {"act:out": {"policy": "BATCH", "max": 64, "timeout_ms": 5}},
        "taps": ["head:probs"],
    }
    doc = load_document(classifier_doc)
    assert doc.runtime is not None
    assert doc.runtime.edges["act:out"].policy == "BATCH"
    classifier_doc["runtime"]["edges"]["act:out"]["policy"] = "RANDOM"
    with pytest.raises(SchemaError, match=r"runtime\.edges"):
        load_document(classifier_doc)


def test_committed_json_schema_is_current() -> None:
    committed = json.loads((ROOT / "docs" / "schema" / "graph-1.json").read_text(encoding="utf-8"))
    assert committed == json_schema(), "run: python -m tysirai.core.schema.export"


def test_yaml_value_that_is_not_json(tmp_path: Path, classifier_doc: dict) -> None:
    text = yaml.safe_dump(classifier_doc) + "task: cls/toy\n"
    text = text.replace("in_features: 16", "in_features: 16\n      start: 2026-01-01")
    path = tmp_path / "g.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SchemaError) as exc:
        load_document(path)
    assert any(
        e.startswith("nodes.proj.args.start: a value of type date") for e in exc.value.errors
    )


def test_trailing_newline_is_rejected(classifier_doc: dict) -> None:
    classifier_doc["nodes"]["head"]["inputs"]["features"] = "act:out\n"
    with pytest.raises(SchemaError, match="invalid binding"):
        load_document(classifier_doc)


def test_every_bad_binding_is_reported(classifier_doc: dict) -> None:
    classifier_doc["nodes"]["head"]["inputs"] = {"left": "bad ref", "right": "also bad"}
    with pytest.raises(SchemaError) as exc:
        load_document(classifier_doc)
    assert sum("invalid binding" in e for e in exc.value.errors) == 2


def test_recursive_yaml_alias_is_reported(tmp_path: Path, classifier_doc: dict) -> None:
    text = yaml.safe_dump(classifier_doc).replace(
        "in_features: 16", "in_features: 16\n      loop: &loop [*loop]"
    )
    path = tmp_path / "g.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(SchemaError) as exc:
        load_document(path)
    assert any("contains itself" in e for e in exc.value.errors)


def test_shared_yaml_alias_is_valid(tmp_path: Path, classifier_doc: dict) -> None:
    text = yaml.safe_dump(classifier_doc).replace(
        "in_features: 16", "in_features: 16\n      a: &v [1, 2]\n      b: *v"
    )
    path = tmp_path / "g.yaml"
    path.write_text(text, encoding="utf-8")
    doc = load_document(path)
    assert doc.nodes["proj"].args["b"] == [1, 2]


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_non_finite_float_is_rejected(classifier_doc: dict, value: float) -> None:
    classifier_doc["nodes"]["proj"]["args"]["scale"] = value
    with pytest.raises(SchemaError, match=r"nodes\.proj\.args\.scale: .* not a valid JSON number"):
        load_document(classifier_doc)
