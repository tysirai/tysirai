"""Schema migrations."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tysirai.core.schema import SchemaError, load_document
from tysirai.core.schema.migrate import migrate


def _graph0(doc: dict) -> dict:
    old = {k: v for k, v in doc.items() if k != "nodes"}
    old["schema"] = "graph/0"
    old["nodes"] = [{"name": n, **spec} for n, spec in doc["nodes"].items()]
    old["order"] = list(doc["nodes"])
    return old


def test_graph0_loads_as_graph1(classifier_doc: dict) -> None:
    assert load_document(_graph0(classifier_doc)) == load_document(classifier_doc)


def test_steps_are_reported_and_input_untouched(classifier_doc: dict) -> None:
    old = _graph0(classifier_doc)
    before = copy.deepcopy(old)
    new, steps = migrate(old)
    assert steps == ["graph/0 -> graph/1"]
    assert old == before
    assert new["schema"] == "graph/1"


def test_current_version_needs_no_step(classifier_doc: dict) -> None:
    _, steps = migrate(classifier_doc)
    assert steps == []


def test_unknown_version(classifier_doc: dict) -> None:
    classifier_doc["schema"] = "graph/9"
    with pytest.raises(SchemaError, match="unknown version"):
        migrate(classifier_doc)


def test_source_file_is_not_rewritten(tmp_path: Path, classifier_doc: dict) -> None:
    path = tmp_path / "old.json"
    text = json.dumps(_graph0(classifier_doc))
    path.write_text(text, encoding="utf-8")
    load_document(path)
    assert path.read_text(encoding="utf-8") == text
