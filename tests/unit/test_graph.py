"""Graph binding, validation, ordering and rendering."""

from __future__ import annotations

from typing import ClassVar

import pytest

from tysirai.core.graph import Graph, GraphError, validate
from tysirai.core.model import override_args
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.schema import load_document
from tysirai.core.types import Port, Tensor


def errors_of(doc: dict) -> list[str]:
    with pytest.raises(GraphError) as exc:
        Graph.build(doc)
    return exc.value.errors


def test_valid_graph(classifier_doc: dict) -> None:
    graph = Graph.build(classifier_doc)
    assert graph.order == ["proj", "act", "head"]
    assert validate(classifier_doc) == []


def test_order_does_not_depend_on_file_order(classifier_doc: dict) -> None:
    reordered = dict(classifier_doc)
    reordered["nodes"] = dict(reversed(list(classifier_doc["nodes"].items())))
    assert Graph.build(reordered).order == Graph.build(classifier_doc).order


def test_required_input_not_bound(classifier_doc: dict) -> None:
    del classifier_doc["nodes"]["head"]["inputs"]["features"]
    assert any("nodes.head.inputs.features: required input" in e for e in errors_of(classifier_doc))


def test_unknown_input_port(classifier_doc: dict) -> None:
    classifier_doc["nodes"]["head"]["inputs"]["feats"] = "act:out"
    assert any(
        "nodes.head.inputs.feats: unknown input port" in e for e in errors_of(classifier_doc)
    )


def test_unknown_node_and_port(classifier_doc: dict) -> None:
    classifier_doc["nodes"]["head"]["inputs"]["features"] = "nope:out"
    assert any("unknown node 'nope'" in e for e in errors_of(classifier_doc))
    classifier_doc["nodes"]["head"]["inputs"]["features"] = "act:nothing"
    assert any("has no output 'nothing'" in e for e in errors_of(classifier_doc))


def test_unknown_graph_input_and_type(classifier_doc: dict) -> None:
    classifier_doc["nodes"]["proj"]["inputs"]["x"] = "y"
    assert any("unknown graph input 'y'" in e for e in errors_of(classifier_doc))
    classifier_doc["nodes"]["proj"]["inputs"]["x"] = "x"
    classifier_doc["inputs"]["x"] = "hologram"
    assert any("unknown input type 'hologram'" in e for e in errors_of(classifier_doc))
    classifier_doc["inputs"]["x"] = "images"  # the plural of the port name is the usual slip
    assert any("did you mean 'image'?" in e for e in errors_of(classifier_doc))


def test_type_mismatch(classifier_doc: dict) -> None:
    classifier_doc["inputs"]["t"] = "text"
    classifier_doc["nodes"]["head"]["inputs"]["features"] = "t"
    assert any("nodes.head.inputs.features" in e and "kind" in e for e in errors_of(classifier_doc))


def test_dimension_mismatch(classifier_doc: dict) -> None:
    classifier_doc["nodes"]["head2"] = {
        "type": "cls.LinearHead@1",
        "args": {"in_features": 3, "num_classes": 2},
        "inputs": {"features": "head:logits"},
    }
    classifier_doc["nodes"]["head"]["args"]["num_classes"] = 4
    assert any("dimension 1 is 4 but 3" in e for e in errors_of(classifier_doc))


def test_cycle(classifier_doc: dict) -> None:
    classifier_doc["nodes"]["proj"]["inputs"]["x"] = "act:out"
    assert any("cycle" in e for e in errors_of(classifier_doc))


def test_untagged_output(classifier_doc: dict) -> None:
    classifier_doc["outputs"]["hidden"] = "act:out"
    assert any("outputs.hidden" in e and "semantic tag" in e for e in errors_of(classifier_doc))


def test_unknown_type(classifier_doc: dict) -> None:
    classifier_doc["nodes"]["head"]["type"] = "cls.LinearHead@7"
    assert any("nodes.head.type" in e for e in errors_of(classifier_doc))


def test_unknown_param_argument(classifier_doc: dict) -> None:
    classifier_doc["params"] = {"t": "head.threshold"}
    assert any("params.t" in e for e in errors_of(classifier_doc))


def test_all_errors_reported_at_once(classifier_doc: dict) -> None:
    del classifier_doc["nodes"]["head"]["inputs"]["features"]
    classifier_doc["outputs"]["hidden"] = "act:out"
    assert len(errors_of(classifier_doc)) >= 2


def test_wanted_outputs(classifier_doc: dict) -> None:
    graph = Graph.build(classifier_doc)
    wanted = graph.wanted_outputs()
    assert wanted["head"] == frozenset({"logits", "probs"})
    assert "label" not in wanted["head"]


def test_render_text(classifier_doc: dict) -> None:
    graph = Graph.build(classifier_doc)
    dot = graph.to_dot()
    assert dot.startswith("digraph") and '"act" -> "head"' in dot
    mermaid = graph.to_mermaid()
    assert mermaid.startswith("flowchart LR") and "head<br/>cls.LinearHead@1" in mermaid


def test_nodes_feeding_only_unused_nodes_are_not_wanted(classifier_doc: dict) -> None:
    classifier_doc["nodes"]["side"] = {
        "type": "torch.nn.Linear",
        "args": {"in_features": 16, "out_features": 4},
        "inputs": {"x": "x"},
    }
    classifier_doc["nodes"]["side2"] = {"type": "torch.nn.ReLU", "inputs": {"x": "side:out"}}
    wanted = Graph.build(classifier_doc).wanted_outputs()
    assert wanted["side"] == frozenset() and wanted["side2"] == frozenset()
    assert wanted["proj"] == frozenset({"out"})
    assert Graph.build(classifier_doc).wanted_outputs(["side2:out"])["side"] == {"out"}


@register_node("test.FaceIn@1")
class FaceIn(Node):
    unit: ClassVar[str | None] = "face"
    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "...")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "...", semantic="features")}


@register_node("test.SampleOut@1")
class SampleOut(Node):
    unit: ClassVar[str | None] = "sample"
    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "...")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "...", semantic="features")}


def _unit_doc(first: str, last: str) -> dict:
    return {
        "schema": "graph/1",
        "inputs": {"x": "tensor"},
        "nodes": {
            "a": {"type": first, "inputs": {"x": "x"}},
            "relu": {"type": "torch.nn.ReLU", "inputs": {"x": "a:y"}},
            "b": {"type": last, "inputs": {"x": "relu:out"}},
        },
        "outputs": {"y": "b:y"},
    }


def test_inherited_unit_cannot_change_silently() -> None:
    errors = errors_of(_unit_doc("test.SampleOut@1", "test.FaceIn@1"))
    assert any(
        "nodes.b.inputs.x" in e and "unit 'sample' cannot feed unit 'face'" in e for e in errors
    )


def test_inherited_unit_passes_through() -> None:
    assert Graph.build(_unit_doc("test.FaceIn@1", "test.FaceIn@1")).order == ["a", "relu", "b"]


def test_dot_and_mermaid_escape_names(classifier_doc: dict) -> None:
    classifier_doc["outputs"] = {
        'score"raw': "head:logits",
        "cls:probs": "head:probs",
        "cls_probs": "head:label",
    }
    graph = Graph.build(classifier_doc)
    dot = graph.to_dot()
    assert '"out:score\\"raw"' in dot
    mermaid = graph.to_mermaid()
    assert "score#quot;raw" in mermaid
    assert mermaid.count("([") == 1 + 3  # one input and three distinct outputs


def test_an_input_type_of_a_pack_is_known_in_a_fresh_process() -> None:
    """A saved graph with an input type that a pack registers (`frame_index`, face pack) builds
    in a new process that has not imported the pack: the plugins are loaded first."""
    import subprocess
    import sys

    code = (
        "from tysirai.core.graph import validate\n"
        "doc = {'schema': 'graph/1', 'inputs': {'frames': 'frame_index'}, 'nodes': {'head': "
        "{'type': 'cls.LinearHead@1', 'args': {'dim': 2, 'classes': 2}, "
        "'inputs': {'features': 'frames'}}}, 'outputs': {'x': 'head:logits'}}\n"
        "print([e for e in validate(doc) if 'unknown input type' in e])\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_a_missing_argument_is_found_before_the_build(classifier_doc: dict) -> None:
    del classifier_doc["nodes"]["proj"]["args"]["in_features"]
    (problem,) = validate(classifier_doc)
    assert problem.startswith("nodes.proj.args: ") and "'in_features'" in problem


def test_the_names_of_the_runtime_section_are_checked(classifier_doc: dict) -> None:
    classifier_doc["runtime"] = {
        "placement": {"proj": "cpu"},
        "edges": {"x": {}, "proj:out": {}},
        "nodes": {"proj": {}},
        "taps": ["proj:out"],
    }
    assert validate(classifier_doc) == []
    classifier_doc["runtime"] = {
        "placement": {"pro": "cpu"},
        "edges": {"y": {}, "proj:nope": {}},
        "nodes": {"nope": {}},
        "taps": ["nope:out"],
    }
    problems = validate(classifier_doc)
    assert [p.partition(": ")[0] for p in problems] == [
        "runtime.edges.y", "runtime.edges.proj:nope", "runtime.taps.0", "runtime.nodes.nope",
        "runtime.placement.pro",
    ]  # fmt: skip


def test_an_override_must_be_json(classifier_doc: dict) -> None:
    doc = load_document(classifier_doc)
    assert override_args(doc, {"proj.bias": False}).nodes["proj"].args["bias"] is False
    with pytest.raises(ValueError, match=r"override 'proj\.bias'.*cannot be saved as JSON"):
        override_args(doc, {"proj.bias": {1, 2}})
    with pytest.raises(ValueError, match=r"override .*cannot be saved as JSON"):
        override_args(doc, {"proj.bias": [float("nan")]})
