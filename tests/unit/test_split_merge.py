"""Split and merge nodes (#207): rows of a split carry its unit, a merge gathers them back per
item, units that do not match are refused, and a LIFO link does not drop rows of a split."""

from __future__ import annotations

from typing import Any, ClassVar

import pytest
import torch

from tysirai.core.executor import Executor
from tysirai.core.graph import Graph, GraphError
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, register_unit
from tysirai.nodes.glue import Merge
from tysirai.runtime.stream import StreamExecutor

_VALID = Tensor("B", "N", dtype="bool")


@register_node("splittest.Pad@1")
class Pad(Node):
    """Padded items from flat features, slots of width 2: a slot is valid when it is not all
    zeros."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {
        "x": Tensor("B", "N", "D", semantic="features"),
        "valid": _VALID,
    }

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = inputs["x"].view(len(inputs["x"]), -1, 2)
        return {"x": x, "valid": x.abs().sum(-1) > 0}


@register_node("splittest.Rows@1")
class Rows(Node):
    """The valid slots of all items as one batch of rows."""

    kind: ClassVar[str] = "split"
    unit: ClassVar[str | None] = "face"
    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "N", "D"), "valid": _VALID}
    outputs: ClassVar[dict[str, Port]] = {"rows": Tensor("B", "D", semantic="features")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"rows": inputs["x"][inputs["valid"]]}


@register_node("splittest.Double@1")
class Double(Node):
    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "D", semantic="features")}
    rowwise: ClassVar[bool] = True

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": 2 * inputs["x"]}


@register_node("splittest.Join@1")
class Join(Node):
    inputs: ClassVar[dict[str, Port]] = {"a": Tensor("B", "D"), "b": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "D", semantic="features")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": inputs["a"]}


def document(**extra_nodes: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": {
            "pad": {"type": "splittest.Pad@1", "inputs": {"x": "x"}},
            "split": {
                "type": "splittest.Rows@1",
                "inputs": {"x": "pad:x", "valid": "pad:valid"},
            },
            "double": {"type": "splittest.Double@1", "inputs": {"x": "split:rows"}},
            "merge": {
                "type": "glue.Merge@1",
                "args": {"semantic": "features"},
                "inputs": {"values": "double:y", "valid": "pad:valid"},
            },
            **extra_nodes,
        },
        "outputs": {"out": "merge:values"},
    }


def test_rows_of_a_split_are_merged_back_per_item() -> None:
    graph = Graph.build(document())
    assert graph.units == {"pad": None, "split": "face", "double": "face", "merge": None}
    x = torch.zeros(2, 3, 2)
    x[0, 0], x[0, 2], x[1, 1] = 1.0, 3.0, 5.0  # two rows in item 0, one in item 1
    out = Executor(graph).run({"x": x.flatten(1)})["outputs"]["out"]
    assert out.shape == (2, 3, 2)
    assert torch.equal(out[0, 0], torch.tensor([2.0, 2.0]))
    assert torch.equal(out[0, 2], torch.tensor([6.0, 6.0]))
    assert torch.equal(out[1, 1], torch.tensor([10.0, 10.0]))
    assert out[0, 1].isnan().all() and out[1, 0].isnan().all() and out[1, 2].isnan().all()


def test_a_face_level_value_cannot_feed_an_item_level_input() -> None:
    join = {"type": "splittest.Join@1", "inputs": {"a": "double:y", "b": "pad:x"}}
    with pytest.raises(GraphError, match="unit"):
        Graph.build(document(join=join))


def test_a_split_reads_one_unit() -> None:
    pad2 = {"type": "splittest.Pad@1", "inputs": {"x": "double:y"}}  # per face
    split2 = {"type": "splittest.Rows@1", "inputs": {"x": "pad2:x", "valid": "pad:valid"}}
    with pytest.raises(GraphError, match=r"nodes\.split2: inputs have different units"):
        Graph.build(document(pad2=pad2, split2=split2))


def test_a_merge_needs_its_semantic_and_rows_for_its_slots() -> None:
    doc = document()
    del doc["nodes"]["merge"]["args"]
    with pytest.raises(GraphError, match=r"nodes\.merge\.args"):
        Graph.build(doc)
    with pytest.raises(ValueError, match="2 rows for 1 valid slots"):
        Merge("features")(values=torch.ones(2, 3), valid=torch.tensor([[True, False]]))


def test_lifo_and_constant_links_cannot_mix_items_of_a_merge() -> None:
    doc = document()
    doc["runtime"] = {"edges": {"double:y": {"policy": "LIFO", "max": 1}}}
    with pytest.raises(ValueError, match="carries rows of a split"):
        StreamExecutor(Graph.build(doc))
    for key in ("double:y", "pad:valid"):  # a kept value would join another item
        doc["runtime"] = {"edges": {key: {"policy": "CONSTANT"}}}
        with pytest.raises(ValueError, match="read by a merge"):
            StreamExecutor(Graph.build(doc))
    doc["runtime"] = {"edges": {"x": {"policy": "LIFO", "max": 1}}}  # whole items: allowed
    StreamExecutor(Graph.build(doc))


def test_only_a_merge_that_runs_needs_whole_items() -> None:
    doc = document()
    doc["outputs"] = {"rows": "double:y"}  # the merge is not computed
    doc["runtime"] = {"edges": {"double:y": {"policy": "LIFO"}, "pad:valid": {"policy": "LIFO"}}}
    StreamExecutor(Graph.build(doc))


def test_rows_given_as_a_graph_input_keep_their_items() -> None:
    from tysirai.core.graph import register_input_type

    register_input_type("splittest_rows", Tensor("B", "D", semantic="features"), unit="face")
    register_input_type("splittest_mask", _VALID)
    doc = {
        "schema": "graph/1",
        "inputs": {"rows": "splittest_rows", "mask": "splittest_mask"},
        "nodes": {
            "double": {"type": "splittest.Double@1", "inputs": {"x": "rows"}},
            "merge": {
                "type": "glue.Merge@1",
                "args": {"semantic": "features"},
                "inputs": {"values": "double:y", "valid": "mask"},
            },
        },
        "outputs": {"out": "merge:values"},
        "runtime": {"edges": {"rows": {"policy": "CONSTANT"}}},
    }
    with pytest.raises(ValueError, match="carries rows of a split"):
        StreamExecutor(Graph.build(doc))


def test_a_package_registers_its_own_unit() -> None:
    from tysirai.core.graph import register_input_type

    unit = register_unit("splittest-object")
    rows = type("ObjectRows", (Rows,), {"unit": unit, "__module__": __name__})
    register_node("splittest.ObjectRows@1")(rows)
    doc = document()
    split = next(node for node in doc["nodes"].values() if node["type"] == "splittest.Rows@1")
    split["type"] = "splittest.ObjectRows@1"
    graph = Graph.build(doc)
    assert graph.units["double"] == unit and graph.units["merge"] is None
    x = torch.tensor([[1.0, 2.0, 0.0, 0.0], [3.0, 4.0, 5.0, 6.0]])
    assert torch.equal(
        Executor(graph)(x=x)["out"].nan_to_num(),
        Executor(Graph.build(document()))(x=x)["out"].nan_to_num(),
    )

    port = Tensor("B", "D", semantic="features")
    register_input_type("splittest_objects", port, unit=unit)
    register_input_type("splittest_objects", port, unit=unit)  # the same again: no change
    with pytest.raises(ValueError, match=r"'splittest_objects' is registered .*'splittest-object'"):
        register_input_type("splittest_objects", port, unit="face")
    with pytest.raises(ValueError, match="'image' is registered"):
        register_input_type("image", port)
    doc["inputs"]["objects"] = "splittest_objects"
    doc["nodes"]["merge"]["inputs"]["values"] = "objects"  # rows of the same unit
    Graph.build(doc)


def test_a_type_of_a_package_that_is_not_installed_is_named() -> None:
    doc = document()
    doc["inputs"]["objects"] = "otherpackage_objects"
    split = next(node for node in doc["nodes"].values() if node["type"] == "splittest.Rows@1")
    split["type"] = "otherpackage.Rows@1"
    with pytest.raises(GraphError) as error:
        Graph.build(doc)
    text = str(error.value)
    assert "unknown input type 'otherpackage_objects'" in text
    assert "unknown node type 'otherpackage.Rows@1'" in text
    assert text.count("known when that package is installed") == 2
