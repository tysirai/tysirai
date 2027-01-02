"""Reference executor."""

from __future__ import annotations

import json
import warnings
import weakref
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch

from tysirai.core import executor
from tysirai.core.compat.dtr import weight_map
from tysirai.core.executor import RESERVED, ExecutionError, Executor, _check_values
from tysirai.core.graph import Graph, GraphError
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.schema import load_document
from tysirai.core.types import Port, Tensor
from tysirai.runtime.stream import StreamExecutor

CALLS = {"double": 0, "half": 0}


@register_node("test.Scale@1")
class Scale(Node):
    """`double` = 2x (always); `half` = x/2 (optional, counted)."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {
        "double": Tensor("B", "D", semantic="features"),
        "half": Tensor("B", "D", semantic="features", optional=True),
    }

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = inputs["x"]
        CALLS["double"] += 1
        out = {"double": 2 * x}
        if "half" in self.wanted:
            CALLS["half"] += 1
            out["half"] = x / 2
        return out


@register_node("test.Loop@1")
class FakeLoop(Node):
    kind: ClassVar[str] = "loop"
    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "D", semantic="features")}


ALIVE: list[list[bool]] = []
"""For each call of `test.Watch@1`, which outputs of the earlier calls are still referenced."""
REFS: list[weakref.ref[torch.Tensor]] = []


@register_node("test.Watch@1")
class Watch(Node):
    """`y = x + 1`; records which earlier outputs are still alive when it runs."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "D", semantic="features")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        ALIVE.append([ref() is not None for ref in REFS])
        y = inputs["x"] + 1
        REFS.append(weakref.ref(y))
        return {"y": y}


def doc(outputs: dict[str, str], nodes: dict | None = None) -> dict:
    return {
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": nodes or {"s": {"type": "test.Scale@1", "inputs": {"x": "x"}}},
        "outputs": outputs,
    }


def test_hand_checked_outputs(classifier_doc: dict) -> None:
    torch.manual_seed(0)
    ex = Executor(Graph.build(classifier_doc))
    x = torch.randn(4, 16)
    out = ex(x=x)
    head = ex.nodes["head"]
    expected = head.fc(torch.relu(ex.nodes["proj"].module(x)))
    torch.testing.assert_close(out["cls:logits"], expected)
    torch.testing.assert_close(out["cls:probs"], torch.softmax(expected, -1))


def test_independent_of_node_order(classifier_doc: dict) -> None:
    torch.manual_seed(0)
    a = Executor(Graph.build(classifier_doc))
    reordered = dict(classifier_doc)
    reordered["nodes"] = dict(reversed(list(classifier_doc["nodes"].items())))
    b = Executor(Graph.build(reordered))
    b.load_state_dict(a.state_dict())
    x = torch.randn(3, 16)
    torch.testing.assert_close(a(x=x)["cls:logits"], b(x=x)["cls:logits"])


def test_unlinked_optional_output_is_not_computed() -> None:
    CALLS.update(double=0, half=0)
    ex = Executor(Graph.build(doc({"y": "s:double"})))
    ex(x=torch.ones(2, 3))
    assert CALLS == {"double": 1, "half": 0}
    ex = Executor(Graph.build(doc({"y": "s:double", "h": "s:half"})))
    out = ex(x=torch.ones(2, 3))
    assert CALLS["half"] == 1
    torch.testing.assert_close(out["h"], torch.full((2, 3), 0.5))


def test_extra_outputs_for_debugging(classifier_doc: dict) -> None:
    ex = Executor(Graph.build(classifier_doc), extra_outputs=["act:out"])
    result = ex.run({"x": torch.randn(2, 16)})
    assert result["values"]["act:out"].shape == (2, 8)
    assert (result["values"]["act:out"] >= 0).all()


def test_unused_nodes_are_not_built() -> None:
    nodes = {
        "s": {"type": "test.Scale@1", "inputs": {"x": "x"}},
        "unused": {"type": "test.Scale@1", "inputs": {"x": "x"}},
    }
    ex = Executor(Graph.build(doc({"y": "s:double"}, nodes)))
    assert list(ex.nodes) == ["s"]


def test_unsupported_kind() -> None:
    nodes = {"sp": {"type": "test.Loop@1", "inputs": {"x": "x"}}}
    with pytest.raises(NotImplementedError, match="loop"):
        Executor(Graph.build(doc({"y": "sp:y"}, nodes)))


def test_input_errors(classifier_doc: dict) -> None:
    ex = Executor(Graph.build(classifier_doc))
    with pytest.raises(ExecutionError, match="missing"):
        ex.run({})
    with pytest.raises(ExecutionError, match="node 'proj'"):
        ex(x=torch.randn(2, 5))  # wrong feature size


def test_nodes_feeding_only_unused_nodes_are_not_built() -> None:
    nodes = {
        "s": {"type": "test.Scale@1", "inputs": {"x": "x"}},
        "side": {"type": "test.Scale@1", "inputs": {"x": "x"}},
        "side2": {"type": "test.Scale@1", "inputs": {"x": "side:double"}},
    }
    ex = Executor(Graph.build(doc({"y": "s:double"}, nodes)))
    assert list(ex.nodes) == ["s"]


def test_node_names_that_clash_with_module_attributes() -> None:
    nodes = {
        "training": {"type": "test.Scale@1", "inputs": {"x": "x"}},
        "forward": {"type": "test.Scale@1", "inputs": {"x": "training:double"}},
        "s": {"type": "test.Scale@1", "inputs": {"x": "forward:double"}},
    }
    ex = Executor(Graph.build(doc({"y": "s:double"}, nodes)))
    out = ex(x=torch.ones(1, 2))
    torch.testing.assert_close(out["y"], torch.full((1, 2), 8.0))
    assert isinstance(ex.node("training"), Scale)
    assert ex.keys["s"] == "s" and ex.keys["training"] != "training"


def test_placement_names_unused_nodes_and_refuses_unknown_ones_and_devices() -> None:
    nodes = {
        "s": {"type": "test.Scale@1", "inputs": {"x": "x"}},
        "unused": {"type": "test.Scale@1", "inputs": {"x": "x"}},
    }
    ex = Executor(Graph.build(doc({"y": "s:double"}, nodes)))
    ex.place({"unused": "cpu"})  # a node of the graph, not built: accepted
    with pytest.raises(ValueError, match="no node or component named"):
        ex.place({"nope": "cpu"})
    with pytest.raises(RuntimeError):
        ex.place({"s": "nodevice:0"})


def test_a_failed_placement_leaves_the_model_as_it_was(
    classifier_doc: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    ex = Executor(Graph.build(classifier_doc))
    ex.place({"proj": "cpu"})
    names = [n for n in ex.order if any(True for _ in ex.node(n).parameters())]
    calls: dict[str, list[str]] = {n: [] for n in names}
    for n in names:  # record the moves; the last one fails (out of memory)

        def to(device: Any, n: str = n) -> None:
            calls[n].append(str(device))
            if n == names[-1] and len(calls[n]) == 1:  # fails half moved, then moves back
                raise RuntimeError("no memory")

        monkeypatch.setattr(ex.node(n), "to", to)
    with pytest.raises(RuntimeError, match="no memory"):
        ex.place({}, default="meta")
    assert len(names) > 1  # each moved, then moved back: the failing one too
    assert all(calls[n] == ["meta", "cpu"] for n in names)
    assert dict(ex.devices) == {"proj": torch.device("cpu")}


def test_a_placed_node_follows_its_weights_after_a_move(classifier_doc: dict) -> None:
    ex = Executor(Graph.build(classifier_doc))
    ex.place({"proj": "cpu"})
    ex.to("meta")  # the weights move: the inputs follow them, not the recorded device
    assert ex(x=torch.randn(2, 16))["cls:logits"].device.type == "meta"


def test_graph_inputs_that_no_built_node_reads_are_dropped() -> None:
    nodes = {
        "s": {"type": "test.Scale@1", "inputs": {"x": "x"}},
        "unused": {"type": "test.Scale@1", "inputs": {"x": "z"}},
    }
    two = {**doc({"y": "s:double"}, nodes), "inputs": {"x": "features", "z": "features"}}
    ex = Executor(Graph.build(two))
    assert ex.unread == ["z"] and list(ex.nodes) == ["s"]
    out = ex.run({"x": torch.ones(2, 3), "z": torch.ones(2, 3)})["outputs"]
    assert torch.equal(out["y"], torch.full((2, 3), 2.0))


@pytest.mark.parametrize("extra", [[], ["a:y"]])
def test_a_value_is_released_after_its_last_reader(extra: list[str]) -> None:
    nodes = {
        "a": {"type": "test.Watch@1", "inputs": {"x": "x"}},
        "b": {"type": "test.Watch@1", "inputs": {"x": "a:y"}},
        "c": {"type": "test.Watch@1", "inputs": {"x": "b:y"}},
    }
    ex = Executor(Graph.build(doc({"y": "c:y"}, nodes)), extra_outputs=extra)
    ALIVE.clear(), REFS.clear()
    out = ex.run({"x": torch.zeros(2, 3)})
    # when `c` runs, `b` has read `a:y` last: it is gone unless it is an extra output
    assert [[], [True], [bool(extra), True]] == ALIVE
    assert torch.equal(out["outputs"]["y"], torch.full((2, 3), 3.0))
    assert list(out["values"]) == extra


def test_out_of_memory_keeps_its_type(
    classifier_doc: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forward(self: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        raise torch.OutOfMemoryError("out of memory")

    model = GraphModel(classifier_doc)
    monkeypatch.setattr(torch.nn.Linear, "forward", forward)
    for kind in (torch.OutOfMemoryError, ExecutionError):  # a retry with a smaller batch (#774)
        with pytest.raises(kind, match="node 'proj'"):
            model(x=torch.randn(2, 16))


def test_the_port_check_names_the_node_and_the_port() -> None:
    from tysirai.core.executor import _check_values

    ports = {
        "x": Tensor("B", "D"),
        "pixels": Tensor("B", 3, "H", "W", dtype="uint8"),
        "any": Tensor("B", "C", "..."),
        "probs": Tensor("B", "C", dtype="float32"),
    }
    fine = {
        "x": torch.zeros(2, 4),
        "pixels": torch.zeros(2, 3, 4, 4, dtype=torch.uint8),
        "any": torch.zeros(2, 3, 4, 5),
        "probs": torch.zeros(2, 3, dtype=torch.float16),  # half precision fits a float32 port
        "labels": ["a", "b"],  # not a tensor port: not checked
    }
    _check_values("n", "t@1", "input", ports, fine)
    with pytest.raises(ExecutionError, match=r"node 'n' \(t@1\): input 'x' is declared Tensor"
                       r"\(B, D\), got shape \(2, 3, 4\), float32"):  # fmt: skip
        _check_values("n", "t@1", "input", ports, {"x": torch.zeros(2, 3, 4)})
    with pytest.raises(ExecutionError, match=r"'pixels' .* got shape .*, float32"):
        _check_values("n", "t@1", "input", ports, {"pixels": torch.zeros(2, 3, 4, 4)})
    with pytest.raises(ExecutionError, match="'any'"):
        _check_values("n", "t@1", "output", ports, {"any": torch.zeros(2)})
    # off unless turned on: a graph runs as before
    model = GraphModel(doc({"y": "s:double"}))
    assert not model.executor.check_ports
    model(x=torch.zeros(2, 4, 4))
    model.executor.check_ports = True
    with pytest.raises(ExecutionError, match=r"node 's' \(test.Scale@1\): input 'x'"):
        model(x=torch.zeros(2, 4, 4))


@register_node("test.Cut@1")
class Cut(Node):
    """Row i without its last i values."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "N")}
    outputs: ClassVar[dict[str, Port]] = {
        "rows": Tensor("B", "N", dtype="float32", semantic="features", ragged=True)
    }

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"rows": [row[: len(row) - i] for i, row in enumerate(inputs["x"])]}


@register_node("test.Sums@1")
class Sums(Node):
    """The sum of each item, from one tensor or a list."""

    inputs: ClassVar[dict[str, Port]] = {"rows": Tensor("B", "N")}
    outputs: ClassVar[dict[str, Port]] = {"sum": Tensor("B", semantic="features")}
    ragged: ClassVar[frozenset[str]] = frozenset({"rows"})

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"sum": torch.stack([row.sum() for row in inputs["rows"]])}


def ragged_doc(reader: dict[str, Any], out: str) -> dict[str, Any]:
    cut = {"type": "test.Cut@1", "inputs": {"x": "x"}}
    return {
        "schema": "graph/1", "inputs": {"x": "features"},
        "nodes": {"cut": cut, "read": reader}, "outputs": {"features": out},
    }  # fmt: skip


def test_an_output_with_items_of_different_sizes_needs_a_reader_of_lists() -> None:
    reader = {"type": "test.Sums@1", "inputs": {"rows": "cut:rows"}}
    model = GraphModel(ragged_doc(reader, "read:sum"))
    model.executor.check_ports = True
    assert model(x=torch.ones(3, 4))["features"].tolist() == [4, 3, 2]
    whole = GraphModel(ragged_doc(reader, "cut:rows"))(x=torch.ones(3, 4))  # a public output
    assert [len(row) for row in whole["features"]] == [4, 3, 2]
    plain = {"type": "torch.nn.ReLU", "inputs": {"x": "cut:rows"}}
    with pytest.raises(GraphError, match=r"cut:rows gives a list of items .* torch.nn.ReLU"):
        GraphModel(ragged_doc(plain, "read:out"))
    with pytest.raises(ValueError, match="in `ragged`"):
        type("Bad", (Node,), {"inputs": {"x": Tensor("B", "N", ragged=True)}})


def test_the_items_of_a_list_are_checked() -> None:
    ports = {
        "rows": Tensor("B", "N", 3, dtype="float32", ragged=True),
        "maybe": Tensor("B", "N", ragged="maybe"),
        "one": Tensor("B", "N"),
    }

    def check(**values: Any) -> None:
        _check_values("n", "t@1", "output", ports, values)

    check(rows=[torch.zeros(2, 3), torch.zeros(5, 3)], maybe=torch.zeros(2, 4))
    check(rows=[], maybe=[torch.zeros(2), torch.zeros(3)])
    for wrong in (torch.zeros(2, 4), torch.zeros(3), torch.zeros(2, 3, dtype=torch.int64), "a"):
        with pytest.raises(ExecutionError, match=r"'rows' is declared .* ragged, got .* item 1"):
            check(rows=[torch.zeros(2, 3), wrong])
    with pytest.warns(UserWarning, match=r"'one' is a list of tensors.*error from v0.3.0"):
        check(one=[torch.zeros(2), torch.zeros(3)])


def test_the_inputs_go_to_the_device_of_what_a_node_holds() -> None:
    # `meta` stands for a second device: the test needs no GPU
    norm = {"type": "torch.nn.BatchNorm1d", "args": {"num_features": 2, "affine": False}}
    ex = Executor(
        Graph.build(doc({"y": "n:out"}, {"n": {**norm, "inputs": {"x": "x"}}}), part=True)
    )
    ex.place({"n": "cpu"})
    ex.to("meta")  # buffers and no parameters
    assert ex(x=torch.ones(3, 2))["y"].device.type == "meta"

    nodes = {
        "act": {"type": "torch.nn.ReLU", "inputs": {"x": "x"}},
        "proj": {"type": "torch.nn.Linear", "args": {"in_features": 2, "out_features": 2},
                 "inputs": {"x": "act:out"}},
    }  # fmt: skip
    ex = Executor(Graph.build(doc({"y": "proj:out"}, nodes), part=True))
    ex.to("meta")
    ex.place({"act": "cpu"})  # a placed node before one that is not placed, and no default
    assert ex(x=torch.ones(3, 2))["y"].device.type == "meta"


def test_uint8_is_no_index() -> None:
    port = {"p": Tensor("B", dtype="int64")}
    for dtype in (torch.int64, torch.int32):
        _check_values("n", "test", "input", port, {"p": torch.zeros(2, dtype=dtype)})
    with pytest.raises(ExecutionError, match="uint8"):
        _check_values("n", "test", "input", port, {"p": torch.zeros(2, dtype=torch.uint8)})
    half = {"p": torch.zeros(2, dtype=torch.float16)}
    _check_values("n", "test", "input", {"p": Tensor("B", dtype="float32")}, half)


def test_the_names_of_the_weights_do_not_depend_on_torch(
    tmp_path: Path, classifier_doc: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.randn(2, 16)
    plain = GraphModel(classifier_doc).eval()
    wanted, names = plain(x=x), set(plain.state_dict())
    assert any(n.startswith("executor.nodes.proj.") for n in names)
    old = plain.save_pretrained(tmp_path / "old")

    # a newer torch that has an attribute with the name of a node
    monkeypatch.setattr(torch.nn.ModuleDict, "proj", lambda self: None, raising=False)
    newer = GraphModel.from_pretrained(old).eval()
    assert set(newer.state_dict()) == names
    assert all(torch.equal(v, wanted[k]) for k, v in newer(x=x).items())

    # a file with the other form of the key, in both directions
    monkeypatch.setattr(executor, "RESERVED", RESERVED | {"proj"})
    suffixed = GraphModel.from_pretrained(old).eval()
    assert any(n.startswith("executor.nodes.proj_node.") for n in suffixed.state_dict())
    assert all(torch.equal(v, wanted[k]) for k, v in suffixed(x=x).items())
    other = suffixed.save_pretrained(tmp_path / "other")
    monkeypatch.setattr(executor, "RESERVED", RESERVED)
    back = GraphModel.from_pretrained(other).eval()
    assert set(back.state_dict()) == names
    assert all(torch.equal(v, wanted[k]) for k, v in back(x=x).items())


def test_a_reserved_name_keeps_its_suffix(classifier_doc: dict[str, Any]) -> None:
    text = load_document(classifier_doc).to_json().replace('"proj', '"training')
    doc = load_document(json.loads(text))
    names = set(Executor(Graph.build(doc)).state_dict())
    assert any(n.startswith("nodes.training_node.") for n in names)
    rules = [r["rename"]["to"] for r in weight_map(doc)["rules"]]
    assert r"nodes.training_node.\1" in rules


def test_the_runtime_settings_without_an_effect_are_named_once(classifier_doc: dict) -> None:
    classifier_doc["runtime"] = {
        "devices": {"all": [0]},
        "nodes": {"proj": {"bias": False}},
        "taps": ["proj:out"],
        "deterministic": True,
        "placement": {"proj": "cpu"},
        "edges": {"proj:out": {"max": 2}},
    }
    with pytest.warns(UserWarning) as caught:
        model = GraphModel(classifier_doc)
        model(x=torch.ones(1, 16))
        StreamExecutor(model.executor)
    (message,) = [str(w.message) for w in caught]
    assert "deterministic, devices, nodes, taps" in message and "no effect" in message
    assert "placement" not in message and "edges" not in message


def test_runtime_settings_at_their_defaults_give_no_warning(classifier_doc: dict) -> None:
    classifier_doc["runtime"] = {"deterministic": False, "taps": [], "edges": {"x": {"max": 2}}}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        GraphModel(classifier_doc)


@register_node("executortest.Both@1")
class Both(Node):
    """Gives each of its two inputs back, also one alone."""

    inputs: ClassVar[dict[str, Port]] = {
        "a": Tensor("B", "D", optional=True),
        "b": Tensor("B", "D", optional=True),
    }
    outputs: ClassVar[dict[str, Port]] = {
        "a": Tensor("B", "D", semantic="features", optional=True),
        "b": Tensor("B", "D", semantic="features", optional=True),
    }

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return dict(inputs)


@register_node("executortest.Needs@1")
class Needs(Node):
    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "D", semantic="features")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": inputs["x"]}


def test_an_input_may_be_left_out_when_nothing_needs_it() -> None:
    both = {"type": "executortest.Both@1", "inputs": {"a": "a", "b": "b"}}
    needs = {"type": "executortest.Needs@1", "inputs": {"x": "both:a"}}
    found: dict[str, Any] = {
        "schema": "graph/1", "inputs": {"a": "tensor", "b": "tensor"}, "nodes": {"both": both},
        "outputs": {"a": "both:a", "b": "both:b"},
    }  # fmt: skip
    t = torch.ones(1, 2)
    assert set(GraphModel(found)(b=t)) == {"b"}
    chain = {**found, "nodes": {"both": both, "needs": needs}}
    chain["outputs"] = {"y": "needs:y", "b": "both:b"}
    assert set(GraphModel(chain)(a=t)) == {"y"}
    with pytest.raises(ExecutionError, match="'needs' needs 'both:a' for its input 'x'"):
        GraphModel(chain)(b=t)
    graph = Graph.build(load_document({**found, "outputs": {"b": "both:b"}}))
    extra = Executor(graph, extra_outputs=["both:a"])
    assert set(extra.run({"a": t, "b": t})["values"]) == {"both:a"}
    with pytest.raises(ExecutionError, match=r"\['both:a'\] cannot be given .* \['a'\]"):
        extra.run({"b": t})
