"""Stream executor: same outputs as the reference executor on lossless links, LIFO drops,
set_param between steps, errors stop the stream."""

from __future__ import annotations

import threading
import time
from typing import Any, ClassVar

import pytest
import torch

from tysirai.core.executor import ExecutionError, Executor
from tysirai.core.graph import Graph
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.runtime.stream import StreamExecutor

_X = Tensor("B", "D", semantic="features")


@register_node("streamtest.Affine@1")
class Affine(Node):
    """`y = scale * x + 1`; `delay` seconds per step; fails on a negative input."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": _X}

    def __init__(self) -> None:
        super().__init__()
        self.scale = 2.0
        self.delay = 0.0

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = inputs["x"]
        if (x < 0).any():
            raise ValueError("negative input")
        time.sleep(self.delay)
        return {"y": self.scale * x + 1}


@register_node("streamtest.Add@1")
class Add(Node):
    inputs: ClassVar[dict[str, Port]] = {"a": Tensor("B", "D"), "b": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": _X}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": inputs["a"] + inputs["b"]}


def graph(runtime: dict | None = None) -> Graph:
    """A diamond: x -> p -> (q, r) -> s, so `p:y` has two consumers."""
    doc: dict[str, Any] = {
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": {
            "p": {"type": "streamtest.Affine@1", "inputs": {"x": "x"}},
            "q": {"type": "streamtest.Affine@1", "inputs": {"x": "p:y"}},
            "r": {"type": "streamtest.Affine@1", "inputs": {"x": "p:y"}},
            "s": {"type": "streamtest.Add@1", "inputs": {"a": "q:y", "b": "r:y"}},
        },
        "outputs": {"out": "s:y", "first": "p:y"},
    }
    if runtime:
        doc["runtime"] = runtime
    return Graph.build(doc)


def items(n: int) -> list[dict[str, torch.Tensor]]:
    return [{"x": torch.full((2, 3), float(i))} for i in range(n)]


@pytest.mark.parametrize("executors", [None, {"front": ["p", "q"], "back": ["r", "s"]}])
def test_same_outputs_as_eager_in_order(executors: dict | None) -> None:
    g = graph()
    eager = Executor(g)
    got = list(StreamExecutor(g, executors=executors).run(items(30)))
    assert len(got) == 30
    for item, out in zip(items(30), got, strict=True):
        want = eager(**item)
        assert set(out) == set(want)
        for key in want:
            assert torch.equal(out[key], want[key])


def test_lifo_input_drops_old_items_and_paths_stay_aligned() -> None:
    stream = StreamExecutor(graph({"edges": {"x": {"policy": "LIFO", "max": 1}}}))
    stream.eager.node("p").delay = 0.01
    eager = Executor(graph())
    got = list(stream.run(items(200)))
    assert 0 < len(got) < 200
    assert stream.dropped()["x"] == 200 - len(got)
    for out in got:  # every output comes from one input, never two
        x = (out["first"] - 1) / 2
        assert torch.equal(out["out"], eager(x=x)["out"])


def test_a_lifo_key_must_have_one_reader() -> None:
    """`j` joins `x` with the slow path `p`: with two LIFO links on `x`, `j` gets a newer `x`
    than `p` has done and waits; with both readers in one executor, every item is aligned."""
    doc: dict[str, Any] = {
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": {
            "p": {"type": "streamtest.Affine@1", "inputs": {"x": "x"}},
            "j": {"type": "streamtest.Add@1", "inputs": {"a": "x", "b": "p:y"}},
        },
        "outputs": {"out": "j:y"},
        "runtime": {"edges": {"x": {"policy": "LIFO", "max": 1}}},
    }
    with pytest.raises(ValueError, match="one executor"):
        StreamExecutor(Graph.build(doc))
    with pytest.raises(ValueError, match="executor of its producer, or make it FIFO"):
        StreamExecutor(graph({"edges": {"p:y": {"policy": "LIFO"}}}))  # outputs read `p:y` too
    stream = StreamExecutor(Graph.build(doc), executors={"frame": ["p", "j"]})
    stream.eager.node("p").delay = 0.01
    got = list(stream.run_indexed(items(100)))
    assert 0 < len(got) < 100
    for seq, out in got:  # j = x + (2x + 1) of the same input
        assert torch.equal(out["out"], torch.full((2, 3), 3.0 * seq + 1))


def test_reuses_an_executor_and_overrides_edges() -> None:
    from tysirai.core.schema.runtime import EdgeSpec

    eager = Executor(graph())
    stream = StreamExecutor(eager, edges={"x": EdgeSpec(policy="LIFO", max=1)})
    assert stream.eager is eager  # same nodes: loaded weights and galleries are shared
    eager.node("p").delay = 0.01
    got = list(stream.run_indexed(items(100)))
    seqs = [seq for seq, _ in got]
    assert 0 < len(got) < 100 and seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    for seq, out in got:  # the index names the input the output came from
        assert torch.equal(out["first"], torch.full((2, 3), 2.0 * seq + 1))


def test_run_indexed_is_dense_on_lossless_links() -> None:
    assert [seq for seq, _ in StreamExecutor(graph()).run_indexed(items(20))] == list(range(20))


def test_set_param_applies_between_steps() -> None:
    stream = StreamExecutor(graph())
    gate = threading.Event()

    def source():
        yield {"x": torch.ones(1, 1)}
        gate.wait(5)
        yield {"x": torch.ones(1, 1)}

    run = stream.run(source())
    first = next(run)
    stream.set_param("p", "scale", 10.0)
    gate.set()
    second = next(run)
    assert float(first["first"]) == 3.0 and float(second["first"]) == 11.0
    with pytest.raises(ValueError, match="no parameter"):
        stream.set_param("q", "missing", 1)
    assert list(run) == []


def test_node_error_stops_the_stream() -> None:
    before = threading.active_count()
    stream = StreamExecutor(graph())
    data = [*items(5), {"x": -torch.ones(2, 3)}, *items(1000)]
    with pytest.raises(ExecutionError, match="negative input"):
        list(stream.run(data))
    assert threading.active_count() == before  # no thread left waiting


def test_bad_executors_and_inputs() -> None:
    with pytest.raises(ValueError, match="later executor"):
        StreamExecutor(graph(), executors={"a": ["p", "s"], "b": ["q", "r"]})
    with pytest.raises(ValueError, match="unknown or repeated"):
        StreamExecutor(graph(), executors={"a": ["p"], "b": ["p"]})
    with pytest.raises(ValueError, match="reserved"):
        StreamExecutor(graph(), executors={"": ["p"]})
    with pytest.raises(ValueError, match="non-CONSTANT"):
        StreamExecutor(
            graph({"edges": {"s:y": {"policy": "CONSTANT"}, "p:y": {"policy": "CONSTANT"}}})
        )
    stream = StreamExecutor(graph(), executors={"p": ["q"]})  # the name of another node
    assert sorted(n for names in stream.groups.values() for n in names) == ["p", "q", "r", "s"]
    assert len(list(stream.run(items(3)))) == 3
    with pytest.raises(ExecutionError, match="missing"):
        list(StreamExecutor(graph()).run([{"y": torch.ones(1, 1)}]))


@register_node("streamtest.Linear@1")
class Linear(Node):
    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": _X}

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(3, 3)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": self.linear(inputs["x"])}


def test_workers_use_the_inference_mode_of_the_caller() -> None:
    g = Graph.build(
        {
            "schema": "graph/1",
            "inputs": {"x": "features"},
            "nodes": {"l": {"type": "streamtest.Linear@1", "inputs": {"x": "x"}}},
            "outputs": {"y": "l:y"},
        }
    )
    stream = StreamExecutor(g)
    seen: list[tuple[bool, bool]] = []

    def source():  # runs in the source thread
        seen.append((torch.is_inference_mode_enabled(), torch.is_grad_enabled()))
        yield {"x": torch.ones(1, 3)}

    with torch.inference_mode():
        out = list(stream.run(source()))
    assert out[0]["y"].is_inference() and seen[-1] == (True, False)
    out = list(stream.run(source()))
    assert out[0]["y"].requires_grad and seen[-1] == (False, True)  # grad stays on
