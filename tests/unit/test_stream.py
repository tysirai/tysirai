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
from tysirai.core.schema.runtime import EdgeSpec
from tysirai.core.types import Port, Tensor
from tysirai.runtime.links import Link
from tysirai.runtime.stream import StreamExecutor, _gather_batch, _Run

_X = Tensor("B", "D", semantic="features")


@register_node("streamtest.Affine@1")
class Affine(Node):
    """`y = scale * x + 1`; `delay` seconds per step; fails on a negative input."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": _X}
    rowwise: ClassVar[bool] = True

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


def test_swap_constant_holds_the_new_value_for_the_rest_of_the_run() -> None:
    stream = StreamExecutor(graph({"edges": {"r:y": {"policy": "CONSTANT"}}}))
    with pytest.raises(ValueError, match="no running stream"):
        stream.swap_constant("r:y", torch.zeros(1, 1))
    gate = threading.Event()

    def source():
        yield {"x": torch.ones(1, 1)}
        gate.wait(5)
        yield {"x": torch.ones(1, 1)}
        yield {"x": torch.ones(1, 1)}

    run = stream.run(source())
    first = next(run)  # p = 3, q = r = 7, s = 14
    with pytest.raises(ValueError, match="expected"):  # refused: the current value stays
        stream.swap_constant("r:y", torch.zeros(1, 2))
    stream.swap_constant("r:y", torch.zeros(1, 1))
    gate.set()
    rest = list(run)
    assert float(first["out"]) == 14.0
    assert [float(o["out"]) for o in rest] == [7.0, 7.0]  # r:y stays swapped
    with pytest.raises(ValueError, match="not a CONSTANT link"):
        stream.swap_constant("q:y", torch.zeros(1, 1))
    with pytest.raises(ValueError, match="no running stream"):  # the run has ended
        stream.swap_constant("r:y", torch.zeros(1, 1))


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


@register_node("streamtest.Total@1")
class Total(Node):
    """One row for the whole input; declared rowwise wrongly, so the split check is reached."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": _X}
    rowwise: ClassVar[bool] = True

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": inputs["x"].sum(0, keepdim=True)}


def chain(policy: dict[str, Any], second: str = "streamtest.Affine@1") -> Graph:
    """x -> p -> q, with the link policy `policy` on `p:y` (read by `q` only)."""
    return Graph.build({
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": {
            "p": {"type": "streamtest.Affine@1", "inputs": {"x": "x"}},
            "q": {"type": second, "inputs": {"x": "p:y"}},
        },
        "outputs": {"out": "q:y"},
        "runtime": {"edges": {"p:y": policy}},
    })  # fmt: skip


def test_a_batch_link_gives_the_outputs_of_eager_item_by_item() -> None:
    g = chain({"policy": "BATCH", "max": 4, "timeout_ms": 50})
    stream = StreamExecutor(g)
    stream.eager.node("q").delay = 0.005  # items pile up while q works: batches of several
    inputs = [{"x": torch.full((i % 3, 3), float(i))} for i in range(40)]  # 0, 1 or 2 rows
    got = list(stream.run_indexed(inputs))
    eager = Executor(chain({"policy": "FIFO"}))
    assert [seq for seq, _ in got] == list(range(40))
    for (_, out), item in zip(got, inputs, strict=True):
        assert torch.equal(out["out"], eager(**item)["out"])
    stats = stream.batched()["p:y"]
    assert stats["items"] == 40 and 1 < stats["largest"] <= 4 and stats["batches"] < 40


def test_a_batch_link_needs_one_reader_and_splittable_outputs() -> None:
    with pytest.raises(ValueError, match="graph outputs cannot read the BATCH key"):
        StreamExecutor(graph({"edges": {"p:y": {"policy": "BATCH"}}}))
    doc: dict[str, Any] = {
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": {
            "p": {"type": "streamtest.Affine@1", "inputs": {"x": "x"}},
            "j": {"type": "streamtest.Add@1", "inputs": {"a": "x", "b": "p:y"}},
        },
        "outputs": {"out": "j:y"},
        "runtime": {"edges": {"p:y": {"policy": "BATCH"}}},
    }
    with pytest.raises(ValueError, match=r"nodes \['j'\] are not rowwise"):
        StreamExecutor(Graph.build(doc))
    with pytest.raises(ValueError, match=r"nodes \['q'\] are not rowwise"):
        StreamExecutor(chain({"policy": "BATCH"}, "streamtest.Linear@1"))  # not declared
    mixed = [{"x": torch.zeros(1, 3)}, {"x": torch.zeros(1, 3, dtype=torch.float64)}]
    stream = StreamExecutor(chain({"policy": "BATCH", "max": 2, "timeout_ms": 1000}))
    with pytest.raises(ExecutionError, match="cannot be batched"):
        list(stream.run(mixed))  # float64 would be promoted: refused, not converted
    stream = StreamExecutor(chain({"policy": "BATCH", "max": 4}, "streamtest.Total@1"))
    with pytest.raises(ExecutionError, match="cannot be split back per item"):
        list(stream.run(items(8)))


def test_items_of_several_shapes_run_in_groups_and_keep_their_order() -> None:
    policy = {"policy": "BATCH", "max": 6, "timeout_ms": 5000}
    shapes = [(1, 3), (2, 4), (1, 3), (0,), (3, 4), (2, 3)]  # an empty item of another shape too
    inputs = [{"x": torch.full(shape, float(i))} for i, shape in enumerate(shapes * 2)]
    for g in (chain(policy), joined("streamtest.Affine@1", policy | {"policy": "FIFO"})):
        stream = StreamExecutor(g, edges={"p:y": EdgeSpec(**policy)})
        got = list(stream.run_indexed(inputs))
        eager = Executor(g)
        assert [seq for seq, _ in got] == list(range(12))
        for (_, out), item in zip(got, inputs, strict=True):
            assert torch.equal(out["out"], eager(**item)["out"])
        stats = stream.batched()["p:y"]
        assert (stats["batches"], stats["groups"]) == (2, 6)  # (N, 3), (N, 4) and (0,)


def test_a_batch_is_given_at_max_items_or_at_the_timeout() -> None:
    from tysirai.runtime.links import END, Link

    now = [0.0]
    link = Link("BATCH", 3, timeout_ms=100, clock=lambda: now[0])
    for i in range(4):
        link.put((i, i))
    assert [seq for seq, _ in link.get_batch()] == [0, 1, 2]  # max ready: at once
    now[0] = 0.2  # the first item left came at 0.0: its timeout has passed
    assert [seq for seq, _ in link.get_batch()] == [3]
    link.put((4, 4))
    link.put(END)
    assert [seq for seq, _ in link.get_batch()] == [4]  # the items before the end come first
    assert link.get_batch() == [END]
    assert (link.batches, link.batched, link.largest) == (3, 5, 3)
    assert link.waited == pytest.approx(0.2)


def test_an_early_swap_waits_for_the_first_value_and_is_checked_against_it() -> None:
    stream = StreamExecutor(graph({"edges": {"r:y": {"policy": "CONSTANT"}}}))
    gate, checked = threading.Event(), threading.Event()

    def source():
        assert gate.wait(5)  # no item yet: r:y has no value
        yield {"x": torch.ones(1, 1)}
        assert checked.wait(5)  # the run stays open until the swap is checked

    results: list[dict[str, Any]] = []
    runner = threading.Thread(target=lambda: results.extend(stream.run(source())))
    runner.start()
    assert stream.active.wait(5)
    errors: list[Exception] = []

    def swap() -> None:
        try:
            stream.swap_constant("r:y", torch.zeros(1, 2))  # the wrong shape for r:y
        except ValueError as exc:
            errors.append(exc)

    swapper = threading.Thread(target=swap)
    swapper.start()
    swapper.join(0.2)
    assert swapper.is_alive() and not errors  # waits for the first value of r:y
    gate.set()
    try:
        swapper.join(5)
    finally:
        checked.set()
    runner.join(5)
    assert errors and "is expected" in str(errors[0])
    assert [float(o["out"]) for o in results] == [14.0]  # the producer value stays


def test_a_swap_pins_all_the_readers_or_none() -> None:
    from tysirai.runtime.links import Link, pin

    good, other = Link("CONSTANT"), Link("CONSTANT")
    good.put((0, torch.zeros(1, 2)))
    other.put((0, torch.zeros(1, 3)))  # another value: the swap does not fit it

    def check(current: Any) -> None:
        if current.shape[1:] != (2,):
            raise ValueError("does not fit")

    with pytest.raises(ValueError, match="does not fit"):
        pin([good, other], torch.ones(4, 2), check)
    assert not good.pinned and torch.equal(good.get()[1], torch.zeros(1, 2))  # left unchanged


def test_a_closed_pinned_link_refuses_values_and_a_scalar_is_not_a_vector() -> None:
    from tysirai.runtime.links import Closed, Link, pin

    link = Link("CONSTANT")
    link.put((0, torch.zeros(3)))
    pin([link], torch.ones(3))
    link.close()
    with pytest.raises(Closed):
        link.put((1, torch.zeros(3)))
    stream = StreamExecutor(graph({"edges": {"r:y": {"policy": "CONSTANT"}}}))
    gate = threading.Event()

    def source():
        yield {"x": torch.ones(1)}  # rank one: the trailing shapes of a scalar match
        assert gate.wait(5)

    runner = threading.Thread(target=lambda: list(stream.run(source())))
    runner.start()
    assert stream.active.wait(5)
    try:
        with pytest.raises(ValueError, match="is expected"):
            stream.swap_constant("r:y", torch.tensor(1.0))  # 0-d for (1,)
    finally:
        gate.set()
        runner.join(5)


@register_node("streamtest.Shift@1")
class Shift(Node):
    """`y = x + shift`, with `shift` one row (1, D) for all the rows of `x`."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D"), "shift": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": _X}
    rowwise: ClassVar[bool] = True

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": inputs["x"] + inputs["shift"]}


def test_a_batching_executor_reads_a_constant_once_per_batch() -> None:
    doc = {
        "schema": "graph/1",
        "inputs": {"x": "features", "shift": "features"},
        "nodes": {
            "p": {"type": "streamtest.Affine@1", "inputs": {"x": "x"}},
            "q": {"type": "streamtest.Shift@1", "inputs": {"x": "p:y", "shift": "shift"}},
        },
        "outputs": {"out": "q:y"},
        "runtime": {
            "edges": {
                "p:y": {"policy": "BATCH", "max": 4, "timeout_ms": 50},
                "shift": {"policy": "CONSTANT"},
            },
        },
    }
    stream = StreamExecutor(Graph.build(doc))
    stream.eager.node("p").delay = 0.002
    shift = torch.tensor([[1.0, 2.0, 3.0]])
    inputs = [{"x": torch.full((i % 3, 3), float(i)), "shift": shift} for i in range(30)]
    got = list(stream.run_indexed(inputs))
    eager = Executor(Graph.build(doc))
    assert [seq for seq, _ in got] == list(range(30))
    for (_, out), item in zip(got, inputs, strict=True):
        assert torch.equal(out["out"], eager(**item)["out"])
    assert stream.batched()["p:y"]["largest"] > 1  # the constant met batches of several items


@register_node("streamtest.Bias@1")
class Bias(Node):
    """No input: a learned row (1, 3); counts its steps."""

    inputs: ClassVar[dict[str, Port]] = {}
    outputs: ClassVar[dict[str, Port]] = {"y": _X}

    def __init__(self) -> None:
        super().__init__()
        self.row = torch.nn.Parameter(torch.tensor([[1.0, 2.0, 3.0]]))
        self.steps = 0

    def forward(self, **inputs: Any) -> dict[str, Any]:
        self.steps += 1
        return {"y": self.row}


def shifted(shift: str, nodes: dict[str, Any], edges: dict[str, Any]) -> Graph:
    """`out = x + shift`, the shift given by `nodes` (which may read the input `scale`)."""
    q = {"type": "streamtest.Shift@1", "inputs": {"x": "x", "shift": shift}}
    return Graph.build({
        "schema": "graph/1",
        "inputs": {"x": "features", "scale": "features"},
        "nodes": {**nodes, "q": q},
        "outputs": {"out": "q:y"},
        "runtime": {"edges": edges},
    })  # fmt: skip


def test_a_node_without_inputs_runs_once_and_gives_a_constant() -> None:
    nodes = {"b": {"type": "streamtest.Bias@1", "inputs": {}}}
    g = shifted("b:y", nodes, {"b:y": {"policy": "CONSTANT"}})
    stream = StreamExecutor(g)
    inputs = [{**item, "scale": torch.ones(1, 3)} for item in items(10)]  # scale: unread
    got = list(stream.run(inputs))
    eager = Executor(shifted("b:y", nodes, {}))
    for out, item in zip(got, inputs, strict=True):
        assert torch.equal(out["out"], eager(**item)["out"])
    assert stream.eager.node("b").steps == 1


def test_a_reader_of_constants_runs_on_each_new_value() -> None:
    nodes = {"m": {"type": "streamtest.Affine@1", "inputs": {"x": "scale"}}}
    edges = {"scale": {"policy": "CONSTANT"}, "m:y": {"policy": "CONSTANT"}}
    stream = StreamExecutor(shifted("m:y", nodes, edges))
    scale = torch.tensor([[1.0, 0.0, 3.0]])
    inputs = [{"x": torch.full((2, 3), float(i)), "scale": scale} for i in range(10)]
    before = threading.active_count()
    got = list(stream.run(inputs))
    eager = Executor(shifted("m:y", nodes, {}))
    for out, item in zip(got, inputs, strict=True):
        assert torch.equal(out["out"], eager(**item)["out"])
    assert threading.active_count() == before  # the waiting executor ends with the run


def test_a_reader_of_constants_runs_once_per_new_value(monkeypatch: pytest.MonkeyPatch) -> None:
    nodes = {"m": {"type": "streamtest.Affine@1", "inputs": {"x": "scale"}}}
    edges = {"scale": {"policy": "CONSTANT"}, "m:y": {"policy": "CONSTANT"}}
    stream = StreamExecutor(shifted("m:y", nodes, edges))
    seen: list[torch.Tensor] = []
    step = stream.eager.node("m").forward
    monkeypatch.setattr(
        stream.eager.node("m"), "forward", lambda **i: seen.append(i["x"]) or step(**i)
    )
    sent = [threading.Event(), threading.Event()]
    send = _Run.send

    def gated(run: _Run, keys: Any, seq: int, values: dict[str, Any]) -> None:
        send(run, keys, seq, values)
        if "m:y" in keys and seq < 2:
            sent[seq].set()

    monkeypatch.setattr(_Run, "send", gated)
    one, two, x = torch.ones(1, 3), torch.full((1, 3), 2.0), torch.zeros(1, 3)

    def source() -> Any:
        yield {"x": x, "scale": one}
        assert sent[0].wait(5)
        yield {"x": x, "scale": two}  # a new value: m runs again
        assert sent[1].wait(5)
        yield {"x": x, "scale": two}  # the same value: m does not run

    got = list(stream.run(source()))
    assert float(got[2]["out"][0, 0]) == 5.0  # 2 * 2 + 1; item 1 may still meet 1 * 2 + 1
    assert [float(v[0, 0]) for v in seen] == [1.0, 2.0]


def test_an_executor_without_a_streaming_input_gives_constants_only() -> None:
    nodes = {"b": {"type": "streamtest.Bias@1", "inputs": {}}}
    with pytest.raises(ValueError, match=r"the keys \['b:y'\] that others read from it must be"):
        StreamExecutor(shifted("b:y", nodes, {}))  # b:y is FIFO
    with pytest.raises(ValueError, match="graph outputs must read at least one non-CONSTANT"):
        StreamExecutor(
            graph({"edges": {"s:y": {"policy": "CONSTANT"}, "p:y": {"policy": "CONSTANT"}}})
        )


def refreshing_run(
    monkeypatch: pytest.MonkeyPatch, release: threading.Event, fail: bool
) -> StreamExecutor:
    """A run whose constant executor `refresh` starts a refresh after the first item and holds
    it until `release`; the run ends during that refresh. `fail`: the refresh then raises."""
    nodes = {"m": {"type": "streamtest.Affine@1", "inputs": {"x": "scale"}}}
    edges = {"scale": {"policy": "CONSTANT"}, "m:y": {"policy": "CONSTANT"}}
    stream = StreamExecutor(shifted("m:y", nodes, edges), executors={"refresh": ["m"]})
    m, ran, refreshing = stream.eager.node("m"), threading.Event(), threading.Event()
    step = m.forward

    def forward(**i: Any) -> dict[str, Any]:
        if ran.is_set():
            refreshing.set()
            assert release.wait(5)
            if fail:
                raise ValueError("refresh failed")
        out = step(**i)
        ran.set()
        return out

    monkeypatch.setattr(m, "forward", forward)
    x = torch.zeros(1, 3)

    def source() -> Any:
        yield {"x": x, "scale": torch.ones(1, 3)}
        assert ran.wait(5)
        yield {"x": x, "scale": torch.full((1, 3), 2.0)}
        assert refreshing.wait(5)  # the run ends during the refresh

    stream.source = source  # type: ignore[attr-defined]
    stream.refreshing = refreshing  # type: ignore[attr-defined]
    return stream


def test_an_executor_still_running_at_the_end_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    import tysirai.runtime.stream as stream_module

    monkeypatch.setattr(stream_module, "JOIN_SECONDS", 0.01)
    release = threading.Event()
    stream = refreshing_run(monkeypatch, release, fail=False)
    try:
        with pytest.warns(RuntimeWarning, match=r"executors \['refresh'\] still ran"):
            assert len(list(stream.run(stream.source()))) == 2  # type: ignore[attr-defined]
    finally:
        release.set()
        for thread in stream.threads:
            thread.join(5)


def released_at_cleanup(monkeypatch: pytest.MonkeyPatch, release: threading.Event) -> None:
    """The refresh is let go when the run starts its cleanup, not after some time."""
    close = _Run.close

    def closing(run: _Run) -> None:
        close(run)
        release.set()

    monkeypatch.setattr(_Run, "close", closing)


def test_a_refresh_failing_after_the_end_is_a_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    release = threading.Event()
    stream = refreshing_run(monkeypatch, release, fail=True)
    released_at_cleanup(monkeypatch, release)  # fails within the join of the end
    with pytest.warns(RuntimeWarning, match="failed after the end of the run: .*refresh failed"):
        assert len(list(stream.run(stream.source()))) == 2  # type: ignore[attr-defined]


def test_a_refresh_failing_after_an_early_close_is_a_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    release = threading.Event()
    stream = refreshing_run(monkeypatch, release, fail=True)
    released_at_cleanup(monkeypatch, release)
    run = stream.run(stream.source())  # type: ignore[attr-defined]
    next(run)
    next(run)  # both outputs
    assert stream.refreshing.wait(5)  # type: ignore[attr-defined]  # the refresh started and holds
    with pytest.warns(RuntimeWarning, match="failed after the end of the run: .*refresh failed"):
        run.close()  # the caller stops early: the cleanup still reports the failure


@register_node("streamtest.RowAdd@1")
class RowAdd(Node):
    """`y = a + b`, row by row; `delay` seconds per step."""

    inputs: ClassVar[dict[str, Port]] = {"a": Tensor("B", "D"), "b": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": _X}
    rowwise: ClassVar[bool] = True

    def __init__(self) -> None:
        super().__init__()
        self.delay = 0.0

    def forward(self, **inputs: Any) -> dict[str, Any]:
        time.sleep(self.delay)
        return {"y": inputs["a"] + inputs["b"]}


def joined(other: str, policy: dict[str, Any] | None = None) -> Graph:
    """x -> p (BATCH) and x -> `other` r, joined by `j = p:y + r:y`."""
    return Graph.build({
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": {
            "p": {"type": "streamtest.Affine@1", "inputs": {"x": "x"}},
            "r": {"type": other, "inputs": {"x": "x"}},
            "j": {"type": "streamtest.RowAdd@1", "inputs": {"a": "p:y", "b": "r:y"}},
        },
        "outputs": {"out": "j:y"},
        "runtime": {"edges": {
            "p:y": {"policy": "BATCH", "max": 4, "timeout_ms": 50}, "r:y": policy or {}
        }},
    })  # fmt: skip


def test_a_batch_key_is_joined_with_another_path() -> None:
    stream = StreamExecutor(joined("streamtest.Affine@1"))
    stream.eager.node("j").delay = 0.002  # items pile up: batches of several
    inputs = [{"x": torch.full((i % 3, 3), float(i))} for i in range(30)]
    got = list(stream.run_indexed(inputs))
    eager = Executor(joined("streamtest.Affine@1"))
    assert [seq for seq, _ in got] == list(range(30))
    for (_, out), item in zip(got, inputs, strict=True):
        assert torch.equal(out["out"], eager(**item)["out"])
    assert stream.batched()["p:y"]["largest"] > 1


def test_a_joined_key_does_not_keep_the_batches_small() -> None:
    g = joined("streamtest.Affine@1")
    edges = {"p:y": EdgeSpec(policy="BATCH", max=32, timeout_ms=5000)}
    stream = StreamExecutor(g, edges=edges)
    assert len(list(stream.run(items(96)))) == 96
    stats = stream.batched()["p:y"]
    assert (stats["batches"], stats["largest"]) == (3, 32)  # full batches, no timeout
    assert stream.links["j"]["r:y"].size == 64
    small = {**edges, "r:y": EdgeSpec(policy="FIFO", max=8)}
    with pytest.warns(RuntimeWarning, match=r"'r:y' \(max 8\) is joined to the BATCH key 'p:y'"):
        assert StreamExecutor(g, edges=small)._link("r:y", "j").size == 8
    for policy, size in (("LIFO", 1), ("CONSTANT", 8)):
        kept = StreamExecutor(g, edges={**edges, "r:y": EdgeSpec(policy=policy)})
        assert kept._link("r:y", "j").size == size


def test_an_item_dropped_on_the_joined_path_is_left_out_of_the_batch() -> None:
    g = joined("streamtest.Affine@1", {"policy": "LIFO"})
    stream = StreamExecutor(g)
    stream.eager.node("j").delay = 0.003  # r:y drops while j works; p:y keeps every item
    inputs = [{"x": torch.full((2, 3), float(i))} for i in range(40)]
    got = list(stream.run_indexed(inputs))
    eager = Executor(joined("streamtest.Affine@1"))
    seqs = [seq for seq, _ in got]
    assert seqs == sorted(set(seqs)) and seqs[-1] == 39 and len(seqs) < 40
    for seq, out in got:
        assert torch.equal(out["out"], eager(**inputs[seq])["out"])


def test_a_joined_key_must_have_the_rows_of_the_batch() -> None:
    stream = StreamExecutor(joined("streamtest.Total@1"))  # one row per item, not two
    with pytest.raises(ExecutionError, match="has \\[1\\] rows per item, not \\[2\\]"):
        list(stream.run([{"x": torch.ones(2, 3)}]))


def test_an_executor_batches_one_key() -> None:
    with pytest.raises(ValueError, match="an executor batches one key"):
        StreamExecutor(joined("streamtest.Affine@1", {"policy": "BATCH"}))


def test_a_dropped_item_still_reads_the_other_joined_links() -> None:
    one = torch.ones(1, 3)
    x, a, b = Link("BATCH", 1), Link("LIFO", 1), Link("FIFO", 1)
    x.put((0, one * 0))
    a.put((1, one))  # `a` dropped item 0
    b.put((0, one))  # full: the source waits on it before it sends item 1 of `x`

    def source() -> None:
        b.put((1, one))
        x.put((1, one))

    threading.Thread(target=source, daemon=True).start()
    got: list[Any] = []
    links = {"x": x, "a": a, "b": b}
    worker = threading.Thread(target=lambda: got.append(_gather_batch(links, "x", {})))
    worker.start()
    worker.join(5)
    for link in (x, a, b):
        link.close()  # frees a stuck worker
    assert got and got[0] is not None, "item 0 of `b` was never read: the source is stuck"
    assert [seqs for seqs, _, _ in got[0]] == [[1]]


def test_closing_the_run_closes_the_indexed_run_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    closed, kept = threading.Event(), []

    def indexed(inputs: Any) -> Any:
        try:
            yield 0, {"y": 1}
            yield 1, {"y": 2}
        finally:
            closed.set()

    def run_indexed(inputs: Any) -> Any:
        generator = indexed(inputs)
        kept.append(generator)  # held elsewhere, as a reference cycle would: no GC close
        return generator

    stream = StreamExecutor.__new__(StreamExecutor)
    monkeypatch.setattr(stream, "run_indexed", run_indexed, raising=False)
    run = stream.run([])
    assert next(run) == {"y": 1}
    run.close()  # the caller stops early: the cleanup of the run happens now
    assert closed.is_set()
