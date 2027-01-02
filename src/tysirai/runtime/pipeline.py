"""Pipelines: a graph file with source and sink nodes, run by `tysirai run` (issue #244).

A source node (`io.Video@1`) has no inputs and gives the items, one at a time; a sink node
(`io.JSONL@1`, `io.VideoWriter@1`, `io.Window@1`) reads values and writes them. The runner
takes them out of the document before the graph is built: the source outputs that nodes read
become graph inputs (named after the port), the values that sinks read become graph outputs,
and the rest is built with `tysirai.build` and run by the reference executor (eager) or the
stream executor (`stream=True`). So the graph, its executors and its evaluation do not change.

Built on: tysirai.build, the reference and stream executors, threading.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import queue
import sys
import threading
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from tysirai.core.schema.runtime import EdgeSpec
from tysirai.hosts.names import redact

__all__ = [
    "COMMANDS",
    "SINKS",
    "SOURCES",
    "Pipeline",
    "RunContext",
    "SourceLostError",
    "apply_sets",
    "command",
    "frame_group",
    "register_command",
    "register_sink",
    "register_source",
    "run",
    "split",
]

SOURCES: dict[str, Any] = {}
"""Source node type name to its class: `__init__(**args)`, `types` (port to graph input type),
`__iter__` giving dicts of port to value, and `paced` (a file read at its own frame rate). At the
end `ended` may say why (`source lost` fails the run) and `note` what to tell the user."""
SINKS: dict[str, Any] = {}
"""Sink node type name to its class: `__init__(**args)`, `start(info)` (the run header, before
the first item), `write(values, item)` and `close()`; `stopped` set to true ends the run."""

COMMANDS: dict[str, Callable[[RunContext, str], str]] = {}
"""Command word to its function `(context, rest of the line) -> message`: a live command of a
stream run, or a command given with `--do` before the run starts. Packs add theirs."""

KEPT = 64  # stream mode: items whose images are held for the sinks while the graph works


def register_source(name: str) -> Callable[[type], type]:
    def add(cls: type) -> type:
        SOURCES[name] = cls
        return cls

    return add


def register_sink(name: str) -> Callable[[type], type]:
    def add(cls: type) -> type:
        SINKS[name] = cls
        return cls

    return add


BUILTIN_COMMANDS = frozenset({"pause", "resume", "cancel", "set", "swap"})
MAX_SWAPS = 16
"""Swaps that may wait at once in a stream run; a later one is ignored until one ends."""


def register_command(name: str) -> Callable[[Callable[..., str]], Callable[..., str]]:
    if name in BUILTIN_COMMANDS:
        raise ValueError(
            f"{name!r} is a command of the runtime; give the pack command another name"
        )

    def add(fn: Callable[..., str]) -> Callable[..., str]:
        COMMANDS[name] = fn
        return fn

    return add


class SourceLostError(OSError):
    """A live source stopped giving frames. The sinks were closed as at the end of a run."""


@dataclass
class RunContext:
    """What a command may use: the built graph, its device, the stream executor (None in
    eager mode) and a dict where a command keeps its state for the run."""

    model: Any
    device: str
    stream: Any = None
    state: dict[str, Any] = field(default_factory=dict)


def _load_io() -> None:
    import tysirai.runtime.sinks
    import tysirai.runtime.sources  # noqa: F401  (they register their nodes)
    from tysirai.core.registry import load_plugins

    load_plugins()  # packs may add sources and sinks


@dataclass
class Pipeline:
    """A pipeline document split into its source, its graph and its sinks."""

    source: str
    source_type: str
    source_args: dict[str, Any]
    graph: dict[str, Any]
    inputs: dict[str, str]
    """Graph input name to the source port it takes."""
    sinks: dict[str, tuple[str, dict[str, Any], dict[str, str]]] = field(default_factory=dict)
    """Sink name to (type, args, port to `node:port` or `<source>:<port>`)."""
    outputs: dict[str, str] = field(default_factory=dict)
    """`node:port` read by a sink to the graph output that gives it."""
    sources: dict[str, tuple[str, dict[str, Any]]] = field(default_factory=dict)
    """Every source: name to (type, args). With several, their items are read in lockstep
    and a port `p` of source `s` is the item key `s_p`."""

    def key(self, source: str, port: str) -> str:
        """The item key (and graph input) of a port of a source."""
        return port if len(self.sources) <= 1 else f"{source}_{port}"


class Zip:
    """Several sources read in lockstep: one item of each per item, with the keys
    `<source>_<port>`; the run ends with the shortest source. `time` is the latest time of
    the item, for pacing."""

    def __init__(self, parts: Mapping[str, Any]) -> None:
        self.parts = dict(parts)
        self.types = {
            f"{n}_{p}": kind for n, s in self.parts.items() for p, kind in s.types.items()
        }
        self.values = tuple(
            f"{n}_{v}" for n, s in self.parts.items() for v in getattr(s, "values", ())
        )
        self.paced = any(getattr(s, "paced", False) for s in self.parts.values())
        self.ended: str | None = None
        self.note = ""

    @property
    def fps(self) -> float | None:
        rates = [r for s in self.parts.values() if (r := getattr(s, "fps", None))]
        return min(rates) if rates else None

    @property
    def times(self) -> dict[str, str]:
        return {n: t for n, s in self.parts.items() if (t := getattr(s, "times", None))}

    def __iter__(self) -> Iterator[dict[str, Any]]:
        readers = {n: iter(s) for n, s in self.parts.items()}
        try:
            while True:
                item: dict[str, Any] = {}
                times = []
                for name, reader in readers.items():
                    part = next(reader, None)
                    if part is None:  # its end is the end of the run
                        self.ended = getattr(self.parts[name], "ended", None)
                        note = getattr(self.parts[name], "note", "")
                        self.note = f"{name}: {note}" if note else ""
                        return
                    item.update({f"{name}_{k}": v for k, v in part.items()})
                    if "time" in part:
                        times.append(float(part["time"]))
                if times:
                    item["time"] = max(times)
                yield item
        finally:
            _close_all(readers.values())  # a generator over a camera releases it

    def close(self) -> None:
        _close_all(self.parts.values())


def _close_all(objects: Iterable[Any]) -> None:
    """Close each object that can be closed; one that fails does not keep the others open."""
    with contextlib.ExitStack() as stack:
        for obj in objects:
            if hasattr(obj, "close"):
                stack.callback(obj.close)


def apply_sets(raw: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of the document with node arguments set, from `{"node.arg": value}`, as
    `override_args` does on a graph (a pipeline document is not a graph until it is split)."""
    doc = copy.deepcopy(dict(raw))
    for key, value in overrides.items():
        node, _, arg = key.partition(".")
        if not node or not arg:
            raise ValueError(f"override {key!r}: expected 'node.argument'")
        if node not in doc.get("nodes", {}):
            raise ValueError(f"override {key!r}: no node {node!r} (nodes: {sorted(doc['nodes'])})")
        doc["nodes"][node].setdefault("args", {})[arg] = value
    return doc


def split(raw: Mapping[str, Any]) -> Pipeline:
    """Take the source and sink nodes out of a pipeline document."""
    _load_io()
    raw = copy.deepcopy(dict(raw))  # the caller's document stays as it is
    nodes = dict(raw.get("nodes", {}))
    names = [n for n, spec in nodes.items() if spec.get("type") in SOURCES]
    if not names:
        raise ValueError("a pipeline needs at least one source node")
    specs = {n: nodes.pop(n) for n in names}
    for name, spec in specs.items():
        if spec.get("inputs"):
            raise ValueError(f"source {name!r} takes no inputs")
    kinds = {n: SOURCES[spec["type"]] for n, spec in specs.items()}
    source, spec = names[0], specs[names[0]]
    pipeline = Pipeline(source, spec["type"], dict(spec.get("args", {})), {}, {})
    pipeline.sources = {n: (s["type"], dict(s.get("args", {}))) for n, s in specs.items()}
    taken: dict[str, str] = {}
    for name, kind in kinds.items():  # `a_b:c` and `a:b_c` would both be the key `a_b_c`
        for port in [*kind.types, *getattr(kind, "values", ())]:
            key = pipeline.key(name, port)
            if taken.setdefault(key, f"{name}:{port}") != f"{name}:{port}":
                raise ValueError(f"{taken[key]} and {name}:{port} are both the item key {key!r}")
    sinks = {n: nodes.pop(n) for n in [n for n, s in nodes.items() if s.get("type") in SINKS]}
    if not sinks:
        raise ValueError("a pipeline needs at least one sink node")
    inputs: dict[str, str] = {}
    for name, node in nodes.items():
        for port, ref in node.get("inputs", {}).items():
            producer, _, out = ref.partition(":")
            if producer in sinks:
                raise ValueError(f"{name}.{port}: a sink gives no outputs ({ref!r})")
            if producer in kinds:
                if out not in kinds[producer].types:
                    raise ValueError(f"{name}.{port}: {producer!r} has no output {out!r}")
                key = pipeline.key(producer, out)
                inputs[key] = key
                node.setdefault("inputs", {})[port] = key
    pipeline.inputs = inputs
    outputs: dict[str, str] = {}
    for name, sink in sinks.items():
        reads = dict(sink.get("inputs", {}))
        for port, ref in reads.items():
            producer, _, out = ref.partition(":")
            if producer in kinds:
                kind = kinds[producer]
                if out not in kind.types and out not in getattr(kind, "values", ()):
                    raise ValueError(f"{name}.{port}: {producer!r} has no output {out!r}")
            elif producer in sinks or producer not in nodes or not out:
                raise ValueError(f"{name}.{port}: {ref!r} is not a node output")
            else:
                if ref not in outputs:  # one name per reference: `a__b:c` is not `a:b__c`
                    alias = f"pipeline_{len(outputs)}"
                    while alias in raw.get("outputs", {}):
                        alias += "_"
                    outputs[ref] = alias
        pipeline.sinks[name] = (sink["type"], dict(sink.get("args", {})), reads)
    if not inputs:
        raise ValueError(f"no node reads the source {source!r}")
    types = {pipeline.key(n, p): t for n, kind in kinds.items() for p, t in kind.types.items()}
    graph = {k: v for k, v in raw.items() if k not in ("nodes", "inputs", "outputs")}
    graph["inputs"] = {key: types[key] for key in inputs}
    graph["nodes"] = nodes
    graph["outputs"] = {**dict(raw.get("outputs", {})), **{v: k for k, v in outputs.items()}}
    runtime = raw.get("runtime")
    edges = runtime.get("edges") if isinstance(runtime, dict) else None
    if isinstance(runtime, dict) and isinstance(edges, dict):  # else the graph schema refuses it
        graph["runtime"] = {**runtime, "edges": _source_edges(edges, pipeline, kinds)}
    pipeline.graph, pipeline.outputs = graph, outputs
    return pipeline


def _source_edges(
    edges: Mapping[str, Any], pipeline: Pipeline, kinds: Mapping[str, Any]
) -> dict[str, Any]:
    """`runtime.edges` with the port of a source (`cam:images`) as its graph input."""
    found: dict[str, Any] = {}
    for ref, spec in edges.items():
        # a key that is no text, such as a number in YAML, goes on to the error of the schema
        producer, _, out = ref.partition(":") if isinstance(ref, str) else ("", "", "")
        key = ref
        if producer in kinds and out:
            kind, key = kinds[producer], pipeline.key(producer, out)
            if out not in kind.types and out not in getattr(kind, "values", ()):
                raise ValueError(f"runtime.edges.{ref}: {producer!r} has no output {out!r}")
            if key not in pipeline.inputs:  # read by the sinks only: there is no queue
                raise ValueError(f"runtime.edges.{ref}: no node reads it")
        if key in found:  # by the name of the input and by that of the source
            raise ValueError(f"runtime.edges.{ref}: the input {key!r} is set twice")
        found[key] = spec
    return found


def frame_group(order: list[str], nodes: Mapping[str, Any], key: str) -> list[str]:
    """The nodes of `order` that read `key` and every node they depend on from the first of
    them on: one executor for them, so that they work on the same item of a `LIFO` key (two
    `LIFO` links would drop different items, and a join of their paths would wait)."""
    return _closure(order, nodes, [n for n in order if key in nodes[n].inputs.values()])


def _closure(order: list[str], nodes: Mapping[str, Any], members: Collection[str]) -> list[str]:
    """`members` and every node they depend on from the first of them on, in `order`."""
    need = set(members)
    for name in reversed(order):
        if name in need:
            need |= {ref.split(":")[0] for ref in nodes[name].inputs.values() if ":" in ref}
    first = min((order.index(n) for n in members), default=0)
    return [n for n in order[first:] if n in need]


def _stream_executor(model: Any, inputs: Mapping[str, str]) -> Any:
    from tysirai.runtime.stream import StreamExecutor

    # by default images keep the newest only; small values (an index) are queued, so the source
    # never waits on them and a join finds the item of the same input
    runtime = model.document.runtime
    edges = {
        k: EdgeSpec(policy="LIFO", max=1) if kind == "image" else EdgeSpec(max=4096)
        for k, kind in inputs.items()
    }
    if runtime is not None:  # the settings of the file win
        edges |= {k: spec for k, spec in runtime.edges.items() if k in inputs}
    lifo = [k for k, spec in edges.items() if spec.policy == "LIFO"]
    order, nodes = model.executor.order, model.document.nodes
    merged: list[list[str]] = []
    for key in lifo:  # a node that reads two image inputs joins their groups
        group = frame_group(order, nodes, key)
        while others := [m for m in merged if set(group) & set(m)]:
            for other in others:
                merged.remove(other)
            # the merged group starts earlier: it also needs what lies between
            group = _closure(order, nodes, set(group).union(*others))
        if group:
            merged.append(group)
    groups = {f"frame_{i}": g for i, g in enumerate(merged)}
    return StreamExecutor(model.executor, executors=groups or None, edges=edges)


def command(context: RunContext, line: str) -> str:
    """Run one command line (`set NODE.ARG VALUE` or a registered command); give its message."""
    word, *rest = line.split(None, 1) or [""]  # any whitespace after the command word
    if word in COMMANDS:
        return COMMANDS[word](context, rest[0].strip() if rest else "")
    words = line.split(None, 2)  # the value may hold spaces, for swap and set (#816)
    if word == "swap" and len(words) == 3:  # a CONSTANT link of the stream, to a JSON value
        if context.stream is None:
            raise ValueError("swap needs a --stream run")
        value = json.loads(words[2])
        context.stream.swap_constant(words[1], torch.as_tensor(value, device=context.device))
        return f"{words[1]} swapped"
    if len(words) != 3 or word != "set" or "." not in words[1]:
        known = ", ".join(
            ["pause", "resume", "cancel", "set NODE.ARG VALUE", "swap KEY VALUE", *sorted(COMMANDS)]
        )
        raise ValueError(f"expected one of: {known}")
    node, _, arg = words[1].partition(".")
    value = json.loads(words[2])
    current = getattr(context.model.executor.node(node), arg, None)
    if current is not None and not _same_kind(current, value):
        raise ValueError(f"{words[1]} is {type(current).__name__}, not {type(value).__name__}")
    if isinstance(current, float):  # `0` for a float stays a float, so `0.4` is taken next
        value = float(value)
    if context.stream is not None:  # applied by its executor before its next step
        context.stream.set_param(node, arg, value)
        return f"{words[1]} queued: {words[2]}"
    set_param(context.model.executor.node(node), arg, value)
    return f"{words[1]} set to {words[2]}"


def set_param(node: Any, name: str, value: Any) -> None:
    if not hasattr(node, name):
        raise ValueError(f"the node has no parameter {name!r}")
    setattr(node, name, value)


def _same_kind(current: Any, value: Any) -> bool:
    """A live value of the kind of the one it replaces (an int may replace a float)."""
    if isinstance(current, bool) or isinstance(value, bool):
        return isinstance(current, bool) and isinstance(value, bool)
    if isinstance(current, float):
        return isinstance(value, (int, float))
    return isinstance(value, type(current))


def _commands(
    lines: Iterable[str],
    context: RunContext,
    paused: threading.Event,
    stop: threading.Event | None = None,
    started: threading.Event | None = None,
) -> None:
    """Live commands of a stream run: `pause`, `resume`, `cancel`, `set NODE.ARG VALUE`,
    `swap KEY VALUE` and the commands of the packs. A swap waits for the first value of its
    link, so the swaps run in order on one worker thread, at most `MAX_SWAPS` waiting:
    `resume` and `cancel` are still read meanwhile."""
    swaps: queue.Queue[str | None] = queue.Queue(MAX_SWAPS)
    worker: threading.Thread | None = None

    def swap_all() -> None:  # ends with the run, or at the end of the commands
        while stop is None or not stop.is_set():
            try:
                line = swaps.get(timeout=0.1)
            except queue.Empty:
                continue
            if line is None:
                return
            if stop is None or not stop.is_set():  # a swap queued before a cancel is dropped
                run_line(line)

    def run_line(line: str) -> None:
        if line.split()[0] == "swap" and started is not None:  # the links exist once it starts
            while not started.wait(0.05):
                if stop is not None and stop.is_set():
                    return
        try:
            message = command(context, line)
        except (SystemExit, Exception) as error:  # a wrong command never stops the run
            print(f"ignored {line.strip()!r}: {error}", file=sys.stderr)
            return
        print(message, file=sys.stderr)

    for line in lines:
        words = line.split()
        if not words:
            continue
        if words in (["pause"], ["resume"]):
            paused.set() if words == ["pause"] else paused.clear()
            print("paused" if paused.is_set() else "resumed", file=sys.stderr)
            continue
        if words == ["cancel"] and stop is not None:  # no new frame; those in flight finish
            stop.set()
            print("cancelled", file=sys.stderr)
            break
        if words[0] == "swap":
            try:
                if worker is None:
                    worker = threading.Thread(target=swap_all, name="swaps", daemon=True)
                    worker.start()
                swaps.put_nowait(line)
            except (RuntimeError, queue.Full) as error:  # the reader goes on with the next lines
                worker = worker if worker is not None and worker.is_alive() else None
                print(
                    f"ignored {line.strip()!r}: {str(error) or 'too many swaps wait'}",
                    file=sys.stderr,
                )
            continue
        run_line(line)
    while worker is not None and worker.is_alive():  # a waiting swap ends with the run
        try:
            swaps.put(None, timeout=0.1)
            break
        except queue.Full:
            continue
    if worker is not None:
        worker.join()


def provenance(model: Any) -> dict[str, Any]:
    """Per component of the graph: its model and, when it is published, the host, revision and
    SHA-256 of its files, as loaded."""
    found = model.component_provenance
    return {
        name: {"model": ref, **{k: v for k, v in found.get(name, {}).items() if k != "name"}}
        for name, ref in model.components.items()
    }


def _value(ref: str, pipeline: Pipeline, item: Mapping[str, Any], out: Mapping[str, Any]) -> Any:
    producer, _, port = ref.partition(":")
    if producer in pipeline.sources:
        return item.get(pipeline.key(producer, port))
    return out[pipeline.outputs[ref]]


def run(
    path: str | Path | Mapping[str, Any],
    *,
    stream: bool = False,
    device: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    slots: Mapping[str, str] | None = None,
    trust_code: bool = False,
    commands: Iterable[str] | None = None,
    do: Iterable[str] = (),
    place: Mapping[str, str] | None = None,
    stop: threading.Event | None = None,
    backend: str | None = None,
) -> dict[str, Any]:
    """Run a pipeline file; give the numbers of items read, processed, skipped and paused, and why
    the run `ended`: `end of file`, `file incomplete`, `limit`, `cancelled` (also by a sink), or
    `end of source`. A camera that stops giving frames raises `SourceLostError`. `do` are
    commands run once before any sink opens (for example `gallery DIR`); one that fails stops
    the run. `place` (node or component to device) adds to and overrides `runtime.placement`
    of the file; the other nodes run on `device`. `backend` is the build of every component."""
    from tysirai.api import build
    from tysirai.core.schema import read_raw
    from tysirai.devices import as_device, default_device

    raw = read_raw(path) if not isinstance(path, Mapping) else dict(path)
    overrides = dict(overrides or {})
    pipeline = split(apply_sets(raw, overrides))
    _check_paths(pipeline, None if isinstance(path, Mapping) else path)  # before any open
    device = str(as_device(device or default_device()))
    model = build(pipeline.graph, slots=slots, trust_code=trust_code, backend=backend).eval()
    placement = {**((pipeline.graph.get("runtime") or {}).get("placement") or {}), **(place or {})}
    if placement:  # each node straight to its device; an unknown node or device stops here
        model.executor.place({k: as_device(v) for k, v in placement.items()}, default=device)
    else:
        model.to(device)
    parts = {n: SOURCES[kind](**args) for n, (kind, args) in pipeline.sources.items()}
    source = parts[pipeline.source] if len(parts) == 1 else Zip(parts)
    kinds = pipeline.graph["inputs"]
    runner = _stream_executor(model, kinds) if stream else None  # checked before any sink opens
    context = RunContext(model, device)  # no stream yet: a `--do` command is applied at once
    for line in do:  # before any sink opens: a refused command truncates no log
        print(command(context, line), file=sys.stderr)
    context.stream = runner  # live commands are queued from here on
    sinks: dict[str, Any] = {}
    with contextlib.ExitStack() as closing:  # every sink built is closed, even if one fails
        if hasattr(source, "close"):  # a camera opened for its rate, if no frame is read
            closing.callback(source.close)
        for name, (kind, args, _) in pipeline.sinks.items():
            sinks[name] = SINKS[kind](**args)
            closing.callback(sinks[name].close)
            if hasattr(sinks[name], "bind"):  # a sink that reads the graph (names of a gallery)
                sinks[name].bind(context, pipeline.sinks[name][2])
        info = {
            "pipeline": Path(path).name if not isinstance(path, Mapping) else None,
            "tysirai": _version(),
            "stream": stream,
            "overrides": {key: _redact(value) for key, value in overrides.items()},
            "fps": getattr(source, "fps", None),
            "models": provenance(model),
        }
        if times := getattr(source, "times", None):  # else the index over the frame rate
            info["time"] = times
        counts: dict[str, Any] = dict.fromkeys(("read", "processed", "skipped", "paused"), 0)
        counts["ended"] = "cancelled"  # unless the source comes to its end

        def graph_inputs(item: Mapping[str, Any]) -> dict[str, Any]:
            return {name: item[port].to(device) for name, port in pipeline.inputs.items()}

        def deliver(item: Mapping[str, Any], out: Mapping[str, Any]) -> bool:
            counts["processed"] += 1
            for name, (_, _, reads) in pipeline.sinks.items():
                values = {port: _value(ref, pipeline, item, out) for port, ref in reads.items()}
                sinks[name].write(values, item)
            return any(getattr(sink, "stopped", False) for sink in sinks.values())

        for sink in sinks.values():
            sink.start(info)
        with torch.inference_mode():
            if runner is None:
                for item in source:
                    if stop is not None and stop.is_set():  # a job cancelled (#495)
                        break
                    counts["read"] += 1
                    if deliver(item, model(**graph_inputs(item))):
                        break
                else:
                    if stop is None or not stop.is_set():
                        counts["ended"] = _ended(source)
            else:
                # every image port of the source, also those only sinks read
                types = getattr(source, "types", {})
                images = {port for port, kind in types.items() if kind == "image"}
                small = {k for k, kind in kinds.items() if kind != "image"}
                links = {k for keys in runner.reads.values() for k in keys} - small
                lossless = [k for k in links if runner.holds(k)]
                if not any(k in kinds for k in lossless):  # no camera waits for the graph
                    lossless = [k for k in lossless if k in runner.edges]
                elif len(lossless) == len(links):
                    images = set()  # no frame is dropped: the queues bound those that wait
                # else a frame can still wait in the queues that drop nothing, one after the other
                limit = KEPT + sum(runner.holds(k) for k in lossless)
                _streamed(
                    runner, source, graph_inputs, deliver, counts, commands, images, context,
                    stop, limit,
                )  # fmt: skip
    counts["skipped"] = counts["read"] - counts["processed"] - counts["paused"]
    note = getattr(source, "note", "")
    if counts["ended"] == "source lost":  # the sinks are closed: what they wrote can be read
        numbers = ", ".join(f"{k} {counts[k]}" for k in ("read", "processed", "skipped", "paused"))
        raise SourceLostError(f"{note} ({numbers})")
    if note and counts["ended"] != "cancelled":
        print(f"warning: {note}", file=sys.stderr)
    return counts


def _ended(source: Any) -> str:
    return getattr(source, "ended", None) or "end of source"


def _check_paths(pipeline: Pipeline, document: str | Path | None = None) -> None:
    """Refuse a sink path that is a source file, the pipeline file or the path of another
    sink: opening it would truncate the video or the pipeline, or two sinks would write one
    file. Two sources may read one file."""
    read: list[tuple[str, Any]] = [("the pipeline file", document)]
    for name, (_, args) in pipeline.sources.items():
        camera = args.get("camera")
        read.append((name, args.get("path")))
        if isinstance(camera, os.PathLike) or (isinstance(camera, str) and "://" not in camera):
            read.append((name, camera))  # a stream URL is not a local file
    seen = [(n, Path(v)) for n, v in read if isinstance(v, (str, os.PathLike))]
    for name, (_, args, _) in pipeline.sinks.items():
        value = args.get("path")
        if not isinstance(value, (str, os.PathLike)):
            continue
        path = Path(value)
        for other, earlier in seen:
            same = path.resolve() == earlier.resolve()
            if same or (path.exists() and earlier.exists() and path.samefile(earlier)):
                raise ValueError(f"{name} and {other} use the same file {value!r}")
        seen.append((name, path))


_redact = redact  # the log header shows no password of a URL


def _version() -> str:
    from tysirai import __version__

    return __version__


def _streamed(
    runner: Any,
    source: Any,
    graph_inputs: Callable[[Mapping[str, Any]], dict[str, Any]],
    deliver: Callable[[Mapping[str, Any], Mapping[str, Any]], bool],
    counts: dict[str, Any],
    commands: Iterable[str] | None,
    images: set[str],
    context: RunContext | None = None,
    stop: threading.Event | None = None,
    limit: int | None = None,
) -> None:
    """`limit`: the newer items after which a waiting item loses its `images`; by default
    `KEPT`."""
    limit = KEPT if limit is None else limit
    paused, started = threading.Event(), threading.Event()
    stop = stop if stop is not None else threading.Event()  # a caller may stop it directly
    if commands is not None and context is not None:
        threading.Thread(
            target=_commands, args=(commands, context, paused, stop, started), daemon=True
        ).start()
    kept: dict[int, Mapping[str, Any]] = {}  # by the number of the input given to the stream

    def items() -> Iterator[dict[str, Any]]:
        start, sent = time.monotonic(), 0
        started.set()  # read in the source thread of the stream: its links exist
        frames = iter(source)
        while not stop.is_set():  # checked before each read: no frame is read after cancel
            item = next(frames, None)
            if item is None or stop.is_set():
                if not stop.is_set():
                    counts["ended"] = _ended(source)
                return
            counts["read"] += 1
            # a file at its own rate, as a camera gives it; a cancel ends the wait, with no frame
            delay = float(item.get("time", 0.0)) - (time.monotonic() - start)
            if getattr(source, "paced", False) and stop.wait(max(0.0, delay)):
                return
            if paused.is_set():  # read and dropped: the video goes on, as a camera does
                counts["paused"] += 1
                continue
            kept[sent] = item
            old = kept.get(sent - limit)
            if old is not None:  # still waited for after `limit` more items: free its images
                kept[sent - limit] = {k: (None if k in images else v) for k, v in old.items()}
            sent += 1
            yield graph_inputs(item)

    results = runner.run_indexed(items())
    try:
        for seq, out in results:
            for old in [k for k in list(kept) if k < seq]:  # items dropped by a LIFO input
                del kept[old]
            if deliver(kept.pop(seq), out):
                counts["ended"] = "cancelled"
                break
    finally:  # also when a sink fails: the reader stops, even while paused, then the stream
        stop.set()
        close = getattr(results, "close", None)
        if close is not None:
            close()
