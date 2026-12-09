"""Reference executor.

Runs `module` and `external` nodes in topological order on one device; an `external` node
(text generation) calls its engine in-process (TYSIR.md 7.6). Its outputs define what a graph
computes; faster executors must reproduce them.

Built on: torch.
"""

from __future__ import annotations

from collections.abc import Iterable
from contextlib import nullcontext
from typing import Any, cast

import torch
from torch import nn

from tysirai.core.graph import Graph
from tysirai.core.node import Node

RUNNABLE = frozenset({"module", "external"})
"""Node kinds the reference executor runs; `split`, `merge`, `loop` and `graph` come later."""


class ExecutionError(RuntimeError):
    """A node failed or returned something other than its declared outputs."""


class Executor(nn.Module):
    """Executes a validated graph. Node modules live in a `ModuleDict`, so `state_dict`,
    `.to()` and `torch.compile` work as for any module.

    Nodes whose outputs nobody consumes are not built and not run. Optional outputs are
    requested from a node only if something consumes them; `extra_outputs` adds producer keys
    (`node:port`) that `run` should return too, for debugging.
    """

    def __init__(
        self,
        graph: Graph,
        *,
        extra_outputs: Iterable[str] = (),
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.graph = graph
        self.extra_outputs = list(extra_outputs)
        for key in self.extra_outputs:
            node, _, port = key.partition(":")
            if node not in graph.nodes or port not in graph.nodes[node].cls.outputs:
                raise ValueError(f"unknown producer key {key!r}")
        wanted = graph.wanted_outputs(self.extra_outputs)
        self.order = [n for n in graph.order if wanted[n]]
        unsupported = [n for n in self.order if graph.nodes[n].cls.kind not in RUNNABLE]
        if unsupported:
            kinds = {n: graph.nodes[n].cls.kind for n in unsupported}
            raise NotImplementedError(
                f"the reference executor runs {sorted(RUNNABLE)} nodes only in this version; "
                f"got {kinds}"
            )
        self.nodes = nn.ModuleDict()
        self.keys = _module_keys(self.order)
        """Graph node name to its key in `nodes` (the same name unless it clashes)."""
        with torch.device(device) if device is not None else nullcontext():
            for name in self.order:
                bound = graph.nodes[name]
                module = bound.node_type.build(bound.args, bound.build)  # type: ignore[arg-type]
                module.wanted = wanted[name]
                self.nodes[self.keys[name]] = module

    def node(self, name: str) -> Node:
        """The built module of a graph node, by its name in the graph."""
        return cast(Node, self.nodes[self.keys[name]])

    def forward(self, **inputs: Any) -> dict[str, Any]:
        """Run the graph; return the public outputs."""
        return self.run(inputs)["outputs"]

    def run(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Run the graph; return `{"outputs": public outputs, "values": extra outputs}`."""
        missing = set(self.graph.document.inputs) - set(inputs)
        unknown = set(inputs) - set(self.graph.document.inputs)
        if missing or unknown:
            raise ExecutionError(f"inputs: missing {sorted(missing)}, unknown {sorted(unknown)}")
        values: dict[str, Any] = dict(inputs)
        for name in self.order:
            self.step(name, values)
        outputs = {public: values[ref] for public, ref in self.graph.document.outputs.items()}
        extra = {key: values[key] for key in self.extra_outputs}
        return {"outputs": outputs, "values": extra}

    def step(self, name: str, values: dict[str, Any]) -> None:
        """Run one node on `values` (input names and `node:port` keys) and add its outputs."""
        node = self.node(name)
        bound = self.graph.nodes[name]
        kwargs = {port: values[ref] for port, ref in bound.inputs.items()}
        try:
            result = node(**kwargs)
        except Exception as exc:
            where = f"node {name!r} ({bound.node_type.name})"
            raise ExecutionError(f"{where} failed: {exc}") from exc
        if not isinstance(result, dict):
            raise ExecutionError(f"node {name!r} returned {type(result).__name__}, not a dict")
        for port in node.wanted:
            if port not in result:
                raise ExecutionError(f"node {name!r} did not return output {port!r}")
        for port, value in result.items():
            values[f"{name}:{port}"] = value


def _module_keys(names: list[str]) -> dict[str, str]:
    """Keys for `nn.ModuleDict`: the node name, unless it clashes with a module attribute
    (`training`, `forward`, ...); clashing names get a `_node` suffix that is kept unique."""
    reserved = set(dir(nn.ModuleDict()))
    keys: dict[str, str] = {}
    used = set(names)
    for name in names:
        key = name
        while key in reserved or (key != name and key in used):
            key += "_node"
        keys[name] = key
        used.add(key)
    return keys
