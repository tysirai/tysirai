"""Shape preview of a graph that is being drawn: the output shapes of its nodes for an image of
a given size, by a dry run of each node on the `meta` device (no weights, no memory).

1. The nodes run one by one, so an unfinished graph has the shapes of the nodes that are linked
   up to an input. The answer of a node is kept, so a change runs only the nodes after it.
2. Only `module` nodes that fetch nothing run: registered ones and plain `torch.nn` classes.
3. A node that needs real values (a decoder, a resize through PIL) cannot run on `meta`: its
   shapes come from its declared ports, when their dimensions are known.
4. What stops a node (a size that does not fit, a wrong argument) is its `note`. It holds for
   this image size, so it is not an error of the graph.

Built on: torch.
"""

from __future__ import annotations

import functools
import inspect
import json
from collections.abc import Mapping
from typing import Any

import torch

from tysirai.core.graph import input_types
from tysirai.core.node import Node
from tysirai.core.registry import REGISTRY
from tysirai.core.schema import GraphDocument, NodeSpec
from tysirai.core.types import PortTypeError, Tensor, check_compatible

BATCH = 2
Value = tuple[tuple[int, ...], str]
"""A shape and the name of its dtype."""


def preview(
    doc: GraphDocument, size: tuple[int, int], parts: Mapping[str, GraphDocument] | None = None
) -> dict[str, dict[str, Any]]:
    """For each node that could be tried: `shapes`, its output shapes without the batch, and
    `note`, what stopped it. `parts` gives the graph of each node that is a module. The
    documents name trusted types only (`untrusted_types`)."""
    known: dict[str, Value] = {}
    for name, kind in doc.inputs.items():
        port = input_types()[kind][0] if kind in input_types() else None
        if port is not None and port.dims == ("B", "C", "H", "W"):
            known[name] = ((BATCH, 3, *size), "uint8")
    return _walk(doc, known, parts or {})


def _walk(
    doc: GraphDocument, known: dict[str, Value], parts: Mapping[str, GraphDocument]
) -> dict[str, dict[str, Any]]:
    """The preview of the nodes that the `known` values reach; their outputs are added to it."""
    found: dict[str, dict[str, Any]] = {}
    read = {ref for spec in doc.nodes.values() for ref in spec.inputs.values()}
    read |= set(doc.outputs.values())
    waiting = dict(doc.nodes)
    while ready := [n for n, s in waiting.items() if _ready(n, s, known, parts)]:
        for name in ready:
            spec = waiting.pop(name)
            given = tuple((port, known[ref]) for port, ref in sorted(spec.inputs.items()))
            ports = frozenset(r.partition(":")[2] for r in read if r.startswith(f"{name}:"))
            if name in parts:
                outputs, note = _module(parts[name], dict(given))
            else:
                outputs, note = _dry_run(spec.type, json.dumps(spec.args), given, ports)
            known |= {f"{name}:{port}": value for port, value in outputs.items()}
            shapes = {port: list(shape[1:]) for port, (shape, _) in outputs.items()}
            found[name] = {"shapes": shapes, "note": note}
    return found


def _module(part: GraphDocument, known: dict[str, Value]) -> tuple[dict[str, Value], str | None]:
    """The outputs of a module for these inputs, and what stopped the first of its nodes."""
    found = _walk(part, known, {})
    notes = [f"{name}: {seen['note']}" for name, seen in found.items() if seen["note"]]
    outputs = {public: known[ref] for public, ref in part.outputs.items() if ref in known}
    return outputs, notes[0] if notes else None


def _ready(
    name: str,
    spec: NodeSpec,
    known: Mapping[str, Value],
    parts: Mapping[str, GraphDocument],
) -> bool:
    if not spec.inputs or not set(spec.inputs.values()) <= set(known):
        return False
    if name in parts:
        return set(spec.inputs) == set(parts[name].inputs)
    if spec.type == "graph":
        return False
    cls = REGISTRY.resolve(spec.type).node_class
    required = {port for port, p in cls.inputs.items() if not p.optional}
    fetches = getattr(cls, "fetches", False)
    return cls.kind == "module" and not fetches and required <= set(spec.inputs)


@functools.lru_cache(maxsize=512)
def _dry_run(
    type_: str, args: str, given: tuple[tuple[str, Value], ...], read: frozenset[str]
) -> tuple[dict[str, Value], str | None]:
    """The outputs of a node for these inputs, and what stopped it."""
    node_type = REGISTRY.resolve(type_)
    cls, kwargs = node_type.node_class, json.loads(args)
    if node_type.wraps:  # an explicit device of a layer would allocate its weights
        kwargs.pop("device", None)
    try:
        declared = _declared(cls, kwargs, given)
    except PortTypeError as exc:
        return {}, str(exc).partition(" ((")[0]  # without the two declared shapes
    try:
        with torch.device("meta"), torch.no_grad():
            node = node_type.build(kwargs).eval()
            ports = cls.outputs_for(kwargs)
            node.wanted = frozenset(k for k, p in ports.items() if not p.optional or k in read)
            tensors = {k: torch.empty(s, dtype=getattr(torch, d)) for k, (s, d) in given}
            outputs = node(**tensors)
    except NotImplementedError:
        return declared, None
    except Exception as exc:  # whatever the code of a node raises is its note
        if "meta" in str(exc):  # it needs real values
            return declared, None
        return {}, (str(exc).strip() or type(exc).__name__).splitlines()[0]
    return {
        k: (tuple(v.shape), str(v.dtype).removeprefix("torch."))
        for k, v in outputs.items()
        if isinstance(v, torch.Tensor)
    }, None


def _declared(
    cls: type[Node], args: dict[str, Any], given: tuple[tuple[str, Value], ...]
) -> dict[str, Value]:
    """The outputs whose declared dimensions follow from the inputs and the arguments. Raises
    `PortTypeError` for an input that the declared port does not take."""
    defaults = {k: p.default for k, p in inspect.signature(cls.__init__).parameters.items()}
    sizes = cls.resolve_sizes({**defaults, **args})
    for port, (shape, dtype) in given:
        if port not in cls.inputs:
            continue
        dims = cls.inputs[port].dims
        check_compatible(
            Tensor("B", *shape[1:], dtype=dtype),
            Tensor(*dims, dtype=getattr(cls.inputs[port], "dtype", None)),
            producer_name=str(list(shape[1:])),
            consumer_name=port,
            consumer_sizes=sizes,
        )
        if len(dims) == len(shape):
            sizes = {
                **{d: s for d, s in zip(dims, shape, strict=True) if isinstance(d, str)},
                **sizes,
            }
    found: dict[str, Value] = {}
    for port, p in cls.outputs_for(args).items():
        known = [BATCH if d == "B" else d if isinstance(d, int) else sizes.get(d) for d in p.dims]
        fixed = tuple(d for d in known if d is not None)
        if p.kind == "tensor" and len(fixed) == len(known):
            found[port] = (fixed, getattr(p, "dtype", None) or "float32")
    return found
