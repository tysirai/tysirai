"""Shape preview of a graph that is being drawn: the output shapes and dtypes of its nodes for
inputs of given sizes, by a dry run of each node on the `meta` device (no weights, no memory).

1. The nodes run one by one, so an unfinished graph has the shapes of the nodes that are linked
   up to an input. The answer of a node is kept, so a change runs only the nodes after it.
2. Only `module` nodes that fetch nothing run: registered ones and plain `torch.nn` classes.
3. A node that needs real values (a decoder, a resize through PIL) cannot run on `meta`: its
   shapes come from its declared ports, when their dimensions are known.
4. What stops a node (a size that does not fit, a wrong argument) is its `note`. It holds for
   these sizes, so it is not an error of the graph.

Built on: torch.
"""

from __future__ import annotations

import functools
import inspect
import json
from collections.abc import Mapping
from typing import Any

import torch

from tysirai.core.graph import GraphError, input_types
from tysirai.core.model import untrusted_errors
from tysirai.core.node import Node
from tysirai.core.registry import REGISTRY
from tysirai.core.schema import GraphDocument, NodeSpec
from tysirai.core.types import ELLIPSIS, PortTypeError, Tensor, check_compatible

BATCH = 2
Value = tuple[tuple[int, ...], str]
"""A shape and the name of its dtype."""
DTYPES = ("float32", "float16", "bfloat16", "float64", "uint8", "int64", "bool")
MAX_DIMS, MAX_SIZE = 8, 2**20
"""Largest number of dimensions of an input without the batch, and largest size of one."""


def input_spec(kind: str) -> dict[str, Any] | None:
    """What the size of a graph input of this type needs: `dims`, its dimensions without the
    batch (null: any), and `dtype`, null when it is free. Images, faces and videos arrive as
    `uint8`. Null for a type that is not a tensor."""
    port = input_types()[kind][0]
    if not isinstance(port, Tensor):
        return None
    pixels = port.semantic in ("image", "face", "video")
    dims = None if ELLIPSIS in port.dims else list(port.dims[1:])
    return {"dims": dims, "dtype": port.dtype or ("uint8" if pixels else None)}


def _given(doc: GraphDocument, inputs: Mapping[str, Mapping[str, Any]]) -> dict[str, Value]:
    """The values of the graph inputs. Raises `ValueError` for a size or a dtype that the type
    of the input does not take."""
    known: dict[str, Value] = {}
    for name, kind in doc.inputs.items():
        spec = input_spec(kind) if name in inputs and kind in input_types() else None
        if spec is None:
            continue
        shape, dims = tuple(inputs[name]["shape"]), spec["dims"]
        dtype = inputs[name].get("dtype") or spec["dtype"] or "float32"
        if dims is not None and len(shape) != len(dims):
            raise ValueError(f"size of input {name!r}: {kind} has the dimensions {dims}")
        if len(shape) > MAX_DIMS or not all(1 <= side <= MAX_SIZE for side in shape):
            raise ValueError(
                f"size of input {name!r}: at most {MAX_DIMS} dimensions, each from 1 to {MAX_SIZE}"
            )
        if dtype not in ((spec["dtype"],) if spec["dtype"] else DTYPES):
            raise ValueError(f"dtype of input {name!r}: {kind} does not take {dtype!r}")
        known[name] = ((BATCH, *shape), dtype)
    return known


def preview(
    doc: GraphDocument,
    inputs: Mapping[str, Mapping[str, Any]],
    parts: Mapping[str, GraphDocument] | None = None,
    *,
    trust_code: bool = False,
) -> dict[str, dict[str, Any]]:
    """For each node that could be tried: `shapes`, its output shapes without the batch,
    `dtypes`, and `note`, what stopped it. `inputs` gives the `shape` (without the batch) and
    the `dtype` of the graph inputs; the nodes after an input without them are not tried.
    `parts` gives the graph of each node that is a module. Unless `trust_code=True`, code that is
    not a registered node type or a plain `torch.nn` class is refused (`GraphError`)."""
    refused = [e for d in (doc, *(parts or {}).values()) for e in untrusted_errors(d)]
    if refused and not trust_code:
        raise GraphError(refused)
    return _walk(doc, _given(doc, inputs), parts or {})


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
                outputs, note = _dry_run(
                    spec.type, json.dumps(spec.args, sort_keys=True), given, ports
                )
            known |= {f"{name}:{port}": value for port, value in outputs.items()}
            shapes = {port: list(shape[1:]) for port, (shape, _) in outputs.items()}
            dtypes = {port: dtype for port, (_, dtype) in outputs.items()}
            found[name] = {"shapes": shapes, "dtypes": dtypes, "note": note}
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
            for layer in node.modules():
                if isinstance(layer, (torch.nn.Linear, torch.nn.modules.batchnorm._BatchNorm)):
                    layer.register_forward_pre_hook(_check_dtype)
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


def _check_dtype(layer: torch.nn.Module, args: tuple[Any, ...]) -> None:
    """These layers take any dtype on `meta`, and a real run refuses it."""
    given, weight = args[0].dtype, layer.weight
    if weight is None:  # a normalization without weights
        return
    linear = isinstance(layer, torch.nn.Linear)
    if given != weight.dtype if linear else not given.is_floating_point:
        names = [str(d).removeprefix("torch.") for d in (given, weight.dtype)]
        raise TypeError(f"the input is {names[0]} and the weights are {names[1]}")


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
