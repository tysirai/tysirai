"""Loader of DTR `PipelineConfig` files (DeepTextRecognition, 2026).

`from_dtr` converts a DTR configuration into a `graph/1` document:

1. `modules[name]` becomes `nodes[name]`: the type `DeepTextRecognition.X` (or a dotted path
   ending in `X`) becomes `str.X@1`; `torch.nn` classes keep their path. `config.args`
   becomes `args`.
2. `routing` lists ports by position and names outputs freely (the same class outputs
   `modeled_features` in one file and `text_predictions` in another). The positions are
   mapped to the ports declared by the node class, in their declared order; plain `torch.nn`
   modules have the default signature (`x`, `out`). Every reference is rewritten.
3. `order` is checked to be a topological order of the bindings, then dropped.
4. `inputs` become graph inputs of type `image`; `outputs` become public outputs, and the
   outputs of the `tokenizer` node are exported as `text:<port>` (`text:labels`).
5. DTR ignored the `padding` argument of its `ImageProcessor`. The converted graph does what
   DTR computed, without padding; a value other than `none` is reported in `notes`, never
   dropped silently. Any other argument that the node does not accept is an error.

`weight_map` gives the renaming of the weights (`pipeline_modules.<name>.*` to
`nodes.<name>.*`, with `.module` for wrapped `torch.nn` modules) as weight-map data.

Built on: the core graph schema and registry.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from torch import nn

from tysirai.core.executor import module_keys
from tysirai.core.node import ModuleNode
from tysirai.core.registry import REGISTRY, NodeType, Registry, RegistryError
from tysirai.core.schema import GraphDocument, SchemaError, parse_document

__all__ = ["Conversion", "DTRError", "from_dtr", "is_dtr_config", "weight_map"]

PREFIX = "DeepTextRecognition"
TASK = "str/recognition"
INPUT_TYPE = "image"
TEXT_NODE = "tokenizer"
TORCH_NN = re.compile(r"torch\.nn\.[A-Z][A-Za-z0-9]*")
CLASS = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
DTR_KEYS = frozenset({"inputs", "modules", "order", "outputs", "routing"})
IGNORED_BY_DTR = {"ImageProcessor": {"padding": "none"}}
"""Arguments that DTR accepted but did not apply, with the value that matches what it computed."""


class DTRError(ValueError):
    """A DTR configuration that cannot be converted; `errors` lists every problem."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


@dataclass
class Conversion:
    """The converted document, and notes on what DTR did differently from its file."""

    document: GraphDocument
    notes: list[str] = field(default_factory=list)


def is_dtr_config(data: Any) -> bool:
    """True for a DTR `PipelineConfig` (no `schema` key, DTR sections)."""
    return isinstance(data, Mapping) and "schema" not in data and set(data) >= DTR_KEYS


def node_type(dtr: str) -> str:
    """Our type name for a DTR module type.

    Only two forms are accepted, so that a configuration cannot name other code: a class of
    `torch.nn` (`torch.nn.Linear`, as the trust gate of `GraphModel` allows), and a DTR class,
    which becomes a registered type `str.<Class>@1`.
    """
    if TORCH_NN.fullmatch(dtr):
        return dtr
    head, _, cls = dtr.rpartition(".")
    if not (head == PREFIX or head.startswith(PREFIX + ".")) or not CLASS.fullmatch(cls):
        raise DTRError([f"{dtr!r} is not a DTR class or a torch.nn class"])
    return f"str.{cls}@1"


def from_dtr(config: Mapping[str, Any], *, registry: Registry | None = None) -> Conversion:
    """Convert a DTR `PipelineConfig` into a `graph/1` document. Raises `DTRError`."""
    registry = registry or REGISTRY
    if not is_dtr_config(config):
        raise DTRError([f"not a DTR configuration: expected the sections {sorted(DTR_KEYS)}"])
    modules, routing = config["modules"], config["routing"]
    errors: list[str] = []
    notes: list[str] = []
    missing = sorted(set(modules) ^ set(routing))
    if missing:
        raise DTRError([f"modules and routing differ on {missing}"])
    ports: dict[str, tuple[list[str], list[str], Any]] = {}  # inputs, outputs, target
    for name, module in modules.items():
        try:
            ntype = _resolve(node_type(module["type"]), registry)
        except (DTRError, RegistryError) as exc:
            errors.append(f"modules.{name}: {exc}")
            continue
        ports[name] = (list(ntype.node_class.inputs), list(ntype.node_class.outputs), ntype)
    if errors:
        raise DTRError(errors)
    renamed: dict[str, str] = {}  # DTR "node:label" to "node:port"
    for name, route in routing.items():
        outs = ports[name][1]
        if len(route["outputs"]) > len(outs):
            errors.append(f"routing.{name}: {len(route['outputs'])} outputs, the node has {outs}")
            continue
        for label, port in zip(route["outputs"], outs, strict=False):
            if label.partition(":")[0] != name:
                errors.append(f"routing.{name}: output {label!r} is not named after its node")
            renamed[label] = f"{name}:{port}"
    graph_inputs = list(config["inputs"])
    nodes: dict[str, Any] = {}
    for name, module in modules.items():
        ins, _outs, ntype = ports[name]
        refs = routing[name]["inputs"]
        if len(refs) > len(ins):
            errors.append(f"routing.{name}: {len(refs)} inputs, the node has {ins}")
            continue
        bound = {}
        for port, ref in zip(ins, refs, strict=False):
            if ref in graph_inputs:
                bound[port] = ref
            elif ref in renamed:
                bound[port] = renamed[ref]
            else:
                errors.append(f"routing.{name}: input {ref!r} is not produced by any module")
        args = dict(module.get("config", {}).get("args", {}))
        cls_name = module["type"].rsplit(".", 1)[1]
        for arg, applied in IGNORED_BY_DTR.get(cls_name, {}).items():
            value = args.pop(arg, applied)
            if value != applied:
                notes.append(
                    f"{name}: {arg}={value!r} was ignored by DTR; the converted graph uses "
                    f"{applied!r}, as DTR computed"
                )
        errors += [f"modules.{name}.args: {e}" for e in _unknown_args(ntype.target, args)]
        extra = sorted(set(module.get("config", {})) - {"args"})
        if extra:
            errors.append(f"modules.{name}.config: unknown fields {extra}")
        nodes[name] = {"type": ntype.name, "args": args, "inputs": bound}
    errors += _check_order(config["order"], routing, graph_inputs)
    outputs = {}
    for ref in config["outputs"]:
        if ref not in renamed:
            errors.append(f"outputs: {ref!r} is not produced by any module")
            continue
        node, _, port = renamed[ref].partition(":")
        outputs[f"text:{port}" if node == TEXT_NODE else renamed[ref]] = renamed[ref]
    if errors:
        raise DTRError(errors)
    data = {
        "schema": "graph/1",
        "task": TASK,
        "inputs": dict.fromkeys(graph_inputs, INPUT_TYPE),
        "nodes": nodes,
        "outputs": outputs,
    }
    try:
        return Conversion(parse_document(data), notes)
    except SchemaError as exc:
        raise DTRError(exc.errors) from None


def _resolve(name: str, registry: Registry) -> NodeType:
    """The node type of a converted type name. A `torch.nn` class is taken from `torch.nn`
    directly, without the registry, so that converting loads no plugin for it."""
    if not TORCH_NN.fullmatch(name):
        return registry.resolve(name)
    target = getattr(nn, name.rsplit(".", 1)[1], None)
    if not (isinstance(target, type) and issubclass(target, nn.Module)):
        raise DTRError([f"{name!r} is not a torch.nn module class"])
    return NodeType(name, ModuleNode, target, registered=False, wraps=True)


def _unknown_args(target: Any, args: Mapping[str, Any]) -> list[str]:
    """Arguments that the constructor of `target` does not accept."""
    try:
        params = inspect.signature(target).parameters.values()
    except (TypeError, ValueError):  # no signature to inspect: the build will tell
        return []
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return []
    known = {p.name for p in params}
    return [f"{a!r} is not an argument of the node" for a in sorted(set(args) - known)]


def _check_order(
    order: list[str], routing: Mapping[str, Any], graph_inputs: list[str]
) -> list[str]:
    """Problems of DTR's `order`: it must list every module once, after its producers."""
    if sorted(order) != sorted(routing):
        return [f"order: lists {sorted(order)}, the modules are {sorted(routing)}"]
    seen: set[str] = set()
    problems = []
    for name in order:
        for ref in routing[name]["inputs"]:
            producer = ref.partition(":")[0]
            if ref not in graph_inputs and producer not in seen:
                problems.append(f"order: {name} comes before {producer}, which it reads")
        seen.add(name)
    return problems


def weight_map(document: GraphDocument) -> dict[str, Any]:
    """The weight map (`weight-map/1` data, see `models.remap`) that renames DTR weights
    (`pipeline_modules.<name>.*`) to ours (`nodes.<name>.*`, and `nodes.<name>.module.*` for a
    wrapped `torch.nn` module). It reads the type names only: no code is resolved."""
    rules: list[dict[str, Any]] = [
        # optional: a graph of weightless modules has an empty checkpoint; missing or
        # unexpected weights are found by the check of the result against the graph
        {"rename": {"match": r"pipeline_modules\.(.*)", "to": r"nodes.\1", "optional": True}}
    ]
    wrapped = [name for name, spec in document.nodes.items() if TORCH_NN.fullmatch(spec.type)]
    if wrapped:
        names = "|".join(re.escape(name) for name in sorted(wrapped))
        rules.append(
            {
                "rename": {
                    "match": rf"nodes\.({names})\.(.*)",
                    "to": r"nodes.\1.module.\2",
                    "optional": True,  # a wrapped module may have no weights (ReLU)
                }
            }
        )
    for name, key in module_keys(list(document.nodes)).items():
        if key != name:  # a name that is reserved, such as `training`
            match, to = rf"nodes\.{re.escape(name)}\.(.*)", rf"nodes.{key}.\1"
            rules.append({"rename": {"match": match, "to": to, "optional": True}})
    return {"schema": "weight-map/1", "rules": rules}
