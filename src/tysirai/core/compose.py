"""Composition: graphs as nodes of other graphs.

A stack attaches published components: a node of type `graph` names a model (`"source":
"tysirai/YuNet-Face@v1"`, a `file://` folder, or a slot `"${detector}"`), binds the inputs of
that model, and its public outputs are read as `<node>:<public output>` (`det:face:boxes`).

`compose` inlines every component into one flat graph before it is built: the nodes of the
component `det` become `det__<node>`, its inputs are replaced by the bindings of the stack,
and the reads of its public outputs by the nodes that produce them. The executor, the graph
checks (port types and semantic tags) and `save_pretrained` then see an ordinary graph; the
weights of each component are copied into its inlined nodes. A saved stack is a flat graph
with all its weights, so it loads, runs and hashes like any model.

Slots (`"slots": {"detector": "tysirai/YuNet-Face@v1"}`) name the components that a call can
replace (`compose(doc, open_model, slots={"detector": ...})`); a replacement whose ports do not
fit the stack fails when the flat graph is built.

The `args` of a component node set the public parameters of the component (`params` of its
graph): `"args": {"crop_size": 112}`. A value its weights do not fit is an error.

`check_stack` makes the same checks on the graphs alone, without weights (`tysirai validate`).

Built on: the graph builder and `GraphModel`.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from tysirai.core.graph import Graph, GraphError
from tysirai.core.model import (
    CONFIG_NAME,
    ORIGIN,
    SEP,
    ComponentRecord,
    GraphModel,
    UntrustedCodeError,
    override_args,
    untrusted_errors,
    untrusted_types,
)
from tysirai.core.node import copy_node
from tysirai.core.schema import GraphDocument, load_document
from tysirai.core.schema.nodes import NodeSpec
from tysirai.core.types import PortTypeError, Tensor, check_compatible

ORACLE = "oracle:"
"""Slot values that replace a component by the ground truth (`eval.Oracle@1`)."""


def open_local(source: str, *, trust_code: bool = False) -> GraphModel:
    """A component from a local folder (`file://...` or a path), loaded with its weights."""
    path = source.removeprefix("file://")
    return GraphModel.from_pretrained(Path(path).expanduser(), trust_code=trust_code)


def compose(
    source: GraphDocument | str | Path | Mapping[str, Any],
    open_model: Callable[[str], GraphModel] | None = None,
    *,
    slots: Mapping[str, str] | None = None,
    trust_code: bool = False,
    open_document: Callable[[str], GraphDocument] | None = None,
) -> GraphModel:
    """Build a stack: open each component with `open_model`, inline it, copy its weights.

    `slots` fills or replaces the slots of the document. A document without sub-graph nodes
    gives the same model as `GraphModel(source)`. Unless `trust_code=True`, the document may
    name only registered node types and plain `torch.nn` classes (`UntrustedCodeError`,
    before any component is opened). Without `open_model`, components are local folders
    opened by `open_local` with the same `trust_code`.

    An oracle needs only the graph of the component it replaces, not its weights:
    `open_document` gives it. Without it, `open_model` opens the whole component.
    """
    if open_model is None:
        open_document = open_document or _local_document
        open_model = functools.partial(open_local, trust_code=trust_code)
    doc = source if isinstance(source, GraphDocument) else load_document(source)
    risky = [] if trust_code else untrusted_types(doc)
    if risky:
        raise UntrustedCodeError(
            f"the graph names code that building it would run: {risky}; "
            "build with trust_code=True if you trust it"
        )
    opened: dict[str, GraphModel] = {}

    def open_graph(name: str, given: str) -> Graph:
        opened[name] = open_model(given)
        return opened[name].graph

    ports = None if open_document is None else _graph_opener(open_document, trust_code)
    stack = _inline(doc, open_graph, slots, ports)
    doc, components = stack.document, {n: opened[n] for n in stack.parts}
    model = GraphModel(stack.flat)
    _check_inputs(doc, stack.parts, model.graph)
    for name, component in components.items():
        for inner in component.executor.keys:
            outer = f"{name}{SEP}{inner}"
            if outer in model.executor.keys:  # a node the stack does not use is not built
                try:
                    copy_node(component.executor.node(inner), model.executor.node(outer))
                except RuntimeError as exc:
                    if not doc.nodes[name].args:
                        raise
                    raise GraphError(
                        [f"nodes.{name}.args: the weights of the component do not fit: {exc}"]
                    ) from None
    model.components = stack.sources
    model.oracle_nodes = frozenset(stack.oracles)  # never inferred from a source string
    model.component_provenance = {
        name: component.provenance
        if not doc.nodes[name].args  # changed by the stack: not the published component alone
        else {**component.provenance, "args": dict(doc.nodes[name].args)}
        for name, component in components.items()
        if component.provenance is not None  # a local folder has none
    }
    other = {n: c.backend for n, c in components.items() if c.backend != "torch"}
    if other:  # part of the identity of a run
        model.backend = ", ".join(f"{name}={other[name]}" for name in sorted(other))
    weights = model.component_weights()
    for name in stack.sources:
        record = ComponentRecord(stack.slots.get(name), weights=weights[name])
        if name in components and components[name].provenance is None:
            record.files = components[name].saved_files
        if name in components:
            part = components[name]
            record.origin = SimpleNamespace(**{k: getattr(part, k) for k in ORIGIN})
            changed = part.changed_components() if part.components else set()
            record.origin.component_records = {  # the hashes above are of the weights of now
                n: replace(r, changed=n in changed) for n, r in part.component_records.items()
            }
        model.component_records[name] = record
    return model.eval() if components else model  # trained weights: ready to predict


def check_stack(
    doc: GraphDocument,
    open_document: Callable[[str], GraphDocument],
    *,
    trust_code: bool = False,
    part: bool = False,
) -> Graph:
    """The checks of `compose` on the graphs alone: no node is built and no weight is read.
    `open_document` gives the graph of a component by its name. Raises `GraphError`, whose
    messages name the nodes of the stack; the flat graph is returned. `part` as in
    `Graph.build`. Unless `trust_code=True`, the stack and its components may name only
    registered node types and plain `torch.nn` classes."""
    if not trust_code and (refused := untrusted_errors(doc)):
        raise GraphError(refused)

    stack = _inline(doc, _graph_opener(open_document, trust_code), None)
    try:
        flat = Graph.build(stack.flat, part=part)
    except GraphError as exc:
        raise GraphError([_outer_name(e, stack.parts) for e in exc.errors]) from None
    _check_inputs(stack.document, stack.parts, flat)
    return flat


def _local_document(source: str) -> GraphDocument:
    """The graph of a component in a local folder, without its weights."""
    return load_document(Path(source.removeprefix("file://")).expanduser() / CONFIG_NAME)


def _graph_opener(
    open_document: Callable[[str], GraphDocument], trust_code: bool
) -> Callable[[str, str], Graph]:
    """Builds the graph of a component (by node name and source) from its document."""

    def open_graph(name: str, given: str) -> Graph:
        opened = open_document(given)
        risky = [] if trust_code else untrusted_types(opened)
        if risky:  # before the build, which imports the types it names
            raise GraphError(
                [f"nodes.{name}.source: {given} names code that building it would run: {risky}"]
            )
        try:
            return Graph.build(opened)
        except GraphError as exc:
            raise GraphError([f"nodes.{name}.source: {given}: {e}" for e in exc.errors]) from None

    return open_graph


def _outer_name(error: str, parts: Mapping[str, Graph]) -> str:
    """An error of the flat graph (`nodes.age__vit.inputs.x: ...`) on the node of the stack that
    causes it (`nodes.age.inputs.images: ...`), when it is about an input of a component."""
    where, sep, text = error.partition(": ")
    for name, part in parts.items():
        prefix = f"nodes.{name}{SEP}"
        if sep and where.startswith(prefix):
            inner, _, port = where.removeprefix(prefix).partition(".inputs.")
            node = part.document.nodes.get(inner)
            ref = node.inputs.get(port, "") if node is not None and port else ""
            if ref in part.document.inputs:
                return f"nodes.{name}.inputs.{ref}: {text}"
            return f"nodes.{name}: {error}"
    return error


@dataclass(frozen=True)
class _Stack:
    """A document with its components inlined."""

    document: GraphDocument
    """The document, with the oracle nodes in place of the components they replace."""
    flat: GraphDocument
    parts: dict[str, Graph]
    """The graph of each component, with the arguments that the stack gives it."""
    sources: dict[str, str]
    oracles: dict[str, NodeSpec]
    slots: dict[str, str]
    """The slot of each component whose source was one."""


def _inline(
    doc: GraphDocument,
    open_graph: Callable[[str, str], Graph],
    slots: Mapping[str, str] | None,
    open_ports: Callable[[str, str], Graph] | None = None,
) -> _Stack:
    """Fill the slots, open the graph of each component (by node name and source) and inline
    them. `open_ports` opens a component whose place an oracle takes; `open_graph` without it."""
    filled = {**doc.slots, **(slots or {})}
    unknown = set(slots or {}) - set(doc.slots)
    if unknown:
        raise GraphError(
            [f"slots: {sorted(unknown)} are not slots of the graph {sorted(doc.slots)}"]
        )
    parts: dict[str, Graph] = {}
    sources: dict[str, str] = {}
    oracles: dict[str, NodeSpec] = {}
    from_slot: dict[str, str] = {}
    errors: list[str] = []
    for name, spec in doc.nodes.items():
        if spec.type != "graph":
            continue
        assert spec.source is not None
        given, slot = spec.source, None
        if given.startswith("${") and given.endswith("}"):
            slot = given[2:-1]
            if not filled.get(slot):
                errors.append(f"nodes.{name}.source: the slot {slot!r} is not filled")
                continue
            given, from_slot[name] = filled[slot], slot
        sources[name] = given
        oracle = slot is not None and given.startswith(ORACLE)  # only a slot value asks for one
        opened = given
        if oracle:
            assert slot is not None
            opened = doc.slots.get(slot) or ORACLE
            if opened.startswith(ORACLE):
                errors.append(
                    f"nodes.{name}.source: an oracle takes the port types of the default "
                    "component of its slot, and this node has none"
                )
                continue
        try:
            open_part = open_ports if oracle and open_ports is not None else open_graph
            part = _with_args(name, spec, open_part(name, opened))
        except GraphError as exc:
            errors += exc.errors
            continue
        if not oracle:
            parts[name] = part
            continue
        try:
            oracles[name] = _oracle(given, part)
        except ValueError as exc:
            errors.append(f"nodes.{name}.source: {exc}")
    if errors:
        raise GraphError(errors)
    if oracles:  # the component nodes become oracle nodes, which read no input
        doc = doc.model_copy(update={"nodes": {**doc.nodes, **oracles}})
    flat = flatten(doc, {n: g.document for n, g in parts.items()})
    return _Stack(doc, flat, parts, sources, oracles, from_slot)


def _with_args(name: str, spec: NodeSpec, part: Graph) -> Graph:
    """The graph of a component with the `args` of its node: they set its public parameters."""
    if not spec.args:
        return part
    params = part.document.params
    unknown = sorted(set(spec.args) - set(params))
    if unknown:
        raise GraphError(
            [
                f"nodes.{name}.args: the component has no parameters {unknown}; "
                f"parameters: {sorted(params)}"
            ]
        )
    doc = override_args(part.document, {params[k]: v for k, v in spec.args.items()})
    try:
        return Graph.build(doc)
    except GraphError as exc:
        raise GraphError([f"nodes.{name}.args: {e}" for e in exc.errors]) from None


def _oracle(value: str, component: Graph) -> NodeSpec:
    """The `eval.Oracle@1` node of a slot value `oracle:<public output>=<field>,...`, with the
    port types of the same outputs of `component`."""
    outputs = {}
    for pair in value.removeprefix(ORACLE).split(","):
        public, _, field = pair.strip().rpartition("=")
        if not public or not field:
            raise ValueError(f"{value!r}: write oracle:<public output>=<field>[,...]")
        ref = component.document.outputs.get(public)
        if ref is None:
            raise ValueError(
                f"the component has no output {public!r}; outputs: "
                f"{sorted(component.document.outputs)}"
            )
        port = component.output_port(ref) if ":" in ref else component.input_port(ref)[0]
        if not isinstance(port, Tensor):
            raise ValueError(f"an oracle gives tensors only; {public!r} is {port.kind}")
        node, _, _ = ref.partition(":")
        unit = component.units.get(node) if ":" in ref else component.input_port(ref)[1]
        if unit is not None:  # an oracle reads no input, so it cannot carry a unit
            raise ValueError(f"an oracle cannot give {public!r}, whose unit is {unit!r}")
        sizes = component.nodes[ref.partition(":")[0]].sizes if ":" in ref else {}
        outputs[public] = {
            "field": field,
            "dims": [sizes.get(d, d) if isinstance(d, str) else d for d in port.dims],
            "dtype": port.dtype,
            "semantic": port.semantic,
            **({"ragged": port.ragged} if port.ragged else {}),
        }
    return NodeSpec(type="eval.Oracle@1", args={"outputs": outputs})


def _check_inputs(doc: GraphDocument, components: Mapping[str, Graph], graph: Graph) -> None:
    """Each binding of a component input must fit the public input type of the component, not
    only the nodes inside it (a `features` input may feed a node that takes any tensor)."""
    parts = {n: m.document for n, m in components.items()}
    errors = []
    first = {n: i for i, n in enumerate(graph.order)}

    def position(name: str) -> int:  # components in execution order, so units flow forward
        return min(
            (i for n, i in first.items() if n.startswith(f"{name}{SEP}")), default=len(first)
        )

    carried: dict[str, str | None] = {}
    """Unit a component without its own takes from what feeds it."""
    for name in sorted(components, key=position):
        component = components[name]
        for port_name, ref in doc.nodes[name].inputs.items():
            flat_ref = resolve(ref, parts)
            if flat_ref is None or port_name not in component.document.inputs:
                continue  # reported by flatten
            where = f"nodes.{name}.inputs.{port_name}"
            if ":" in flat_ref:
                node, port = flat_ref.split(":", 1)
                bound = graph.nodes.get(node)
                if bound is None or port not in bound.outputs:
                    errors.append(f"{where}: unknown producer {ref!r}")
                    continue
                producer, unit, sizes = bound.outputs[port], graph.units.get(node), bound.sizes
                owner, _, public = ref.partition(":")
                if unit is None and owner in components and public:
                    # the unit the component knew (from its public input type) is lost once
                    # it is inlined behind a stack input without one
                    inner = components[owner].document.outputs[public].partition(":")[0]
                    unit = components[owner].units.get(inner) or carried.get(owner)
            elif flat_ref in graph.document.inputs:
                (producer, unit), sizes = graph.input_port(flat_ref), {}
            else:
                errors.append(f"{where}: unknown graph input {ref!r}")
                continue
            consumer, consumer_unit = component.input_port(port_name)
            carried[name] = carried.get(name) or consumer_unit or unit
            try:
                check_compatible(
                    producer,
                    consumer,
                    producer_name=ref,
                    consumer_name=f"{name}.{port_name}",
                    producer_unit=unit,
                    consumer_unit=consumer_unit,
                    producer_sizes=sizes,
                )
            except PortTypeError as exc:
                errors.append(f"{where}: {exc}")
    if errors:
        raise GraphError(errors)


def resolve(ref: str, parts: Mapping[str, GraphDocument]) -> str | None:
    """A binding of the stack in the flat graph: a read of a component output becomes its
    producing node (`det:face:boxes` to `det__yunet:boxes`); None for an unknown output."""
    node, _, public = ref.partition(":")
    if node not in parts or not public:
        return ref
    produced = parts[node].outputs.get(public)
    if produced is None:
        return None
    inner, _, port = produced.partition(":")
    return f"{node}{SEP}{inner}:{port}"


def flatten(doc: GraphDocument, parts: Mapping[str, GraphDocument]) -> GraphDocument:
    """`doc` with each sub-graph node `name` replaced by the nodes of `parts[name]`.

    Raises `GraphError` listing every binding that does not fit: an input of a component that
    the stack does not bind, a binding to an input it does not have, a public output it does
    not have.
    """
    if not parts:
        return doc  # nothing to inline: keep the document, runtime included
    errors: list[str] = []

    def outer(ref: str, where: str) -> str:
        """A binding of the stack, with reads of component outputs replaced by their producer."""
        node, sep, _ = ref.partition(":")
        if (node not in doc.nodes) if sep else (ref not in doc.inputs):
            # an inlined name such as det__hidden is not a node of the stack
            errors.append(f"{where}: {ref!r} names no input or node of the stack")
            return ref
        flat = resolve(ref, parts)
        if flat is None:
            node, _, public = ref.partition(":")
            errors.append(
                f"{where}: the component {node!r} has no output {public!r}; "
                f"outputs: {sorted(parts[node].outputs)}"
            )
            return ref
        return flat

    def add(name: str, spec: NodeSpec) -> None:
        if name in nodes:  # an outer node det__n and the node n of component det
            errors.append(f"nodes.{name}: the name is used twice once the components are inlined")
        nodes[name] = spec

    nodes: dict[str, NodeSpec] = {}
    placed = doc.runtime is not None and bool(doc.runtime.placement)
    for name, spec in doc.nodes.items():
        bindings = {p: outer(r, f"nodes.{name}.inputs.{p}") for p, r in spec.inputs.items()}
        owner = next((c for c in parts if c != name and name.startswith(f"{c}{SEP}")), None)
        if owner is not None and placed:  # placement of the component would move it too
            errors.append(
                f"nodes.{name}: the prefix {owner}{SEP} names the nodes of component {owner!r}, "
                "which runtime.placement places"
            )
        if name not in parts:
            add(name, spec.model_copy(update={"inputs": bindings}))
            continue
        part = parts[name]
        extra = set(bindings) - set(part.inputs)
        if extra:
            errors.append(
                f"nodes.{name}.inputs: the component has no inputs {sorted(extra)}; "
                f"inputs: {sorted(part.inputs)}"
            )
        for missing in sorted(set(part.inputs) - set(bindings)):
            errors.append(f"nodes.{name}.inputs.{missing}: input of the component is not bound")
        for inner_name, inner in part.nodes.items():
            inputs = {}
            for p, r in inner.inputs.items():
                n, sep, port = r.partition(":")
                inputs[p] = f"{name}{SEP}{n}:{port}" if sep else bindings.get(r, r)
            add(f"{name}{SEP}{inner_name}", inner.model_copy(update={"inputs": inputs}))
    outputs = {k: outer(v, f"outputs.{k}") for k, v in doc.outputs.items()}
    params = dict(doc.params)  # they name nodes of the stack: those of a component are added below
    for name, part in parts.items():
        for public, ref in part.params.items():
            key = f"{name}.{public}"
            if key in params:
                errors.append(f"params.{key}: the stack and the component {name!r} both name it")
            params[key] = f"{name}{SEP}{ref}"
    runtime = None
    if doc.runtime is not None:  # placement keys stay: a component names its inlined nodes
        given = doc.runtime
        for name in sorted(set(given.nodes) & set(parts)):
            errors.append(f"runtime.nodes.{name}: a component has no arguments to override")
        edges: dict[str, Any] = {}
        for k, v in given.edges.items():
            key = outer(k, f"runtime.edges.{k}")
            if key in edges and edges[key] != v:  # two aliases of one producer
                errors.append(f"runtime.edges.{k}: {key!r} already has another edge spec")
            edges[key] = v
        runtime = given.model_copy(
            update={
                "edges": edges,
                "taps": [outer(t, f"runtime.taps.{i}") for i, t in enumerate(given.taps)],
            }
        )
    if errors:
        raise GraphError(errors)
    flat = {
        "schema": "graph/1",
        "task": doc.task,
        "inputs": dict(doc.inputs),
        "nodes": {n: s.model_dump(exclude_none=True) for n, s in nodes.items()},
        "outputs": outputs,
        "params": params,
    }
    if runtime is not None:
        flat["runtime"] = runtime.model_dump(exclude_defaults=True)
    return GraphDocument.model_validate(flat)
