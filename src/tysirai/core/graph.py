"""Graph binding, validation, execution order and rendering.

Validation needs only the node classes, never their weights: every check below runs on the
port declarations and the constructor arguments.

Built on: graphlib (standard library), graphviz (optional, for images).
"""

from __future__ import annotations

import difflib
import graphlib
import inspect
import types
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tysirai.core.node import Node
from tysirai.core.registry import REGISTRY, NodeType, Registry, RegistryError, load_plugins
from tysirai.core.schema import GraphDocument, SchemaError, load_document
from tysirai.core.types import (
    ELLIPSIS,
    Port,
    PortTypeError,
    Tensor,
    Text,
    check_compatible,
    check_unit,
)

_INPUT_TYPES: dict[str, tuple[Port, str | None]] = {
    "tensor": (Tensor("B", ELLIPSIS), None),
    "image": (Tensor("B", "C", "H", "W", semantic="image"), None),
    "face": (Tensor("B", "C", "H", "W", semantic="face"), None),
    "volume": (Tensor("B", "C", "D", "H", "W", semantic="volume"), None),
    "video": (Tensor("B", "T", "C", "H", "W", semantic="video"), None),
    "features": (Tensor("B", "D", semantic="features"), None),
    "tokens": (Tensor("B", "T", dtype="int64"), None),
    "text": (Text("B", semantic="text"), None),
    "time": (Tensor("B"), None),  # of a generative model: one time per row
    "class": (Tensor("B", dtype="int64"), None),  # a condition of it: one class number per row
}


def register_input_type(name: str, port: Port, unit: str | None = None) -> None:
    """Add a graph input type, usable in the `inputs` section of a document. A name that is
    taken by another type is refused; the same type can be registered again."""
    check_unit(unit)
    known = _INPUT_TYPES.get(name)
    if known is not None and known != (port, unit):
        raise ValueError(
            f"the input type {name!r} is registered as {known[0].describe()} with the unit "
            f"{known[1]!r}, and not as {port.describe()} with the unit {unit!r}"
        )
    _INPUT_TYPES[name] = (port, unit)


def input_types() -> dict[str, tuple[Port, str | None]]:
    """Known graph input types."""
    return dict(_INPUT_TYPES)


def _dot_quote(text: str) -> str:
    """A DOT quoted string: backslashes and double quotes escaped, newlines as `\\n`."""
    escaped = text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def _mermaid_quote(text: str) -> str:
    """A Mermaid quoted label: double quotes written as the `#quot;` entity."""
    return '"' + text.replace('"', "#quot;") + '"'


_SCALARS = (bool, int, float, str, type(None))


def _scalar_types(hint: Any) -> set[type] | None:
    """The plain types a type hint allows (`int`, `float | None`, ...), or None when the hint
    is not made of plain types only (a list, a tuple, `Any`, a class)."""
    if hint in _SCALARS:
        return {hint}
    if typing.get_origin(hint) in (typing.Union, types.UnionType):
        parts = typing.get_args(hint)
        if all(p in _SCALARS for p in parts):
            return set(parts)
    return None


def _fits(value: Any, allowed: set[type]) -> bool:
    if isinstance(value, bool):  # a bool is an int to Python, not to a graph file
        return bool in allowed
    if isinstance(value, int):
        return int in allowed or float in allowed
    return type(value) in allowed


def wrong_arg_types(target: Any, args: Mapping[str, Any]) -> list[str]:
    """`name: expected int, got 'x'` for each argument whose value does not have a type of the
    hint of its parameter. Only hints made of `bool`, `int`, `float`, `str` and `None` are
    checked; an int is taken for a float. A target without readable hints is not checked."""
    try:
        hints = typing.get_type_hints(target.__init__ if inspect.isclass(target) else target)
    except Exception:  # hints that cannot be read (forward references, C code)
        return []
    wrong = []
    for key, value in args.items():
        allowed = _scalar_types(hints.get(key))
        if allowed is not None and not _fits(value, allowed):
            names = " or ".join(sorted("null" if t is type(None) else t.__name__ for t in allowed))
            wrong.append(f"{key}: expected {names}, got {value!r}")
    return wrong


class GraphError(ValueError):
    """A graph is invalid. `errors` lists one message per problem, each naming the node."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


@dataclass
class BoundNode:
    """A node of a validated graph: its resolved type and its bindings."""

    name: str
    node_type: NodeType
    args: dict[str, Any]
    inputs: dict[str, str]
    build: str
    sizes: dict[str, int] = field(default_factory=dict)
    outputs: dict[str, Port] = field(default_factory=dict)
    """Its output ports, for its arguments (`Node.outputs_for`)."""

    @property
    def cls(self) -> type[Node]:
        return self.node_type.node_class


@dataclass
class Graph:
    """A validated graph: the document, the bound nodes and the execution order."""

    document: GraphDocument
    nodes: dict[str, BoundNode]
    order: list[str]
    consumers: dict[str, set[str]]
    """Binding (`node:port` or a graph input name) to the node inputs (`node.port`) bound to it."""
    units: dict[str, str | None] = field(default_factory=dict)
    """Effective unit of work of each node: declared, or inherited from its inputs."""

    @classmethod
    def build(
        cls,
        source: GraphDocument | str | Path | Mapping[str, Any],
        registry: Registry | None = None,
        *,
        part: bool = False,
    ) -> Graph:
        """Load, bind and validate a graph. Raises `GraphError` listing every problem. The
        outputs of a `part` of a graph (a module) may have no semantic tag.

        For a graph that you trust: a node type that is the path of a class or a function is
        imported here. `validate` and `tysirai.build` refuse such types."""
        doc = source if isinstance(source, GraphDocument) else load_document(source)
        return _Builder(doc, registry or REGISTRY, part).run()

    def accepts_ragged(self, name: str) -> bool:
        """True if every node input bound to the graph input `name` accepts a list of items
        of different shapes (`Node.ragged`), so a batch need not be stacked."""
        bound = self._readers(name)
        return bool(bound) and all(port in node.cls.ragged for node, port in bound)

    def frames_kept(self, name: str) -> int | None:
        """The number of frames that the graph keeps of each clip at its input `name`, when every
        node input bound to it keeps the same number (`Node.keeps_frames`); the caller can then
        leave the other frames out. `None`: the graph reads every frame."""
        found: set[Any] = set()
        for node, port in self._readers(name):
            # of the class itself: a node that inherits from one may read other frames
            argument = vars(node.cls).get("keeps_frames", {}).get(port)
            if argument is None:
                return None
            named = inspect.signature(node.cls.__init__).parameters.get(argument)
            found.add(node.args.get(argument, named and named.default))  # not known: None
        if len(found) != 1 or name in self.document.outputs.values():
            return None
        (number,) = found
        return number if type(number) is int and number > 0 else None

    def _readers(self, name: str) -> list[tuple[BoundNode, str]]:
        """The nodes that read the graph input `name`, each with its port."""
        return [
            (node, port)
            for node in self.nodes.values()
            for port, ref in node.inputs.items()
            if ref == name
        ]

    def input_port(self, name: str) -> tuple[Port, str | None]:
        """Port type and unit of a graph input."""
        return _INPUT_TYPES[self.document.inputs[name]]

    def output_port(self, ref: str) -> Port:
        """Port type of a producer key `node:port`."""
        node, port = ref.split(":", 1)
        return self.nodes[node].outputs[port]

    def wanted_outputs(self, extra: list[str] | None = None) -> dict[str, frozenset[str]]:
        """For each node, the outputs it must compute.

        Walks backward from the graph outputs and the producer keys in `extra`: a node is
        needed only if a needed node or an output consumes it, and then computes its required
        outputs plus the optional outputs that are consumed. Nodes that are not needed get an
        empty set.
        """
        wanted: dict[str, set[str]] = {n: set() for n in self.nodes}
        needed: set[str] = set()
        stack = [*self.document.outputs.values(), *(extra or [])]
        while stack:
            producer, _, port = stack.pop().partition(":")
            if producer not in wanted or not port:
                continue  # a graph input, or a node whose type did not resolve
            wanted[producer].add(port)
            if producer not in needed:
                needed.add(producer)
                stack.extend(self.nodes[producer].inputs.values())
        for name in needed:
            for port, spec in self.nodes[name].outputs.items():
                if not spec.optional:
                    wanted[name].add(port)
        return {n: frozenset(p) for n, p in wanted.items()}

    def to_dot(self) -> str:
        """Graphviz DOT text of the graph. Every identifier and label is quoted and escaped."""
        q = _dot_quote
        lines = ["digraph tysirai {", "  rankdir=LR;", "  node [shape=box, fontname=Helvetica];"]
        for name, kind in self.document.inputs.items():
            lines.append(f"  {q('in:' + name)} [shape=ellipse, label={q(name + chr(10) + kind)}];")
        for name in self.order:
            label = name + "\n" + self.nodes[name].node_type.name
            lines.append(f"  {q(name)} [label={q(label)}];")
        for name in self.order:
            for port, ref in self.nodes[name].inputs.items():
                if ":" in ref:
                    src, sport = ref.split(":", 1)
                    lines.append(f"  {q(src)} -> {q(name)} [label={q(sport + ' -> ' + port)}];")
                else:
                    lines.append(f"  {q('in:' + ref)} -> {q(name)} [label={q(port)}];")
        for public, ref in self.document.outputs.items():
            src, sport = ref.split(":", 1)
            lines.append(f"  {q('out:' + public)} [shape=ellipse, label={q(public)}];")
            lines.append(f"  {q(src)} -> {q('out:' + public)} [label={q(sport)}];")
        lines.append("}")
        return "\n".join(lines) + "\n"

    def to_mermaid(self) -> str:
        """Mermaid flowchart text of the graph.

        Identifiers are generated (`i0`, `n0`, `o0`), so distinct inputs, nodes and outputs
        never collide; names appear only in escaped labels.
        """
        q = _mermaid_quote
        ids: dict[tuple[str, str], str] = {}
        for i, name in enumerate(self.document.inputs):
            ids["in", name] = f"i{i}"
        for i, name in enumerate(self.order):
            ids["node", name] = f"n{i}"
        for i, public in enumerate(self.document.outputs):
            ids["out", public] = f"o{i}"
        lines = ["flowchart LR"]
        for name, kind in self.document.inputs.items():
            lines.append(f"  {ids['in', name]}([{q(name + ': ' + kind)}])")
        for name in self.order:
            label = f"{name}<br/>{self.nodes[name].node_type.name}"
            lines.append(f"  {ids['node', name]}[{q(label)}]")
        for name in self.order:
            for port, ref in self.nodes[name].inputs.items():
                if ":" in ref:
                    src, sport = ref.split(":", 1)
                    edge = q(f"{sport} -> {port}")
                    lines.append(f"  {ids['node', src]} -- {edge} --> {ids['node', name]}")
                else:
                    lines.append(f"  {ids['in', ref]} -- {q(port)} --> {ids['node', name]}")
        for public, ref in self.document.outputs.items():
            src, sport = ref.split(":", 1)
            lines.append(f"  {ids['out', public]}([{q(public)}])")
            lines.append(f"  {ids['node', src]} -- {q(sport)} --> {ids['out', public]}")
        return "\n".join(lines) + "\n"

    def render(self, path: str | Path, fmt: str = "png") -> Path:
        """Render the graph to an image with Graphviz (needs the `graphviz` package)."""
        try:
            import graphviz
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "rendering images needs the 'graphviz' package and the Graphviz programs; "
                "use to_dot() or to_mermaid() for text output"
            ) from exc
        out = Path(path)
        src = graphviz.Source(self.to_dot())
        rendered = src.render(outfile=str(out.with_suffix(f".{fmt}")), format=fmt, cleanup=True)
        return Path(rendered)


class _Builder:
    def __init__(self, doc: GraphDocument, registry: Registry, part: bool = False) -> None:
        self.doc = doc
        self.part = part
        self.registry = registry
        self.errors: list[str] = []
        self.nodes: dict[str, BoundNode] = {}
        self.units: dict[str, str | None] = {}
        """Effective unit of each bound node: declared, or inherited from its inputs."""

    def err(self, msg: str) -> None:
        self.errors.append(msg)

    def run(self) -> Graph:
        if any(kind not in _INPUT_TYPES for kind in self.doc.inputs.values()):
            load_plugins()  # a pack registers its input types when it is imported
        for name, kind in self.doc.inputs.items():
            if kind not in _INPUT_TYPES:
                close = difflib.get_close_matches(str(kind), sorted(_INPUT_TYPES), n=1)
                hint = f"; did you mean {close[0]!r}?" if close else ""
                self.err(
                    f"inputs.{name}: unknown input type {kind!r}{hint}; "
                    f"known: {sorted(_INPUT_TYPES)}; a type of another package is known when "
                    "that package is installed"
                )
        self._resolve_nodes()
        order = self._order()
        consumers = self._bind(order)
        self._check_outputs()
        self._check_params()
        self._check_runtime()
        if self.errors:
            raise GraphError(self.errors)
        return Graph(self.doc, self.nodes, order, consumers, dict(self.units))

    def _resolve_nodes(self) -> None:
        for name, spec in self.doc.nodes.items():
            if spec.type == "graph":
                self.err(
                    f"nodes.{name}: a sub-graph node is inlined before the graph is built; "
                    "build the stack with tysirai.build or tysirai.core.compose.compose"
                )
                continue
            try:
                ntype = self.registry.resolve(spec.type)
            except (RegistryError, ValueError, ImportError) as exc:
                self.err(f"nodes.{name}.type: {exc}")
                continue
            try:  # the arguments must fit the constructor; nothing is built here
                inspect.signature(ntype.target).bind(**spec.args)
            except TypeError as exc:
                self.err(f"nodes.{name}.args: {exc}")
                continue
            except ValueError:  # no signature to check (a built-in)
                pass
            for problem in wrong_arg_types(ntype.target, spec.args):
                self.err(f"nodes.{name}.args.{problem}")
            bound = BoundNode(name, ntype, dict(spec.args), dict(spec.inputs), spec.build)
            bound.sizes = ntype.node_class.resolve_sizes(spec.args)
            try:
                bound.outputs = dict(ntype.node_class.outputs_for(spec.args))
            except (KeyError, TypeError, ValueError) as exc:
                self.err(f"nodes.{name}.args: {exc}")
                continue
            self.nodes[name] = bound

    def _check_runtime(self) -> None:
        """The names in `runtime`: `edges` and `taps` have producer keys, `nodes` has nodes, and
        `placement` has nodes or components of a stack (`<component>__<node>`)."""
        runtime = self.doc.runtime
        if runtime is None:
            return
        for key in runtime.edges:
            self._source(key, f"runtime.edges.{key}")
        for i, key in enumerate(runtime.taps):
            self._source(key, f"runtime.taps.{i}")
        for name in runtime.nodes:
            if name not in self.doc.nodes:
                self.err(f"runtime.nodes.{name}: unknown node {name!r}")
        for name in runtime.placement:
            if not any(n == name or n.startswith(f"{name}__") for n in self.doc.nodes):
                self.err(f"runtime.placement.{name}: no node or component named {name!r}")

    def _source(self, ref: str, where: str) -> tuple[Port, str | None, dict[str, int]] | None:
        if ":" not in ref:
            if ref not in self.doc.inputs:
                self.err(f"{where}: unknown graph input {ref!r}")
                return None
            kind = self.doc.inputs[ref]
            if kind not in _INPUT_TYPES:
                return None
            port, unit = _INPUT_TYPES[kind]
            return port, unit, {}
        node, port_name = ref.split(":", 1)
        if node not in self.doc.nodes:
            self.err(f"{where}: unknown node {node!r} in {ref!r}")
            return None
        if node not in self.nodes:
            return None  # its type failed to resolve; already reported
        producer = self.nodes[node]
        if port_name not in producer.outputs:
            self.err(
                f"{where}: node {node!r} has no output {port_name!r}; "
                f"outputs: {sorted(producer.outputs)}"
            )
            return None
        return producer.outputs[port_name], self.units.get(node), producer.sizes

    def _bind(self, order: list[str]) -> dict[str, set[str]]:
        consumers: dict[str, set[str]] = {}
        # Topological order first, so inherited units are known before consumers are bound.
        ordered = set(order)
        names = order + [n for n in self.nodes if n not in ordered]
        for name in names:
            node = self.nodes[name]
            declared = node.cls.inputs
            kind = node.cls.kind
            input_units: dict[str, str | None] = {}
            for port in node.inputs:
                if port not in declared:
                    self.err(
                        f"nodes.{name}.inputs.{port}: unknown input port; "
                        f"{node.node_type.name} has {sorted(declared)}"
                    )
            for port, spec in declared.items():
                if port not in node.inputs:
                    if not spec.optional:
                        self.err(f"nodes.{name}.inputs.{port}: required input is not bound")
                    continue
                ref = node.inputs[port]
                where = f"nodes.{name}.inputs.{port}"
                src = self._source(ref, where)
                if src is None:
                    continue
                sport, sunit, ssizes = src
                consumers.setdefault(ref, set()).add(f"{name}.{port}")
                input_units[port] = sunit
                try:
                    check_compatible(
                        sport,
                        spec,
                        producer_name=ref,
                        consumer_name=f"{name}.{port}",
                        producer_unit=sunit,
                        # a split reads the items it splits, a merge reads both levels
                        consumer_unit=(
                            None
                            if kind in ("split", "merge") or port in node.cls.item_inputs
                            else node.cls.unit
                        ),
                        producer_sizes=ssizes,
                        consumer_sizes=node.sizes,
                    )
                    if getattr(sport, "ragged", False) is True and port not in node.cls.ragged:
                        raise PortTypeError(
                            f"{ref} -> {name}.{port}: {ref} gives a list of items of different "
                            f"sizes, and {node.node_type.name} takes one tensor"
                        )
                except PortTypeError as exc:
                    self.err(f"{where}: {exc}")
            if kind == "merge":
                parent = node.cls.parent
                assert parent is not None  # checked by Node
                self.units[name] = input_units.get(parent)
                if any(u == self.units[name] for p, u in input_units.items() if p != parent):
                    self.err(
                        f"nodes.{name}: a merge node reads child rows: its inputs other than "
                        f"{parent!r} must have another unit than {parent!r}"
                    )
                continue
            # every kind: the inputs, but `item_inputs`, share one unit (a split too, before it
            # declares the unit of its rows)
            rows = {p: u for p, u in input_units.items() if p not in node.cls.item_inputs}
            inherited = self._inherited_unit(name, rows)  # reports mixed units
            self.units[name] = node.cls.unit or inherited
        return consumers

    def _inherited_unit(self, name: str, input_units: dict[str, str | None]) -> str | None:
        """Unit of a node that declares none: the common unit of its inputs. An input without a
        unit is at the unit of the items of the graph, so it cannot be mixed with another."""
        distinct = sorted(set(input_units.values()), key=str)
        if len(distinct) > 1:
            detail = ", ".join(f"{p}={u or 'item'}" for p, u in sorted(input_units.items()))
            self.err(
                f"nodes.{name}: inputs have different units ({detail}); "
                "use a split or merge node to change the unit of work"
            )
            return None
        return distinct[0] if distinct else None

    def _order(self) -> list[str]:
        sorter: graphlib.TopologicalSorter[str] = graphlib.TopologicalSorter()
        for name in self.doc.nodes:
            deps = {
                ref.split(":", 1)[0]
                for ref in self.doc.nodes[name].inputs.values()
                if ":" in ref and ref.split(":", 1)[0] in self.doc.nodes
            }
            sorter.add(name, *deps)
        order: list[str] = []
        try:
            sorter.prepare()
        except graphlib.CycleError as exc:
            cycle = " -> ".join(exc.args[1])
            self.err(f"nodes: the graph has a cycle: {cycle}")
            return order
        while sorter.is_active():
            ready = sorted(sorter.get_ready())  # sorted: the order never depends on the file
            order.extend(ready)
            sorter.done(*ready)
        return [n for n in order if n in self.nodes]

    def _check_outputs(self) -> None:
        for public, ref in self.doc.outputs.items():
            src = self._source(ref, f"outputs.{public}")
            if src is None:
                continue
            port = src[0]
            if not port.semantic and not self.part:
                self.err(
                    f"outputs.{public}: {ref} has no semantic tag; graph outputs must be tagged "
                    "so that metrics and sinks know what they are"
                )

    def _check_params(self) -> None:
        for public, ref in self.doc.params.items():
            node, _, arg = ref.partition(".")
            if node in self.doc.nodes and arg not in self.doc.nodes[node].args:
                self.err(f"params.{public}: node {node!r} has no argument {arg!r}")


def validate(
    source: GraphDocument | str | Path | Mapping[str, Any], *, trust_code: bool = False
) -> list[str]:
    """Validate a graph; return the list of problems (empty if valid). Unless `trust_code=True`,
    a node type that is not registered and no plain `torch.nn` class is a problem, and its module
    is not imported."""
    from tysirai.core.model import untrusted_errors

    try:
        doc = source if isinstance(source, GraphDocument) else load_document(source)
        if not trust_code and (refused := untrusted_errors(doc)):
            return refused
        Graph.build(doc)
    except SchemaError as exc:
        return list(exc.errors)
    except GraphError as exc:
        return list(exc.errors)
    return []
