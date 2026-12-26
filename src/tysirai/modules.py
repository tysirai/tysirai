"""Modules: parts of a graph, saved once and used as one node in other graphs (the Design tab of
`tysirai ui`).

1. A module is a file `<home>/modules/<name>/v<N>.json` (`TYSIRAI_HOME`), schema `module/1`: a
   `graph/1` document and its settings. It holds no weights: each use gets its own new weights.
   A trained part is a saved or published model instead (`tysirai.core.compose`).
2. A setting sets one or more arguments of the nodes of the module: `"width":
   ["conv.out_channels", "norm.num_features"]`. Its default is the value in the graph.
3. A graph uses a module as a node of type `graph` with the source `module://NAME@vN`; its `args`
   are the settings. A module may use other modules.
4. A version is never changed: `write` makes the next one. A graph names the version it uses.
5. `expand` replaces the module nodes by the nodes of the modules, named `<node>__<inner node>`,
   before the graph is checked or built, so a saved model does not depend on the module files.

Built on: pydantic, the graph schema and `tysirai.core.compose.flatten`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from tysirai.core.compose import flatten
from tysirai.core.graph import GraphError
from tysirai.core.model import override_args
from tysirai.core.schema import GraphDocument, NodeSpec
from tysirai.core.schema.nodes import Name, ParamRef

SCHEME = "module://"
NAME = r"[a-z][a-z0-9_-]{0,63}"
_SOURCE = re.compile(rf"{SCHEME}(?P<name>{NAME})@v(?P<version>[1-9][0-9]{{0,8}})")


class ModuleError(ValueError):
    """A module that is not there, or whose file is not valid."""


class Module(BaseModel):
    """The file of one version of a module."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_: Literal["module/1"] = Field(default="module/1", alias="schema")
    name: str = Field(pattern=rf"^{NAME}$")
    version: int = Field(ge=1)
    doc: str = ""
    """One line that says what the module does."""
    settings: dict[Name, list[ParamRef]] = Field(default_factory=dict)
    """Name of a setting to the arguments (`node.argument`) that it sets."""
    graph: GraphDocument

    @model_validator(mode="after")
    def _check_settings(self) -> Module:
        for name, refs in self.settings.items():
            values = []
            for ref in refs:
                node, _, arg = ref.partition(".")
                if node not in self.graph.nodes or arg not in self.graph.nodes[node].args:
                    raise ValueError(f"setting {name!r}: {ref} is not an argument set in the graph")
                values.append(self.graph.nodes[node].args[arg])
            if not values or any(v != values[0] for v in values):
                raise ValueError(f"setting {name!r}: its arguments need one same value: {values}")
        return self

    @property
    def source(self) -> str:
        """What a graph writes to use this version."""
        return f"{SCHEME}{self.name}@v{self.version}"

    def defaults(self) -> dict[str, Any]:
        """The value of each setting in the graph of the module."""
        first = {k: refs[0].partition(".") for k, refs in self.settings.items()}
        return {k: self.graph.nodes[node].args[arg] for k, (node, _, arg) in first.items()}

    def to_dict(self) -> dict[str, Any]:
        return {**self.model_dump(by_alias=True), "graph": self.graph.to_dict()}


def root() -> Path:
    from tysirai.hosts.config import home

    return home() / "modules"


def versions(name: str) -> list[int]:
    """The versions of a module, in order; none for an unknown one."""
    if not re.fullmatch(NAME, name):
        return []
    found = (re.fullmatch(r"v([1-9][0-9]*)", p.stem) for p in (root() / name).glob("v*.json"))
    return sorted(int(m[1]) for m in found if m)


def read(source: str) -> Module:
    """The module of a source `module://NAME@vN`."""
    match = _SOURCE.fullmatch(source)
    if match is None:
        raise ModuleError(f"{source!r}: a module is written {SCHEME}NAME@v1")
    try:
        text = (root() / match["name"] / f"v{match['version']}.json").read_text(encoding="utf-8")
        module = Module.model_validate(json.loads(text))
    except FileNotFoundError:
        raise ModuleError(f"no module {source} on this machine") from None
    except (OSError, ValueError) as exc:  # a pydantic or a JSON error is a ValueError
        raise ModuleError(f"the file of {source} cannot be read: {_text(exc)}") from exc
    if module.source != source:
        raise ModuleError(f"the file of {source} is that of {module.source}")
    return module


def _text(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
    return str(exc)


def write(name: str, graph: GraphDocument, settings: dict[str, list[str]], doc: str) -> Module:
    """Save the next version of a module; the latest one is returned if nothing changed."""
    if not re.fullmatch(NAME, name):
        raise ModuleError(
            f"name {name!r}: use lowercase letters, digits, - and _, starting with a letter"
        )
    known = versions(name)
    try:
        new = Module(
            name=name, version=(known or [0])[-1] + 1, doc=doc, settings=settings, graph=graph
        )
    except ValidationError as exc:
        raise ModuleError(_text(exc)) from None
    if known:
        last = read(f"{SCHEME}{name}@v{known[-1]}")
        if last.model_copy(update={"version": new.version}) == new:
            return last
    folder = root() / name
    folder.mkdir(parents=True, exist_ok=True)
    content = json.dumps(new.to_dict(), indent=2, ensure_ascii=False) + "\n"
    try:  # `x`: a version that another page saved meanwhile is never written over
        with open(folder / f"v{new.version}.json", "x", encoding="utf-8") as file:
            file.write(content)
    except FileExistsError:
        raise ModuleError(f"{new.source} was saved meanwhile; save again") from None
    return new


def is_module(spec: NodeSpec) -> bool:
    return spec.type == "graph" and str(spec.source).startswith(SCHEME)


def part(name: str, spec: NodeSpec, trail: tuple[str, ...] = ()) -> GraphDocument:
    """The graph of the module that the node `name` uses, with its settings applied and the
    modules inside it expanded. Raises `GraphError`."""
    source = str(spec.source)
    if source in trail:
        raise GraphError([f"nodes.{name}.source: {source} contains itself"])
    try:
        module = read(source)
    except ModuleError as exc:
        raise GraphError([f"nodes.{name}.source: {exc}"]) from None
    if unknown := sorted(set(spec.args) - set(module.settings)):
        raise GraphError(
            [f"nodes.{name}.args: no settings {unknown}; settings: {sorted(module.settings)}"]
        )
    given = {ref: value for k, value in spec.args.items() for ref in module.settings[k]}
    try:
        return expand(override_args(module.graph, given), (*trail, source))[0]
    except GraphError as exc:
        raise GraphError([f"nodes.{name}: in {source}: {e}" for e in exc.errors]) from None


def expand(
    doc: GraphDocument, trail: tuple[str, ...] = ()
) -> tuple[GraphDocument, dict[str, GraphDocument]]:
    """`doc` with its module nodes replaced by the nodes of the modules, and the graph of each
    module node. A graph without modules is returned as it is."""
    parts: dict[str, GraphDocument] = {}
    errors: list[str] = []
    for name, spec in doc.nodes.items():
        if is_module(spec):
            try:
                parts[name] = part(name, spec, trail)
            except GraphError as exc:
                errors += exc.errors
    if errors:
        raise GraphError(errors)
    if not parts:
        return doc, parts
    # the slots name published components, which are inlined later
    return flatten(doc, parts).model_copy(update={"slots": dict(doc.slots)}), parts
