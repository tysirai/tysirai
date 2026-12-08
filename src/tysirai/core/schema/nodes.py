"""Node entries of the graph document.

Built on: pydantic.
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
REF = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(:\S*[^\s:])?\Z")
"""A binding: a graph input name, or `node:port`. The node name ends at the first colon, so a
public output of a sub-graph node is `node:public:name` (`rec:text:labels`, `c:top-1`): any
name without spaces that does not end with a colon."""


def _name(value: str) -> str:
    if not NAME.match(value):
        raise ValueError(f"invalid name {value!r}; use letters, digits and '_'")
    return value


def _ref(value: str) -> str:
    if not REF.match(value):
        raise ValueError(f"invalid binding {value!r}; expected an input name or 'node:port'")
    return value


def _port_ref(value: str) -> str:
    if ":" not in value or not REF.match(value):
        raise ValueError(f"expected 'node:port', got {value!r}")
    return value


def _param_ref(value: str) -> str:
    node, _, arg = value.partition(".")
    if not (NAME.match(node) and NAME.match(arg)):
        raise ValueError(f"expected 'node.argument', got {value!r}")
    return value


Name = Annotated[str, AfterValidator(_name)]
"""A name of a graph input, node or port."""
Ref = Annotated[str, AfterValidator(_ref)]
"""A binding: a graph input name or `node:port`."""
PortRef = Annotated[str, AfterValidator(_port_ref)]
"""A producer key `node:port`."""
ParamRef = Annotated[str, AfterValidator(_param_ref)]
"""A node argument `node.argument`."""


class NodeSpec(BaseModel):
    """One node of the graph: its type, constructor arguments and input bindings.

    `type` is a registered type name (`cls.LinearHead@1`), a dotted path to a class or a
    factory (`torch.nn.Linear`, `timm.create_model`), or `graph` for a sub-graph given by
    `source`. `build` says whether `type` is a class (default) or a factory function.
    """

    model_config = ConfigDict(extra="forbid")

    type: str = Field(min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[Name, Ref] = Field(default_factory=dict)
    build: Literal["class", "factory"] = "class"
    source: str | None = None

    @model_validator(mode="after")
    def _check_source(self) -> NodeSpec:
        if self.type == "graph" and not self.source:
            raise ValueError("a node of type 'graph' needs a 'source'")
        if self.type != "graph" and self.source is not None:
            raise ValueError("'source' is only allowed on nodes of type 'graph'")
        return self
