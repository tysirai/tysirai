"""Node entries of the graph document.

Built on: pydantic.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
REF = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(:[A-Za-z_][A-Za-z0-9_.]*)?$")
"""A binding: a graph input name, or `node:port`."""


class NodeSpec(BaseModel):
    """One node of the graph: its type, constructor arguments and input bindings.

    `type` is a registered type name (`cls.LinearHead@1`), a dotted path to a class or a
    factory (`torch.nn.Linear`, `timm.create_model`), or `graph` for a sub-graph given by
    `source`. `build` says whether `type` is a class (default) or a factory function.
    """

    model_config = ConfigDict(extra="forbid")

    type: str = Field(min_length=1)
    args: dict[str, Any] = Field(default_factory=dict)
    inputs: dict[str, str] = Field(default_factory=dict)
    build: Literal["class", "factory"] = "class"
    source: str | None = None

    @field_validator("inputs")
    @classmethod
    def _check_bindings(cls, value: dict[str, str]) -> dict[str, str]:
        for port, ref in value.items():
            if not NAME.match(port):
                raise ValueError(f"invalid input port name {port!r}")
            if not REF.match(ref):
                raise ValueError(
                    f"input {port!r}: invalid binding {ref!r}; "
                    "expected an input name or 'node:port'"
                )
        return value

    @model_validator(mode="after")
    def _check_source(self) -> NodeSpec:
        if self.type == "graph" and not self.source:
            raise ValueError("a node of type 'graph' needs a 'source'")
        if self.type != "graph" and self.source is not None:
            raise ValueError("'source' is only allowed on nodes of type 'graph'")
        return self
