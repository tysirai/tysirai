"""The graph document, schema `graph/1`.

JSON is the stored format (`config.json`); YAML is accepted for authoring and loads into the
same models. Unknown fields are errors.

Built on: pydantic, PyYAML.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from tysirai.core.schema.nodes import NAME, REF, NodeSpec
from tysirai.core.schema.runtime import RuntimeSpec

CURRENT_SCHEMA = "graph/1"


class SchemaError(ValueError):
    """A graph document is invalid. `errors` lists one message per problem."""

    def __init__(self, errors: list[str], source: str | None = None) -> None:
        self.errors = errors
        self.source = source
        head = f"{source}: " if source else ""
        super().__init__(head + "; ".join(errors))


class GraphDocument(BaseModel):
    """A model graph: inputs, nodes with their bindings, public outputs, runtime profile.

    - `inputs`: graph input name to input type name (`image`, `face`, `tensor`, `text`).
    - `nodes`: node name to `NodeSpec`.
    - `outputs`: public output name (for example `cls:probs`) to `node:port`.
    - `params`: public parameter name to `node.argument`, for arguments that users may set.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_: Literal["graph/1"] = Field(alias="schema")
    task: str | None = None
    inputs: dict[str, str] = Field(min_length=1)
    nodes: dict[str, NodeSpec] = Field(min_length=1)
    outputs: dict[str, str] = Field(min_length=1)
    params: dict[str, str] = Field(default_factory=dict)
    runtime: RuntimeSpec | None = None

    @field_validator("inputs")
    @classmethod
    def _check_inputs(cls, value: dict[str, str]) -> dict[str, str]:
        for name in value:
            if not NAME.match(name):
                raise ValueError(f"invalid input name {name!r}")
        return value

    @field_validator("nodes")
    @classmethod
    def _check_node_names(cls, value: dict[str, NodeSpec]) -> dict[str, NodeSpec]:
        for name in value:
            if not NAME.match(name):
                raise ValueError(f"invalid node name {name!r}; use letters, digits and '_'")
        return value

    @field_validator("outputs")
    @classmethod
    def _check_outputs(cls, value: dict[str, str]) -> dict[str, str]:
        for public, ref in value.items():
            if ":" not in ref or not REF.match(ref):
                raise ValueError(f"output {public!r}: expected 'node:port', got {ref!r}")
        return value

    @field_validator("params")
    @classmethod
    def _check_params(cls, value: dict[str, str]) -> dict[str, str]:
        for public, ref in value.items():
            node, _, arg = ref.partition(".")
            if not (NAME.match(node) and NAME.match(arg)):
                raise ValueError(f"param {public!r}: expected 'node.argument', got {ref!r}")
        return value

    @model_validator(mode="after")
    def _check_names(self) -> GraphDocument:
        clash = set(self.inputs) & set(self.nodes)
        if clash:
            raise ValueError(f"names used both as input and node: {sorted(clash)}")
        for public, ref in self.params.items():
            if ref.partition(".")[0] not in self.nodes:
                raise ValueError(f"param {public!r}: unknown node in {ref!r}")
        return self

    def to_dict(self) -> dict[str, Any]:
        """The document as plain data, with the `schema` key and without empty optional parts."""
        return self.model_dump(by_alias=True, exclude_none=True)

    def to_json(self, indent: int = 2) -> str:
        """The document as JSON text."""
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False) + "\n"


def json_schema() -> dict[str, Any]:
    """JSON Schema of `graph/1`."""
    schema = GraphDocument.model_json_schema(by_alias=True)
    schema["$id"] = "https://tysirai.com/schema/graph-1.json"
    schema["title"] = "TysirAI graph/1"
    return schema


def read_raw(path: str | Path) -> dict[str, Any]:
    """Read a JSON or YAML file into a dict, without validation."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text) if p.suffix.lower() in {".yaml", ".yml"} else json.loads(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise SchemaError([f"cannot parse file: {exc}"], source=str(p)) from exc
    if not isinstance(data, dict):
        raise SchemaError(["the document must be a mapping"], source=str(p))
    return data


def parse_document(data: Mapping[str, Any], source: str | None = None) -> GraphDocument:
    """Validate a document of the current version; errors name the field path."""
    try:
        return GraphDocument.model_validate(dict(data))
    except ValidationError as exc:
        raise SchemaError(_format_errors(exc), source=source) from None


def load_document(data: str | Path | Mapping[str, Any]) -> GraphDocument:
    """Load a graph document from a file path (JSON or YAML) or a dict."""
    if isinstance(data, (str, Path)):
        return parse_document(read_raw(data), source=str(data))
    return parse_document(dict(data))


def _format_errors(exc: ValidationError) -> list[str]:
    out = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "<root>"
        msg = err["msg"].removeprefix("Value error, ")
        out.append(f"{loc}: {msg}")
    return out
