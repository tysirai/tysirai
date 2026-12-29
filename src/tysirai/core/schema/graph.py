"""The graph document, schema `graph/1`.

JSON is the stored format (`config.json`); YAML is accepted for authoring and loads into the
same models. Unknown fields are errors.

Built on: pydantic, PyYAML.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from tysirai.core.schema.nodes import Name, NodeSpec, ParamRef, PortRef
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
    - `slots`: component name to the model that fills it (`tysirai/CRNN-STR@v1`), used by
      sub-graph nodes as `"source": "${name}"` and replaceable when the stack is built.
    """

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_: Literal["graph/1"] = Field(alias="schema")
    task: str | None = None
    inputs: dict[Name, str] = Field(min_length=1)
    nodes: dict[Name, NodeSpec] = Field(min_length=1)
    outputs: dict[str, PortRef] = Field(min_length=1)
    params: dict[str, ParamRef] = Field(default_factory=dict)
    slots: dict[Name, str] = Field(default_factory=dict)
    runtime: RuntimeSpec | None = None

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
        data = self.model_dump(by_alias=True, exclude_none=True)
        if not data["slots"]:  # graphs without slots keep their text, so their hash
            del data["slots"]
        return data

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
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise SchemaError([f"cannot read file: {exc}"], source=str(p)) from exc
    return parse_raw(data, p)


def _once(pairs: Iterable[tuple[Any, Any]]) -> dict[Any, Any]:
    """The pairs of a mapping as a dict; a key given twice is an error."""
    found: dict[Any, Any] = {}
    for key, value in pairs:
        if key in found:
            raise ValueError(f"the key {key!r} is given twice")
        found[key] = value
    return found


class RepeatedKeyError(ValueError, yaml.YAMLError):
    """A mapping of a YAML file gives a key twice. YAML readers drop the first value silently."""


class _Loader(yaml.SafeLoader):
    """`yaml.SafeLoader` that refuses a key given twice in one mapping."""

    def compose_mapping_node(self, anchor: Any) -> Any:
        # each mapping once, as written: `<<` adds its keys later, and they may be given again
        node = super().compose_mapping_node(anchor)
        seen = set()
        for key, _ in node.value:
            if isinstance(key, yaml.ScalarNode):
                if key.value in seen:
                    line = key.start_mark.line + 1
                    raise RepeatedKeyError(f"the key {key.value!r} is given twice (line {line})")
                seen.add(key.value)
        return node


def load_yaml(text: str | bytes, source: str | Path | None = None, *, strict: bool = True) -> Any:
    """`yaml.safe_load` that refuses a key given twice in one mapping (`RepeatedKeyError`, a
    `ValueError` and a `yaml.YAMLError`). `source` is named in the error. With `strict=False` it
    warns and takes the last value: for files of a published version, which nobody can correct."""
    try:
        return yaml.load(text, Loader=_Loader)  # a SafeLoader
    except RepeatedKeyError as exc:
        said = f"{source}: {exc}" if source is not None else str(exc)
        if strict:
            raise RepeatedKeyError(said) from None
        warnings.warn(f"{said}; the last value is used", stacklevel=2)
        return yaml.safe_load(text)


def parse_raw(content: bytes, path: str | Path) -> dict[str, Any]:
    """Parse the bytes of the JSON or YAML file `path` into a dict, without validation."""
    p = Path(path)
    try:
        text = content.decode("utf-8-sig")  # some Windows editors write a byte order mark
    except UnicodeDecodeError as exc:
        raise SchemaError([f"cannot read file: {exc}"], source=str(p)) from exc
    try:
        if p.suffix.lower() in {".yaml", ".yml"}:
            data = load_yaml(text)
        else:
            data = json.loads(text, object_pairs_hook=_once)
    except (ValueError, yaml.YAMLError) as exc:  # ValueError: not JSON, or a key given twice
        raise SchemaError([f"cannot parse file: {exc}"], source=str(p)) from exc
    if not isinstance(data, dict):
        raise SchemaError(["the document must be a mapping"], source=str(p))
    return data


def parse_document(data: Mapping[str, Any], source: str | None = None) -> GraphDocument:
    """Validate a document of the current version; errors name the field path.

    Every value must be representable in JSON, the stored format: YAML values such as an
    unquoted date are rejected with their path.
    """
    not_json = _non_json_values(data)
    if not_json:
        raise SchemaError(not_json, source=source)
    try:
        return GraphDocument.model_validate(dict(data))
    except ValidationError as exc:
        raise SchemaError(_format_errors(exc), source=source) from None


def load_document(data: str | Path | Mapping[str, Any], *, migrate: bool = True) -> GraphDocument:
    """Load a graph document from a file path or a dict, applying migrations if needed."""
    from tysirai.core.schema.migrate import migrate as run_migrations

    source = None
    if isinstance(data, (str, Path)):
        source = str(data)
        raw = read_raw(data)
    else:
        raw = dict(data)
    if migrate:
        raw, _ = run_migrations(raw, source=source)
    return parse_document(raw, source=source)


_JSON_SCALARS = (str, int, bool, type(None))


def _non_json_values(data: Any, path: str = "", active: set[int] | None = None) -> list[str]:
    """Paths of values that JSON cannot represent.

    `active` holds the containers on the current path, so a container that contains itself
    (possible with YAML aliases) is reported instead of recursing forever. Shared containers
    that are not cyclic stay valid.
    """
    where = path or "<root>"
    if isinstance(data, float):
        return [] if math.isfinite(data) else [f"{where}: {data} is not a valid JSON number"]
    if isinstance(data, _JSON_SCALARS):
        return []
    if not isinstance(data, (Mapping, list)):
        return [
            f"{where}: a value of type {type(data).__name__} cannot be stored as JSON; "
            "quote it in YAML"
        ]
    active = set() if active is None else active
    if id(data) in active:
        return [f"{where}: the value contains itself"]
    active.add(id(data))
    out: list[str] = []
    if isinstance(data, Mapping):
        for key, value in data.items():
            sub = f"{path}.{key}" if path else str(key)
            if not isinstance(key, str):
                out.append(f"{sub}: keys must be strings, got {type(key).__name__}")
            out.extend(_non_json_values(value, sub, active))
    else:
        for i, value in enumerate(data):
            out.extend(_non_json_values(value, f"{path}.{i}", active))
    active.discard(id(data))
    return out


def _format_errors(exc: ValidationError) -> list[str]:
    out = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "<root>"
        msg = err["msg"].removeprefix("Value error, ")
        out.append(f"{loc}: {msg}")
    return out
