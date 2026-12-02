"""Schema versions and migrations.

Each migration turns a raw document of one version into the next version. Migrations run on
plain dicts before validation. Loading never rewrites the source file; saving always writes
the current version.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from typing import Any

from tysirai.core.schema.graph import CURRENT_SCHEMA, SchemaError

Migration = Callable[[dict[str, Any]], dict[str, Any]]


def _graph0_to_graph1(doc: dict[str, Any]) -> dict[str, Any]:
    """`graph/0`, a test format: nodes are a list with `name`, plus an explicit `order`.

    `graph/1` keys nodes by name and derives the order from the bindings.
    """
    out = {k: v for k, v in doc.items() if k not in ("schema", "nodes", "order")}
    out["schema"] = "graph/1"
    nodes: dict[str, Any] = {}
    for item in doc.get("nodes", []):
        entry = dict(item)
        name = entry.pop("name")
        if name in nodes:
            raise SchemaError([f"nodes: duplicate node name {name!r}"])
        nodes[name] = entry
    out["nodes"] = nodes
    return out


MIGRATIONS: dict[str, tuple[str, Migration]] = {
    "graph/0": ("graph/1", _graph0_to_graph1),
}
"""Version to (next version, migration)."""


def migrate(doc: dict[str, Any], source: str | None = None) -> tuple[dict[str, Any], list[str]]:
    """Bring a raw document to the current schema. Returns the document and the steps applied.

    The input dict is not modified.
    """
    if "schema" not in doc:
        raise SchemaError(["schema: missing; expected for example 'graph/1'"], source=source)
    version = doc["schema"]
    steps: list[str] = []
    result = copy.deepcopy(doc)
    while version != CURRENT_SCHEMA:
        if version not in MIGRATIONS:
            known = sorted({*MIGRATIONS, CURRENT_SCHEMA})
            raise SchemaError(
                [f"schema: unknown version {version!r}; known versions: {known}"], source=source
            )
        target, step = MIGRATIONS[version]
        result = step(result)
        steps.append(f"{version} -> {target}")
        version = target
    return result, steps
