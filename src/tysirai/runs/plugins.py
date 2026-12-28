"""The packages outside TysirAI that gave a node or a metric of a run (#734).

A run id has the types of the nodes and not their code, so a node that is edited without a new
version gives the stored scores. The record of a run therefore has the SHA-256 of the sources of
each package that it used, and a reuse compares them. An entry has:

1. `nodes` and `metrics`: the node types and metric cards of the package that the run used, and
   `objectives`, only when the training used one of the package. A class
   named by its import path is listed by its class name only;
2. `version`: the version of its distribution, `None` for a module without one;
3. `sha256`: the hash of its Python files, by relative path and content.

Run folders are published as they are, so the name of the package, which may be private, is not
in the entry. A package that TysirAI depends on (torch, timm) is not listed: its version is in
`environment.packages`.

Built on: importlib.metadata, importlib.util.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from importlib.metadata import entry_points, packages_distributions, version
from importlib.util import find_spec
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tysirai.runs.provenance import packages, sources_hash

if TYPE_CHECKING:
    from tysirai.core.graph import Graph

__all__ = ["changed", "plugins"]


def _package(module: str) -> tuple[str, Path] | None:
    """The outermost package of `module` that has a file, and this file: a namespace package
    (`acme` of `acme.shapes`) has none, and other distributions may share it."""
    parts = module.split(".")
    for i in range(1, len(parts) + 1):
        name = ".".join(parts[:i])
        file = getattr(sys.modules.get(name), "__file__", None)
        if file is None and name not in sys.modules:
            spec = find_spec(name)
            file = spec.origin if spec is not None and spec.has_location else None
        if file is not None:
            return name, Path(file)
    return None  # defined in an interactive session: no source to hash


def _distribution(module: str) -> str | None:
    """The distribution of `module`: the one whose entry point names it (this also finds an
    editable install), else the one that lists its top package."""
    for group in ("tysirai.nodes", "tysirai.metrics", "tysirai.objectives"):
        for point in entry_points(group=group):
            named = point.value.partition(":")[0]
            dist = getattr(point, "dist", None)
            if dist is not None and f"{named}.".startswith(f"{module}."):
                return str(dist.name)
    found = packages_distributions().get(module.partition(".")[0], [])
    return found[0] if len(set(found)) == 1 else None


def plugins(
    graphs: Iterable[Graph] = (),
    metrics: Iterable[tuple[str, str]] = (),
    objectives: Iterable[str] = (),
) -> list[Any]:
    """One entry per package outside TysirAI that gives a node of `graphs`, a metric of
    `metrics` (each a protocol family and the name that the protocol uses), or one of the
    training `objectives` (their names)."""
    from packaging.utils import canonicalize_name

    from tysirai.eval.metrics.card import card_for, package_of

    used: dict[str, dict[str, set[str]]] = {}  # module: its nodes and metrics
    for graph in graphs:
        for node in graph.nodes.values():
            kind = node.node_type
            name = kind.name if kind.registered else kind.name.rpartition(".")[2]
            module = getattr(kind.target, "__module__", None) or ""
            used.setdefault(module, {}).setdefault("nodes", set()).add(name)
    for family, metric in metrics:
        card = card_for(family, metric)
        module = card.scorer.partition(":")[0] if card.scorer else package_of(card)
        used.setdefault(module, {}).setdefault("metrics", set()).add(f"{card.name}@{card.version}")
    wanted = set(objectives)
    for point in entry_points(group="tysirai.objectives"):
        if point.name in wanted:
            module = point.value.partition(":")[0]
            used.setdefault(module, {}).setdefault("objectives", set()).add(point.name)

    found: dict[str, dict[str, Any]] = {}
    for module, names in used.items():
        if module.partition(".")[0] in ("", "tysirai", "torch", "builtins"):
            continue
        place = _package(module)
        if place is None:
            continue
        package, file = place
        if package not in found:
            dist = _distribution(package)
            if dist is not None and canonicalize_name(dist) in packages():
                continue
            found[package] = {
                "nodes": set(), "metrics": set(),
                "version": None if dist is None else version(dist), "sha256": sources_hash(file),
            }  # fmt: skip
        for key, values in names.items():
            found[package].setdefault(key, set()).update(values)
    entries = [
        {k: sorted(v) if isinstance(v, set) else v for k, v in e.items()} for e in found.values()
    ]
    return sorted(entries, key=lambda e: (e["nodes"], e["metrics"]))


def changed(record: dict[str, Any], now: list[Any]) -> list[str]:
    """The nodes and metrics whose package had other sources when the run of `record` was made,
    in one piece, in shards or in several attempts. An older record has no entry to compare."""
    names: set[str] = set()
    for part in (record, *(record.get("shards") or []), *(record.get("attempts") or [])):
        before = {(*e["nodes"], *e["metrics"]): e["sha256"] for e in part.get("plugins") or []}
        for e in now:
            key = (*e["nodes"], *e["metrics"])
            if before.get(key, e["sha256"]) != e["sha256"]:
                names.update(key)
    return sorted(names)
