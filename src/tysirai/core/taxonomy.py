"""Taxonomy registry and taxonomy records of models (TYSIR.md 5.9, decisions 29 and 30).

A pack ships a `taxonomy.yaml` (schema `taxonomy/1`): its tasks, the roles of each task with
the families that fit each role, and its methods. The pack registers the file when its node
plugin is imported, as it registers its nodes (`register_taxonomy`); the core merges the files
and knows no topic.

A node declares its place at registration: `register_node("str.X@1", roles={"prediction":
"ctc"}, method="crnn")`. A whole-model node declares several roles. The taxonomy record of a
model is derived from the nodes of its graph (`taxonomy_record`): the task, the family and
method of each role, and the version of the task's taxonomy. A term that the task does not
know is an error. A graph whose task is not in the taxonomy gets a record without a version:
it is marked, not refused (TYSIR.md 5.9.4, rule 3).

Built on: pydantic, pyyaml.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tysirai.core.graph import Graph
from tysirai.core.registry import TERM, load_plugins

__all__ = [
    "TAXONOMY",
    "RoleEntry",
    "Taxonomy",
    "TaxonomyError",
    "TaxonomyRecord",
    "register_taxonomy",
    "taxonomy_record",
]

SCHEMA = "taxonomy/1"
Term = Annotated[str, Field(pattern=TERM)]
TaskName = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*(/[a-z][a-z0-9_]*)+$")]
"""`domain/task`, with more levels if needed: `text/str`, `face/age/real`."""


class TaxonomyError(ValueError):
    """A taxonomy file is invalid, or a model uses terms its task does not know."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TaskSpec(_Strict):
    """One task: other names of it, and the families allowed in each of its roles."""

    aliases: list[str] = Field(default_factory=list)
    """Task names used by graphs before the taxonomy existed, for example `str/recognition`."""
    roles: dict[Term, list[Term]] = Field(default_factory=dict)


class TaxonomyFile(_Strict):
    """The `taxonomy.yaml` of a pack."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_: Literal["taxonomy/1"] = Field(alias="schema")
    version: Annotated[int, Field(ge=1)]
    tasks: dict[TaskName, TaskSpec] = Field(default_factory=dict)
    methods: list[Term] = Field(default_factory=list)


class RoleEntry(_Strict):
    """A node of the graph in one role."""

    node: str
    family: Term
    method: Term | None = None


class TaxonomyRecord(_Strict):
    """The place of a model in the taxonomy, derived from its graph."""

    task: str | None = None
    """The task in the taxonomy, or the task of the graph when the taxonomy does not know it;
    absent for a graph without a task."""
    version: int | None = None
    """Version of the taxonomy of the task; absent when the task is not in the taxonomy."""
    roles: dict[str, list[RoleEntry]] = Field(default_factory=dict)
    """Role to the nodes in that role, in execution order."""


class Taxonomy:
    """The merged taxonomy files of the packs."""

    def __init__(self) -> None:
        self._tasks: dict[str, tuple[int, TaskSpec, frozenset[str]]] = {}
        """Task to the version, the spec and the methods of its file."""
        self._names: dict[str, str] = {}
        """Task name or alias to the task."""

    def add(self, source: str | Path | Traversable | Mapping[str, Any]) -> None:
        """Merge one taxonomy file. A task, or an alias, belongs to one file only."""
        data = source if isinstance(source, Mapping) else _read(source)
        try:
            file = TaxonomyFile.model_validate(data)
        except ValidationError as exc:
            raise TaxonomyError(
                [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
            ) from None
        problems = []
        names: dict[str, str] = {}
        for task, spec in file.tasks.items():
            for name in [task, *spec.aliases]:
                owner = self._names.get(name, names.get(name))
                if owner is not None:
                    problems.append(f"{name!r} is already a name of the task {owner!r}")
                names[name] = task
        if problems:
            raise TaxonomyError(problems)
        methods = frozenset(file.methods)
        self._tasks.update({t: (file.version, spec, methods) for t, spec in file.tasks.items()})
        self._names.update(names)

    def task(self, name: str | None) -> str | None:
        """The task with this name or alias, or None."""
        return None if name is None else self._names.get(name)

    def record(self, graph: Graph) -> TaxonomyRecord:
        """The record of a graph. Raises `TaxonomyError` for a term its task does not know."""
        task = self.task(graph.document.task)
        if task is None:
            return TaxonomyRecord(task=graph.document.task)
        version, spec, methods = self._tasks[task]
        roles: dict[str, list[RoleEntry]] = {}
        problems = []
        for name in graph.order:
            node_type = graph.nodes[name].node_type
            for role, family in node_type.roles.items():
                if role not in spec.roles:
                    problems.append(f"{name}: {role!r} is not a role of {task}")
                elif family not in spec.roles[role]:
                    problems.append(f"{name}: {family!r} is not a family of {task} {role}")
                roles.setdefault(role, []).append(
                    RoleEntry(node=name, family=family, method=node_type.method)
                )
            if node_type.method is not None and node_type.method not in methods:
                problems.append(f"{name}: {node_type.method!r} is not a method of {task}")
        if problems:
            raise TaxonomyError(problems)
        return TaxonomyRecord(task=task, version=version, roles=roles)


def _read(path: str | Path | Traversable) -> Any:
    source = Path(path) if isinstance(path, str) else path
    try:
        return yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise TaxonomyError([f"{source}: cannot read the taxonomy: {exc}"]) from None


TAXONOMY = Taxonomy()


def register_taxonomy(source: str | Path | Traversable | Mapping[str, Any]) -> None:
    """Merge a pack's taxonomy file into the global taxonomy (call it from the node plugin)."""
    TAXONOMY.add(source)


def taxonomy_record(graph: Graph, taxonomy: Taxonomy | None = None) -> TaxonomyRecord:
    """The record of a graph against `taxonomy`, by default the taxonomy of all packs."""
    if taxonomy is None:
        load_plugins()  # the packs register their taxonomy with their nodes
        taxonomy = TAXONOMY
    return taxonomy.record(graph)
