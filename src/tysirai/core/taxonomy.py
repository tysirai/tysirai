"""Taxonomy registry and taxonomy records of models (TYSIR.md 5.9, decisions 29 and 30).

A pack ships a `taxonomy.yaml` (schema `taxonomy/1`): its tasks, the roles of each task with
the families that fit each role, and its methods. The pack registers the file when its node
plugin is imported, as it registers its nodes (`register_taxonomy`); the core merges the files
and knows no topic.

A node declares its place at registration: `register_node("str.X@1", roles={"prediction":
"ctc"}, method="crnn")`. A whole-model node declares several roles. A role that only some
arguments give (an optional stage) comes from the node class's `roles_for(args)`. The taxonomy
record of a model is derived from the nodes of its graph (`taxonomy_record`): the task, the
family and method of each role, and the version of the task's taxonomy. A term that the task
does not know is an error. A graph whose task is not in the taxonomy gets a record without a
version: it is marked, not refused (TYSIR.md 5.9.4, rule 3).

A blueprint (schema `blueprint/1`) says how a model of a task is assembled: its roles in
execution order, which are required, the families allowed in each, and the roles coupled with
another (the decoder follows the prediction family). The record names the blueprint the model
fits, or lists why it does not; a model that does not fit is allowed and marked. A graph with a
`generate` role (a VLM) is checked against the generic `vlm` blueprint.

Built on: pydantic, pyyaml.
"""

from __future__ import annotations

from collections.abc import Mapping
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from tysirai.core.graph import Graph
from tysirai.core.registry import TERM, load_plugins

__all__ = [
    "TAXONOMY",
    "RoleEntry",
    "Taxonomy",
    "TaxonomyError",
    "TaxonomyRecord",
    "register_blueprint",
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


class BlueprintRole(_Strict):
    """One role of a blueprint."""

    required: bool = False
    families: list[Term] = Field(default_factory=list)
    """The families allowed; empty when the role is coupled with another."""
    coupled_with: Term | None = None
    """A role whose families this role follows."""

    @model_validator(mode="after")
    def _coupled_has_no_families(self) -> BlueprintRole:
        if self.coupled_with is not None and self.families:
            raise ValueError("a role coupled with another takes its families, it lists none")
        return self


class BlueprintFile(_Strict):
    """A blueprint file of a pack: `blueprint/1`."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_: Literal["blueprint/1"] = Field(alias="schema")
    blueprint: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*(/[a-z][a-z0-9_]*)*$")]
    """The task it describes, or `vlm` for the generic VLM blueprint."""
    version: Annotated[int, Field(ge=1)]
    roles: dict[Term, BlueprintRole] = Field(min_length=1)
    """In execution order."""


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
    blueprint: str | None = None
    """The blueprint the model fits, `name@version`."""
    misfit: list[str] = Field(default_factory=list)
    """Why the model does not fit the blueprint of its task, when it does not."""


class Taxonomy:
    """The merged taxonomy files of the packs."""

    def __init__(self) -> None:
        self._tasks: dict[str, tuple[int, TaskSpec, frozenset[str]]] = {}
        """Task to the version, the spec and the methods of its file."""
        self._names: dict[str, str] = {}
        """Task name or alias to the task."""
        self._blueprints: dict[str, BlueprintFile] = {}

    def add_blueprint(self, source: str | Path | Traversable | Mapping[str, Any]) -> None:
        """Add one blueprint file; a blueprint name belongs to one file only."""
        data = source if isinstance(source, Mapping) else _read(source)
        try:
            file = BlueprintFile.model_validate(data)
        except ValidationError as exc:
            raise TaxonomyError(
                [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
            ) from None
        problems = [
            f"{file.blueprint}: {role}: coupled with an unknown role {spec.coupled_with!r}"
            for role, spec in file.roles.items()
            if spec.coupled_with is not None and spec.coupled_with not in file.roles
        ]
        problems += [
            f"{file.blueprint}: {role}: coupled with itself"
            for role, spec in file.roles.items()
            if spec.coupled_with == role
        ]
        if file.blueprint in self._blueprints:
            problems.append(f"the blueprint {file.blueprint!r} is already registered")
        if problems:
            raise TaxonomyError(problems)
        self._blueprints[file.blueprint] = file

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
        """The record of a graph. Raises `TaxonomyError` for a term its task does not know.

        A task outside the taxonomy gives a record without a version; a VLM graph (a node in
        the role `generate`) is still checked against the generic `vlm` blueprint."""
        task = self.task(graph.document.task)
        version, spec, methods = self._tasks[task] if task is not None else (None, None, None)
        roles: dict[str, list[RoleEntry]] = {}
        problems = []
        declared = {name: _roles(graph, name) for name in graph.order}
        for name in graph.order:
            node_type = graph.nodes[name].node_type
            for role, family in declared[name].items():
                if spec is None:
                    pass
                elif role not in spec.roles:
                    problems.append(f"{name}: {role!r} is not a role of {task}")
                elif family not in spec.roles[role]:
                    problems.append(f"{name}: {family!r} is not a family of {task} {role}")
                roles.setdefault(role, []).append(
                    RoleEntry(node=name, family=family, method=node_type.method)
                )
            if methods is not None and node_type.method not in (None, *methods):
                problems.append(f"{name}: {node_type.method!r} is not a method of {task}")
        if problems:
            raise TaxonomyError(problems)
        vlm = "generate" in roles
        if task is None and not vlm:
            return TaxonomyRecord(task=graph.document.task)
        blueprint = self._blueprints.get("vlm" if vlm else str(task))
        record = TaxonomyRecord(task=task or graph.document.task, version=version, roles=roles)
        if blueprint is None:
            return record
        order = [declared[n] for n in graph.order]
        misfit = check_blueprint(blueprint, roles, [r for r in order if r])
        fit = None if misfit else f"{blueprint.blueprint}@{blueprint.version}"
        return record.model_copy(update={"blueprint": fit, "misfit": misfit})


def _roles(graph: Graph, name: str) -> dict[str, str]:
    """The roles of a node: those of its type, then those its arguments add."""
    node = graph.nodes[name]
    return {**node.node_type.roles, **node.node_type.node_class.roles_for(node.args)}


def check_blueprint(
    blueprint: BlueprintFile,
    roles: Mapping[str, list[RoleEntry]],
    nodes: list[Mapping[str, str]],
) -> list[str]:
    """Why a model does not fit `blueprint`: missing required roles, roles the blueprint does
    not have, families not allowed or not coupled, roles out of order. `nodes` gives the roles
    of each declared node, in execution order."""
    name = blueprint.blueprint
    missing = [r for r, spec in blueprint.roles.items() if spec.required and r not in roles]
    problems = [f"{name}: the required role {r!r} is missing" for r in missing]
    for role, entries in roles.items():
        spec = blueprint.roles.get(role)
        if spec is None:
            problems.append(f"{name}: {role!r} is not a role of the blueprint")
            continue
        coupled = roles.get(spec.coupled_with, []) if spec.coupled_with is not None else []
        wrong = []
        for e in entries:
            # a node in both roles couples with the other nodes of the role, when there are any
            others = [c for c in coupled if c.node != e.node] or coupled
            if e.family not in set(spec.families) | {c.family for c in others}:
                wrong.append(e)
        problems += [
            f"{name}: {e.node}: {e.family!r} does not fit the role {role!r}" for e in wrong
        ]
    rank = {role: i for i, role in enumerate(blueprint.roles)}
    reached = -1
    for declared in nodes:
        ranks = [rank[r] for r in declared if r in rank]
        if ranks and min(ranks) < reached:
            problems.append(f"{name}: the roles {sorted(declared)} come after a later role")
        reached = max([reached, *ranks])
    return problems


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


def register_blueprint(source: str | Path | Traversable | Mapping[str, Any]) -> None:
    """Add a pack's blueprint file to the global taxonomy (call it from the node plugin)."""
    TAXONOMY.add_blueprint(source)


def taxonomy_record(graph: Graph, taxonomy: Taxonomy | None = None) -> TaxonomyRecord:
    """The record of a graph against `taxonomy`, by default the taxonomy of all packs."""
    if taxonomy is None:
        load_plugins()  # the packs register their taxonomy with their nodes
        taxonomy = TAXONOMY
    return taxonomy.record(graph)
