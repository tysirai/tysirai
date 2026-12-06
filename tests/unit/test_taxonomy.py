"""The taxonomy registry and the records derived from graphs."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from tysirai.core.graph import Graph
from tysirai.core.registry import Registry, RegistryError
from tysirai.core.taxonomy import Taxonomy, TaxonomyError, TaxonomyRecord, taxonomy_record
from tysirai.nodes.heads import LinearHead

TOY: dict[str, Any] = {
    "schema": "taxonomy/1",
    "version": 2,
    "tasks": {
        "cls/toy": {
            "aliases": ["toy/old"],
            "roles": {"backbone": ["mlp"], "head": ["linear", "ordinal"]},
        }
    },
    "methods": ["toynet"],
}


class Whole(LinearHead):
    """A head that is a whole model: several roles."""


class Bare(LinearHead):
    """A head without a declaration."""


def toy(task: str = "cls/toy") -> Taxonomy:
    taxonomy = Taxonomy()
    taxonomy.add(TOY | {"tasks": {task: TOY["tasks"]["cls/toy"]}})
    return taxonomy


def graph(doc: dict[str, Any], roles: dict[str, str] | None, method: str | None = None) -> Graph:
    registry = Registry()
    registry.register("test.Head@1", Whole if roles else Bare, roles=roles, method=method)
    doc = copy.deepcopy(doc)
    doc["nodes"]["head"]["type"] = "test.Head@1"
    return Graph.build(doc, registry)


def test_a_node_in_several_roles(classifier_doc: dict) -> None:
    built = graph(classifier_doc, {"backbone": "mlp", "head": "linear"}, "toynet")
    record = toy().record(built)
    assert record.task == "cls/toy"
    assert record.version == 2
    assert {r: [e.model_dump() for e in es] for r, es in record.roles.items()} == {
        "backbone": [{"node": "head", "family": "mlp", "method": "toynet"}],
        "head": [{"node": "head", "family": "linear", "method": "toynet"}],
    }


def test_an_alias_gives_the_task(classifier_doc: dict) -> None:
    built = graph(classifier_doc | {"task": "toy/old"}, {"head": "ordinal"})
    assert toy().record(built).task == "cls/toy"


def test_nodes_without_a_declaration_are_not_in_the_record(classifier_doc: dict) -> None:
    record = toy().record(graph(classifier_doc, None))
    assert (record.task, record.version, record.roles) == ("cls/toy", 2, {})


def test_unknown_terms_are_errors(classifier_doc: dict) -> None:
    built = graph(classifier_doc, {"neck": "mlp", "head": "ctc"}, "crnn")
    with pytest.raises(TaxonomyError) as info:
        toy().record(built)
    assert len(info.value.errors) == 3
    assert "'neck' is not a role" in str(info.value)
    assert "'ctc' is not a family" in str(info.value)
    assert "'crnn' is not a method of cls/toy" in str(info.value)


def test_a_method_belongs_to_the_file_of_its_task(classifier_doc: dict) -> None:
    taxonomy = toy()
    taxonomy.add(
        {"schema": "taxonomy/1", "version": 1, "tasks": {"cls/b": {}}, "methods": ["crnn"]}
    )
    with pytest.raises(TaxonomyError, match="'crnn' is not a method of cls/toy"):
        taxonomy.record(graph(classifier_doc, {"head": "linear"}, "crnn"))


def test_a_graph_without_a_task(classifier_doc: dict) -> None:
    doc = {k: v for k, v in classifier_doc.items() if k != "task"}
    record = toy().record(graph(doc, None))
    dumped = record.model_dump(mode="json", exclude_none=True)
    assert dumped == {"roles": {}} and TaxonomyRecord.model_validate(dumped) == record


def test_a_task_outside_the_taxonomy_is_marked_not_refused(classifier_doc: dict) -> None:
    record = toy("cls/other").record(graph(classifier_doc, {"neck": "x"}))
    assert (record.task, record.version, record.roles) == ("cls/toy", None, {})


def test_the_default_taxonomy_loads_the_plugins(classifier_doc: dict) -> None:
    assert taxonomy_record(Graph.build(classifier_doc)).task == "cls/toy"


def test_declarations_are_terms() -> None:
    registry = Registry()
    with pytest.raises(RegistryError, match="not taxonomy terms"):
        registry.register("test.A@1", Whole, roles={"Head": "linear"})
    with pytest.raises(RegistryError, match="not taxonomy terms"):
        registry.register("test.A@1", Whole, roles={"head": "linear"}, method="Toy-Net")
    with pytest.raises(RegistryError, match="with the roles"):
        registry.register("test.A@1", Whole, method="toynet")
    registry.register("test.A@1", Whole, roles={"head": "linear"})
    registry.register("test.A@1", Whole, roles={"head": "linear"})  # the same declaration again
    with pytest.raises(RegistryError, match="other taxonomy roles"):
        registry.register("test.A@1", Whole, roles={"head": "mlp"})


def test_a_name_belongs_to_one_task(tmp_path: Path) -> None:
    taxonomy = toy()
    with pytest.raises(TaxonomyError, match="already a name"):
        taxonomy.add(TOY | {"tasks": {"cls/new": {"aliases": ["toy/old"]}}})
    path = tmp_path / "taxonomy.yaml"
    path.write_text("schema: taxonomy/1\nversion: 1\ntasks: {Bad: {}}\n", encoding="utf-8")
    with pytest.raises(TaxonomyError, match="tasks"):
        taxonomy.add(path)
    with pytest.raises(TaxonomyError, match="cannot read"):
        taxonomy.add(tmp_path / "missing.yaml")


def test_resolved_roles_are_read_only() -> None:
    registry = Registry()
    registry.register("test.Head@1", Whole, roles={"head": "linear"})
    roles = registry.resolve("test.Head@1").roles
    with pytest.raises(TypeError):
        roles["head"] = "mlp"  # type: ignore[index]
    registry.register("test.Head@1", Whole, roles={"head": "linear"})  # unchanged
