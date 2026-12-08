"""The taxonomy registry and the records derived from graphs."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from tysirai.core.graph import Graph
from tysirai.core.registry import Registry, RegistryError
from tysirai.core.taxonomy import (
    BlueprintFile,
    RoleEntry,
    Taxonomy,
    TaxonomyError,
    TaxonomyRecord,
    check_blueprint,
    taxonomy_record,
)
from tysirai.nodes.heads import LinearHead

TOY: dict[str, Any] = {
    "schema": "taxonomy/1",
    "version": 2,
    "tasks": {
        "cls/toy": {
            "aliases": ["toy/old"],
            "roles": {"backbone": ["mlp"], "head": ["linear", "ordinal", "mlp"]},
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
    assert dumped == {"roles": {}, "misfit": []} and TaxonomyRecord.model_validate(dumped) == record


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


BLUEPRINT: dict[str, Any] = {
    "schema": "blueprint/1",
    "blueprint": "cls/toy",
    "version": 1,
    "roles": {
        "backbone": {"required": True, "families": ["mlp"]},
        "head": {"required": True, "families": ["linear"]},
    },
}


def with_blueprint(blueprint: dict[str, Any] = BLUEPRINT) -> Taxonomy:
    taxonomy = toy()
    taxonomy.add_blueprint(blueprint)
    return taxonomy


def test_a_model_that_fits_its_blueprint(classifier_doc: dict) -> None:
    built = graph(classifier_doc, {"backbone": "mlp", "head": "linear"}, "toynet")
    record = with_blueprint().record(built)
    assert (record.blueprint, record.misfit) == ("cls/toy@1", [])


def test_a_model_that_does_not_fit_is_marked(classifier_doc: dict) -> None:
    record = with_blueprint().record(graph(classifier_doc, {"head": "ordinal"}))
    assert record.blueprint is None
    assert any("required role 'backbone' is missing" in m for m in record.misfit)
    assert any("'ordinal' does not fit the role 'head'" in m for m in record.misfit)


def test_roles_out_of_order(classifier_doc: dict) -> None:
    doc = copy.deepcopy(classifier_doc)
    doc["nodes"]["proj"]["type"] = "test.Head2@1"
    doc["nodes"]["proj"]["args"] = {"in_features": 16, "num_classes": 8}
    doc["nodes"]["proj"]["inputs"] = {"features": "x"}
    doc["nodes"]["act"]["inputs"] = {"x": "proj:logits"}
    registry = Registry()
    registry.register("test.Head2@1", Whole, roles={"head": "linear"})
    registry.register("test.Head@1", Bare, roles={"backbone": "mlp"})
    doc["nodes"]["head"]["type"] = "test.Head@1"
    record = with_blueprint().record(Graph.build(doc, registry))
    assert any("come after a later role" in m for m in record.misfit)


def test_a_coupled_role_follows_its_role(classifier_doc: dict) -> None:
    blueprint = copy.deepcopy(BLUEPRINT)
    blueprint["roles"]["head"] = {"required": True, "coupled_with": "backbone"}
    built = graph(classifier_doc, {"backbone": "mlp", "head": "mlp"})
    assert with_blueprint(blueprint).record(built).misfit == []
    built = graph(classifier_doc, {"backbone": "mlp", "head": "linear"})
    assert with_blueprint(blueprint).record(built).misfit
    blueprint["roles"]["head"]["coupled_with"] = "neck"
    with pytest.raises(TaxonomyError, match="unknown role"):
        with_blueprint(blueprint)
    blueprint["roles"]["head"]["coupled_with"] = "head"
    with pytest.raises(TaxonomyError, match="coupled with itself"):
        with_blueprint(blueprint)
    with pytest.raises(TaxonomyError, match="already registered"):
        taxonomy = with_blueprint()
        taxonomy.add_blueprint(BLUEPRINT)


def test_a_node_does_not_couple_with_itself() -> None:
    blueprint = copy.deepcopy(BLUEPRINT)
    blueprint["roles"]["backbone"]["families"] = ["ctc", "attention"]
    blueprint["roles"]["head"] = {"required": True, "coupled_with": "backbone"}
    spec = BlueprintFile.model_validate(blueprint)
    tok = RoleEntry(node="tok", family="ctc")
    alone = {"backbone": [tok], "head": [tok]}  # a tokenizer that is also the prediction
    assert check_blueprint(spec, alone, [{"backbone": "ctc", "head": "ctc"}]) == []
    att = RoleEntry(node="att", family="attention")
    mixed = {"backbone": [att, tok], "head": [tok]}
    assert check_blueprint(
        spec, mixed, [{"backbone": "attention"}, {"backbone": "ctc", "head": "ctc"}]
    )


def test_every_str_model_fits_its_blueprint() -> None:
    """The 27 STR models (the 26 of the board and Qwen3-VL-32B-FP8): 19 fit text/str, 8 VLMs vlm."""
    root = Path(__file__).resolve().parents[2] / "catalog" / "configs" / "str"
    fits = {}
    for path in sorted(root.glob("*-STR/config.json")):
        record = taxonomy_record(Graph.build(path))
        assert record.task == "text/str" and record.misfit == [], (path.parent.name, record)
        fits[path.parent.name] = record.blueprint
    assert len(fits) == 27
    assert sum(b == "vlm@1" for b in fits.values()) == 8
    assert sum(b == "text/str@1" for b in fits.values()) == 19


def test_roles_that_depend_on_the_arguments() -> None:
    """ASTER's ResNet adds the sequence stage when it runs its BiLSTM, and only then; no other
    STR model gets a role from its arguments."""
    import tysirai.packs.str  # noqa: F401
    from tysirai.packs.str.nodes.backbones import ResNetModel

    assert ResNetModel.roles_for({"variant": "ASTER", "with_lstm": True}) == {"sequence": "bilstm"}
    assert ResNetModel.roles_for({"variant": "ASTER"}) == {}
    assert ResNetModel.roles_for({"variant": "DTRB", "with_lstm": True}) == {}
    root = Path(__file__).resolve().parents[2] / "catalog" / "configs" / "str"
    added = {}
    for path in sorted(root.glob("*-STR/config.json")):
        graph = Graph.build(path)
        for name in graph.order:
            node = graph.nodes[name]
            if node.node_type.node_class.roles_for(node.args):
                added[path.parent.name] = name
    assert list(added) == ["ASTER-STR"]
    record = taxonomy_record(Graph.build(root / "ASTER-STR" / "config.json"))
    assert [e.family for e in record.roles["sequence"]] == ["bilstm"]
    assert record.roles["sequence"][0].node == record.roles["backbone"][0].node


def test_the_age_taxonomy_and_blueprints_load() -> None:
    pack = Path(__file__).resolve().parents[2] / "src" / "tysirai" / "packs" / "age"
    taxonomy = Taxonomy()
    taxonomy.add(pack / "taxonomy.yaml")
    for path in sorted((pack / "blueprints").glob("*.yaml")):
        taxonomy.add_blueprint(path)
    assert [taxonomy.task(f"face/age/{t}") for t in ("real", "apparent", "group")] == [
        "face/age/real",
        "face/age/apparent",
        "face/age/group",
    ]


def test_resolved_roles_are_read_only() -> None:
    registry = Registry()
    registry.register("test.Head@1", Whole, roles={"head": "linear"})
    roles = registry.resolve("test.Head@1").roles
    with pytest.raises(TypeError):
        roles["head"] = "mlp"  # type: ignore[index]
    registry.register("test.Head@1", Whole, roles={"head": "linear"})  # unchanged


def test_a_vlm_of_an_unknown_task_meets_the_vlm_blueprint() -> None:
    path = (
        Path(__file__).resolve().parents[2] / "catalog" / "configs" / "str" / "Florence-2-large-STR"
    )
    doc = json.loads((path / "config.json").read_text(encoding="utf-8")) | {"task": "text/custom"}
    record = taxonomy_record(Graph.build(doc))
    assert (record.task, record.version, record.blueprint) == ("text/custom", None, "vlm@1")
    del doc["nodes"]["parse"]
    doc["outputs"] = {"text:labels": "generate:text"}
    record = taxonomy_record(Graph.build(doc))
    assert record.blueprint is None and any("parser" in m for m in record.misfit)


def test_a_coupled_role_lists_no_families() -> None:
    blueprint = copy.deepcopy(BLUEPRINT)
    blueprint["roles"]["head"] = {"coupled_with": "backbone", "families": ["linear"]}
    with pytest.raises(TaxonomyError, match="lists none"):
        with_blueprint(blueprint)
