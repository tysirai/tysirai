"""Model cards: validation, generation from the graph, agreement with graph and files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from tysirai.core.model import GraphModel
from tysirai.hosts.exporters.huggingface import _body
from tysirai.hosts.integrity import sha256_file
from tysirai.models.cards import (
    CARD_NAME,
    CITATION_NEEDED,
    CardError,
    Interface,
    ModelCard,
    check_card,
    make_card,
)

LICENSES = {"code": "Apache-2.0", "weights": "Apache-2.0", "training_data": "unknown"}


@pytest.fixture
def folder(tmp_path: Path, classifier_doc: dict) -> Path:
    path = GraphModel(classifier_doc).save_pretrained(tmp_path / "toy")
    (path / "fidelity").mkdir()
    (path / "fidelity" / "inputs.safetensors").write_bytes(b"\x00")
    (path / "fidelity" / "expected.json").write_text("{}", encoding="utf-8")
    return path


def carded(folder: Path) -> ModelCard:
    card = make_card(
        folder,
        name="tysirai/toy",
        version="v1",
        licenses=LICENSES,
        fidelity={"set": "fidelity", "tolerances": {"cls:probs": {"atol": 1e-6}}},
    )
    card.save(folder)
    return card


def edit(folder: Path, change) -> None:
    data = yaml.safe_load((folder / CARD_NAME).read_text(encoding="utf-8"))
    change(data)
    (folder / CARD_NAME).write_text(yaml.safe_dump(data), encoding="utf-8")


def test_toy_card_validates(folder: Path) -> None:
    card = carded(folder)
    assert card.kind == "hosted" and card.task == "cls/toy"
    assert card.interface.inputs == {"x": "features"}
    assert card.interface.params == {"classes": "head.num_classes"}
    assert card.lineage.paper == CITATION_NEEDED
    assert set(card.files) == {
        "config.json",
        "model.safetensors",
        "tysirai.json",
        "fidelity/expected.json",
        "fidelity/inputs.safetensors",
    }
    assert check_card(folder) == card
    assert ModelCard.load(folder / CARD_NAME) == card  # YAML round trip


def test_interface_must_match_the_graph(folder: Path) -> None:
    carded(folder)
    edit(folder, lambda d: d["interface"]["inputs"].update(x="image"))
    with pytest.raises(CardError, match=r"interface\.inputs\.x: card says 'image'"):
        check_card(folder)
    carded(folder)
    edit(folder, lambda d: d["interface"]["outputs"].pop("cls:logits"))
    with pytest.raises(CardError, match=r"interface\.outputs\.cls:logits: missing"):
        check_card(folder)


def test_graph_change_is_detected(folder: Path) -> None:
    carded(folder)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    del config["outputs"]["cls:logits"]
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(CardError) as info:
        check_card(folder)
    assert info.value.errors == ["files.config.json: does not match its SHA-256"]
    edit(folder, lambda d: d["files"].update({"config.json": sha256_file(folder / "config.json")}))
    with pytest.raises(CardError) as info:
        check_card(folder)
    assert info.value.errors == ["interface.outputs.cls:logits: not in the graph"]


@pytest.mark.parametrize("field", ["code", "weights", "training_data"])
def test_missing_license_fails(folder: Path, field: str) -> None:
    carded(folder)
    edit(folder, lambda d: d["licenses"].pop(field))
    with pytest.raises(CardError, match=rf"licenses\.{field}: Field required"):
        check_card(folder)


def test_files_and_kind(folder: Path) -> None:
    carded(folder)
    (folder / "extra.txt").write_text("x", encoding="utf-8")
    with pytest.raises(CardError, match=r"files\.extra\.txt: present but not listed"):
        check_card(folder)
    (folder / "extra.txt").unlink()
    edit(folder, lambda d: d.update(kind="rebuild"))
    with pytest.raises(CardError, match="a rebuild model does not ship"):
        check_card(folder)


def test_fidelity_checks(folder: Path) -> None:
    carded(folder)
    edit(folder, lambda d: d["fidelity"]["tolerances"].update({"cls:none": {"atol": 0.1}}))
    with pytest.raises(CardError, match=r"\['cls:none'\] are not outputs"):
        check_card(folder)
    carded(folder)
    edit(folder, lambda d: d["fidelity"].update(set="../elsewhere"))
    with pytest.raises(CardError, match=r"fidelity\.set"):
        check_card(folder)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(name="toy"), "name"),
        (lambda d: d.update(name="tysirai/toy@v1"), "without a version"),
        (lambda d: d.update(version="1"), "version"),
        (lambda d: d["files"].update({"config.json": "abc"}), "not a SHA-256"),
        (lambda d: d.update(colour="red"), "colour: Extra inputs"),
        (lambda d: d["lineage"].update(training_data="secret"), "lineage.training_data"),
    ],
)
def test_invalid_cards(folder: Path, change, message: str) -> None:
    carded(folder)
    edit(folder, change)
    with pytest.raises(CardError, match=message):
        ModelCard.load(folder)


def test_interface_from_graph(classifier_doc: dict) -> None:
    from tysirai.core.graph import Graph

    interface = Interface.from_graph(Graph.build(classifier_doc))
    assert set(interface.outputs) == {"cls:logits", "cls:probs"}


def test_fidelity_set_dot_and_links(folder: Path, tmp_path: Path) -> None:
    carded(folder)
    edit(folder, lambda d: d["fidelity"].update(set="fide\0lity"))
    with pytest.raises(CardError, match=r"fidelity\.set"):
        check_card(folder)
    carded(folder)
    edit(folder, lambda d: d["fidelity"].update(set="."))
    with pytest.raises(CardError, match=r"fidelity\.set: '\.'"):
        check_card(folder)
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (folder / "linked").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("symbolic links are not available")
    carded(folder)
    edit(folder, lambda d: d["fidelity"].update(set="linked"))
    with pytest.raises(CardError, match=r"fidelity\.set: 'linked'"):
        check_card(folder)


def test_file_link_outside_is_a_card_error(folder: Path, tmp_path: Path) -> None:
    carded(folder)
    (tmp_path / "secret.txt").write_text("x", encoding="utf-8")
    try:
        (folder / "leak.txt").symlink_to(tmp_path / "secret.txt")
    except OSError:
        pytest.skip("symbolic links are not available")
    with pytest.raises(CardError, match="points outside the folder"):
        check_card(folder)


def test_untrusted_code_is_not_built(
    tmp_path: Path, classifier_doc: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    classifier_doc["nodes"]["act"]["type"] = "torch.nn.modules.activation.ReLU"
    folder = GraphModel(classifier_doc).save_pretrained(tmp_path / "m")
    carded_plain = make_card(folder, name="tysirai/m", version="v1", licenses=LICENSES)
    carded_plain.save(folder)
    import tysirai.core.registry as registry

    imported: list[str] = []
    real = registry.import_string
    monkeypatch.setattr(registry, "import_string", lambda p: imported.append(p) or real(p))
    with pytest.raises(CardError, match="names code that building the graph would run"):
        check_card(folder)
    assert imported == []
    assert check_card(folder, trust_code=True) == carded_plain


def test_checksums_are_checked_before_the_graph(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    carded(folder)
    (folder / "model.safetensors").write_bytes(b"changed")
    import tysirai.models.cards as cards

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("the graph was read")

    monkeypatch.setattr(cards, "load_document", fail)
    with pytest.raises(CardError, match=r"model\.safetensors: does not match"):
        check_card(folder)


def test_save_replaces_a_link(folder: Path, tmp_path: Path) -> None:
    target = tmp_path / "target.txt"
    target.write_text("keep", encoding="utf-8")
    card = make_card(folder, name="tysirai/toy", version="v1", licenses=LICENSES)
    try:
        (folder / CARD_NAME).symlink_to(target)
    except OSError:
        pytest.skip("symbolic links are not available")
    card.save(folder)
    assert target.read_text(encoding="utf-8") == "keep"
    assert not (folder / CARD_NAME).is_symlink()
    assert not list(folder.glob(".*.tmp"))


def test_invalid_card_fails_before_hashing(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    carded(folder)
    edit(folder, lambda d: d.pop("licenses"))
    import tysirai.models.cards as cards

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("the folder was hashed")

    monkeypatch.setattr(cards, "manifest", fail)
    with pytest.raises(CardError, match="licenses"):
        check_card(folder)
    (folder / CARD_NAME).unlink()
    with pytest.raises(CardError, match="is missing"):
        check_card(folder)


def test_card_link_loop_is_a_card_error(folder: Path) -> None:
    try:
        (folder / CARD_NAME).symlink_to(folder / CARD_NAME)
    except OSError:
        pytest.skip("symbolic links are not available")
    with pytest.raises(CardError):
        check_card(folder)


def test_fetched_folder_checks(folder: Path, tmp_path: Path) -> None:
    from tysirai.hosts.filesystem import FilesystemHost

    carded(folder)
    (folder / "manifest.json").write_text("{}", encoding="utf-8")  # as a host writes it
    assert check_card(folder).name == "tysirai/toy"
    (folder / "manifest.json").unlink()
    host = FilesystemHost("lab", str(tmp_path / "store"), cache=tmp_path / "cache")
    host.publish(folder, "tysirai/toy", "v1")
    assert check_card(host.fetch(host.resolve("tysirai/toy", "v1"))).version == "v1"


def test_rebuild_sources_round_trip(folder: Path) -> None:
    (folder / "model.safetensors").unlink()
    (folder / "weight_map.yaml").write_text("rules: []\n", encoding="utf-8")
    sources = [
        {"url": "https://example.org/M0.pth", "sha256": "0" * 64, "prefix": "M0."},
        {"url": "https://example.org/M1.pth", "sha256": "1" * 64, "prefix": "M1."},
    ]
    card = make_card(
        folder,
        name="tysirai/toy",
        version="v1",
        licenses=LICENSES,
        rebuild={"method": "remap", "sources": sources, "map": "weight_map.yaml"},
    )
    card.save(folder)
    assert card.kind == "rebuild"
    assert yaml.safe_load(card.to_yaml())["rebuild"]["sources"] == sources
    assert check_card(folder) == card
    edit(folder, lambda d: d["rebuild"].update(source=sources[0]))
    with pytest.raises(CardError, match=r"rebuild\.source: Extra inputs are not permitted"):
        check_card(folder)


def test_notes_are_lines_of_text(folder: Path) -> None:
    card = make_card(
        folder, name="tysirai/toy", version="v1", licenses=LICENSES, notes=["One fact.", "Two."]
    )
    card.save(folder)
    assert check_card(folder).notes == ["One fact.", "Two."]
    assert "notes" not in yaml.safe_load(carded(folder).to_yaml())
    for bad in ("", "   ", "two\nlines"):
        with pytest.raises(CardError, match=r"notes\.0"):
            make_card(folder, name="tysirai/toy", version="v1", licenses=LICENSES, notes=[bad])


def vlm_folder(tmp_path: Path) -> Path:
    doc = {
        "schema": "graph/1",
        "task": "str/recognition",
        "inputs": {"images": "image"},
        "nodes": {
            "prompt": {
                "type": "vlm.ChatPrompt@1",
                "args": {"text": "Read the word."},
                "inputs": {"images": "images"},
            },
            "generate": {
                "type": "vlm.External@1",
                "args": {"model": "org/vlm", "revision": "a" * 40},
                "inputs": {"chat": "prompt:chat"},
            },
            "parse": {"type": "str.WordParser@1", "inputs": {"text": "generate:text"}},
        },
        "outputs": {"text:labels": "parse:labels"},
    }
    return GraphModel(doc).save_pretrained(tmp_path / "vlm")


def test_a_vlm_card_lists_the_model_its_graph_loads(tmp_path: Path) -> None:
    folder = vlm_folder(tmp_path)
    source = {"repository": "org/vlm", "revision": "a" * 40, "license": "Apache-2.0"}
    card = make_card(
        folder,
        name="tysirai/vlm",
        version="v1",
        licenses=LICENSES,
        model_type="vlm",
        external=[source],
    )
    card.save(folder)
    assert card.kind == "hosted" and card.model_type == "vlm"
    assert check_card(folder) == card
    edit(folder, lambda d: d["external"][0].update(revision="b" * 40))
    with pytest.raises(CardError) as info:
        check_card(folder)
    assert any("does not list" in e for e in info.value.errors)
    assert any("does not load it" in e for e in info.value.errors)
    edit(folder, lambda d: d.pop("external"))
    with pytest.raises(CardError, match="does not list"):
        check_card(folder)


def test_older_cards_are_read_as_3(folder: Path) -> None:
    card = carded(folder)
    assert card.card == "model-card/3"
    assert card.taxonomy is not None and card.taxonomy.task == "cls/toy"
    two = card.model_dump(mode="json", exclude={"taxonomy"}) | {"card": "model-card/2"}
    assert ModelCard.parse(two) == card.model_copy(update={"taxonomy": None})
    one = card.model_dump(mode="json", exclude={"model_type", "external", "taxonomy"}) | {
        "card": "model-card/1"
    }
    assert ModelCard.parse(one) == ModelCard.parse(two)  # the defaults of the fields of /2
    with pytest.raises(CardError, match="card"):
        ModelCard.parse(two | {"card": "model-card/5"})


def test_check_derives_the_record_of_a_card_2(folder: Path) -> None:
    record = carded(folder).taxonomy
    edit(folder, lambda d: d.pop("taxonomy") and d.update(card="model-card/2"))
    assert check_card(folder).taxonomy == record
    edit(folder, lambda d: d.update(card="model-card/3", taxonomy={"task": "cls/other"}))
    with pytest.raises(CardError, match="taxonomy: the record differs"):
        check_card(folder)


def test_a_card_2_can_be_published(folder: Path) -> None:
    from tysirai.hosts.huggingface import _card
    from tysirai.hosts.integrity import manifest

    carded(folder)
    edit(folder, lambda d: d.pop("taxonomy") and d.update(card="model-card/2"))
    read = _card(folder, manifest(folder), "tysirai/toy", "v1")
    assert read is not None and read[1].taxonomy is None  # the uploaded card, as it is


def test_a_record_round_trips_through_the_card_file(folder: Path) -> None:
    from tysirai.core.taxonomy import RoleEntry

    card = carded(folder)
    assert card.taxonomy is not None
    record = card.taxonomy.model_copy(
        update={"version": 2, "roles": {"head": [RoleEntry(node="head", family="linear")]}}
    )
    full = card.model_copy(update={"taxonomy": record})
    assert ModelCard.parse(yaml.safe_load(full.to_yaml())) == full


COMPARISON = {
    "script": "scripts/toy_original.py",
    "commit": "a" * 40,
    "original": "toy 1.0",
    "inputs": "8 random inputs",
    "max_difference": {"cls:probs": 6e-8},
}


def test_comparison_with_the_original_code(folder: Path) -> None:
    def card(comparison: dict) -> ModelCard:
        lineage = {"comparison": comparison}
        return make_card(
            folder, name="tysirai/toy", version="v1", licenses=LICENSES, lineage=lineage
        )

    made = card(COMPARISON)
    made.save(folder)
    assert check_card(folder) == made  # the YAML keeps the small value
    assert "Largest difference: `cls:probs` 6e-08" in _body(made)
    reason = card({"not_compared": "trained by us"})
    assert "Not compared with the original code: trained by us" in _body(reason)
    carded(folder)
    assert "comparison" not in (folder / CARD_NAME).read_text(encoding="utf-8")

    for wrong in (
        {},
        {k: v for k, v in COMPARISON.items() if k != "commit"},
        COMPARISON | {"max_difference": {}},
        COMPARISON | {"not_compared": "both"},
    ):
        with pytest.raises(CardError, match="or only not_compared"):
            card(wrong)
    with pytest.raises(CardError, match="max_difference"):
        card(COMPARISON | {"max_difference": {"cls:probs": float("nan")}})
    card(COMPARISON | {"max_difference": {"other": 0.0}}).save(folder)
    with pytest.raises(CardError, match=r"lineage\.comparison: \['other'\] are not outputs"):
        check_card(folder)


def test_committed_json_schema_is_current() -> None:
    path = Path(__file__).parents[2] / "docs" / "schema" / "model-card-4.json"
    committed = json.loads(path.read_text(encoding="utf-8"))
    assert committed == ModelCard.model_json_schema(), (
        "regenerate docs/schema/model-card-4.json from ModelCard.model_json_schema()"
    )


def test_a_card_2_needs_no_blueprint_note(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai.models import cards as cards_module

    carded(folder)
    misfit = cards_module.taxonomy_record
    monkeypatch.setattr(
        cards_module,
        "taxonomy_record",
        lambda graph: misfit(graph).model_copy(update={"misfit": ["no parser"]}),
    )
    with pytest.raises(CardError, match="blueprint_note"):
        check_card(folder)  # a model-card/3 card gives the reason
    edit(folder, lambda d: d.pop("taxonomy") and d.update(card="model-card/2"))
    assert check_card(folder).taxonomy.misfit == ["no parser"]  # a published card is kept


def test_a_card_3_without_record_still_needs_the_note(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.models import cards as cards_module

    carded(folder)
    derive = cards_module.taxonomy_record
    monkeypatch.setattr(
        cards_module,
        "taxonomy_record",
        lambda graph: derive(graph).model_copy(update={"misfit": ["no parser"]}),
    )
    edit(folder, lambda d: d.pop("taxonomy"))  # still model-card/3
    with pytest.raises(CardError, match="blueprint_note"):
        check_card(folder)
