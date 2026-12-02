"""Model cards: validation, generation from the graph, agreement with graph and files."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from tysirai.core.model import GraphModel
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
    assert "interface.outputs.cls:logits: not in the graph" in info.value.errors
    assert "files.config.json: does not match its SHA-256" in info.value.errors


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
