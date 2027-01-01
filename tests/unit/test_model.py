"""GraphModel: save, load, integrity, slots."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tysirai.core.model import CONFIG_NAME, META_NAME, WEIGHTS_NAME, GraphModel, IntegrityError


def test_save_load_identical_outputs(tmp_path: Path, classifier_doc: dict) -> None:
    torch.manual_seed(0)
    model = GraphModel(classifier_doc)
    folder = model.save_pretrained(tmp_path / "m")
    assert {p.name for p in folder.iterdir()} == {CONFIG_NAME, WEIGHTS_NAME, META_NAME}
    loaded = GraphModel.from_pretrained(folder)
    x = torch.randn(5, 16)
    torch.testing.assert_close(model(x=x)["cls:probs"], loaded(x=x)["cls:probs"])


def test_meta_records_versions_and_checksums(tmp_path: Path, classifier_doc: dict) -> None:
    folder = GraphModel(classifier_doc).save_pretrained(tmp_path / "m")
    meta = json.loads((folder / META_NAME).read_text(encoding="utf-8"))
    assert meta["schema"] == "graph/1"
    assert "cls.LinearHead@1" in meta["nodes"]
    assert set(meta["files"]) == {CONFIG_NAME, WEIGHTS_NAME}
    assert all(len(d) == 64 for d in meta["files"].values())


def test_modified_weights_fail_checksum(tmp_path: Path, classifier_doc: dict) -> None:
    folder = GraphModel(classifier_doc).save_pretrained(tmp_path / "m")
    data = bytearray((folder / WEIGHTS_NAME).read_bytes())
    data[-1] ^= 0xFF
    (folder / WEIGHTS_NAME).write_bytes(bytes(data))
    with pytest.raises(IntegrityError, match=WEIGHTS_NAME):
        GraphModel.from_pretrained(folder)


def test_not_a_model_folder(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=META_NAME):
        GraphModel.from_pretrained(tmp_path)


def test_slots(classifier_doc: dict) -> None:
    slots = {(s.kind, s.name): s for s in GraphModel(classifier_doc).slots()}
    assert slots[("In", "x")].type == "features"
    assert slots[("Out", "cls:probs")].semantic == "cls.probs"
    assert "head.num_classes = 3" in slots[("Param", "classes")].type
    text = GraphModel(classifier_doc).describe()
    assert "cls:logits" in text and "classes" in text


def test_meta_must_cover_config_and_weights(tmp_path: Path, classifier_doc: dict) -> None:
    folder = GraphModel(classifier_doc).save_pretrained(tmp_path / "m")
    meta = json.loads((folder / META_NAME).read_text(encoding="utf-8"))
    del meta["files"][WEIGHTS_NAME]
    (folder / META_NAME).write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(IntegrityError, match="no checksum"):
        GraphModel.from_pretrained(folder)


def test_meta_file_names_stay_in_folder(tmp_path: Path, classifier_doc: dict) -> None:
    folder = GraphModel(classifier_doc).save_pretrained(tmp_path / "m")
    meta = json.loads((folder / META_NAME).read_text(encoding="utf-8"))
    meta["files"]["../outside.txt"] = "0" * 64
    (folder / META_NAME).write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(IntegrityError, match="invalid file path"):
        GraphModel.from_pretrained(folder)


@pytest.mark.parametrize("content", ["not json", "[]", '{"files": 3}'])
def test_broken_meta_file(tmp_path: Path, classifier_doc: dict, content: str) -> None:
    folder = GraphModel(classifier_doc).save_pretrained(tmp_path / "m")
    (folder / META_NAME).write_text(content, encoding="utf-8")
    with pytest.raises(IntegrityError):
        GraphModel.from_pretrained(folder)


def test_saved_config_records_versions(tmp_path: Path, classifier_doc: dict) -> None:
    classifier_doc["nodes"]["head"]["type"] = "cls.LinearHead"  # no version
    with pytest.warns(UserWarning, match="no version"):
        folder = GraphModel(classifier_doc).save_pretrained(tmp_path / "m")
    config = json.loads((folder / CONFIG_NAME).read_text(encoding="utf-8"))
    assert config["nodes"]["head"]["type"] == "cls.LinearHead@1"
    assert config["nodes"]["proj"]["type"] == "torch.nn.Linear"


def test_recorded_node_types_must_match(tmp_path: Path, classifier_doc: dict) -> None:
    folder = GraphModel(classifier_doc).save_pretrained(tmp_path / "m")
    meta = json.loads((folder / META_NAME).read_text(encoding="utf-8"))
    meta["nodes"] = ["cls.LinearHead@2"]
    (folder / META_NAME).write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(IntegrityError, match="do not match"):
        GraphModel.from_pretrained(folder)
