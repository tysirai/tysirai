"""Hashed text files of a model folder are written with LF line ends on every platform."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from tysirai.core.model import GraphModel
from tysirai.models.cards import CARD_NAME, make_card
from tysirai.models.fidelity import EXPECTED_JSON, make_fidelity_set


def test_model_files_have_lf_line_ends(tmp_path: Path, classifier_doc: dict) -> None:
    model = GraphModel(classifier_doc)
    folder = model.save_pretrained(tmp_path / "toy")
    licenses = {"code": "MIT", "weights": "MIT", "training_data": "unknown"}
    make_card(folder, name="tysirai/toy", version="v1", licenses=licenses).save(folder)
    texts = [folder / "config.json", folder / "tysirai.json", folder / CARD_NAME]
    for path in texts:
        data = path.read_bytes()
        assert b"\n" in data and b"\r\n" not in data, path.name


def test_fidelity_json_has_lf_line_ends(tmp_path: Path) -> None:
    doc = {
        "schema": "graph/1",
        "inputs": {"logits": "tensor"},
        "nodes": {
            "tokenizer": {
                "type": "str.CTCTokenizer@1",
                "args": {"characters": ["a", "b"], "max_length": 25},
                "inputs": {"logits": "logits"},
            }
        },
        "outputs": {"text:labels": "tokenizer:labels"},
    }
    pytest.importorskip("torchvision")
    model = GraphModel(doc)
    folder = make_fidelity_set(model, {"logits": torch.randn(4, 5, 3)}, tmp_path / "set")
    data = (folder / EXPECTED_JSON).read_bytes()
    assert b"\n" in data and b"\r\n" not in data
