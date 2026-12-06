"""Shared test fixtures."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

CLASSIFIER: dict[str, Any] = {
    "schema": "graph/1",
    "task": "cls/toy",
    "inputs": {"x": "features"},
    "nodes": {
        "proj": {
            "type": "torch.nn.Linear",
            "args": {"in_features": 16, "out_features": 8},
            "inputs": {"x": "x"},
        },
        "act": {"type": "torch.nn.ReLU", "inputs": {"x": "proj:out"}},
        "head": {
            "type": "cls.LinearHead@1",
            "args": {"in_features": 8, "num_classes": 3},
            "inputs": {"features": "act:out"},
        },
    },
    "outputs": {"cls:logits": "head:logits", "cls:probs": "head:probs"},
    "params": {"classes": "head.num_classes"},
}


@pytest.fixture
def classifier_doc() -> dict[str, Any]:
    """A small valid classifier graph: Linear, ReLU, LinearHead."""
    return copy.deepcopy(CLASSIFIER)


CATALOG = Path(__file__).resolve().parents[1] / "catalog"


def pytest_configure(config: pytest.Config) -> None:
    if not (CATALOG / "catalog.yaml").is_file():
        pytest.exit("catalog/ is empty: run 'git submodule update --init' (tysirai/catalog)", 4)


@pytest.fixture(autouse=True)
def core_catalog_folder(monkeypatch: pytest.MonkeyPatch) -> Path:
    """The core catalog of the tests: the `catalog` submodule (tysirai/catalog at a pinned
    commit), never the hosts."""
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + CATALOG.as_posix())
    return CATALOG
