"""Shared test fixtures."""

from __future__ import annotations

import copy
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
