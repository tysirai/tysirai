"""Shared test fixtures."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml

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


@pytest.fixture(autouse=True)
def released_code(monkeypatch: pytest.MonkeyPatch) -> None:
    """The runs of the tests are made by code of no checkout: a test run from a changed working
    copy would otherwise be refused by the board build (#469)."""
    monkeypatch.setattr("tysirai.eval.evaluator.code", lambda: {"commit": None, "dirty": None})


def _write_benchmark(root: Path, ids: list[str], **extra: Any) -> Path:
    """`toy/split@v1` of `lab/Toy-STR@v1`: `train` is a file of `ids`, `test` the split `b`."""
    folder = root / "benchmarks" / "toy"
    (folder / "splits").mkdir(parents=True, exist_ok=True)
    data = "".join(f"{i}\n" for i in ids).encode()
    (folder / "splits" / "train.txt").write_bytes(data)
    doc = {
        "benchmark": "benchmark/1",
        "name": "toy/split",
        "version": "v1",
        "title": "Toy split",
        "dataset": "lab/Toy-STR@v1",
        "defined_by": "[CITATION NEEDED]",
        "kind": "file",
        "folds": [
            {
                "parts": {
                    "train": {
                        "file": "splits/train.txt",
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "size": len(ids),
                    },
                    "test": {"official": "b", "size": 3},
                }
            }
        ],
        **extra,
    }
    path = folder / "split-v1.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return path


@pytest.fixture
def write_benchmark() -> Any:
    """Writes `toy/split@v1` of `lab/Toy-STR@v1` (see `_write_benchmark`)."""
    return _write_benchmark
