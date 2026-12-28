"""Numeric arrays (#879): the card field, the reader, and an evaluation on `.npy` and parquet."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from tysirai.catalog.cards import ArraySpec, CardError, DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, Text
from tysirai.data.arrays import ArrayError, read_array
from tysirai.data.loaders import register_labels
from tysirai.eval.evaluator import EvaluationError, evaluate
from tysirai.eval.protocol import Protocol
from tysirai.hosts.integrity import sha256_file
from tysirai.runs.store import RunStore

DEPTH = {"shape": [2, None, None], "stored": "uint16", "scale": 0.001, "unit": "m", "missing": 0}
SEEN: list[torch.Tensor] = []


@register_node("arraytest.Reader@1")
class Reader(Node):
    """Names the depth of the first cell; keeps the batches it reads."""

    inputs = {"x": Tensor("B", 2, "H", "W", dtype="float32")}  # noqa: RUF012
    outputs: dict[str, Port] = {"labels": Text("B", semantic="text")}  # noqa: RUF012

    def forward(self, **inputs: Any) -> dict[str, Any]:
        SEEN.append(inputs["x"].clone())
        return {"labels": [f"{float(x[0, 0, 0]):.3f}" for x in inputs["x"]]}


register_labels("arraytest.name", lambda root, rels: {r: {"text": Path(r).stem} for r in rels})


def test_scale_and_missing(tmp_path: Path) -> None:
    raw = np.array([[[1500, 0]], [[65535, 2]]], dtype=np.uint16)
    np.save(tmp_path / "a.npy", raw)
    spec = ArraySpec(**DEPTH)
    x = read_array(str(tmp_path / "a.npy"), spec)
    assert x.dtype == torch.float32 and x.shape == (2, 1, 2)
    assert x.tolist() == [[[1.5, 0.0]], [[np.float32(65.535), np.float32(0.002)]]]
    assert torch.equal(x, read_array(raw.tolist(), spec))  # a parquet cell gives the same
    kept = ArraySpec(shape=[2], stored="float32", scale=2.0, missing=-9999.9)
    assert read_array([1.0, -9999.9], kept).tolist() == [2.0, np.float32(-9999.9)]
    nan = read_array([1.0, float("nan")], ArraySpec(shape=[2], stored="float32", missing="nan"))
    assert nan[0] == 1.0 and nan[1].isnan()


@pytest.mark.parametrize(
    ("value", "spec", "match"),
    [
        ([[1.0, 2.0]], {"shape": [2], "stored": "float32"}, "shape"),
        ([1.0, float("nan")], {"shape": [2], "stored": "float32"}, "not finite"),
        ([1, 70000], {"shape": [2], "stored": "uint16"}, "cannot hold"),
        ([1, None], {"shape": [2], "stored": "uint16"}, "not a numeric array"),
        ([[1], [1, 2]], {"shape": [2, None], "stored": "uint8"}, "not a numeric array"),
    ],
)
def test_wrong_values_are_refused(value: Any, spec: dict[str, Any], match: str) -> None:
    with pytest.raises(ArrayError, match=match):
        read_array(value, ArraySpec(**spec), "s1")


def test_wrong_files_are_refused(tmp_path: Path) -> None:
    spec = ArraySpec(shape=[2], stored="uint16")
    np.save(tmp_path / "f.npy", np.zeros(2, dtype=np.float32))
    with pytest.raises(ArrayError, match="stored as float32"):
        read_array(str(tmp_path / "f.npy"), spec)
    np.save(tmp_path / "o.npy", np.array([{}, {}], dtype=object), allow_pickle=True)
    with pytest.raises(ArrayError, match="not a readable"):  # a pickle is never run
        read_array(str(tmp_path / "o.npy"), spec)


def make(tmp_path: Path, fmt: str, **samples: Any) -> tuple[DatasetCard, Path]:
    root = tmp_path / fmt
    root.mkdir()
    arrays = {t: np.full((2, 3, 4), int(float(t) * 1000), np.uint16) for t in ("1.500", "0.250")}
    if fmt == "parquet":
        datasets = pytest.importorskip("datasets")
        rows = {"depth": [a.tolist() for a in arrays.values()], "text": list(arrays)}
        datasets.Dataset.from_dict(rows).to_parquet(str(root / "a.parquet"))
        names, columns = ["a.parquet"], {"depth": "depth", "text": "text"}
    else:
        for name, a in arrays.items():
            np.save(root / f"{name}.npy", a)
        names, columns = [f"{t}.npy" for t in arrays], {"depth": "path", "text": "text"}
    media = {"id": "{split}/{row}", "media": {"depth": "array"}, "arrays": {"depth": DEPTH}}
    variant = {
        "format": fmt, "columns": columns, "splits": {"test": names},
        "files": {n: sha256_file(root / n) for n in names},
        **({"labels": "arraytest.name"} if fmt == "image-folder" else {}),
    }  # fmt: skip
    card = {
        "name": "lab/Depth", "version": "v1", "title": "Depth", "tasks": ["str/recognition"],
        "license": {"name": "unknown", "redistribution": "unstated", "commercial": "unstated",
                    "checked": "2026-12-28"},
        "acquire": {"access": "open", "source": "https://example.org"},
        "governance": {"access": "public", "allowed_uses": ["research"]},
        "samples": {**media, **samples},
        "layers": {"text": {"type": "text.labels", "scheme": "word"}},
        "splits": {"test": {"size": 2}}, "variants": {"v": variant},
    }  # fmt: skip
    return DatasetCard.parse(card), root


@pytest.mark.parametrize("fmt", ["image-folder", "parquet"])
def test_evaluate_reads_arrays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str) -> None:
    pytest.importorskip("rapidfuzz")
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    card, root = make(tmp_path, fmt)
    card.save(tmp_path / "catalog" / "Depth")
    registry = Registry()
    registry.update(scan([root], [card], registry), [root])
    registry.save()
    model = GraphModel(
        {
            "schema": "graph/1", "task": "str/recognition", "inputs": {"x": "tensor"},
            "nodes": {"reader": {"type": "arraytest.Reader@1", "inputs": {"x": "x"}}},
            "outputs": {"text:labels": "reader:labels"},
        }
    )  # fmt: skip
    protocol = Protocol.parse(
        {
            "name": "toy/depth", "version": "v1", "title": "Toy", "task": "str/recognition",
            "inputs": {"x": "depth"}, "target": "text", "prediction": "text:labels",
            "preprocessing": "none", "metrics": ["word_accuracy"], "primary": "word_accuracy",
            "normalization": {"keep": None}, "groups": {"all": {"title": "All"}},
            "datasets": [
                {"name": "D", "dataset": "lab/Depth@v1", "split": "test", "group": "all"}
            ],
        }
    )  # fmt: skip
    SEEN.clear()
    store = RunStore(tmp_path / "runs")
    options = {"device": "cpu", "catalogs": [tmp_path / "catalog"], "store": store}
    result = evaluate(model, protocol, **options)
    assert result.metrics["datasets"]["D"]["word_accuracy"] == 1.0
    assert SEEN[0].dtype == torch.float32 and SEEN[0].shape == (2, 2, 3, 4)
    if fmt == "image-folder":  # a card that states another type than the files have
        wrong = {"depth": {**DEPTH, "stored": "int32"}}
        other = card.model_dump(mode="json")
        other["samples"]["arrays"] = wrong
        DatasetCard.parse(other).save(tmp_path / "catalog" / "Depth")
        with pytest.raises(EvaluationError, match="stored as uint16, the card says int32"):
            evaluate(model, protocol, **options)


def test_the_card_checks_its_arrays(tmp_path: Path) -> None:
    card, _ = make(tmp_path, "image-folder")
    again = DatasetCard.load(card.save(tmp_path / "saved")).samples.arrays["depth"]
    assert again == ArraySpec(**DEPTH)
    data = card.model_dump(mode="json")
    for arrays, match in (
        ({}, "no entry for 'depth'"),
        ({"depth": DEPTH, "other": DEPTH}, "arrays.other"),
        ({"depth": {**DEPTH, "missing": "nan"}}, "cannot hold nan"),
        ({"depth": {**DEPTH, "missing": -1}}, "cannot hold -1"),
        ({"depth": {**DEPTH, "scale": 0}}, "scale"),
    ):
        data["samples"]["arrays"] = arrays
        with pytest.raises(CardError, match=match):
            DatasetCard.parse(data)


def test_cards_without_arrays_do_not_name_the_field() -> None:
    """The hash of a card is in the id of every run."""
    from tysirai.catalog.cards import Samples

    assert "arrays" not in Samples(id="{row}", media={"image": "image"}).model_dump(mode="json")
