"""`array.Prepare@1` (#932): missing cells and the scale of numeric arrays."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from tysirai.core.graph import GraphError
from tysirai.core.model import GraphModel
from tysirai.core.schema.graph import load_document
from tysirai.nodes.arrays import Prepare, unhandled_missing

ARGS: dict[str, Any] = {"missing": 0, "mean": [4.0], "std": [2.0], "clip": [1.0, 10.0]}


def test_the_order_of_the_steps() -> None:
    x = torch.tensor([[[0.0, 0.5, 6.0, 20.0]]])
    found = Prepare(**ARGS)(values=x)
    assert found["values"].tolist() == [[[0.0, -1.5, 1.0, 3.0]]]  # filled, clipped, 1, clipped
    assert found["mask"].tolist() == [[[True, False, False, False]]]
    # a number to fill is in the unit of the card: scaled, not clipped
    assert Prepare(**ARGS, fill=12)(values=x)["values"][0, 0, 0] == 4.0
    both = Prepare(**ARGS, mask=True)(values=x)["values"]
    assert both.shape == (1, 2, 4) and both[0, 1].tolist() == [1, 0, 0, 0]
    assert torch.equal(Prepare()(values=x)["values"], x)
    assert Prepare(missing=0, fill=7)(values=x)["values"][0, 0].tolist() == [7.0, 0.5, 6.0, 20.0]


@pytest.mark.parametrize("missing", ["nan", 65.535, -9999.9])
@pytest.mark.parametrize("shape", [(2, 2, 5, 6), (2, 2, 7), (2, 2)])
def test_a_missing_cell_changes_no_other(missing: Any, shape: tuple[int, ...]) -> None:
    draw = torch.Generator().manual_seed(0)
    x = torch.rand(shape, generator=draw)
    gone = torch.rand(shape, generator=draw) < 0.3
    held = torch.where(gone, float(missing), x)
    node = Prepare(missing=missing, mean=[0.4, 0.6], std=[0.2, 0.3])
    found = node(values=held)
    assert torch.equal(found["mask"], gone)
    assert torch.equal(found["values"][~gone], node(values=x)["values"][~gone])
    assert (found["values"][gone] == 0).all()
    empty = node(values=torch.full(shape, float(missing)))
    assert (empty["values"] == 0).all() and empty["mask"].all()


def test_a_list_of_arrays_of_different_sizes() -> None:
    node = Prepare(missing="nan", mean=[1.0], std=[2.0], mask=True)
    arrays = [torch.full((1, 2, 3), 5.0), torch.full((1, 4, 1), torch.nan)]
    found = node(values=arrays)
    assert [tuple(v.shape) for v in found["values"]] == [(2, 2, 3), (2, 4, 1)]
    assert [tuple(v.shape) for v in found["mask"]] == [(1, 2, 3), (1, 4, 1)]
    for one, value in zip(arrays, found["values"], strict=True):
        assert torch.equal(node(values=one[None])["values"][0], value)
    equal = node(values=[arrays[0], arrays[0]])  # what an evaluation gives to the first node
    assert equal["values"].shape == (2, 2, 2, 3) and equal["mask"].shape == (2, 1, 2, 3)


@pytest.mark.parametrize(
    ("args", "words"),
    [
        ({"missing": 0}, "needs the mean"),
        ({"missing": "none"}, "a number or 'nan'"),
        ({"missing": 0, "fill": "zero"}, "a number or 'mean'"),
        ({"mean": [1.0]}, "one value per channel in both"),
        ({"mean": [1.0], "std": [1.0, 2.0]}, "one value per channel in both"),
        ({"mean": [1.0], "std": [0.0]}, "std above 0"),
        ({"clip": [3, 1]}, "clip"),
        ({"missing": float("nan"), "fill": 0}, "finite"),
    ],
)
def test_wrong_settings(args: dict[str, Any], words: str) -> None:
    with pytest.raises(ValueError, match=words):
        Prepare(**args)


def graph(prepare: dict[str, Any], features: int = 12) -> dict[str, Any]:
    return {
        "schema": "graph/1", "inputs": {"x": "tensor"}, "outputs": {"cls:logits": "head:logits"},
        "nodes": {
            "prepare": {"type": "array.Prepare@1", "args": prepare, "inputs": {"values": "x"}},
            "flat": {"type": "torch.nn.Flatten", "inputs": {"x": "prepare:values"}},
            "head": {"type": "cls.LinearHead@1", "inputs": {"features": "flat:out"},
                     "args": {"in_features": features, "num_classes": 2}},
        },
    }  # fmt: skip


def test_the_channels_are_checked() -> None:
    with pytest.raises(ValueError, match="2 channels, mean and std have 1"):
        Prepare(**ARGS)(values=torch.ones(1, 2, 3))
    two = graph(ARGS)
    two["nodes"]["again"] = {
        "type": "array.Prepare@1", "args": {"mean": [0.0] * 3, "std": [1.0] * 3},
        "inputs": {"values": "prepare:values"},
    }  # fmt: skip
    with pytest.raises(GraphError, match="dimension 1 is 1 but 3 is required"):
        GraphModel(two)


def test_a_warning_when_no_node_handles_the_missing_value() -> None:
    document = load_document(graph({**ARGS, "missing": 0.1}))
    assert unhandled_missing(document, 0.1, "depth") is None
    assert unhandled_missing(document, None, "depth") is None
    assert "nodes.prepare has missing: 0.1" in (unhandled_missing(document, 0, "depth") or "")
    plain = graph(ARGS)
    del plain["nodes"]["prepare"]
    plain["nodes"]["flat"]["inputs"] = {"x": "x"}
    said = unhandled_missing(load_document(plain), "nan", "depth")
    assert said is not None and "the graph has no array.Prepare node" in said


def test_onnx_gives_the_same_values(tmp_path: Any) -> None:
    pytest.importorskip("onnxscript")
    ort = pytest.importorskip("onnxruntime")
    draw = torch.Generator().manual_seed(0)
    x = torch.rand(3, 1, 3, 2, generator=draw) * 12
    x[0, 0, 0, 0] = torch.nan
    node = Prepare(**{**ARGS, "missing": "nan"}, mask=True)

    class Net(torch.nn.Module):
        def forward(self, values: torch.Tensor) -> Any:
            found = node(values=values)
            return found["values"], found["mask"]

    path = tmp_path / "prepare.onnx"
    torch.onnx.export(Net(), (x,), str(path), dynamo=True, input_names=["values"])
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    values, mask = session.run(None, {"values": x.numpy()})
    found = node(values=x)
    assert torch.allclose(torch.from_numpy(values), found["values"], atol=1e-6)
    assert torch.equal(torch.from_numpy(mask), found["mask"])
