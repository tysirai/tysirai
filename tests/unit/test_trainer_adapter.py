"""LoRA adapters through peft: only the adapter weights are trained (#656)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch

pytest.importorskip("accelerate")
pytest.importorskip("peft")
datasets = pytest.importorskip("datasets")
PIL = pytest.importorskip("PIL.Image")

from safetensors.torch import load_file  # noqa: E402

from tysirai.core.model import GraphModel  # noqa: E402
from tysirai.core.node import Node  # noqa: E402
from tysirai.core.registry import register_node  # noqa: E402
from tysirai.core.types import Port, Tensor  # noqa: E402
from tysirai.train import checkpoint, trainer  # noqa: E402
from tysirai.train.recipe import Recipe  # noqa: E402
from tysirai.train.trainer import TrainingError, train  # noqa: E402


@register_node("adaptertest.Backbone@1")
class Backbone(Node):
    """Two layers on the pixels; the adapters go on them."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "D")}

    def __init__(self, pixels: int = 48, dim: int = 8) -> None:
        super().__init__()
        self.first = torch.nn.Linear(pixels, dim)
        self.second = torch.nn.Linear(dim, dim)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = inputs["images"].float().flatten(1) / 255
        return {"features": torch.tanh(self.second(torch.tanh(self.first(x))))}


@register_node("adaptertest.Head@1")
class Head(Node):
    """Two class scores from the features, trained in full."""

    inputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", 2, semantic="cls.logits")}

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(dim, 2)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"logits": self.linear(inputs["features"])}


GRAPH = {
    "schema": "graph/1",
    "inputs": {"images": "image"},
    "nodes": {
        "backbone": {"type": "adaptertest.Backbone@1", "inputs": {"images": "images"}},
        "head": {"type": "adaptertest.Head@1", "inputs": {"features": "backbone:features"}},
    },
    "outputs": {"cls:logits": "head:logits"},
}  # fmt: skip


def _rows(n: int = 16) -> Any:
    rng = np.random.default_rng(0)
    images = [PIL.fromarray(rng.integers(0, 255, (4, 4, 3), dtype=np.uint8)) for _ in range(n)]
    return datasets.Dataset.from_dict({"image": images, "label": [i % 2 for i in range(n)]})


def _images(rows: Any) -> torch.Tensor:
    return torch.stack([torch.from_numpy(np.array(r["image"])).permute(2, 0, 1) for r in rows])


def _recipe(tmp_path: Path, **changes: Any) -> Recipe:
    (tmp_path / "graph.json").write_text(json.dumps(GRAPH), encoding="utf-8")
    data = {
        "recipe": "recipe/1",
        "model": str(tmp_path / "graph.json"),
        "data": {"train": [{"dataset": "toy/Text@v1", "split": "train"}], "target": "label"},
        "loss": {"type": "cross_entropy", "logits": "head:logits"},
        "optimizer": {"name": "adam", "lr": 0.05},
        "steps": 12,
        "batch_size": 4,
        "checkpoint_every": 100,
        "adapter": {"nodes": ["backbone"], "target_modules": ["first", "second"], "r": 2},
    }
    return Recipe.model_validate({**data, **changes})


def _losses(out: Path) -> list[float]:
    lines = (out / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["loss"] for line in lines]


def test_an_adapted_node_computed_again_gives_the_same_model(tmp_path: Path) -> None:
    """#1098"""
    models = []
    for name, nodes in (("plain", []), ("again", ["backbone"])):
        recipe = _recipe(tmp_path, recompute=nodes)
        models.append(train(recipe, tmp_path / name, data=_rows(), device="cpu"))
    assert _losses(tmp_path / "again") == pytest.approx(_losses(tmp_path / "plain"), rel=1e-5)
    plain, again = (GraphModel.from_pretrained(folder).state_dict() for folder in models)
    for key, value in plain.items():
        torch.testing.assert_close(again[key], value)


def test_only_the_adapters_train_and_the_saved_model_gives_their_outputs(tmp_path: Path) -> None:
    recipe = _recipe(tmp_path)
    folder = train(recipe, tmp_path / "run", data=_rows(), device="cpu")
    (last,) = (tmp_path / "run" / "checkpoints").iterdir()
    saved = load_file(str(last / checkpoint.WEIGHTS))
    backbone = sorted(k for k in saved if ".backbone." in k)
    assert backbone and all(".lora_" in k for k in backbone)  # no weight of the base layers
    assert any(".head." in k for k in saved)  # a node without adapter trains in full
    # the model at the end of the training: the first weights, the adapters of the checkpoint
    torch.manual_seed(recipe.seed)
    start = GraphModel(GRAPH)
    plain = {k: v.clone() for k, v in start.state_dict().items()}
    trainer._adapt(start, recipe.adapter)  # type: ignore[arg-type]
    start.load_state_dict(saved, strict=False)
    model = GraphModel.from_pretrained(folder)
    weights = model.state_dict()
    assert sorted(weights) == sorted(plain)  # merged: a plain graph model
    for name, value in plain.items():  # LoRA changed the weights of the layers, not the biases
        changed = ".head." in name or (".backbone." in name and name.endswith(".weight"))
        assert (not torch.equal(weights[name], value)) == changed, name
    images = _images(_rows())
    with torch.no_grad():
        trained, read = start.eval()(images=images), model.eval()(images=images)
    assert torch.allclose(trained["cls:logits"], read["cls:logits"], atol=1e-5)


def test_a_stopped_run_with_adapters_resumes_exactly(tmp_path: Path) -> None:
    recipe = _recipe(tmp_path)
    whole = train(recipe, tmp_path / "whole", data=_rows(), device="cpu")
    train(recipe, tmp_path / "parts", data=_rows(), device="cpu", stop_after=5)
    parts = train(recipe, tmp_path / "parts", data=_rows(), device="cpu", resume=True)
    assert _losses(tmp_path / "parts") == _losses(tmp_path / "whole")
    a = GraphModel.from_pretrained(whole).state_dict()
    b = GraphModel.from_pretrained(parts).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_a_resume_refuses_changed_base_weights(tmp_path: Path) -> None:
    recipe, out = _recipe(tmp_path), tmp_path / "run"
    train(recipe, out, data=_rows(), device="cpu", stop_after=5)
    (out / "adapter-base.sha256").write_text("0" * 64 + "\n", encoding="utf-8")
    with pytest.raises(TrainingError, match="base weights"):
        train(recipe, out, data=_rows(), device="cpu", resume=True)


def test_train_names_layers_of_an_adapted_node_trained_in_full(tmp_path: Path) -> None:
    adapter = {"nodes": ["backbone"], "target_modules": ["first"], "train": ["second"]}
    train(_recipe(tmp_path, adapter=adapter), tmp_path / "run", data=_rows(), device="cpu")
    (last,) = (tmp_path / "run" / "checkpoints").iterdir()
    backbone = sorted(k for k in load_file(str(last / checkpoint.WEIGHTS)) if ".backbone." in k)
    assert [k for k in backbone if ".lora_" not in k] == [
        "executor.nodes.backbone.second.bias", "executor.nodes.backbone.second.weight"
    ]  # fmt: skip
    with pytest.raises(TrainingError, match="no layer 'fc'"):
        train(_recipe(tmp_path, adapter={**adapter, "train": ["fc"]}), tmp_path / "fc",
              data=_rows(), device="cpu")  # fmt: skip


def test_adapters_that_do_not_fit_are_refused(tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match=r"no node \['neck'\]"):
        train(_recipe(tmp_path, adapter={"nodes": ["neck"], "target_modules": ["first"]}),
              tmp_path / "a", data=_rows(), device="cpu")  # fmt: skip
    with pytest.raises(TrainingError, match="node backbone"):
        train(_recipe(tmp_path, adapter={"nodes": ["backbone"], "target_modules": ["qkv"]}),
              tmp_path / "b", data=_rows(), device="cpu")  # fmt: skip
    unused = {
        **GRAPH,
        "nodes": {
            **GRAPH["nodes"],
            "spare": {  # type: ignore[dict-item]
                "type": "adaptertest.Head@1",
                "inputs": {"features": "backbone:features"},
            },
        },
    }
    (tmp_path / "spare.json").write_text(json.dumps(unused), encoding="utf-8")
    with pytest.raises(TrainingError, match=r"no output reads the nodes \['spare'\]"):
        train(_recipe(tmp_path, model=str(tmp_path / "spare.json"),
                      adapter={"nodes": ["spare"], "target_modules": ["linear"]}),
              tmp_path / "c", data=_rows(), device="cpu")  # fmt: skip
    with pytest.raises(ValueError, match="both name"):
        _recipe(tmp_path, freeze=["backbone"])


def test_a_checkpoint_with_adapters_loads_as_the_saved_model(tmp_path: Path) -> None:
    import tysirai

    out = tmp_path / "run"
    folder = train(_recipe(tmp_path), out, data=_rows(), device="cpu")
    (last,) = (out / "checkpoints").iterdir()
    (tmp_path / "graph.json").unlink()  # the run folder has its own graph
    read = tysirai.load(f"file://{last}").state_dict()
    saved = GraphModel.from_pretrained(folder).state_dict()
    assert sorted(read) == sorted(saved) and all(torch.equal(read[k], saved[k]) for k in saved)
    (out / "adapter-base.sha256").write_text("0" * 64 + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="base weights"):
        tysirai.load(f"file://{last}")
