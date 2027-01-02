"""Activations computed again in the backward pass (#1098): the run is the same, in less memory."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch

pytest.importorskip("accelerate")
datasets = pytest.importorskip("datasets")
PIL = pytest.importorskip("PIL.Image")

from tysirai.core.model import GraphModel  # noqa: E402
from tysirai.core.node import Node  # noqa: E402
from tysirai.core.registry import register_node  # noqa: E402
from tysirai.core.types import Port, Tensor  # noqa: E402
from tysirai.train.recipe import Recipe  # noqa: E402
from tysirai.train.trainer import TrainingError, train  # noqa: E402


class _Refuses(torch.nn.Module):
    """A model with the switch of timm that does not support it."""

    def __init__(self) -> None:
        super().__init__()
        self.norm = torch.nn.LayerNorm(8)

    def set_grad_checkpointing(self, enable: bool = True) -> None:
        assert not enable, "gradient checkpointing not supported"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)


def _net(kind: str) -> torch.nn.Module:
    if kind == "timm":
        timm = pytest.importorskip("timm")
        return timm.create_model("resnet10t", num_classes=8, drop_rate=0.1)
    if kind == "transformers":
        transformers = pytest.importorskip("transformers")
        config = transformers.ViTConfig(
            hidden_size=8, num_hidden_layers=2, num_attention_heads=2, intermediate_size=16,
            image_size=32, patch_size=16, num_labels=8, hidden_dropout_prob=0.1,
        )  # fmt: skip
        return transformers.ViTForImageClassification(config)
    layers = [torch.nn.Conv2d(3, 8, 3), torch.nn.BatchNorm2d(8), torch.nn.AdaptiveAvgPool2d(1)]
    last = _Refuses() if kind == "refuses" else torch.nn.Tanh()
    return torch.nn.Sequential(*layers, torch.nn.Flatten(), torch.nn.Dropout(0.1), last)


@register_node("recomputetest.Backbone@1")
class Backbone(Node):
    """Eight features of an image."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "D")}

    def __init__(self, kind: str) -> None:
        super().__init__()
        self.net = _net(kind)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        made = self.net(inputs["images"].float() / 255)
        return {"features": getattr(made, "logits", made)}


@register_node("recomputetest.Head@1")
class Head(Node):
    """Two class scores from the features."""

    inputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", 2, semantic="cls.logits")}

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(8, 2)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"logits": self.linear(inputs["features"])}


def _rows() -> Any:
    rng = np.random.default_rng(0)
    images = [PIL.fromarray(rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)) for _ in range(16)]
    return datasets.Dataset.from_dict({"image": images, "label": [i % 2 for i in range(16)]})


def _recipe(folder: Path, kind: str = "own", **changes: Any) -> Recipe:
    head = {"type": "recomputetest.Head@1", "inputs": {"features": "backbone:features"}}
    graph = {
        "schema": "graph/1",
        "inputs": {"images": "image"},
        "nodes": {
            "backbone": {
                "type": "recomputetest.Backbone@1",
                "args": {"kind": kind},
                "inputs": {"images": "images"},
            },
            "head": head,
            "spare": head,
        },
        "outputs": {"logits": "head:logits"},
    }
    (folder / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    data = {
        "recipe": "recipe/1",
        "model": str(folder / "graph.json"),
        "data": {"train": [{"dataset": "toy/Noise@v1", "split": "train"}], "target": "label"},
        "loss": {"type": "cross_entropy", "logits": "head:logits"},
        "optimizer": {"name": "sgd", "lr": 0.05, "momentum": 0.9},
        "steps": 6,
        "batch_size": 8,
        "device_batch_size": 4,
        "checkpoint_every": 100,
    }
    return Recipe.model_validate({**data, **changes})


def _same(a: Path, b: Path) -> None:
    """The same losses and the same saved model, with the statistics of the batch norms."""
    logs = [(out / "log.jsonl").read_text(encoding="utf-8").splitlines() for out in (a, b)]
    first, second = ([json.loads(line)["loss"] for line in log] for log in logs)
    assert len(first) == 6 and np.allclose(first, second, rtol=1e-5)
    one, two = (GraphModel.from_pretrained(out / "model").state_dict() for out in (a, b))
    assert list(one) == list(two)
    for key, value in one.items():
        torch.testing.assert_close(two[key], value, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("kind", ["own", "refuses", "timm", "transformers"])
def test_a_run_is_the_same_and_goes_on_without_it(tmp_path: Path, kind: str) -> None:
    norms: list[int] = []

    def count(module: torch.nn.Module, inputs: Any) -> None:
        if isinstance(module, torch.nn.BatchNorm2d | torch.nn.LayerNorm) and module.training:
            norms.append(1)

    given = {"data": _rows(), "device": "cpu"}
    ema = {"ema": {"decay": 0.9}}  # a copy of the model, which must use its own weights
    plain, again = (
        _recipe(tmp_path, kind, **ema),
        _recipe(tmp_path, kind, recompute=["backbone"], **ema),
    )
    hook = torch.nn.modules.module.register_module_forward_pre_hook(count)
    try:
        train(plain, tmp_path / "plain", **given)
        once = len(norms)
        train(again, tmp_path / "again", **given)
    finally:
        hook.remove()
    assert len(norms) - once > 1.3 * once  # blocks were run again in the backward pass
    _same(tmp_path / "plain", tmp_path / "again")
    record = json.loads((tmp_path / "again" / "train.json").read_text(encoding="utf-8"))
    assert record["recompute"] == ["backbone"]
    train(again, tmp_path / "part", stop_after=3, **given)
    train(plain, tmp_path / "part", resume=True, **given)
    _same(tmp_path / "plain", tmp_path / "part")


def test_what_cannot_be_recomputed_is_refused(tmp_path: Path) -> None:
    for names, why in (
        (["none"], r"recompute: the graph has no node \['none'\]"),
        (["spare"], r"recompute: no output reads the nodes \['spare'\]"),
    ):
        recipe = _recipe(tmp_path, recompute=names)
        with pytest.raises(TrainingError, match=why):
            train(recipe, tmp_path / names[0], data=_rows(), device="cpu")
    with pytest.raises(ValueError, match=r"recompute and freeze both name \['backbone'\]"):
        _recipe(tmp_path, recompute=["backbone"], freeze=["backbone"])


def _worker(rank: int, store: str, folder: str, changes: dict[str, Any]) -> None:
    import os

    import torch.distributed as dist

    ranks = {"RANK": rank, "LOCAL_RANK": rank, "WORLD_SIZE": 2, "LOCAL_WORLD_SIZE": 2}
    os.environ.update({k: str(v) for k, v in ranks.items()})
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29500")
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        train(_recipe(Path(folder).parent, **changes), Path(folder), data=_rows(), device="cpu")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform == "darwin", reason="gloo over a file store: Linux and Windows")
def test_two_processes_give_the_run_without_it(tmp_path: Path) -> None:
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is not available")
    for name, nodes in (("plain", []), ("again", ["backbone", "head"])):
        store = "file:///" + (tmp_path / f"store-{name}").as_posix().lstrip("/")
        mp.spawn(_worker, args=(store, str(tmp_path / name), {"recompute": nodes}), nprocs=2)
    _same(tmp_path / "plain", tmp_path / "again")
