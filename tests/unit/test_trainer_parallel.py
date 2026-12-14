"""Data-parallel training (#209): the global batch of a step is split over the processes and
over accumulated batches, and the run gives the same steps as one process with one batch."""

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


@register_node("trainpar.Classes@1")
class Classes(Node):
    """Two classes from the mean colour of an image; no dropout, so the processes draw no
    random numbers."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", 2, semantic="features")}

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(3, 2)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"logits": self.linear(inputs["images"].float().mean(dim=(2, 3)) / 255)}


def _rows() -> Any:
    tones = np.random.default_rng(0).integers(0, 256, size=(16, 3))
    images = [PIL.fromarray(np.full((4, 4, 3), t, np.uint8)) for t in tones]
    labels = [int(t.mean() > 128) for t in tones]
    return datasets.Dataset.from_dict({"image": images, "label": labels})


def _recipe(folder: Path, **changes: Any) -> Recipe:
    graph = {
        "schema": "graph/1",
        "inputs": {"images": "image"},
        "nodes": {"cls": {"type": "trainpar.Classes@1", "inputs": {"images": "images"}}},
        "outputs": {"logits": "cls:logits"},
    }
    (folder / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    data = {
        "recipe": "recipe/1",
        "model": str(folder / "graph.json"),
        "data": {"train": [{"dataset": "toy/Tones@v1", "split": "train"}], "target": "label"},
        "loss": {"type": "cross_entropy", "logits": "cls:logits"},
        "optimizer": {"name": "adam", "lr": 0.05},
        "schedule": {"name": "linear", "warmup_steps": 2},  # each step moves the rate
        "steps": 12,
        "batch_size": 4,
        "checkpoint_every": 6,
    }
    return Recipe.model_validate({**data, **changes})


def _rates(out: Path) -> list[float]:
    lines = (out / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["lr"] for line in lines]


def _losses(out: Path) -> list[float]:
    lines = (out / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["loss"] for line in lines]


def _weights(folder: Path) -> dict[str, torch.Tensor]:
    return dict(GraphModel.from_pretrained(folder).state_dict())


def _same_run(a: Path, b: Path) -> None:
    assert len(_losses(a)) == len(_losses(b)) == 12  # each step logged once
    assert np.allclose(_losses(a), _losses(b), rtol=1e-5, atol=1e-6)
    assert _rates(a) == _rates(b)
    wa, wb = _weights(a / "model"), _weights(b / "model")
    assert all(torch.allclose(wa[k], wb[k], rtol=1e-5, atol=1e-6) for k in wa)


def test_accumulated_batches_give_the_steps_of_one_batch(tmp_path: Path) -> None:
    train(_recipe(tmp_path), tmp_path / "one", data=_rows(), device="cpu")
    recipe = _recipe(tmp_path, device_batch_size=2)
    train(recipe, tmp_path / "two", data=_rows(), device="cpu")
    _same_run(tmp_path / "one", tmp_path / "two")


def test_a_batch_that_does_not_split_is_refused(tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match="not a multiple"):
        train(_recipe(tmp_path, device_batch_size=3), tmp_path / "run", data=_rows(), device="cpu")


def _worker(rank: int, world: int, store: str, folder: str, changes: dict[str, Any]) -> None:
    import os

    import torch.distributed as dist

    # what `accelerate launch` sets; the port is not opened, the group uses the file store
    ranks = {"RANK": rank, "LOCAL_RANK": rank, "WORLD_SIZE": world, "LOCAL_WORLD_SIZE": world}
    os.environ.update({k: str(v) for k, v in ranks.items()})
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29500")
    # a file store: torchrun needs libuv, which some Windows builds of torch lack
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=world)
    try:
        out = Path(folder)
        train(_recipe(out.parent, **changes), out, data=_rows(), device="cpu")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform == "darwin", reason="gloo over a file store: Linux and Windows")
@pytest.mark.parametrize("changes", [{}, {"device_batch_size": 1}])
def test_two_processes_give_the_steps_of_one(tmp_path: Path, changes: dict[str, Any]) -> None:
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is not available")
    train(_recipe(tmp_path), tmp_path / "one", data=_rows(), device="cpu")
    store = "file:///" + (tmp_path / "store").as_posix().lstrip("/")
    mp.spawn(_worker, args=(2, store, str(tmp_path / "two"), changes), nprocs=2)
    _same_run(tmp_path / "one", tmp_path / "two")
    names = sorted(p.name for p in (tmp_path / "two" / "checkpoints").iterdir())
    assert names == ["step-000000006", "step-000000012"]
