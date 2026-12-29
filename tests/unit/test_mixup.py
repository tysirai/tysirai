"""`augment.mixup` and `augment.cutmix` (#822): the mixed images and their targets."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.train import trainer
from tysirai.train.recipe import Recipe
from tysirai.train.trainer import TrainingError, train

datasets = pytest.importorskip("datasets")
pytest.importorskip("accelerate")

BOTH = {"mixup": 0.4, "cutmix": 1.0}


@register_node("mixtest.Linear@1")
class Linear(Node):
    inputs = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}  # noqa: RUF012
    outputs: dict[str, Port] = {"logits": Tensor("B", 3, semantic="cls.logits")}  # noqa: RUF012
    seen: list[torch.Tensor] = []  # noqa: RUF012

    def __init__(self) -> None:
        super().__init__()
        self.head = torch.nn.Linear(3 * 8 * 8, 3)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        logits = self.head(inputs["images"].flatten(1).float() / 255)
        self.seen.append(logits.detach())
        return {"logits": logits}


def rows(n: int = 12) -> Any:
    draw = np.random.default_rng(0)
    images = [Image.fromarray(draw.integers(0, 256, (8, 8, 3), np.uint8)) for _ in range(n)]
    return datasets.Dataset.from_dict({"image": images, "label": [i % 3 for i in range(n)]})


def recipe(folder: Path, augment: dict[str, Any], **changes: Any) -> Recipe:
    graph = {
        "schema": "graph/1", "task": "image-classification", "inputs": {"images": "image"},
        "nodes": {"net": {"type": "mixtest.Linear@1", "inputs": {"images": "images"}}},
        "outputs": {"cls:logits": "net:logits"},
    }  # fmt: skip
    folder.mkdir(exist_ok=True)
    (folder / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    return Recipe.model_validate(
        {
            "recipe": "recipe/1", "model": str(folder / "graph.json"),
            "data": {"train": [{"dataset": "toy/Images@v1", "split": "train"}], "target": "label",
                     "augment": augment},
            "loss": {"type": "cross_entropy", "logits": "net:logits"},
            "optimizer": {"name": "adam", "lr": 0.01}, "steps": 6, "batch_size": 4,
            "device_batch_size": 2, "checkpoint_every": 100, **changes,
        }
    )  # fmt: skip


def losses(out: Path) -> list[float]:
    lines = (out / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["loss"] for line in lines]


def weights(out: Path) -> dict[str, torch.Tensor]:
    return GraphModel.from_pretrained(out / "model").state_dict()


@pytest.mark.parametrize("name", ["mixup", "cutmix"])
@pytest.mark.parametrize("shape", [(3, 16, 16), (5, 3, 16, 16)])  # images and clips
def test_the_weights_are_the_parts_of_the_rows(
    tmp_path: Path, name: str, shape: tuple[int, ...]
) -> None:
    made = recipe(tmp_path, {name: 1.0})
    values = torch.tensor([0, 80, 160, 240], dtype=torch.uint8)
    images = values.view(4, *[1] * len(shape)).expand(4, *shape).contiguous()
    state, before = torch.get_rng_state(), images.clone()
    seen = []
    for step in range(8):
        mixed, parts = trainer._mix(images, made, step, 0)
        assert mixed.dtype == torch.uint8 and mixed.shape == images.shape
        torch.testing.assert_close(parts.sum(1), torch.ones(4))
        # each image has one value, so the mean of a mixed one gives the parts back
        found = mixed.float().flatten(1).mean(1)
        torch.testing.assert_close(found, parts @ values.float(), atol=0.51, rtol=0)
        if len(shape) == 4:
            assert (mixed == mixed[:, :1]).all()  # every frame alike
        seen.append(parts[0, 0].item())
    assert len(set(seen)) > 4
    assert torch.equal(torch.get_rng_state(), state) and torch.equal(images, before)
    assert torch.equal(trainer._mix(images, made, 7, 0)[0], mixed)
    assert not torch.equal(trainer._mix(images, made, 7, 2)[0], mixed)


def test_the_loss_is_that_of_the_mixed_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made, real, calls = recipe(tmp_path, BOTH), trainer._mix, []

    def mix(images: Any, *args: Any) -> Any:
        out = real(images, *args)
        calls.append((args[1:], images, *out))
        return out

    monkeypatch.setattr(trainer, "_mix", mix)
    Linear.seen.clear()
    data = rows()
    train(made, tmp_path / "run", data=data, device="cpu")
    assert [c[0] for c in calls] == [(s, p) for s in range(6) for p in (0, 2)]
    label = {np.asarray(r["image"]).tobytes(): r["label"] for r in data}
    each = []
    for (_, images, _, parts), logits in zip(calls, Linear.seen, strict=True):
        ids = [label[i.permute(1, 2, 0).numpy().tobytes()] for i in images]
        each.append(-((parts @ torch.eye(3)[ids]) * logits.log_softmax(-1)).sum(-1).mean().item())
    want = [(a + b) / 2 for a, b in zip(each[::2], each[1::2], strict=True)]
    assert losses(tmp_path / "run") == pytest.approx(want, rel=1e-5)
    # with both, some passes average the images and the others cut a box
    cut = [bool(((m == i) | (m == i.roll(1, 0))).all()) for _, i, m, _ in calls]
    assert any(cut) and not all(cut)


def test_resume_and_workers_give_the_same_run(tmp_path: Path) -> None:
    made = recipe(tmp_path, {**BOTH, "hflip": 0.5})
    train(made, tmp_path / "whole", data=rows(), device="cpu")
    train(made, tmp_path / "parts", data=rows(), device="cpu", stop_after=4)
    train(made, tmp_path / "parts", data=rows(), device="cpu", resume=True, workers=1)
    assert losses(tmp_path / "whole") == losses(tmp_path / "parts")
    a, b = weights(tmp_path / "whole"), weights(tmp_path / "parts")
    assert all(torch.equal(a[k], b[k]) for k in a)


def _worker(rank: int, store: str, folder: str) -> None:
    import torch.distributed as dist

    ranks = {"RANK": rank, "LOCAL_RANK": rank, "WORLD_SIZE": 2, "LOCAL_WORLD_SIZE": 2}
    os.environ.update({k: str(v) for k, v in ranks.items()})
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29500")
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        made = recipe(Path(folder) / f"graph-{rank}", BOTH)
        train(made, Path(folder) / "two", data=rows(), device="cpu")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform == "darwin", reason="gloo over a file store: Linux and Windows")
def test_two_processes_give_the_steps_of_one(tmp_path: Path) -> None:
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is not available")
    train(recipe(tmp_path, BOTH), tmp_path / "one", data=rows(), device="cpu")
    store = "file:///" + (tmp_path / "store").as_posix().lstrip("/")
    mp.spawn(_worker, args=(store, str(tmp_path)), nprocs=2)
    assert losses(tmp_path / "two") == pytest.approx(losses(tmp_path / "one"), rel=1e-5)


def test_what_is_refused(tmp_path: Path) -> None:
    for name in ("mixup", "cutmix"):
        with pytest.raises(ValueError, match="greater than 0"):
            recipe(tmp_path, {name: 0})
        with pytest.raises(ValueError, match="are for the cross_entropy loss only"):
            recipe(tmp_path, {name: 1.0}, loss={"type": "l1", "logits": "net:logits"})
    with pytest.raises(TrainingError, match="device_batch_size of 2 or more"):
        one = recipe(tmp_path, BOTH, device_batch_size=1)
        train(one, tmp_path / "x", data=rows(), device="cpu")
    with pytest.raises(TrainingError, match=r"set data\.resize"):
        trainer._mix([torch.zeros(3, 4, 4), torch.zeros(3, 5, 5)], recipe(tmp_path, BOTH), 0, 0)
