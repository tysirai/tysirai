"""Parameter groups of a recipe: a rate per node, layer decay and weights without decay (#822)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

pytest.importorskip("accelerate")
pytest.importorskip("datasets")

from test_trainer_parallel import _rows, _same_run

import tysirai.nodes.heads  # noqa: F401  (cls.LinearHead, also in the processes of DDP)
from tysirai.core.graph import register_input_type
from tysirai.core.model import GraphModel
from tysirai.core.types import Tensor
from tysirai.train import trainer
from tysirai.train.recipe import Recipe
from tysirai.train.trainer import TrainingError, train

GROUP = {"nodes": ["first"], "lr_scale": 0.1}


def recipe(folder: Path, optimizer: dict[str, Any] | None = None, **changes: Any) -> Recipe:
    """Two linear layers with a normalization between them, on the mean colour of an image."""
    nodes = {
        "tones": {"type": "trainpar.Classes@1", "inputs": {"images": "images"}},
        "first": {"type": "torch.nn.Linear", "args": {"in_features": 2, "out_features": 4},
                  "inputs": {"x": "tones:logits"}},
        "norm": {"type": "torch.nn.LayerNorm", "args": {"normalized_shape": 4},
                 "inputs": {"x": "first:out"}},
        "head": {"type": "cls.LinearHead@1", "args": {"in_features": 4, "num_classes": 2},
                 "inputs": {"features": "norm:out"}},
        "unread": {"type": "cls.LinearHead@1", "args": {"in_features": 4, "num_classes": 2},
                   "inputs": {"features": "norm:out"}},
    }  # fmt: skip
    graph = {"schema": "graph/1", "inputs": {"images": "image"}, "nodes": nodes,
             "outputs": {"logits": "head:logits"}}  # fmt: skip
    (folder / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    data = {
        "recipe": "recipe/1",
        "model": str(folder / "graph.json"),
        "data": {"train": [{"dataset": "toy/Tones@v1", "split": "train"}], "target": "label"},
        "loss": {"type": "cross_entropy", "logits": "head:logits"},
        "optimizer": {"name": "adamw", "lr": 0.05, "weight_decay": 0.1} | (optimizer or {}),
        "schedule": {"name": "linear", "warmup_steps": 2},
        "steps": 12,
        "batch_size": 4,
        "checkpoint_every": 6,
    }
    return Recipe.model_validate({**data, **changes})


def run(made: Recipe, out: Path, **options: Any) -> Path:
    train(made, out, data=_rows(), device="cpu", **options)
    return out


def weights(out: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    (file,) = (out / "model").glob("*.safetensors")
    return load_file(file)


def test_lr_scale_moves_a_node_by_that_much(tmp_path: Path) -> None:
    sgd = {"name": "sgd", "lr": 0.5, "momentum": 0.0, "weight_decay": 0.0}
    one = {"steps": 1, "schedule": {"name": "constant"}}
    still = weights(run(recipe(tmp_path, {**sgd, "lr": 1e-30}, **one), tmp_path / "still"))
    plain = weights(run(recipe(tmp_path, sgd, **one), tmp_path / "plain"))
    grouped = weights(run(recipe(tmp_path, {**sgd, "groups": [GROUP]}, **one), tmp_path / "tenth"))
    seen = 0
    for name, start in still.items():
        scale = 0.1 if "first" in name else 1.0
        moved = plain[name] - start
        assert torch.allclose(grouped[name] - start, scale * moved, atol=1e-7), name
        seen += "first" in name and bool(moved.abs().max() > 1e-4)
    assert seen


def test_the_record_and_the_log(tmp_path: Path) -> None:
    options = {"groups": [GROUP], "no_decay": ["bias", "norm"]}
    out = run(recipe(tmp_path, options), tmp_path / "run")
    groups = json.loads((out / "train.json").read_text(encoding="utf-8"))["param_groups"]
    assert groups == [
        {"node": None, "tensors": 2, "weights": 14, "lr": 0.05, "weight_decay": 0.1},
        {"node": None, "tensors": 4, "weights": 12, "lr": 0.05, "weight_decay": 0.0},
        {"node": "first", "tensors": 1, "weights": 8, "lr": pytest.approx(0.005),
         "weight_decay": 0.1},
        {"node": "first", "tensors": 1, "weights": 4, "lr": pytest.approx(0.005),
         "weight_decay": 0.0},
    ]  # fmt: skip
    plain = run(recipe(tmp_path), tmp_path / "plain")
    rates = [[json.loads(line)["lr"] for line in (f / "log.jsonl").read_text().splitlines()]
             for f in (out, plain)]  # fmt: skip
    assert rates[0] == rates[1] and rates[0][:3] == [0.025, 0.05, 0.05]
    assert "param_groups" not in json.loads((plain / "train.json").read_text(encoding="utf-8"))


def test_a_group_of_scale_one_gives_the_steps_of_no_group(tmp_path: Path) -> None:
    run(recipe(tmp_path), tmp_path / "one")
    run(recipe(tmp_path, {"groups": [{"nodes": ["first"]}]}), tmp_path / "two")
    _same_run(tmp_path / "one", tmp_path / "two")


def test_no_decay_keeps_a_weight_without_gradient(tmp_path: Path) -> None:
    made = recipe(tmp_path, {"no_decay": ["bias"]})
    model, _ = trainer._model(made, False)
    optimizer, _ = trainer._optimizer(made, model)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    optimizer.step()
    for name, p in model.named_parameters():
        assert torch.equal(p, before[name]) == (name.endswith("bias") or not before[name].any())


def test_a_stop_and_a_resume_with_groups(tmp_path: Path) -> None:
    made = recipe(tmp_path, {"groups": [GROUP], "no_decay": ["norm"]})
    run(made, tmp_path / "whole")
    run(made, tmp_path / "cut", stop_after=8)
    run(made, tmp_path / "cut", resume=True)
    _same_run(tmp_path / "whole", tmp_path / "cut", rtol=0, atol=0)
    with pytest.raises(TrainingError, match=r"differs from the run in \['optimizer'\]"):
        run(recipe(tmp_path), tmp_path / "cut", resume=True)


def _worker(rank: int, store: str, folder: str, out: str) -> None:
    import os

    import torch.distributed as dist

    ranks = {"RANK": rank, "LOCAL_RANK": rank, "WORLD_SIZE": 2, "LOCAL_WORLD_SIZE": 2}
    os.environ.update({k: str(v) for k, v in ranks.items()})
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29500")
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        run(recipe(Path(folder) / str(rank), {"groups": [GROUP]}), Path(out))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform == "darwin", reason="gloo over a file store: Linux and Windows")
def test_two_processes_with_groups_give_the_steps_of_one(tmp_path: Path) -> None:
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is not available")
    for name in ("0", "1"):  # each process writes its own copy of the graph file
        (tmp_path / name).mkdir()
    run(recipe(tmp_path, {"groups": [GROUP]}), tmp_path / "one")
    store = "file:///" + (tmp_path / "store").as_posix().lstrip("/")
    mp.spawn(_worker, args=(store, str(tmp_path), str(tmp_path / "two")), nprocs=2)
    _same_run(tmp_path / "one", tmp_path / "two")


def test_layer_decay_gives_the_groups_of_timm(tmp_path: Path) -> None:
    optim = pytest.importorskip("timm.optim")
    nodes = {
        "vit": {"type": "cls.TimmClassifier@1", "inputs": {"pixels": "pixels"},
                "args": {"model": "vit_tiny_patch16_224", "num_classes": 2}},
    }  # fmt: skip
    graph = {"schema": "graph/1", "inputs": {"pixels": "grouptest.pixels"}, "nodes": nodes,
             "outputs": {"logits": "vit:logits"}}  # fmt: skip
    register_input_type("grouptest.pixels", Tensor("B", 3, "H", "W"))
    model = GraphModel(graph)
    options = {"groups": [{"nodes": ["vit"], "layer_decay": 0.75}], "no_decay": ["bias", "norm"]}
    made, record = trainer._param_groups(recipe(tmp_path, options), model)
    net = model.executor.node("vit").net
    theirs = optim.param_groups_layer_decay(net, weight_decay=0.1, layer_decay=0.75)

    def of(groups: list[dict[str, Any]], rate: Any) -> dict[int, tuple[float, float]]:
        return {id(p): (rate(g), g["weight_decay"]) for g in groups for p in g["params"]}

    ours, wanted = of(made, lambda g: g["lr"]), of(theirs, lambda g: 0.05 * g["lr_scale"])
    assert ours.keys() == wanted.keys() and len(record) == len(theirs) > 20
    assert all(ours[k] == pytest.approx(wanted[k]) for k in ours)


@pytest.mark.parametrize("layer_decay", [None, 0.75])
@pytest.mark.parametrize(
    ("name", "words"),
    [
        ("vit_tiny_patch16_224", ["bias", "norm", "model"]),
        ("swin_tiny_patch4_window7_224", ["bias", "norm", "model"]),
        ("convnext_tiny", ["bias", "norm"]),  # it names no weight
    ],
)
def test_the_three_words_give_the_optimizer_of_timm(
    tmp_path: Path, name: str, words: list[str], layer_decay: float | None
) -> None:
    """`no_weight_decay()` of a model names its position embedding, for example (#920)."""
    optim = pytest.importorskip("timm.optim")
    nodes = {
        "net": {"type": "cls.TimmClassifier@1", "inputs": {"pixels": "pixels"},
                "args": {"model": name, "num_classes": 2}},
    }  # fmt: skip
    graph = {"schema": "graph/1", "inputs": {"pixels": "grouptest.pixels"}, "nodes": nodes,
             "outputs": {"logits": "net:logits"}}  # fmt: skip
    register_input_type("grouptest.pixels", Tensor("B", 3, "H", "W"))
    model = GraphModel(graph)
    net = model.executor.node("net").net
    options: dict[str, Any] = {"no_decay": words}
    if layer_decay is not None:
        options["groups"] = [{"nodes": ["net"], "layer_decay": layer_decay}]
    made, _ = trainer._param_groups(recipe(tmp_path, options), model)
    theirs = optim.create_optimizer_v2(
        net, "adamw", lr=0.05, weight_decay=0.1, layer_decay=layer_decay
    ).param_groups
    ours = {id(p): (g["lr"], g["weight_decay"]) for g in made for p in g["params"]}
    wanted = {
        id(p): (g["lr"] * g.get("lr_scale", 1.0), g["weight_decay"])
        for g in theirs
        for p in g["params"]
    }
    assert ours.keys() == wanted.keys()
    assert all(ours[k] == pytest.approx(wanted[k]) for k in ours)
    if name == "convnext_tiny":
        with pytest.raises(TrainingError, match="no module of the graph names a trained weight"):
            trainer._param_groups(recipe(tmp_path, {"no_decay": ["model"]}), model)


def test_a_module_of_our_own_names_its_weights() -> None:
    class Net(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.token = torch.nn.Parameter(torch.zeros(1, 2))
            self.blocks = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(2))

        def no_weight_decay(self) -> set[str]:
            return {"token", "blocks.*.weight"}

    model = torch.nn.ModuleDict({"node": Net(), "head": torch.nn.Linear(2, 2)})
    names = ["node.token", "node.blocks.0.weight", "node.blocks.1.weight"]
    assert trainer.named_without_decay(model) == names
    model["node"].token.requires_grad_(False)  # a frozen weight is no match
    assert trainer.named_without_decay(model) == names[1:]

    class Outer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.token = torch.nn.Parameter(torch.zeros(1, 2))
            self.child = Net()

        def no_weight_decay(self) -> set[str]:
            return {"token"}

    # the child is not asked, whether the outer module is the model or a part of it
    assert trainer.named_without_decay(Outer()) == ["token"]
    assert trainer.named_without_decay(torch.nn.ModuleDict({"n": Outer()})) == ["n.token"]


@pytest.mark.parametrize(
    ("optimizer", "words"),
    [
        ({"groups": [{"nodes": ["other"]}]}, "no node 'other' in use"),
        ({"groups": [{"nodes": ["unread"]}]}, "no node 'unread' in use"),
        ({"groups": [{"nodes": ["first"], "layer_decay": 0.5}]}, "node first has 0"),
    ],
)
def test_a_group_that_does_not_fit_stops_the_run(
    tmp_path: Path, optimizer: Any, words: str
) -> None:
    with pytest.raises(TrainingError, match=words):
        run(recipe(tmp_path, optimizer), tmp_path / "run")


def test_names_without_a_weight_and_recipes_that_are_refused(tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match="no trained weight is a norm"):
        run(recipe(tmp_path, {"no_decay": ["norm"]}, freeze=["norm"]), tmp_path / "run")
    with pytest.raises(ValueError, match=r"optimizer.groups and freeze both name \['first'\]"):
        recipe(tmp_path, {"groups": [GROUP]}, freeze=["first"])
    with pytest.raises(ValueError, match="more than one group"):
        recipe(tmp_path, {"groups": [GROUP, {"nodes": ["first"], "layer_decay": 0.5}]})
