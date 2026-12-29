"""Generative training (#878): the objectives, their draws and runs on a two-dimensional toy set."""

from __future__ import annotations

import json
import os
import sys
from importlib.metadata import EntryPoint
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("accelerate")
pytest.importorskip("datasets")

import tysirai
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.runs import plugins
from tysirai.sampling import Sampler
from tysirai.train import objectives, trainer
from tysirai.train.recipe import Recipe
from tysirai.train.trainer import TrainingError, train

SEEN: list[tuple[torch.Tensor, torch.Tensor]] = []


@register_node("objectivetest.Scale@1")
class Scale(Node):
    """`(x - shift) / scale`, or its inverse; keeps an integer an integer without `scale`."""

    inputs = {"x": Tensor("B", "D")}  # noqa: RUF012
    outputs: dict[str, Port] = {"x": Tensor("B", "D", semantic="features")}  # noqa: RUF012

    def __init__(self, scale: float = 1.0, shift: float = 0.0, inverse: bool = False) -> None:
        super().__init__()
        self.scale, self.shift, self.inverse = scale, shift, inverse

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = inputs["x"]
        x = x * self.scale + self.shift if self.inverse else (x - self.shift) / self.scale
        return {"x": x}


@register_node("objectivetest.Net@1")
class Net(Node):
    inputs = {"x": Tensor("B", "D"), "t": Tensor("B")}  # noqa: RUF012
    outputs: dict[str, Port] = {"out": Tensor("B", "D", semantic="features")}  # noqa: RUF012

    def __init__(self, out: int = 2) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(3, 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(),
            torch.nn.Linear(64, out),
        )  # fmt: skip

    def forward(self, **inputs: Any) -> dict[str, Any]:
        SEEN.append((inputs["x"].detach().clone(), inputs["t"].clone()))
        t = inputs["t"].float()[:, None]
        return {"out": self.net(torch.cat([inputs["x"], t], 1))}


def rows(x: Any) -> Any:
    from datasets import Dataset

    return Dataset.from_dict({"x": x}).with_format("torch")


def points(n: int = 64) -> Any:
    """Two groups, around (100, 100) and (140, 100), with a deviation of 2."""
    draw = np.random.default_rng(0)
    x = draw.normal(100, 2, (n, 2))
    x[::2, 0] += 40
    return rows(x.astype(np.float32).tolist())


NODES: dict[str, Any] = {
    "prepare": {"type": "objectivetest.Scale@1", "args": {"scale": 20.0, "shift": 120.0},
                "inputs": {"x": "x"}},
    "net": {"type": "objectivetest.Net@1", "inputs": {"x": "prepare:x", "t": "t"}},
    "restore": {"type": "objectivetest.Scale@1",
                "args": {"scale": 20.0, "shift": 120.0, "inverse": True},
                "inputs": {"x": "prepare:x"}},
}  # fmt: skip
FLOW = {"type": "flow_matching", "input": "x", "time": "t", "output": "net:out",
        "prepare": "prepare:x", "restore": "restore:x"}  # fmt: skip


def recipe(
    folder: Path, objective: dict[str, Any] = FLOW, nodes: dict[str, Any] = NODES, **changes: Any
) -> Recipe:
    graph = {
        "schema": "graph/1", "inputs": {"x": "features", "t": "time"}, "nodes": nodes,
        "outputs": {"out": "net:out", "sample": "restore:x"},
    }  # fmt: skip
    (folder / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    data = {"train": [{"dataset": "toy/Points@v1", "split": "train"}], "media": "x"}
    fields = {
        "recipe": "recipe/1", "model": str(folder / "graph.json"), "data": data,
        "objective": objective, "optimizer": {"name": "adam", "lr": 0.003}, "steps": 6,
        "batch_size": 16, "checkpoint_every": 3,
    }  # fmt: skip
    return Recipe.model_validate({**fields, **changes})


def losses(out: Path) -> list[float]:
    lines = (out / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["loss"] for line in lines]


def test_the_samples_follow_the_data(tmp_path: Path) -> None:
    made = recipe(tmp_path, steps=600, batch_size=128, checkpoint_every=600)
    out = train(made, tmp_path / "run", device="cpu", data=points(1024))
    found = losses(tmp_path / "run")
    assert np.mean(found[-50:]) < 0.7 * np.mean(found[:10])
    record = json.loads((out / "generation.json").read_text(encoding="utf-8"))
    assert record["schema"] == "generation/1" and record["shape"] == [2]
    assert record["times"] == {"data": 0, "noise": 1} and record["objective"]["restore"]
    pytest.importorskip("diffusers")
    x = Sampler(tysirai.load(f"file://{out}")).draw(range(500))  # in the unit of the data
    left = x[:, 0] < 120
    assert 0.35 < left.float().mean() < 0.65
    assert x[left, 0].mean() == pytest.approx(100, abs=4)
    assert x[~left, 0].mean() == pytest.approx(140, abs=4)
    assert x[:, 1].mean() == pytest.approx(100, abs=2)


def test_a_stopped_run_resumes_exactly(tmp_path: Path) -> None:
    made = recipe(tmp_path, ema={"decay": 0.9})
    whole = train(made, tmp_path / "whole", device="cpu", data=points())
    train(made, tmp_path / "part", device="cpu", data=points(), stop_after=4)
    again = train(made, tmp_path / "part", device="cpu", data=points(), resume=True)
    assert losses(tmp_path / "part") == losses(tmp_path / "whole")
    a, b = (GraphModel.from_pretrained(f).state_dict() for f in (whole, again))
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_the_draws_do_not_depend_on_the_device_batch(tmp_path: Path) -> None:
    seen = {}
    for size in (4, 8):
        SEEN.clear()
        made = recipe(tmp_path, steps=1, device_batch_size=size)
        train(made, tmp_path / str(size), device="cpu", data=points())
        seen[size] = [torch.cat(parts) for parts in zip(*SEEN, strict=True)]
    assert all(torch.equal(a, b) for a, b in zip(seen[4], seen[8], strict=True))
    assert losses(tmp_path / "4") == pytest.approx(losses(tmp_path / "8"), rel=1e-5)


def _worker(rank: int, store: str, folder: str, out: str) -> None:
    """One of two processes that train the recipe on the CPU."""
    import torch.distributed as dist

    ranks = {"RANK": rank, "LOCAL_RANK": rank, "WORLD_SIZE": 2, "LOCAL_WORLD_SIZE": 2}
    os.environ.update({k: str(v) for k, v in ranks.items()})
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29500")
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        made = recipe(Path(folder) / str(rank), steps=12)
        train(made, Path(out), device="cpu", data=points())
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform == "darwin", reason="gloo over a file store: Linux and Windows")
def test_two_processes_give_the_steps_of_one(tmp_path: Path) -> None:
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is not available")
    for name in ("0", "1"):  # each process writes its own copy of the graph file
        (tmp_path / name).mkdir()
    train(recipe(tmp_path, steps=12), tmp_path / "one", device="cpu", data=points())
    store = "file:///" + (tmp_path / "store").as_posix().lstrip("/")
    mp.spawn(_worker, args=(store, str(tmp_path), str(tmp_path / "two")), nprocs=2)
    one, two = losses(tmp_path / "one"), losses(tmp_path / "two")
    assert len(one) == len(two) == 12 and one == pytest.approx(two, rel=1e-5)


def test_the_draws_of_a_row() -> None:
    def first(*key: int) -> float:
        return float(torch.rand((), generator=trainer._draws(key[0], key[1], [key[2]], key[3])[0]))

    keys = [(0, 0, 0, 1), (1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 1, 1), (0, 0, 0, 2)]
    assert len({first(*k) for k in keys}) == len(keys)
    assert first(*keys[0]) == first(*keys[0])


def test_flow_matching_is_the_velocity() -> None:
    x = torch.tensor([[3.0, -1.0], [0.5, 2.0]])

    def right(noisy: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        noise = (noisy - (1 - t[:, None]) * x) / t[:, None]
        return noise - x

    made = objectives.make_objective("flow_matching", {})
    assert float(made(right, x, trainer._draws(0, 0, [0, 1], 1))) < 1e-9


def test_ddpm_is_the_noise(tmp_path: Path) -> None:
    diffusers = pytest.importorskip("diffusers")
    x = torch.tensor([[3.0, -1.0], [0.5, 2.0]])
    linear = {"beta_schedule": "linear", "beta_start": 0.001, "beta_end": 0.2}
    for name, given in (("linear", linear), ("cosine", {"beta_schedule": "squaredcos_cap_v2"})):
        made = objectives.make_objective("ddpm", {"schedule": name, "steps": 100})
        kept = diffusers.DDPMScheduler(num_train_timesteps=100, **given)

        def right(noisy: torch.Tensor, t: torch.Tensor, a: Any = kept.alphas_cumprod) -> Any:
            assert t.dtype == torch.int64 and 0 <= int(t.min()) <= int(t.max()) < 100
            return (noisy - a[t][:, None].sqrt() * x) / (1 - a[t])[:, None].sqrt()

        assert float(made(right, x, trainer._draws(0, 0, [0, 1], 1))) < 1e-6
    ddpm = {**FLOW, "type": "ddpm", "schedule": "cosine", "steps": 100}
    out = train(recipe(tmp_path, ddpm), tmp_path / "run", device="cpu", data=points())
    record = json.loads((out / "generation.json").read_text(encoding="utf-8"))
    assert record["times"] == {"data": 0, "noise": 99} and record["objective"]["steps"] == 100
    assert "beta_start" not in record  # of the linear schedule only
    ddpm["schedule"] = "linear"
    out = train(recipe(tmp_path, ddpm), tmp_path / "linear", device="cpu", data=points())
    record = json.loads((out / "generation.json").read_text(encoding="utf-8"))
    assert (record["beta_start"], record["beta_end"]) == (0.001, 0.2)


def test_the_last_step_of_ddpm_is_noise() -> None:
    diffusers = pytest.importorskip("diffusers")
    for schedule in ("linear", "cosine"):
        for steps in (21, 100, 250, 1000, 4000):
            made = objectives.make_objective("ddpm", {"schedule": schedule, "steps": steps})
            assert float(made.scheduler.alphas_cumprod[-1].sqrt()) < 0.01  # what is left of x
    usual = diffusers.DDPMScheduler(num_train_timesteps=1000).betas  # those of diffusers
    assert torch.equal(objectives.make_objective("ddpm", {}).scheduler.betas, usual)


def test_the_validation_keeps_its_draws_and_selects(tmp_path: Path) -> None:
    val = {"train": [{"dataset": "toy/Points@v1", "split": "train"}], "media": "x",
           "val": [{"dataset": "toy/Points@v1", "split": "dev"}]}  # fmt: skip
    made = recipe(tmp_path, data=val, steps=None, epochs=3, select={"metric": "loss"},
                  optimizer={"name": "sgd", "lr": 1e-30})  # fmt: skip
    assert made.select is not None and made.select.mode == "min"
    train(made, tmp_path / "run", device="cpu", data=points(), val_data=points(20))
    lines = (tmp_path / "run" / "val.jsonl").read_text(encoding="utf-8").splitlines()
    scores = [json.loads(line) for line in lines]
    assert [s["n"] for s in scores] == [20] * 3
    assert len({s["loss"] for s in scores}) == 1  # the weights do not move, nor do the draws


def test_an_objective_of_a_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = tmp_path / "ownobjective"
    package.mkdir()
    (package / "__init__.py").write_text(
        "def zero(scale):\n"
        "    def loss(run, batch, draws):\n"
        "        return scale * (run(batch, batch[:, 0] * 0) ** 2).mean()\n"
        "    return loss\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    point = EntryPoint("own_zero", "ownobjective:zero", "tysirai.objectives")

    for module in (objectives, plugins):
        real = module.entry_points
        monkeypatch.setattr(
            module, "entry_points",
            lambda group, real=real: [point] if group == point.group else real(group=group),
        )  # fmt: skip
    made = recipe(tmp_path, {**FLOW, "type": "own_zero", "scale": 0.5})
    out = train(made, tmp_path / "run", device="cpu", data=points())
    record = json.loads((tmp_path / "run" / "train.json").read_text(encoding="utf-8"))
    (own,) = [p for p in record["plugins"] if "objectives" in p]
    assert own["objectives"] == ["own_zero"] and len(own["sha256"]) == 64
    assert json.loads((out / "generation.json").read_text(encoding="utf-8"))["times"] is None
    with pytest.raises(objectives.ObjectiveError, match="'gone': it is not installed"):
        train(recipe(tmp_path, {**FLOW, "type": "gone"}), tmp_path / "x", device="cpu",
              data=points())  # fmt: skip


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"loss": {"type": "mse", "logits": "net:out"}}, "one of the two"),
        ({"objective": None}, "one of the two"),
        ({"objective": {**FLOW, "speed": 2}}, "flow_matching: .*argument"),
        ({"objective": {**FLOW, "type": "ddpm", "schedule": "sqrt"}}, "linear or cosine"),
        ({"objective": {**FLOW, "type": "ddpm", "steps": 1}}, "steps: a whole number"),
        ({"objective": {**FLOW, "type": "ddpm", "steps": 20}}, "more than 20 .* cosine"),
        ({"objective": {**FLOW, "prepare": None}}, "restore is the inverse of prepare"),
        ({"objective": {**FLOW, "output": "net"}}, "expected 'node:port'"),
        ({"data": {"train": [{"dataset": "a/b@v1", "split": "s"}], "target": "y"}}, "no target"),
        ({"select": {"metric": "mae"}}, "gives its loss only"),
    ],
)
def test_wrong_recipes_are_refused(tmp_path: Path, changes: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        recipe(tmp_path, **changes)


def test_a_saved_recipe_is_the_same(tmp_path: Path) -> None:
    made = recipe(tmp_path, {**FLOW, "type": "ddpm", "steps": 100})
    assert Recipe.model_validate_json(made.model_dump_json(by_alias=True)) == made


@pytest.mark.parametrize(
    ("node", "change", "match"),
    [
        ("net", {"inputs": {"x": "x", "t": "t"}}, r"reads \['t', 'x'\]"),  # sees the data itself
        ("restore", {"inputs": {"x": "net:out"}}, "restore: restore:x must read"),
    ],
)
def test_a_network_that_sees_the_data_is_refused(
    tmp_path: Path, node: str, change: dict[str, Any], match: str
) -> None:
    nodes = {**NODES, node: {**NODES[node], **change}}
    with pytest.raises(TrainingError, match=match):
        train(recipe(tmp_path, nodes=nodes), tmp_path / "run", device="cpu", data=points())


def test_a_network_that_is_not_saved_is_refused(tmp_path: Path) -> None:
    made = recipe(tmp_path)
    graph = json.loads((tmp_path / "graph.json").read_text(encoding="utf-8"))
    del graph["outputs"]["out"]  # only the sample is public: nothing reads the network
    (tmp_path / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    with pytest.raises(TrainingError, match=r"needs the nodes \['net'\]"):
        train(made, tmp_path / "run", device="cpu", data=points())


def test_integers_and_wrong_shapes_are_refused(tmp_path: Path) -> None:
    whole = rows([[1, 2]] * 32)
    plain = {k: v for k, v in FLOW.items() if k not in ("prepare", "restore")}
    nodes = {**NODES, "net": {**NODES["net"], "inputs": {"x": "x", "t": "t"}},
             "restore": {**NODES["restore"], "inputs": {"x": "x"}}}  # fmt: skip
    with pytest.raises(TrainingError, match=r"'x' is torch.int64; scale the data in a node"):
        train(recipe(tmp_path, plain, nodes), tmp_path / "a", device="cpu", data=whole)
    nodes = {**NODES, "net": {**NODES["net"], "args": {"out": 1}}}
    with pytest.raises(objectives.ObjectiveError, match=r"gives \(16, 1\) for a batch of"):
        train(recipe(tmp_path, nodes=nodes), tmp_path / "b", device="cpu", data=points())


def test_restore_error(tmp_path: Path) -> None:
    x = points()[:8]["x"]
    right = recipe(tmp_path)
    assert trainer.restore_error(trainer._model(right, False)[0], right, x) < 1e-5
    nodes = {**NODES, "restore": {**NODES["restore"], "args": {"scale": 20.0, "inverse": True}}}
    wrong = recipe(tmp_path, nodes=nodes)
    assert trainer.restore_error(trainer._model(wrong, False)[0], wrong, x) > 1


def test_check_runs_one_step_and_tests_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.catalog.cards import DatasetCard
    from tysirai.catalog.scanner import Registry, scan
    from tysirai.check import check_training
    from tysirai.hosts.integrity import sha256_file

    for name, folder in (("HOME", "home"), ("CACHE", "cache")):
        monkeypatch.setenv(f"TYSIRAI_{name}", str(tmp_path / folder))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    root = tmp_path / "data"
    root.mkdir()
    points().with_format(None).to_parquet(str(root / "a.parquet"))
    card = DatasetCard.parse(
        {
            "name": "toy/Points", "version": "v1", "title": "Points", "tasks": ["toy/points"],
            "license": {"name": "unknown", "redistribution": "unstated",
                        "commercial": "unstated", "checked": "2026-12-28"},
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{split}/{row}", "media": {"x": "array"},
                        "arrays": {"x": {"shape": [2], "stored": "float32"}}},
            "layers": {"group": {"type": "cls.label", "scheme": "left or right"}},
            "splits": {"train": {"size": 64}},
            "variants": {"v": {"format": "parquet", "columns": {"x": "x"}, "without": ["group"],
                               "splits": {"train": ["a.parquet"]},
                               "files": {"a.parquet": sha256_file(root / "a.parquet")}}},
        }
    )  # fmt: skip
    card.save(tmp_path / "catalog" / "Points")
    (tmp_path / "home").mkdir()
    config = json.dumps({"catalogs": [str(tmp_path / "catalog")]})  # JSON is YAML
    (tmp_path / "home" / "config.yaml").write_text(config, encoding="utf-8")
    registry = Registry()
    registry.update(scan([root], [card], registry), [root])
    registry.save()
    wrong = {**NODES, "restore": {**NODES["restore"], "args": {"scale": 20.0, "inverse": True}}}
    for nodes, status in ((NODES, "ok"), (wrong, "fail")):
        made = recipe(tmp_path, nodes=nodes).model_dump_json()
        (tmp_path / "recipe.json").write_text(made, encoding="utf-8")
        checks = check_training(tmp_path / "recipe.json", tmp_path / "out", device="cpu")
        found = {c.area: c for c in checks}
        assert found["one batch"].status == "ok", found["one batch"].detail
        assert found["restore"].status == status, found["restore"].detail
