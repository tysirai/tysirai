"""Generative models with a class as condition (#946): training, dropping, guidance, sampling."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("accelerate")
pytest.importorskip("datasets")

from typer.testing import CliRunner

import tysirai
from tysirai.cli.main import app
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.sampling import Sampler, SamplingError, load_samples, sample
from tysirai.train.recipe import Recipe
from tysirai.train.trainer import TrainingError, train

SEEN: list[dict[str, torch.Tensor]] = []


@register_node("conditiontest.Net@1")
class Net(Node):
    """Reads the class; `classes` has one more row than there are classes, for "none"."""

    inputs = {"x": Tensor("B", "D"), "t": Tensor("B"), "y": Tensor("B", dtype="int64")}  # noqa: RUF012
    outputs: dict[str, Port] = {"out": Tensor("B", "D", semantic="features")}  # noqa: RUF012

    def __init__(self) -> None:
        super().__init__()
        self.classes = torch.nn.Embedding(3, 16)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(19, 64), torch.nn.SiLU(), torch.nn.Linear(64, 64), torch.nn.SiLU(),
            torch.nn.Linear(64, 2),
        )  # fmt: skip

    def forward(self, **inputs: Any) -> dict[str, Any]:
        SEEN.append({k: v.detach().clone() for k, v in inputs.items()})
        t = inputs["t"].float()[:, None]
        return {"out": self.net(torch.cat([inputs["x"], t, self.classes(inputs["y"])], 1))}


@register_node("conditiontest.Class@1")
class Class(Node):
    """The exact velocity for data that are all the number of their class."""

    inputs = {"x": Tensor("B", "D"), "t": Tensor("B"), "y": Tensor("B", dtype="int64")}  # noqa: RUF012
    outputs: dict[str, Port] = {"out": Tensor("B", "D", semantic="features")}  # noqa: RUF012

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        SEEN.append({"y": inputs["y"].clone()})
        return {"out": self.weight * (inputs["x"] - inputs["y"][:, None]) / inputs["t"].view(-1, 1)}


def points(n: int = 64, **columns: Any) -> Any:
    """Class 0 is around (-1, 0) and class 1 around (1, 0), with a deviation of 0.1."""
    from datasets import Dataset

    label = np.arange(n) % 2
    x = np.random.default_rng(0).normal(0, 0.1, (n, 2))
    x[:, 0] += 2 * label - 1
    data = {"x": x.astype(np.float32).tolist(), "label": label.tolist(), **columns}
    return Dataset.from_dict(data).with_format("torch")


FLOW = {"type": "flow_matching", "input": "x", "time": "t", "output": "net:out"}
CLASS = {**FLOW, "condition": {"y": {"field": "label", "classes": 2}}}
FREE = {
    **FLOW, "condition": {"y": {"field": "label", "classes": 2, "empty": 2}}, "drop_condition": 0.3,
}  # fmt: skip


def document(net: str = "conditiontest.Net@1", **inputs: str) -> dict[str, Any]:
    names = {"x": "features", "t": "time", "y": "class", **inputs}
    node = {"type": net, "inputs": {k: k for k in names}}
    return {"schema": "graph/1", "inputs": names, "nodes": {"net": node},
            "outputs": {"out": "net:out"}}  # fmt: skip


def recipe(folder: Path, objective: dict[str, Any] = CLASS, **changes: Any) -> Recipe:
    (folder / "graph.json").write_text(json.dumps(document()), encoding="utf-8")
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


def seen(name: str) -> torch.Tensor:
    return torch.cat([s[name] for s in SEEN])


def test_the_samples_of_a_class_come_from_its_group(tmp_path: Path) -> None:
    pytest.importorskip("diffusers")
    made = recipe(tmp_path, FREE, steps=500, batch_size=128, checkpoint_every=500)
    out = train(made, tmp_path / "run", device="cpu", data=points(1024))
    record = json.loads((out / "generation.json").read_text(encoding="utf-8"))
    assert record["objective"]["condition"] == FREE["condition"]
    model = tysirai.load(f"file://{out}")
    for guidance in (1.0, 2.0):
        for k, side in ((0, -1), (1, 1)):
            x = Sampler(model, guidance=guidance).draw(range(200), {"y": [k] * 200})
            assert (x[:, 0].sign() == side).float().mean() > 0.95
    free = Sampler(model).draw(range(300), {"y": [2] * 300})  # "none": the whole set
    assert 0.3 < (free[:, 0] > 0).float().mean() < 0.7


@pytest.mark.parametrize("objective", [CLASS, FREE])
def test_a_stopped_run_and_other_batches_see_the_same(
    tmp_path: Path, objective: dict[str, Any]
) -> None:
    found = {}
    for size in (4, 16):
        SEEN.clear()
        made = recipe(tmp_path, objective, steps=1, device_batch_size=size)
        train(made, tmp_path / str(size), device="cpu", data=points())
        found[size] = {k: seen(k) for k in ("x", "t", "y")}
    assert all(torch.equal(found[4][k], found[16][k]) for k in found[4])
    made = recipe(tmp_path, objective)
    whole = train(made, tmp_path / "whole", device="cpu", data=points())
    train(made, tmp_path / "part", device="cpu", data=points(), stop_after=4)
    again = train(made, tmp_path / "part", device="cpu", data=points(), resume=True)
    assert losses(tmp_path / "part") == losses(tmp_path / "whole")
    a, b = (GraphModel.from_pretrained(f).state_dict() for f in (whole, again))
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_only_the_condition_is_dropped(tmp_path: Path) -> None:
    given = {}
    for name, objective in {"never": CLASS, "some": FREE}.items():
        SEEN.clear()
        made = recipe(tmp_path, objective, steps=8, batch_size=64)
        train(made, tmp_path / name, device="cpu", data=points(64))
        given[name] = {k: seen(k) for k in ("x", "t", "y")}
    assert torch.equal(given["never"]["x"][:64], given["some"]["x"][:64])
    assert torch.equal(given["never"]["t"], given["some"]["t"])  # the same draws
    lost = given["some"]["y"] == 2
    assert 0.2 < lost.float().mean() < 0.4
    assert not torch.equal(lost, given["some"]["t"] < 0.3)  # not the draw of the time
    assert torch.equal(given["some"]["y"][~lost], given["never"]["y"][~lost])
    assert not torch.equal(lost[:64], lost[64:128])  # a new draw in every epoch


def test_the_validation_keeps_the_condition(tmp_path: Path) -> None:
    data = {"train": [{"dataset": "toy/Points@v1", "split": "train"}], "media": "x",
            "val": [{"dataset": "toy/Points@v1", "split": "dev"}]}  # fmt: skip
    made = recipe(tmp_path, FREE, data=data, steps=None, epochs=2, select={"metric": "loss"},
                  optimizer={"name": "sgd", "lr": 1e-30})  # fmt: skip
    SEEN.clear()
    train(made, tmp_path / "run", device="cpu", data=points(16), val_data=points(20))
    val = torch.cat([s["y"] for s in SEEN[1:3]])  # after the one step of the first epoch
    assert val.tolist() == [0, 1] * 10
    lines = (tmp_path / "run" / "val.jsonl").read_text(encoding="utf-8").splitlines()
    assert len({json.loads(line)["loss"] for line in lines}) == 1


def _worker(rank: int, store: str, folder: str, out: str) -> None:
    """One of two processes that train the recipe on the CPU."""
    import torch.distributed as dist

    ranks = {"RANK": rank, "LOCAL_RANK": rank, "WORLD_SIZE": 2, "LOCAL_WORLD_SIZE": 2}
    os.environ.update({k: str(v) for k, v in ranks.items()})
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29500")
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        made = recipe(Path(folder) / str(rank), FREE)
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
    train(recipe(tmp_path, FREE), tmp_path / "one", device="cpu", data=points())
    store = "file:///" + (tmp_path / "store").as_posix().lstrip("/")
    mp.spawn(_worker, args=(store, str(tmp_path), str(tmp_path / "two")), nprocs=2)
    assert losses(tmp_path / "one") == pytest.approx(losses(tmp_path / "two"), rel=1e-5)


@pytest.mark.parametrize("value", [2, -1, 0.5, None])
def test_a_wrong_label_stops_before_the_first_step(tmp_path: Path, value: Any) -> None:
    label: list[Any] = [0, 1] * 32
    label[5] = value
    data = points(sample_id=[f"p{i}" for i in range(64)]).remove_columns("label")
    data = data.add_column("label", label)
    why = r"condition y: sample 'p5': label \S+ is not a class from 0 to 1; 1 of 64 rows"
    SEEN.clear()
    with pytest.raises(TrainingError, match=why):
        train(recipe(tmp_path), tmp_path / "run", device="cpu", data=data)
    assert not SEEN


def test_the_name_of_a_class_is_not_its_number(tmp_path: Path) -> None:
    data = points().remove_columns("label").add_column("label", ["cat", "dog"] * 32)
    with pytest.raises(TrainingError, match=r"training row 0: label 'cat' is not a class"):
        train(recipe(tmp_path), tmp_path / "run", device="cpu", data=data)


def test_a_label_of_a_transform_is_checked_at_its_batch(tmp_path: Path) -> None:
    def moved(batch: dict[str, Any]) -> dict[str, Any]:  # it needs both columns
        label = [2 if x[0] > 0 else 0 for x in batch["x"]]
        return {"x": [torch.tensor(x) for x in batch["x"]], "label": label}

    with pytest.raises(TrainingError, match="label 2 is not a class from 0 to 1"):
        train(recipe(tmp_path), tmp_path / "run", device="cpu", data=points().with_transform(moved))


def test_a_column_that_is_missing(tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match="condition y: the training data has no column 'label'"):
        train(recipe(tmp_path), tmp_path / "run", device="cpu",
              data=points().remove_columns("label"))  # fmt: skip


def condition(**changes: Any) -> dict[str, Any]:
    given = {"field": "label", "classes": 2, **changes}
    return {**FLOW, "condition": {"y": {k: v for k, v in given.items() if v is not None}}}


@pytest.mark.parametrize(
    ("objective", "match"),
    [
        (condition(field="x"), "condition y: 'x' is the data itself"),
        (condition(classes=None), "classes"),
        (condition(classes=0), "classes"),
        ({**condition(), "drop_condition": 0.1}, "condition y: drop_condition needs `empty`"),
        (condition(empty=2), "condition y: `empty` is for drop_condition"),
        ({**condition(empty=1), "drop_condition": 0.1}, "`empty` 1 is a class"),
        ({**condition(empty=2), "drop_condition": 1.0}, "less than 1"),
        ({**condition(empty=2), "drop_condition": 0}, "greater than 0"),
        ({**FLOW, "drop_condition": 0.1}, "drop_condition: there is no condition"),
        ({**FLOW, "condition": {"t": {"field": "label", "classes": 2}}}, "takes the time"),
        ({**FLOW, "condition": {"x": {"field": "label", "classes": 2}}}, "takes the data"),
    ],
)
def test_wrong_conditions_are_refused(
    tmp_path: Path, objective: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        recipe(tmp_path, objective)


def test_the_graph_and_the_recipe_name_the_same_conditions(tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match=r"must be 'x' and 't', got \['t', 'x', 'y'\]"):
        train(recipe(tmp_path, FLOW), tmp_path / "a", device="cpu", data=points())
    two = {**CLASS, "condition": {**CLASS["condition"], "z": {"field": "label", "classes": 2}}}  # type: ignore[dict-item]
    with pytest.raises(TrainingError, match=r"must be 'x', 't' and the conditions \['y', 'z'\]"):
        train(recipe(tmp_path, two), tmp_path / "b", device="cpu", data=points())
    made = recipe(tmp_path)
    graph = document()
    graph["nodes"]["net"] = {
        "type": "conditiontest.Net@1",
        "inputs": {"x": "x", "t": "t", "y": "t"},
    }
    (tmp_path / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    with pytest.raises(TrainingError, match=r"it reads \['t', 'x'\]"):
        train(made, tmp_path / "c", device="cpu", data=points())


def test_a_saved_recipe_is_the_same(tmp_path: Path) -> None:
    made = recipe(tmp_path, FREE)
    assert Recipe.model_validate_json(made.model_dump_json(by_alias=True)) == made


def saved(folder: Path, objective: dict[str, Any] = FREE) -> str:
    """A model whose samples are the number of their class; gives its address."""
    GraphModel(document("conditiontest.Class@1")).save_pretrained(folder)
    record = {"schema": "generation/1", "times": {"data": 0, "noise": 1}, "shape": [3],
              "objective": objective}  # fmt: skip
    (folder / "generation.json").write_text(json.dumps(record), encoding="utf-8")
    return f"file://{folder}"


def test_the_classes_of_the_samples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("diffusers")
    monkeypatch.setattr("tysirai.sampling.PART", 4)
    model, given = saved(tmp_path / "model"), {"n": 10, "steps": 3, "device": "cpu"}
    tysirai.sample(model, tmp_path / "one", condition={"y": 1}, **given)  # type: ignore[arg-type]
    rows = load_samples(tmp_path / "one")
    assert rows["condition_y"][:] == [1] * 10
    np.testing.assert_allclose(np.array(rows["sample"][:]), 1, atol=1e-5)
    each = {"y": [0, 1, 2]}  # sample i takes value i of the list, which starts again at its end
    for index in (2, 1):
        sample(model, tmp_path / "all", condition=each, shard=(index, 2), first_seed=7, **given)  # type: ignore[arg-type]
    rows = load_samples(tmp_path / "all")
    assert rows["condition_y"][:] == [0, 1, 2, 0, 1, 2, 0, 1, 2, 0]
    np.testing.assert_allclose(np.array(rows["sample"][:])[:, 0], rows["condition_y"][:], atol=1e-5)
    record = json.loads((tmp_path / "all" / "sample.json").read_text(encoding="utf-8"))
    assert record["condition"] == each and record["guidance"] == 1.0
    with pytest.raises(SamplingError, match="made with another condition, first_seed, guidance"):
        sample(model, tmp_path / "all", condition={"y": 1}, guidance=2, resume=True, **given)  # type: ignore[arg-type]


def test_guidance_moves_the_network_away_from_none(tmp_path: Path) -> None:
    pytest.importorskip("diffusers")
    model = tysirai.load(saved(tmp_path / "model"))
    for guidance, passes in ((1.0, 1), (3.0, 2), (0.0, 2)):
        SEEN.clear()
        found = Sampler(model, steps=4, guidance=guidance).draw([0, 1], {"y": [0, 1]})
        assert len(SEEN) == 4 * passes  # without guidance, the network runs once per step
        # the data of "none" are 2: 2 + guidance * (class - 2)
        want = torch.tensor([[2 - 2 * guidance], [2 - guidance]]).expand(2, 3)
        torch.testing.assert_close(found, want, atol=1e-4, rtol=0)


def test_a_class_for_each_seed(tmp_path: Path) -> None:
    pytest.importorskip("diffusers")
    sampler = Sampler(tysirai.load(saved(tmp_path / "model")), steps=2)
    SEEN.clear()
    for classes in ([1], [0, 1, 1]):
        with pytest.raises(ValueError, match=f"condition y: {len(classes)} values for 2 seeds"):
            sampler.draw([0, 1], {"y": classes})
    assert not SEEN  # refused before the network runs


@pytest.mark.parametrize(
    ("objective", "given", "match"),
    [
        (FREE, {}, r"needs a condition: y \(0 to 1, or 2 for none\)"),
        (CLASS, {}, r"needs a condition: y \(0 to 1\)"),
        (CLASS, {"condition": {"y": 2}}, r"condition y: 2, expected 0 to 1"),
        (FREE, {"condition": {"y": [0, 3]}}, r"condition y: 3, expected 0 to 1, or 2 for none"),
        (FREE, {"condition": {"y": []}}, "condition y: no value"),
        (FREE, {"condition": {"y": [0, 0.5]}}, r"condition y: 0.5, expected 0 to 1"),
        (FREE, {"condition": {"y": 1, "z": 1}}, r"no condition 'z'"),
        (CLASS, {"condition": {"y": 1}, "guidance": 2}, "guidance: .* without `drop_condition`"),
        (FREE, {"condition": {"y": 1}, "guidance": -1}, "guidance: a number from 0"),
        (FREE, {"condition": {"y": 1}, "guidance": float("nan")}, "guidance: a number from 0"),
    ],
)
def test_what_the_sampler_refuses(
    tmp_path: Path, objective: dict[str, Any], given: dict[str, Any], match: str
) -> None:
    pytest.importorskip("diffusers")
    model = saved(tmp_path / "model", objective)
    with pytest.raises((SamplingError, ValueError), match=match):
        sample(model, tmp_path / "out", n=2, steps=2, device="cpu", **given)
    assert not (tmp_path / "out").exists()


def test_a_column_gives_the_classes(tmp_path: Path) -> None:
    pytest.importorskip("diffusers")
    given: dict[str, Any] = {"n": 3, "steps": 2, "device": "cpu"}
    for name, column in {"list": points(4)["label"], "numpy": np.array([0, 1])}.items():
        sample(saved(tmp_path / "model"), tmp_path / name, condition={"y": column}, **given)
        assert load_samples(tmp_path / name)["condition_y"][:] == [0, 1, 0]


def test_a_protocol_does_not_draw_from_it_yet(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from tysirai.eval.generated import draw_sets

    model, spec = tysirai.load(saved(tmp_path / "model")), SimpleNamespace(samples=2, sets=1)
    with pytest.raises(SamplingError, match="a model with a condition yet"):
        draw_sets(model, spec, tmp_path / "out", limit=None, batch_size=2, device="cpu", say=print)  # type: ignore[arg-type]


def test_the_command(tmp_path: Path) -> None:
    pytest.importorskip("diffusers")
    given = ["sample", saved(tmp_path / "model"), "--steps", "2", "--device", "cpu", "--n", "4"]
    out = tmp_path / "out"
    result = CliRunner().invoke(
        app,
        [*given, "--out", str(out), "--condition", "y=0,1", "--guidance", "1.5", "--backend",
         "torch"],
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert load_samples(out)["condition_y"][:] == [0, 1, 0, 1]
    result = CliRunner().invoke(
        app, [*given, "--out", str(tmp_path / "no"), "--condition", "y=0", "--backend", "onnx"]
    )
    assert result.exit_code == 2 and "has no build 'onnx'" in result.output
    for wrong in ("y", "y=a", "y=1,"):
        result = CliRunner().invoke(app, [*given, "--out", str(out), "--condition", wrong])
        assert result.exit_code == 2 and "expected NAME=CLASS" in result.output


def test_check_reads_every_class(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai.catalog.cards import DatasetCard
    from tysirai.catalog.scanner import Registry, scan
    from tysirai.check import check_training
    from tysirai.hosts.integrity import sha256_file

    label = [0, 1] * 32
    label[50] = 7  # after the rows of the one step that the check trains
    root = tmp_path / "data"
    root.mkdir()
    points().with_format(None).to_parquet(str(root / "right.parquet"))
    wrong = points().with_format(None).remove_columns("label").add_column("label", label)
    wrong.to_parquet(str(root / "wrong.parquet"))
    files = {n: sha256_file(root / n) for n in ("right.parquet", "wrong.parquet")}
    card = DatasetCard.parse(
        {
            "name": "toy/Points", "version": "v1", "title": "Points", "tasks": ["toy/points"],
            "license": {"name": "unknown", "redistribution": "unstated",
                        "commercial": "unstated", "checked": "2026-12-28"},
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{split}/{row}", "media": {"x": "array"},
                        "arrays": {"x": {"shape": [2], "stored": "float32"}}},
            "layers": {"label": {"type": "cls.label", "scheme": "left or right"}},
            "splits": {"right": {"size": 64}, "wrong": {"size": 64}},
            "variants": {"v": {"format": "parquet", "columns": {"x": "x", "label": "label"},
                               "splits": {n: [f"{n}.parquet"] for n in ("right", "wrong")},
                               "files": files}},
        }
    )  # fmt: skip
    for name, folder in (("HOME", "home"), ("CACHE", "cache")):
        monkeypatch.setenv(f"TYSIRAI_{name}", str(tmp_path / folder))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    card.save(tmp_path / "catalog" / "Points")
    (tmp_path / "home").mkdir()
    config = json.dumps({"catalogs": [str(tmp_path / "catalog")]})  # JSON is YAML
    (tmp_path / "home" / "config.yaml").write_text(config, encoding="utf-8")
    registry = Registry()
    registry.update(scan([root], [card], registry), [root])
    registry.save()
    for split, status in (("right", "ok"), ("wrong", "fail")):
        data = {"train": [{"dataset": "toy/Points@v1", "split": split}], "media": "x"}
        text = recipe(tmp_path, FREE, data=data).model_dump_json()
        (tmp_path / "recipe.json").write_text(text, encoding="utf-8")
        checks = check_training(tmp_path / "recipe.json", tmp_path / "out", device="cpu")
        found = {c.area: c for c in checks}
        assert found["one batch"].status == "ok", found["one batch"].detail
        assert found["conditions"].status == status, found["conditions"].detail
    assert "label 7 is not a class from 0 to 1; 1 of 64 rows" in found["conditions"].detail
