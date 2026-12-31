"""Scores of generated sets (#881): the metrics, the protocol section and whole evaluations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("diffusers")
pytest.importorskip("datasets")
pytest.importorskip("torchmetrics")

import tysirai
from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import ELLIPSIS, Port, Tensor
from tysirai.data.loaders import register_labels
from tysirai.eval import generated
from tysirai.eval.evaluator import EvaluationError, evaluate
from tysirai.eval.metrics.generation import MAX_FEATURES, set_metrics
from tysirai.eval.protocol import Protocol, ProtocolError
from tysirai.hosts.integrity import sha256_file
from tysirai.runs.store import RunStore

READ: list[int] = []


@register_node("generationtest.Net@1")
class Net(Node):
    inputs = {"x": Tensor("B", ELLIPSIS), "t": Tensor("B")}  # noqa: RUF012
    outputs: dict[str, Port] = {"out": Tensor("B", ELLIPSIS, semantic="features")}  # noqa: RUF012

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.full((1,), 0.3))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"out": torch.tanh(self.weight * inputs["x"])}


@register_node("generationtest.Unit@1")
class Unit(Node):
    """[-1, 1] to [0, 255], or its inverse."""

    inputs = {"x": Tensor("B", ELLIPSIS)}  # noqa: RUF012
    outputs: dict[str, Port] = {"x": Tensor("B", ELLIPSIS, semantic="features")}  # noqa: RUF012

    def __init__(self, back: bool = False) -> None:
        super().__init__()
        self.back = back

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = inputs["x"]
        return {"x": (x + 1) * 127.5 if self.back else x.float() / 127.5 - 1}


@register_node("generationtest.Encoder@1")
class Encoder(Node):
    """Two features per sample; counts the samples it reads."""

    inputs = {"x": Tensor("B", ELLIPSIS)}  # noqa: RUF012
    outputs: dict[str, Port] = {"features": Tensor("B", 2, semantic="features")}  # noqa: RUF012

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = inputs["x"].float().flatten(1)
        READ.append(len(x))
        return {"features": torch.stack([x.mean(1), x.std(1)], 1)}


register_labels("generationtest.name", lambda root, rels: {r: {"text": Path(r).stem} for r in rels})


def generative(folder: Path, kind: str) -> str:
    graph = {
        "schema": "graph/1", "inputs": {"x": kind, "t": "time"},
        "nodes": {
            "prepare": {"type": "generationtest.Unit@1", "inputs": {"x": "x"}},
            "net": {"type": "generationtest.Net@1", "inputs": {"x": "prepare:x", "t": "t"}},
            "restore": {"type": "generationtest.Unit@1", "args": {"back": True},
                        "inputs": {"x": "prepare:x"}},
        },
        "outputs": {"out": "net:out", "sample": "restore:x"},
    }  # fmt: skip
    GraphModel(graph).save_pretrained(folder)
    record = {
        "schema": "generation/1", "times": {"data": 0, "noise": 1}, "shape": [3, 2, 2],
        "objective": {"type": "flow_matching", "input": "x", "time": "t", "output": "net:out",
                      "prepare": "prepare:x", "restore": "restore:x"},
    }  # fmt: skip
    (folder / "generation.json").write_text(json.dumps(record), encoding="utf-8")
    return f"file://{folder}"


PROTOCOL: dict[str, Any] = {
    "name": "toy/generated", "version": "v1", "title": "Toy", "task": "toy/generation",
    "inputs": {"x": "depth"}, "preprocessing": "none", "metrics": ["frechet", "mmd"],
    "primary": "frechet", "groups": {"all": {"title": "All"}},
    "generation": {"samples": 20, "sets": 3, "first_seed": 4, "solver": "euler", "steps": 3},
    "datasets": [{"name": "D", "dataset": "lab/Depth@v1", "split": "test", "group": "all"}],
}  # fmt: skip


@pytest.fixture(params=["array", "image"])
def lab(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: Any) -> Any:
    """A reference split of 24 samples, a generative model and a protocol."""
    from PIL import Image

    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    root, kind = tmp_path / "data", request.param
    root.mkdir()
    draw = np.random.default_rng(0)
    names = [f"{i:02}.{'npy' if kind == 'array' else 'png'}" for i in range(24)]
    for name in names:
        x = draw.integers(60, 200, (3, 2, 2))
        if kind == "array":
            np.save(root / name, x.astype(np.float32))
        else:
            Image.fromarray(x.astype(np.uint8).transpose(1, 2, 0)).save(root / name)
    media: dict[str, Any] = {"id": "{split}/{row}", "media": {"depth": kind}}
    if kind == "array":
        media["arrays"] = {"depth": {"shape": [3, 2, 2], "stored": "float32"}}
    card = DatasetCard.parse(
        {
            "name": "lab/Depth", "version": "v1", "title": "Depth", "tasks": ["str/recognition"],
            "license": {"name": "unknown", "redistribution": "unstated",
                        "commercial": "unstated", "checked": "2026-12-28"},
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": media, "layers": {"text": {"type": "text.labels", "scheme": "word"}},
            "splits": {"test": {"size": 24}},
            "variants": {"v": {
                "format": "image-folder", "columns": {"depth": "path", "text": "text"},
                "splits": {"test": names}, "labels": "generationtest.name",
                "files": {n: sha256_file(root / n) for n in names},
            }},
        }
    )  # fmt: skip
    card.save(tmp_path / "catalog" / "Depth")
    registry = Registry()
    registry.update(scan([root], [card], registry), [root])
    registry.save()
    name = generative(tmp_path / "model", "tensor" if kind == "array" else "image")
    options = {
        "device": "cpu", "catalogs": [tmp_path / "catalog"], "store": RunStore(tmp_path / "runs")
    }  # fmt: skip
    return name, options


def test_the_metrics_follow_their_formulas() -> None:
    linalg = pytest.importorskip("scipy.linalg")
    draw = np.random.default_rng(1)
    a, b = draw.normal(0, 1, (300, 5)), draw.normal(0.3, 1.4, (300, 5))
    found = set_metrics(torch.tensor(a), torch.tensor(b), ["frechet", "mmd"])
    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root = np.trace(linalg.sqrtm(ca @ cb).real)
    frechet = ((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca) + np.trace(cb) - 2 * root
    assert found["frechet"] == pytest.approx(frechet, rel=1e-9)

    def kernel(x: Any, y: Any) -> Any:
        return (x @ y.T / 5 + 1) ** 3

    m, off = 300, ~np.eye(300, dtype=bool)
    mmd = (kernel(a, a)[off].sum() + kernel(b, b)[off].sum()) / (m * (m - 1))
    assert found["mmd"] == pytest.approx(mmd - 2 * kernel(a, b).mean(), rel=1e-9)
    same = set_metrics(torch.tensor(a), torch.tensor(a), ["frechet"])
    assert same["frechet"] == pytest.approx(0, abs=1e-6)


def test_the_subsets_of_the_mmd_are_fixed() -> None:
    draw = torch.Generator().manual_seed(0)
    a, b = torch.randn(40, 3, generator=draw), torch.randn(50, 3, generator=draw)
    state = torch.get_rng_state()
    first = set_metrics(a, b, ["mmd"])
    torch.rand(3)
    assert set_metrics(a, b, ["mmd"]) == first
    torch.set_rng_state(state)


def test_sets_that_cannot_be_compared_are_refused() -> None:
    a = torch.zeros(4, 3)
    with pytest.raises(ValueError, match="has 2 values and one of the reference 3"):
        set_metrics(a, torch.zeros(4, 2), ["mmd"])
    with pytest.raises(ValueError, match="two samples or more"):
        set_metrics(a, torch.zeros(1, 3), ["mmd"])
    with pytest.raises(ValueError, match="not finite"):
        set_metrics(a, torch.full((4, 3), float("nan")), ["mmd"])
    wide = torch.zeros(2, MAX_FEATURES + 1)
    with pytest.raises(ValueError, match="features of an encoder"):
        set_metrics(wide, wide, ["frechet"])


def test_an_evaluation_scores_the_sets(lab: Any, tmp_path: Path) -> None:
    name, options = lab
    lines: list[str] = []
    run = evaluate(name, Protocol.parse(PROTOCOL), progress=lines.append, **options)
    scores = run.metrics["datasets"]["D"]
    assert (scores["n"], scores["sets"], scores["reference"]) == (20, 3, 24)
    rows = list(run.predictions("D"))
    assert [r["first_seed"] for r in rows] == [4, 24, 44] and len(rows[0]["samples"]) == 24
    each = [r["prediction"]["frechet"] for r in rows]
    assert len(set(each)) == 3 and scores["frechet"] == pytest.approx(np.mean(each))
    assert scores["frechet_std"] == pytest.approx(np.std(each, ddof=1))
    assert run.metrics["averages"]["all"]["frechet"] == scores["frechet"]
    record = run.record
    assert record["metric_cards"] == {"frechet": "frechet@1", "mmd": "mmd@1"}
    assert (record["samples"]["n"], record["samples"]["solver"]) == (60, "euler")
    assert "model" not in record["samples"] and "features" not in record
    assert record["identity"]["data"][0]["split"] == "test"
    assert not (run.path / "samples").exists()
    assert not any("singular" in line for line in lines)  # 20 samples, 12 values

    # the same samples, made before by `tysirai sample`
    folder = tmp_path / "made"
    tysirai.sample(name, folder, n=60, first_seed=4, steps=3, device="cpu", batch_size=7)
    other = {**options, "store": RunStore(tmp_path / "again")}
    again = evaluate(name, Protocol.parse(PROTOCOL), samples=folder, **other)
    assert again.id == run.id and (folder / "sample.json").is_file()
    assert again.metrics["datasets"]["D"]["mmd"] == pytest.approx(scores["mmd"], rel=1e-4)
    tysirai.sample(name, tmp_path / "wrong", n=60, first_seed=5, steps=3, device="cpu")
    third = {**options, "store": RunStore(tmp_path / "third")}
    with pytest.raises(RuntimeError, match="made with another first_seed"):
        evaluate(name, Protocol.parse(PROTOCOL), samples=tmp_path / "wrong", **third)


def test_the_features_of_an_encoder(
    lab: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    name, options = lab
    kind = GraphModel.from_pretrained(name.removeprefix("file://")).document.inputs["x"]
    encoder = GraphModel(
        {
            "schema": "graph/1", "inputs": {"x": kind},
            "nodes": {"enc": {"type": "generationtest.Encoder@1", "inputs": {"x": "x"}}},
            "outputs": {"features": "enc:features"},
        }
    )  # fmt: skip
    monkeypatch.setattr(generated, "encoder_of", lambda spec: encoder)
    monkeypatch.setattr("tysirai.eval.evaluator.encoder_of", lambda spec: encoder)
    features = {"model": "lab/encoder@v1", "output": "enc:features"}
    protocol = Protocol.parse(
        {**PROTOCOL, "generation": {**PROTOCOL["generation"], "features": features}}
    )
    READ.clear()
    run = evaluate(name, protocol, **options)
    assert sum(READ) == 24 + 60
    assert run.record["features"]["model"] == "lab/encoder@v1"
    assert len(run.record["features"]["weights"]) == 64
    READ.clear()
    again = evaluate(name, protocol, **{**options, "store": RunStore(tmp_path / "again")})
    assert sum(READ) == 60  # the reference comes from the cache
    assert again.metrics == run.metrics


def test_the_precision_of_the_protocol(lab: Any) -> None:
    name, options = lab
    plain = Protocol.parse(PROTOCOL)
    assert "precision" not in plain.identity()["generation"]  # the hash of earlier protocols
    said = Protocol.parse({**PROTOCOL, "generation": {**PROTOCOL["generation"], "precision": "no"}})
    assert said.identity() == plain.identity()
    half = {**PROTOCOL, "generation": {**PROTOCOL["generation"], "precision": "bf16"}}
    run = evaluate(name, Protocol.parse(half), **options)
    assert run.record["samples"]["precision"]["autocast"] == "bfloat16"
    assert run.id != evaluate(name, plain, **options).id
    half["generation"]["precision"] = "fp16"
    with pytest.raises(ValueError, match="needs a GPU"):
        evaluate(name, Protocol.parse(half), **options)


def test_the_checkpoints_of_a_training(lab: Any, tmp_path: Path) -> None:
    from datasets import Dataset

    from tysirai.train.progress import evaluate_checkpoints
    from tysirai.train.recipe import Recipe
    from tysirai.train.trainer import train

    pytest.importorskip("accelerate")
    _, options = lab
    data = {"train": [{"dataset": "toy/Depth@v1", "split": "train"}], "media": "depth"}
    record = json.loads((tmp_path / "model" / "generation.json").read_text(encoding="utf-8"))
    recipe = Recipe.model_validate({
        "recipe": "recipe/1", "model": str(tmp_path / "model" / "config.json"), "data": data,
        "objective": record["objective"], "optimizer": {"name": "adam", "lr": 0.01},
        "steps": 4, "batch_size": 8, "checkpoint_every": 2,
    })  # fmt: skip
    x = np.random.default_rng(0).uniform(60, 200, (16, 3, 2, 2)).astype(np.float32)
    rows = Dataset.from_dict({"depth": x.tolist()}).with_format("torch")
    train(recipe, tmp_path / "run", device="cpu", data=rows, stop_after=2)
    protocol = Protocol.parse(PROTOCOL)
    with pytest.raises(EvaluationError, match="not on validation splits only"):
        evaluate_checkpoints(tmp_path / "run", protocol, **options)
    (first,) = evaluate_checkpoints(tmp_path / "run", protocol, allow_test=True, **options)
    train(recipe, tmp_path / "run", device="cpu", data=rows, resume=True)
    found = evaluate_checkpoints(tmp_path / "run", protocol, allow_test=True, **options)
    assert [(r["step"], r["reused"]) for r in found] == [(2, True), (4, False)]
    assert found[0]["datasets"] == first["datasets"] != found[1]["datasets"]
    (tmp_path / "run" / "generation.json").unlink()
    (tmp_path / "run" / "model" / "generation.json").unlink()
    with pytest.raises(EvaluationError, match="after its training is resumed or done"):
        evaluate_checkpoints(tmp_path / "run", protocol, allow_test=True, **options)


def test_what_an_evaluation_refuses(lab: Any, tmp_path: Path) -> None:
    name, options = lab
    protocol = Protocol.parse(PROTOCOL)
    with pytest.raises(EvaluationError, match="tysirai sample --shard"):
        evaluate(name, protocol, shard=(1, 2), **options)
    with pytest.raises(EvaluationError, match="was trained on 'x'"):
        evaluate(name, Protocol.parse({**PROTOCOL, "inputs": {"y": "depth"}}), **options)
    (tmp_path / "model" / "generation.json").unlink()
    with pytest.raises(EvaluationError, match="not generative"):
        evaluate(name, protocol, **options)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"generation": None}, "need the `generation` section"),
        ({"target": "text"}, "target: a generation protocol has none"),
        ({"metrics": ["frechet", "mae"]}, "not mixed"),
        ({"generation": {"solver": "euler", "steps": 3}}, "generation.samples: Field required"),
        ({"clip": [0, 1]}, "takes no prefix"),
        (
            {"generation": {**PROTOCOL["generation"],
                            "features": {"model": "lab/encoder", "output": "enc:features"}}},
            "pin a version",
        ),
    ],
)  # fmt: skip
def test_the_protocol_section_is_checked(change: dict[str, Any], match: str) -> None:
    with pytest.raises(ProtocolError, match=match):
        Protocol.parse({**PROTOCOL, **change})
