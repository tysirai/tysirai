"""Multi-label classification (#318): AUROC per class and their mean, the masked BCE loss,
and a training run that selects its epoch by `auroc_mean`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch

pytest.importorskip("sklearn")

from tysirai.eval.metrics.multilabel import (
    auroc_resamples,
    class_aurocs,
    multilabel_metrics,
)
from tysirai.eval.stats import resampled_ci
from tysirai.train.losses import LossError, make_loss, multilabel_targets

NAN = float("nan")


def test_each_class_is_scored_on_its_labels_0_and_1() -> None:
    scores = np.array([[0.9, 0.1, 0.5], [0.8, 0.9, 0.5], [0.2, 0.2, 0.5], [0.1, 0.8, 0.5]])
    labels = np.array([[1, 0, 1], [1, NAN, 1], [0, -1, 1], [0, 1, 1]])
    aurocs = class_aurocs(scores, labels)
    assert aurocs[0] == 1.0  # the positives score above the negatives
    assert aurocs[1] == 1.0  # rows 0 and 3 only: the missing and the uncertain are skipped
    assert np.isnan(aurocs[2])  # one label value only: no AUROC
    metrics = multilabel_metrics(scores, labels, ["Atelectasis", "Pleural Effusion", "Mass"])
    assert metrics["auroc_mean"] == 1.0  # the undefined class is left out of the mean
    assert metrics["auroc_pleural_effusion"] == 1.0 and np.isnan(metrics["auroc_mass"])
    ties = class_aurocs(np.full((4, 1), 0.3), np.array([[1], [0], [1], [0]]))
    assert ties[0] == 0.5


def test_multilabel_inputs_are_checked() -> None:
    with pytest.raises(ValueError, match=r"two \(N, K\) arrays"):
        class_aurocs(np.zeros((3, 2)), np.zeros((3, 3)))
    with pytest.raises(ValueError, match="one metric name"):
        multilabel_metrics(np.zeros((2, 2)), np.array([[0, 1], [1, 0]]), ["A b", "a-B"])
    with pytest.raises(ValueError, match="name of the mean"):
        multilabel_metrics(np.array([[0, 1], [1, 0]]), np.array([[0, 0], [1, 1]]), ["Mean", "b"])
    with pytest.raises(ValueError, match="3 class names for 2"):
        multilabel_metrics(np.zeros((2, 2)), np.array([[0, 1], [1, 0]]), ["a", "b", "c"])


def test_the_resamples_give_an_interval_around_the_mean() -> None:
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 2, (200, 3)).astype(float)
    scores = labels + rng.normal(0, 0.8, labels.shape)
    point = multilabel_metrics(scores, labels, ["a", "b", "c"])["auroc_mean"]
    values = auroc_resamples(scores, labels, resamples=200)
    assert np.array_equal(values, auroc_resamples(scores, labels, resamples=200))  # seeded
    low, high = resampled_ci(values)
    assert low < point < high and low > 0.5


def test_bce_counts_the_labels_as_the_recipe_says() -> None:
    targets = [[1, 0, -1], [None, 1, -1]]
    for uncertain, last in (("ignore", NAN), ("zeros", 0.0), ("ones", 1.0)):
        t = multilabel_targets(targets, uncertain)
        assert t[0, :2].tolist() == [1.0, 0.0] and torch.isnan(t[1, 0])
        assert torch.equal(torch.isnan(t[:, 2]), torch.tensor([np.isnan(last)] * 2))
        if not np.isnan(last):
            assert t[:, 2].tolist() == [last, last]
    scores = torch.tensor([[2.0, -1.0, 0.5], [0.3, 1.5, -0.5]], requires_grad=True)
    loss = make_loss("bce", None, "x:y")(scores, targets)  # type: ignore[arg-type]
    counted = torch.tensor([[2.0, -1.0], [1.5, 0.0]])[[0, 0, 1], [0, 1, 0]]
    expected = torch.nn.functional.binary_cross_entropy_with_logits(
        counted, torch.tensor([1.0, 0.0, 1.0])
    )
    assert torch.allclose(loss, expected)
    loss.backward()
    assert scores.grad is not None and scores.grad[1, 0] == 0  # a missing label: no gradient
    nothing = make_loss("bce", None, "x:y")(scores, [[None, -1, -1]] * 2)  # type: ignore[arg-type]
    assert float(nothing.detach()) == 0.0 and nothing.requires_grad
    with pytest.raises(LossError, match="bce: scores"):
        make_loss("bce", None, "x:y")(scores, [[1, 0]] * 2)  # type: ignore[arg-type]
    with pytest.raises(LossError, match="one list of labels"):
        multilabel_targets([[1, 0], [1]])


datasets = pytest.importorskip("datasets")
PIL = pytest.importorskip("PIL.Image")
pytest.importorskip("accelerate")

from safetensors.torch import load_file  # noqa: E402

from tysirai.core.node import Node  # noqa: E402
from tysirai.core.registry import register_node  # noqa: E402
from tysirai.core.types import Port, Tensor  # noqa: E402
from tysirai.train.recipe import Recipe  # noqa: E402
from tysirai.train.trainer import train  # noqa: E402


@register_node("multilabeltest.Findings@1")
class Findings(Node):
    """Three findings, one per colour channel: a channel brighter than the middle."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", 3, semantic="multilabel.logits")}

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(3, 3)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"logits": self.linear(inputs["images"].float().mean(dim=(2, 3)) / 255 - 0.5)}


def _rows(n: int, seed: int) -> Any:
    rng = np.random.default_rng(seed)
    tones = rng.integers(0, 256, (n, 3))
    labels: list[list[Any]] = (tones > 128).astype(int).tolist()
    labels[0][2], labels[1][1] = None, -1  # a missing and an uncertain label
    images = [PIL.fromarray(np.full((4, 4, 3), t, np.uint8)) for t in tones]
    return datasets.Dataset.from_dict({"image": images, "findings": labels})


def test_a_multilabel_model_trains_and_is_selected_by_auroc_mean(tmp_path: Path) -> None:
    graph = {
        "schema": "graph/1",
        "inputs": {"images": "image"},
        "nodes": {"f": {"type": "multilabeltest.Findings@1", "inputs": {"images": "images"}}},
        "outputs": {"findings": "f:logits"},
    }
    (tmp_path / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    recipe = Recipe.model_validate({
        "recipe": "recipe/1",
        "model": str(tmp_path / "graph.json"),
        "data": {"train": [{"dataset": "toy/Findings@v1", "split": "train"}],
                 "val": [{"dataset": "toy/Findings@v1", "split": "val"}], "target": "findings"},
        "loss": {"type": "bce", "logits": "f:logits", "uncertain": "zeros"},
        "optimizer": {"name": "adam", "lr": 0.1},
        "epochs": 5,
        "batch_size": 8,
        "select": {"metric": "auroc_mean"},
    })  # fmt: skip
    out = tmp_path / "run"
    train(recipe, out, data=_rows(32, 0), val_data=_rows(32, 1), device="cpu")
    losses = [json.loads(x)["loss"] for x in (out / "log.jsonl").read_text().splitlines()]
    assert sum(losses[-4:]) < sum(losses[:4])
    scores = [json.loads(x) for x in (out / "val.jsonl").read_text().splitlines()]
    assert len(scores) == 5 and scores[-1]["auroc_mean"] > 0.9
    assert {"auroc_0", "auroc_1", "auroc_2", "n"} <= set(scores[-1])
    chosen = json.loads((out / "train.json").read_text())["selected"]
    best = max(scores, key=lambda r: (r["auroc_mean"], -r["step"]))
    assert chosen == {"epoch": best["epoch"], "step": best["step"]}


def test_a_split_step_is_the_mean_over_the_counted_labels_of_the_step(tmp_path: Path) -> None:
    graph = {
        "schema": "graph/1",
        "inputs": {"images": "image"},
        "nodes": {"f": {"type": "multilabeltest.Findings@1", "inputs": {"images": "images"}}},
        "outputs": {"findings": "f:logits"},
    }
    (tmp_path / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    rows = _rows(4, 0)
    # 3, 1, 2 and 3 counted labels: the rows weigh differently in the mean of the step
    labels = [[1, 1, 0], [None, None, 1], [0, None, 1], [1, 0, 1]]
    rows = rows.remove_columns("findings").add_column("findings", labels)
    weights = []
    for device_batch, data in ((4, rows), (1, rows), (1, rows.with_transform(_inverted))):
        recipe = Recipe.model_validate({
            "recipe": "recipe/1",
            "model": str(tmp_path / "graph.json"),
            "data": {"train": [{"dataset": "toy/Findings@v1", "split": "train"}],
                     "target": "findings"},
            "loss": {"type": "bce", "logits": "f:logits"},
            "optimizer": {"name": "sgd", "lr": 1.0},
            "steps": 1,
            "batch_size": 4,
            "device_batch_size": device_batch,
        })  # fmt: skip
        out = tmp_path / f"run-{len(weights)}"
        train(recipe, out, data=data, device="cpu")
        weights.append(load_file(str(out / "model" / "model.safetensors")))
        logged = json.loads((out / "log.jsonl").read_text().splitlines()[0])["loss"]
        weights[-1]["loss"] = torch.tensor(logged)
    for other in weights[1:]:  # split; split with a transform that reads every column
        assert weights[0].keys() == other.keys()
        for key in weights[0]:
            assert torch.allclose(weights[0][key], other[key], atol=1e-6), key


def test_validation_reads_whole_rows_of_a_custom_transform(tmp_path: Path) -> None:
    graph = {
        "schema": "graph/1",
        "inputs": {"images": "image"},
        "nodes": {"f": {"type": "multilabeltest.Findings@1", "inputs": {"images": "images"}}},
        "outputs": {"findings": "f:logits"},
    }
    (tmp_path / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    recipe = Recipe.model_validate({
        "recipe": "recipe/1",
        "model": str(tmp_path / "graph.json"),
        "data": {"train": [{"dataset": "toy/Findings@v1", "split": "train"}],
                 "val": [{"dataset": "toy/Findings@v1", "split": "val"}], "target": "findings"},
        "loss": {"type": "bce", "logits": "f:logits"},
        "optimizer": {"name": "adam", "lr": 0.1},
        "epochs": 1,
        "batch_size": 8,
    })  # fmt: skip
    out = tmp_path / "run"
    # the transform reads the image column: a read of the target column alone would fail
    train(recipe, out, data=_rows(16, 0), val_data=_rows(16, 1).with_transform(_inverted))
    (scored,) = [json.loads(x) for x in (out / "val.jsonl").read_text().splitlines()]
    assert scored["n"] == 16 and 0 <= scored["auroc_mean"] <= 1


def _inverted(batch: dict) -> dict:
    """A transform that reads the images and the labels: twice inverted, the same rows."""
    images = [
        PIL.fromarray(255 - np.asarray(PIL.fromarray(255 - np.asarray(i)))) for i in batch["image"]
    ]
    return {"image": images, "findings": batch["findings"]}


def test_recipe_checks_of_the_multilabel_fields() -> None:
    base = {
        "recipe": "recipe/1", "model": "m.json",
        "data": {"train": [{"dataset": "toy/X@v1", "split": "train"}],
                 "val": [{"dataset": "toy/X@v1", "split": "val"}]},
        "optimizer": {"name": "adam", "lr": 0.1}, "steps": 1, "batch_size": 1,
    }  # fmt: skip
    with pytest.raises(ValueError, match="bce loss only"):
        Recipe.model_validate(
            {**base, "loss": {"type": "l1", "logits": "a:b", "uncertain": "ones"}}
        )
    with pytest.raises(ValueError, match="auroc_mean for bce"):
        Recipe.model_validate({**base, "loss": {"type": "cross_entropy", "logits": "a:b"},
                               "select": {"metric": "auroc_mean"}})  # fmt: skip
    with pytest.raises(ValueError, match="does not fit a bce loss"):
        Recipe.model_validate({**base, "loss": {"type": "bce", "logits": "a:b"},
                               "select": {"metric": "f1"}})  # fmt: skip
