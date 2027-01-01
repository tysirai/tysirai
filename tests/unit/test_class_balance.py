"""Datasets with rare classes (#939): class weights in the loss, and balanced sampling."""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch
from torch.nn import functional as F

pytest.importorskip("accelerate")
datasets = pytest.importorskip("datasets")
PIL = pytest.importorskip("PIL.Image")

from tysirai.core.model import GraphModel  # noqa: E402
from tysirai.core.node import Node  # noqa: E402
from tysirai.core.registry import register_node  # noqa: E402
from tysirai.core.types import Port, Tensor  # noqa: E402
from tysirai.train import trainer  # noqa: E402
from tysirai.train.balance import balanced_draws, class_weights, count_classes  # noqa: E402
from tysirai.train.losses import make_loss  # noqa: E402
from tysirai.train.recipe import Recipe  # noqa: E402
from tysirai.train.trainer import TrainingError, train  # noqa: E402


@register_node("balancetest.Tones@1")
class Tones(Node):
    """Three scores from the mean colour of an image."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", 3, semantic="features")}

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(3, 3)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"logits": self.linear(inputs["images"].float().mean(dim=(2, 3)) / 255)}


def rows(counts: tuple[int, ...] = (18, 4, 2), multilabel: bool = False) -> Any:
    """Images whose brightest channel is their class; class `k` has `counts[k]` of them."""
    rng = np.random.default_rng(0)
    labels = rng.permutation(np.repeat(np.arange(len(counts)), counts)).tolist()
    tones = rng.integers(0, 160, size=(len(labels), 3))
    tones[np.arange(len(labels)), labels] += 60
    images = [PIL.fromarray(np.full((4, 4, 3), t, np.uint8)) for t in tones]
    many = [[int(y == 0), int(y > 0), None if i % 5 == 0 else int(y == 2)]
            for i, y in enumerate(labels)]  # fmt: skip
    return datasets.Dataset.from_dict({"image": images, "label": many if multilabel else labels})


def recipe(folder: Path, loss: Any = None, data: Any = None, **changes: Any) -> Recipe:
    graph = {
        "schema": "graph/1", "inputs": {"images": "image"},
        "nodes": {"net": {"type": "balancetest.Tones@1", "inputs": {"images": "images"}}},
        "outputs": {"logits": "net:logits"},
    }  # fmt: skip
    (folder / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    given = {
        "recipe": "recipe/1", "model": str(folder / "graph.json"),
        "data": {"train": [{"dataset": "toy/Tones@v1", "split": "train"}], "target": "label",
                 **(data or {})},
        "loss": {"type": "cross_entropy", "logits": "net:logits", **(loss or {})},
        "optimizer": {"name": "adam", "lr": 0.05}, "epochs": 3, "batch_size": 8,
        "checkpoint_every": 2,
    }  # fmt: skip
    return Recipe.model_validate({**given, **changes})


def losses(out: Path) -> list[float]:
    lines = (out / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["loss"] for line in lines]


def weights(out: Path) -> dict[str, torch.Tensor]:
    return dict(GraphModel.from_pretrained(out / "model").state_dict())


def same(a: Path, b: Path, atol: float = 1e-5) -> None:
    assert np.allclose(losses(a), losses(b), atol=atol)
    wa, wb = weights(a), weights(b)
    assert all(torch.allclose(wa[k], wb[k], atol=atol) for k in wa)


BALANCED = {"class_weight": "balanced"}


def test_balanced_is_the_rule_of_scikit_learn() -> None:
    utils = pytest.importorskip("sklearn.utils.class_weight")
    labels = [0] * 18 + [1] * 4 + [2] * 2
    counts = count_classes("cross_entropy", labels, 3)
    assert counts == {"rows": [18, 4, 2]}
    want = utils.compute_class_weight("balanced", classes=np.arange(3), y=np.array(labels))
    assert class_weights("balanced", counts) == pytest.approx(want.tolist())
    assert class_weights("sqrt_balanced", counts) == pytest.approx(np.sqrt(want).tolist())
    assert class_weights([1.0, 2.0, 5.0], counts) == [1.0, 2.0, 5.0]


def test_the_weight_of_a_label_is_its_negatives_over_its_positives() -> None:
    labels = [[1, 0, None], [0, 0, 1], [0, 1, -1], [0, 1, 0]]
    counts = count_classes("bce", labels, 3)
    assert counts == {"negative": [3, 2, 1], "positive": [1, 2, 1]}  # no missing, no uncertain
    assert class_weights("balanced", counts) == [3.0, 1.0, 1.0]
    ones = count_classes("bce", labels, 3, "ones")
    assert ones == {"negative": [3, 2, 1], "positive": [1, 2, 2]}


def test_the_losses_are_those_of_torch() -> None:
    scores, w = torch.randn(4, 3, generator=torch.Generator().manual_seed(0)), [0.5, 2.0, 4.0]
    found = make_loss("cross_entropy", None, "x:y", None, 0.1, w)(scores, [0, 2, 1, 1])  # type: ignore[arg-type]
    want = F.cross_entropy(
        scores, torch.tensor([0, 2, 1, 1]), weight=torch.tensor(w), label_smoothing=0.1
    )
    torch.testing.assert_close(found, want)
    targets = torch.tensor([[1.0, 0, 1], [0, 0, 1], [1, 1, 0], [0, 1, 0]])
    found = make_loss("bce", None, "x:y", None, 0.0, w)(scores, targets.tolist())  # type: ignore[arg-type]
    want = F.binary_cross_entropy_with_logits(scores, targets, pos_weight=torch.tensor(w))
    torch.testing.assert_close(found, want)


@pytest.mark.parametrize("multilabel", [False, True])
def test_a_step_does_not_depend_on_its_parts(tmp_path: Path, multilabel: bool) -> None:
    loss = {**BALANCED, "type": "bce" if multilabel else "cross_entropy"}
    data = rows(multilabel=multilabel)
    for size in (8, 2):
        made = recipe(tmp_path, loss, device_batch_size=size)
        train(made, tmp_path / str(size), data=data, device="cpu")
    same(tmp_path / "8", tmp_path / "2")
    train(recipe(tmp_path, {**loss, "class_weight": None}), tmp_path / "no", data=data,
          device="cpu")  # fmt: skip
    assert not np.allclose(losses(tmp_path / "8"), losses(tmp_path / "no"), atol=1e-3)


def test_weights_change_nothing_when_the_classes_are_equal(tmp_path: Path) -> None:
    for name, loss in {"with": BALANCED, "without": {}}.items():
        train(recipe(tmp_path, loss), tmp_path / name, data=rows((8, 8, 8)), device="cpu")
    same(tmp_path / "with", tmp_path / "without")


def test_mixed_rows_take_the_weights(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first loss is that of torch on the mixed targets, with the weights."""
    seen: list[tuple[torch.Tensor, torch.Tensor]] = []
    real = trainer.make_loss

    def watched(*args: Any) -> Any:
        fn = real(*args)

        def loss(scores: torch.Tensor, targets: Any) -> torch.Tensor:
            seen.append((scores.detach().clone(), torch.as_tensor(targets).detach().clone()))
            found: torch.Tensor = fn(scores, targets)
            return found

        return loss

    monkeypatch.setattr(trainer, "make_loss", watched)
    data = {"augment": {"mixup": 0.4}}
    train(recipe(tmp_path, BALANCED, data), tmp_path / "out", data=rows(), device="cpu")
    scores, targets = seen[0]
    assert targets.shape == (8, 3) and ((targets > 0) & (targets < 1)).any()  # they are mixed
    weight = torch.tensor([24 / 54, 2.0, 4.0])
    want = F.cross_entropy(scores, targets, weight=weight).item()
    assert losses(tmp_path / "out")[0] == pytest.approx(want, abs=1e-5)
    assert want != pytest.approx(F.cross_entropy(scores, targets).item(), abs=1e-2)


def test_the_run_records_the_classes(tmp_path: Path) -> None:
    train(recipe(tmp_path, BALANCED), tmp_path / "w", data=rows(), device="cpu")
    record = json.loads((tmp_path / "w" / "train.json").read_text(encoding="utf-8"))["classes"]
    assert record["rows"] == [18, 4, 2]
    assert record["weights"] == pytest.approx([24 / 54, 2.0, 4.0])
    train(recipe(tmp_path, data={"sample": "balanced"}), tmp_path / "s", data=rows(), device="cpu")
    record = json.loads((tmp_path / "s" / "train.json").read_text(encoding="utf-8"))["classes"]
    assert record == {"rows": [18, 4, 2]}
    train(recipe(tmp_path), tmp_path / "plain", data=rows(), device="cpu")
    assert "classes" not in json.loads((tmp_path / "plain" / "train.json").read_text("utf-8"))


@pytest.mark.parametrize("change", [{"loss": BALANCED}, {"data": {"sample": "balanced"}}])
def test_a_stopped_run_goes_on_with_the_same_rows(tmp_path: Path, change: dict[str, Any]) -> None:
    made = recipe(tmp_path, **change)
    train(made, tmp_path / "whole", data=rows(), device="cpu")
    train(made, tmp_path / "parts", data=rows(), device="cpu", stop_after=4)
    shutil.copytree(tmp_path / "parts", tmp_path / "other")
    train(made, tmp_path / "parts", data=rows(), device="cpu", resume=True)
    assert losses(tmp_path / "parts") == losses(tmp_path / "whole")
    wa, wb = weights(tmp_path / "parts"), weights(tmp_path / "whole")
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    with pytest.raises(TrainingError, match="classes changed since the run started"):
        train(made, tmp_path / "other", data=rows((17, 5, 2)), device="cpu", resume=True)


@pytest.mark.parametrize("change", [{"loss": BALANCED}, {"data": {"sample": "balanced"}}])
def test_a_class_without_a_row_stops_the_run(tmp_path: Path, change: dict[str, Any]) -> None:
    with pytest.raises(TrainingError, match=r"class 2 has no training row"):
        train(recipe(tmp_path, **change), tmp_path / "out", data=rows((20, 4)), device="cpu")
    assert losses(tmp_path / "out") == []
    given = recipe(tmp_path, {"class_weight": [1, 5, 1]})  # these need no count
    train(given, tmp_path / "given", data=rows((20, 4)), device="cpu")


def test_a_label_with_one_value_stops_the_run(tmp_path: Path) -> None:
    data = rows(multilabel=True).map(lambda r: {"label": [r["label"][0], 0, 1]})
    with pytest.raises(TrainingError, match=r"class 1 has no positive.*class 2 has no negative"):
        train(recipe(tmp_path, {**BALANCED, "type": "bce"}), tmp_path / "o", data=data,
              device="cpu")  # fmt: skip


def test_the_labels_of_a_transform_are_counted_from_whole_rows(tmp_path: Path) -> None:
    def moved(batch: dict[str, Any]) -> dict[str, Any]:  # it needs both columns
        flipped = [[y[1], y[0], y[2]] for y in batch["label"]]
        return {"image": [i.copy() for i in batch["image"]], "label": flipped}

    made = recipe(tmp_path, {**BALANCED, "type": "bce"})
    train(made, tmp_path / "o", data=rows(multilabel=True).with_transform(moved), device="cpu")
    record = json.loads((tmp_path / "o" / "train.json").read_text(encoding="utf-8"))["classes"]
    assert record["positive"][:2] == [6, 18] and record["negative"][:2] == [18, 6]


@pytest.mark.parametrize("sampled", [False, True])
def test_the_count_leaves_the_draws_of_a_transform(tmp_path: Path, sampled: bool) -> None:
    def noisy(batch: dict[str, Any]) -> dict[str, Any]:  # random images, fixed labels
        images = [
            PIL.fromarray((np.array(i) * float(0.5 + torch.rand(()) / 2)).astype(np.uint8))
            for i in batch["image"]
        ]
        return {"image": images, "label": batch["label"]}

    change = {"data": {"sample": "balanced"}} if sampled else {"loss": {**BALANCED, "type": "bce"}}
    made = recipe(tmp_path, **change)
    data = rows(multilabel=not sampled).with_transform(noisy)
    train(made, tmp_path / "whole", data=data, device="cpu")
    train(made, tmp_path / "cut", data=data, device="cpu", stop_after=4)
    train(made, tmp_path / "cut", data=data, device="cpu", resume=True)
    same(tmp_path / "whole", tmp_path / "cut")


def test_a_list_has_one_weight_for_each_class(tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match=r"2 weights for the 3 classes"):
        train(recipe(tmp_path, {"class_weight": [1, 2]}), tmp_path / "o", data=rows(), device="cpu")


def test_the_draws_are_balanced_and_numbered() -> None:
    labels = [0] * 900 + [1] * 80 + [2] * 20
    draws = balanced_draws(labels, torch.Generator().manual_seed(3))
    assert draws.shape == (1000,)
    drawn = (draws % 1000).tolist()
    shares = Counter(labels[i] for i in drawn)
    assert all(270 < shares[k] < 400 for k in range(3))  # a third each
    assert {i for i in drawn if labels[i] == 2} == set(range(980, 1000))  # each rare row
    assert len(set(draws.tolist())) == 1000  # the second draw of a row has a number of its own
    first = {i: d for d, i in zip(reversed(draws.tolist()), reversed(drawn), strict=True)}
    assert all(d == i for i, d in first.items())  # and the first one has that of the row
    again = balanced_draws(labels, torch.Generator().manual_seed(3))
    assert torch.equal(draws, again)


@pytest.mark.parametrize(("redraw", "different"), [("per_epoch", True), ("per_run", False)])
def test_a_row_drawn_again_gets_a_new_augmentation(redraw: str, different: bool) -> None:
    made = Recipe.model_validate({
        "recipe": "recipe/1", "model": "graph.json",
        "data": {"train": [{"dataset": "toy/Tones@v1", "split": "train"}], "target": "label",
                 "sample": "balanced", "augment": {"brightness": [0.2, 1.0], "redraw": redraw}},
        "loss": {"type": "cross_entropy", "logits": "net:logits"},
        "optimizer": {"name": "sgd", "lr": 0.1}, "steps": 1, "batch_size": 2,
    })  # fmt: skip
    data = rows()
    parts = trainer._Parts(data, made, False, None, None)
    targets, images = parts[0, [5, 5 + len(data)]]
    assert targets[0] == targets[1] == data[5]["label"]
    assert bool((images[0] != images[1]).any()) is different


def test_the_epoch_is_chosen_by_the_balanced_accuracy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    given = iter([(0.6, 0.5), (0.7, 0.8), (0.9, 0.6)])  # the accuracy would choose the last one

    def scored(*_: Any, **__: Any) -> dict[str, Any]:
        accuracy, balanced = next(given)
        return {"n": 24, "accuracy": accuracy, "balanced_accuracy": balanced}

    monkeypatch.setattr(trainer, "_validate", scored)
    made = recipe(tmp_path, BALANCED, {"val": [{"dataset": "toy/Tones@v1", "split": "val"}]},
                  select={"metric": "balanced_accuracy"})  # fmt: skip
    train(made, tmp_path / "out", data=rows(), val_data=rows(), device="cpu")
    record = json.loads((tmp_path / "out" / "train.json").read_text(encoding="utf-8"))
    assert record["selected"] == {"epoch": 2, "step": 6}


def test_the_balanced_accuracy_is_that_of_scikit_learn(tmp_path: Path) -> None:
    metrics = pytest.importorskip("sklearn.metrics")
    made = recipe(tmp_path, BALANCED, {"val": [{"dataset": "toy/Tones@v1", "split": "val"}]},
                  select={"metric": "balanced_accuracy"}, epochs=1)  # fmt: skip
    data = rows()
    train(made, tmp_path / "out", data=data, val_data=data, device="cpu")
    line = json.loads((tmp_path / "out" / "val.jsonl").read_text(encoding="utf-8"))
    model = GraphModel.from_pretrained(tmp_path / "out" / "model")
    images = torch.stack([torch.from_numpy(np.array(i)).permute(2, 0, 1) for i in data["image"]])
    predicted = model(images=images)["logits"].argmax(-1).tolist()
    want = metrics.balanced_accuracy_score(data["label"], predicted)
    assert line["balanced_accuracy"] == pytest.approx(want)


@pytest.mark.parametrize(
    ("loss", "data", "message"),
    [
        ({"type": "l1", **BALANCED}, {}, "class_weight is for the cross_entropy and bce"),
        (BALANCED, {"sample": "balanced"}, "the same effect twice"),
        ({"type": "bce"}, {"sample": "balanced"}, "data.sample is for the cross_entropy"),
        ({"class_weight": [1, 0]}, {}, "greater than 0"),
        ({"class_weight": [1, float("inf")]}, {}, "finite"),
        ({"class_weight": "equal"}, {}, "balanced"),
        ({}, {"sample": "twice"}, "balanced"),
    ],
)
def test_a_wrong_recipe_is_refused(
    tmp_path: Path, loss: dict[str, Any], data: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        recipe(tmp_path, loss, data)
