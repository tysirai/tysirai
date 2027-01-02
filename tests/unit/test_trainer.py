"""Training from a recipe: the loss goes down, and a stopped run resumes exactly."""

from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch

pytest.importorskip("accelerate")
datasets = pytest.importorskip("datasets")
PIL = pytest.importorskip("PIL.Image")

import tysirai.packs.str.nodes  # noqa: E402, F401  (str.CTCTokenizer)
from tysirai.core.model import GraphModel  # noqa: E402
from tysirai.core.node import Node  # noqa: E402
from tysirai.core.registry import register_node  # noqa: E402
from tysirai.core.types import Port, Tensor  # noqa: E402
from tysirai.train.recipe import Recipe  # noqa: E402
from tysirai.train.trainer import TrainingError, git_blob, train  # noqa: E402


@register_node("traintest.Columns@1")
class Columns(Node):
    """Scores per image column: a linear layer over the pixels of each column, with dropout
    (so the random states matter for an exact resume)."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", "T", "K")}

    def __init__(self, height: int, classes: int) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(3 * height, classes)
        self.dropout = torch.nn.Dropout(0.1)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = inputs["images"].float() / 255
        b, c, h, w = x.shape
        columns = x.permute(0, 3, 1, 2).reshape(b, w, c * h)
        return {"logits": self.linear(self.dropout(columns))}


class _InfiniteGrad(torch.autograd.Function):
    """The identity forward, infinite gradients backward: an overflow in the backward pass."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        return x.clone()

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> torch.Tensor:
        return torch.full_like(grad, float("inf"))


@register_node("traintest.InfiniteGrad@1")
class InfiniteGrad(Columns):
    """Columns whose weights get infinite gradients while the loss stays finite."""

    def forward(self, **inputs: Any) -> dict[str, Any]:
        logits = super().forward(**inputs)["logits"]
        return {"logits": _InfiniteGrad.apply(logits)}


GRAPH = {
    "schema": "graph/1",
    "task": "str/recognition",
    "inputs": {"images": "image"},
    "nodes": {
        "cols": {"type": "traintest.Columns@1", "args": {"height": 4, "classes": 3},
                 "inputs": {"images": "images"}},
        "decode": {"type": "str.CTCTokenizer@1", "args": {"characters": "ab", "max_length": 8},
                   "inputs": {"logits": "cols:logits"}},
    },
    "outputs": {"text:labels": "decode:labels"},
}  # fmt: skip


def _data(n: int = 16) -> Any:
    """Images of 8 columns: a dark column pair is an `a`, a bright one a `b`; blank between."""
    torch.manual_seed(1)
    images, texts = [], []
    for i in range(n):
        text = ["ab", "ba", "aa", "bb"][i % 4]
        pixels = torch.full((4, 8, 3), 128, dtype=torch.uint8)
        for k, ch in enumerate(text):
            pixels[:, 1 + 4 * k : 3 + 4 * k] = 20 if ch == "a" else 240
        images.append(PIL.fromarray(pixels.numpy()))
        texts.append(text)
    return datasets.Dataset.from_dict({"image": images, "text": texts})


def _recipe(tmp_path: Path, **changes: Any) -> Recipe:
    (tmp_path / "graph.json").write_text(json.dumps(GRAPH), encoding="utf-8")
    data = {
        "recipe": "recipe/1",
        "model": str(tmp_path / "graph.json"),
        "data": {"train": [{"dataset": "toy/Text@v1", "split": "train"}]},
        "loss": {"type": "ctc", "logits": "cols:logits"},
        "optimizer": {"name": "adam", "lr": 0.1},
        "schedule": {"name": "cosine", "warmup_steps": 2},
        "steps": 200,
        "batch_size": 4,
        "checkpoint_every": 100,
    }
    return Recipe.model_validate({**data, **changes})


def _losses(out: Path) -> list[float]:
    lines = (out / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["loss"] for line in lines]


def test_the_loss_goes_down_and_the_model_reads_the_text(tmp_path: Path) -> None:
    out = tmp_path / "run"
    folder = train(_recipe(tmp_path), out, data=_data(), device="cpu")
    losses = _losses(out)
    assert len(losses) == 200 and sum(losses[-5:]) < 0.25 * sum(losses[:5])
    model = GraphModel.from_pretrained(folder).eval()
    rows = _data()
    images = torch.stack([torch.from_numpy(np.array(r["image"])).permute(2, 0, 1) for r in rows])
    with torch.no_grad():
        assert model(images=images)["text:labels"] == rows["text"]
    assert sorted(p.name for p in (out / "checkpoints").iterdir()) == [
        "step-000000100", "step-000000200"
    ]  # fmt: skip
    record = json.loads((out / "train.json").read_text(encoding="utf-8"))
    assert record["steps"] == 200
    assert not (folder / "training.json").exists()  # the data was given in code: no name
    assert record["graph_blob"] == git_blob((tmp_path / "graph.json").read_bytes())


def test_a_16_bit_image_is_refused_with_its_sample(tmp_path: Path) -> None:
    rows = _data(4)
    images = [*rows["image"][:3], PIL.fromarray(np.full((4, 8), 40000, np.uint16))]
    rows = datasets.Dataset.from_dict(
        {"sample_id": [f"train/{i}" for i in range(4)], "image": images, "text": rows["text"]}
    ).cast_column("image", datasets.Image())
    with pytest.raises(ValueError, match=r"^train/3 is not an 8-bit image .*40000"):
        train(_recipe(tmp_path, steps=2), tmp_path / "run", data=rows, device="cpu")


def test_a_stopped_run_resumes_exactly(tmp_path: Path) -> None:
    recipe = _recipe(tmp_path, steps=12, checkpoint_every=100)
    whole = train(recipe, tmp_path / "whole", data=_data(), device="cpu")
    train(recipe, tmp_path / "parts", data=_data(), device="cpu", stop_after=5)
    assert len(_losses(tmp_path / "parts")) == 5
    parts = train(recipe, tmp_path / "parts", data=_data(), device="cpu", resume=True)
    assert _losses(tmp_path / "parts") == _losses(tmp_path / "whole")
    a = GraphModel.from_pretrained(whole).state_dict()
    b = GraphModel.from_pretrained(parts).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("at", [5, 12])  # in the middle, and in the last step
def test_a_run_ended_by_a_signal_has_a_checkpoint_of_its_last_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, at: int
) -> None:
    import signal

    from tysirai import signals
    from tysirai.train import attempts, trainer

    recipe = _recipe(tmp_path, steps=12, checkpoint_every=100)
    whole = train(recipe, tmp_path / "whole", data=_data(), device="cpu")
    before, moved, calls = signal.getsignal(signal.SIGTERM), trainer._to, []

    def hit(*args: Any) -> Any:  # one batch per step, moved to the device in the step itself
        calls.append(1)  # (_images may read the batch of the next step ahead, #820)
        if len(calls) == at:
            signal.raise_signal(signal.SIGTERM)
        return moved(*args)

    out = tmp_path / "parts"
    monkeypatch.setattr(signals, "_may_wait", False)  # restored after the test
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        signals.exit_on_signals(wait=True)
        with monkeypatch.context() as patch:
            patch.setattr(trainer, "_to", hit)
            with pytest.raises(SystemExit) as err:
                train(recipe, out, data=_data(), device="cpu")
    finally:
        signal.signal(signal.SIGTERM, before)
    assert err.value.code == 143 and len(_losses(out)) == at
    assert [p.name for p in (out / "checkpoints").iterdir()] == [f"step-{at:09d}"]
    assert (attempts.read(out)[-1]["state"], attempts.read(out)[-1]["step"]) == ("cancelled", at)
    parts = train(recipe, out, data=_data(), device="cpu", resume=True)
    assert _losses(out) == _losses(tmp_path / "whole")
    a = GraphModel.from_pretrained(whole).state_dict()
    b = GraphModel.from_pretrained(parts).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_train_json_records_the_code_of_each_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.runs import provenance

    recipe = _recipe(tmp_path, steps=6, checkpoint_every=100)
    monkeypatch.setattr(provenance, "code", lambda: {"commit": "a" * 40, "dirty": True})
    train(recipe, tmp_path / "run", data=_data(), device="cpu", stop_after=3)
    monkeypatch.setattr(provenance, "code", lambda: {"commit": "b" * 40, "dirty": False})
    train(recipe, tmp_path / "run", data=_data(), device="cpu", resume=True)
    record = json.loads((tmp_path / "run" / "train.json").read_text(encoding="utf-8"))
    (outside,) = record["plugins"]  # the node of this test file (#734)
    assert outside["nodes"] == ["traintest.Columns@1"] and len(outside["sha256"]) == 64
    assert record["code"] == {"commit": "b" * 40, "dirty": False}  # the code that finished
    assert [a["code"]["dirty"] for a in record["attempts"]] == [True, False]
    assert all(a["started"] for a in record["attempts"])
    assert "packages" in record["environment"]
    train(recipe, tmp_path / "run2", data=_data(), device="cpu")  # one attempt, from step 0
    record = json.loads((tmp_path / "run2" / "train.json").read_text(encoding="utf-8"))
    assert len(record["attempts"]) == 1 and record["code"]["dirty"] is False


def test_the_end_of_each_attempt_is_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.train import attempts, trainer

    recipe, out = _recipe(tmp_path, steps=6, checkpoint_every=100), tmp_path / "run"
    train(recipe, out, data=_data(), device="cpu", stop_after=2)
    finite = math.isfinite

    def fails(at: BaseException) -> None:
        calls = iter([True])

        def check(value: float) -> bool:
            if next(calls, False):
                return finite(value)
            raise at

        monkeypatch.setattr(trainer.math, "isfinite", check)
        with pytest.raises(type(at)):
            train(recipe, out, data=_data(), device="cpu", resume=True)
        monkeypatch.setattr(trainer.math, "isfinite", finite)

    fails(RuntimeError("cannot read /home/me/secret\nsecond line"))
    fails(SystemExit(143))
    with (out / attempts.FILE).open("a", encoding="utf-8") as f:  # a killed attempt, cut line
        f.write(json.dumps({"started": "2026-12-27T00:00:00+00:00", "code": {}}) + '\n{"fini')
    said: list[str] = []
    train(recipe, out, data=_data(), device="cpu", resume=True, progress=said.append)

    made = attempts.read(out)
    assert [a["state"] for a in made] == ["stopped", "failed", "cancelled", "unknown", "done"]
    assert [(a["from_step"], a["step"]) for a in made if "step" in a] == [
        (0, 2),
        (2, 3),
        (2, 3),
        (2, 6),
    ]
    assert made[1]["error"] == {
        "type": "RuntimeError",
        "message": "cannot read /home/me/secret",
        "category": "unexpected",
    }
    assert "second line" in (out / attempts.ERROR_FILE).read_text(encoding="utf-8")
    assert any(line.startswith("last attempt: unknown") for line in said)
    text = (out / "train.json").read_text(encoding="utf-8")
    assert "secret" not in text  # published: the type of the error only
    published = json.loads(text)["attempts"]
    assert [a["state"] for a in published] == [a["state"] for a in made]
    assert published[1]["error"] == "RuntimeError"


def test_a_failure_before_the_first_step_is_recorded_and_can_start_again(tmp_path: Path) -> None:
    from tysirai.train import attempts

    recipe, out = _recipe(tmp_path, steps=2), tmp_path / "run"
    graph = tmp_path / "graph.json"
    text = graph.read_text(encoding="utf-8")
    graph.write_text("{", encoding="utf-8")
    with pytest.raises(Exception):  # noqa: B017
        train(recipe, out, data=_data(), device="cpu")
    assert attempts.read(out)[0]["state"] == "failed"
    graph.write_text(text, encoding="utf-8")
    train(recipe, out, data=_data(), device="cpu")  # no resume: the folder holds no run
    assert [a["state"] for a in attempts.read(out)] == ["failed", "done"]


def test_resume_refuses_a_changed_graph_file(tmp_path: Path) -> None:
    recipe = _recipe(tmp_path, steps=12, checkpoint_every=100)
    out = tmp_path / "run"
    train(recipe, out, data=_data(), device="cpu", stop_after=5)
    graph = tmp_path / "graph.json"
    graph.write_text(graph.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(TrainingError, match="changed since the run started"):
        train(recipe, out, data=_data(), device="cpu", resume=True)


def test_resume_refuses_a_hosted_run_that_now_resolves_to_a_graph_file(tmp_path: Path) -> None:
    recipe = _recipe(tmp_path, steps=12, checkpoint_every=100)
    out = tmp_path / "run"
    train(recipe, out, data=_data(), device="cpu", stop_after=5)
    (out / "graph.blob").write_text(f"hosted:{recipe.model}\n", encoding="utf-8")
    with pytest.raises(TrainingError, match="changed since the run started"):
        train(recipe, out, data=_data(), device="cpu", resume=True)


def test_a_fresh_start_drops_the_init_counts_of_a_failed_attempt(tmp_path: Path) -> None:
    out = tmp_path / "run"
    out.mkdir()
    (out / "init_drawn.json").write_text('{"head": 2}\n', encoding="utf-8")  # no checkpoint
    train(_recipe(tmp_path, steps=2), out, data=_data(), device="cpu", resume=True)
    assert not (out / "init_drawn.json").exists()
    assert "init_drawn" not in json.loads((out / "train.json").read_text(encoding="utf-8"))


def test_a_run_started_without_graph_blob_records_none(tmp_path: Path) -> None:
    recipe = _recipe(tmp_path, steps=12, checkpoint_every=100)
    out = tmp_path / "run"
    train(recipe, out, data=_data(), device="cpu", stop_after=5)
    (out / "graph.blob").unlink()  # as a run started before graph.blob existed
    train(recipe, out, data=_data(), device="cpu", resume=True)
    assert "graph_blob" not in json.loads((out / "train.json").read_text(encoding="utf-8"))


def _module_recipe(tmp_path: Path, node_type: str, **changes: Any) -> Recipe:
    """A recipe whose graph has its network in the module `net` of the Design tab."""
    from tysirai import modules
    from tysirai.core.schema import GraphDocument

    net = {**GRAPH["nodes"]["cols"], "type": node_type, "inputs": {"images": "x"}}
    part = {"schema": "graph/1", "inputs": {"x": "image"}, "nodes": {"cols": net},
            "outputs": {"logits": "cols:logits"}}  # fmt: skip
    graph = GraphDocument.model_validate(part)
    source = modules.write("net", graph, {"classes": ["cols.classes"]}, "").source
    recipe = _recipe(tmp_path, loss={"type": "ctc", "logits": "body__cols:logits"}, **changes)
    nodes = {
        "body": {"type": "graph", "source": source, "args": {"classes": 3},
                 "inputs": {"x": "images"}},
        "decode": {**GRAPH["nodes"]["decode"], "inputs": {"logits": "body:logits"}},
    }  # fmt: skip
    (tmp_path / "graph.json").write_text(json.dumps({**GRAPH, "nodes": nodes}), encoding="utf-8")
    return recipe


def test_a_graph_with_a_module_is_trained(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai import modules

    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    recipe = _module_recipe(tmp_path, "traintest.Columns@1", steps=12)
    out = tmp_path / "run"
    train(recipe, out, data=_data(), device="cpu", stop_after=5)
    folder = train(recipe, out, data=_data(), device="cpu", resume=True)
    record = json.loads((out / "train.json").read_text(encoding="utf-8"))
    assert record["modules"] == {"body": "module://net@v1"}
    for file in modules.root().rglob("*.json"):  # the saved model does not need it
        file.unlink()
    assert set(GraphModel.from_pretrained(folder).graph.nodes) == {"body__cols", "decode"}
    with pytest.raises(ValueError, match="no module module://net@v1 on this machine"):
        train(recipe, tmp_path / "again", data=_data(), device="cpu")


def test_code_in_a_module_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai.core.model import UntrustedCodeError

    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    recipe = _module_recipe(tmp_path, "some_package.Net", steps=1)
    with pytest.raises(UntrustedCodeError, match=r"some_package\.Net"):
        train(recipe, tmp_path / "run", data=_data(), device="cpu")


def test_recipes_that_do_not_fit_are_refused(tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match="no output"):
        train(_recipe(tmp_path, loss={"type": "ctc", "logits": "cols:nothing"}), tmp_path / "a",
              data=_data(), device="cpu")  # fmt: skip
    with pytest.raises(TrainingError, match="fewer than one batch"):
        train(_recipe(tmp_path, batch_size=64), tmp_path / "b", data=_data(), device="cpu")
    train(_recipe(tmp_path, steps=1), tmp_path / "c", data=_data(), device="cpu")
    with pytest.raises(TrainingError, match="not empty"):
        train(_recipe(tmp_path, steps=1), tmp_path / "c", data=_data(), device="cpu")
    with pytest.raises(ValueError, match="node:port"):
        _recipe(tmp_path, loss={"type": "ctc", "logits": "cols"})


def test_a_loss_that_is_not_finite_stops_before_the_step(tmp_path: Path) -> None:
    from tysirai.train import trainer

    real = trainer.make_loss

    def nan_loss(*args: Any, **kwargs: Any) -> Any:
        loss = real(*args, **kwargs)
        return lambda *a: loss(*a) * float("nan")

    def no_step(*a: Any, **k: Any) -> None:
        raise AssertionError("the optimizer stepped on a NaN loss")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(trainer, "make_loss", nan_loss)
        mp.setattr(torch.optim.Adam, "step", no_step)
        with pytest.raises(TrainingError, match="step 1: the loss is nan"):
            train(_recipe(tmp_path, steps=3), tmp_path / "run", data=_data(), device="cpu")


def test_weights_that_are_not_finite_are_never_saved(tmp_path: Path) -> None:
    graph = json.loads(json.dumps(GRAPH))
    graph["nodes"]["cols"]["type"] = "traintest.InfiniteGrad@1"
    out = tmp_path / "run"
    recipe = _recipe(tmp_path, steps=1, checkpoint_every=100)
    (tmp_path / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    with pytest.raises(TrainingError, match="step 1: some weights are not finite"):
        train(recipe, out, data=_data(), device="cpu")
    assert math.isfinite(_losses(out)[0])  # the loss gave no sign of it
    assert not (out / "model").exists() and not (out / "checkpoints").exists()


def test_the_finite_check_reads_buffers_and_every_process() -> None:
    from types import SimpleNamespace

    from tysirai.train.trainer import _check_finite

    one = SimpleNamespace(device=torch.device("cpu"), num_processes=1)
    model = torch.nn.BatchNorm1d(2)
    _check_finite(model, 1, one)
    model.running_var.fill_(float("nan"))  # a persistent buffer, not a parameter
    with pytest.raises(TrainingError, match="step 1: some weights are not finite"):
        _check_finite(model, 1, one)
    model.running_var.fill_(1.0)
    # another process found NaN weights: this one, with finite weights, raises as well
    other = SimpleNamespace(device=torch.device("cpu"), num_processes=2,
                            reduce=lambda flag, reduction: flag + 1)  # fmt: skip
    with pytest.raises(TrainingError, match="step 3"):
        _check_finite(model, 3, other)


def test_the_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from typer.testing import CliRunner

    import tysirai
    from tysirai.cli.main import app

    recipe = _recipe(tmp_path, steps=2)
    path = tmp_path / "recipe.json"
    path.write_text(recipe.model_dump_json(), encoding="utf-8")
    monkeypatch.setattr("tysirai.train.trainer._data", lambda splits, recipe, lists: _data())
    result = CliRunner().invoke(
        app, ["train", str(path), "--out", str(tmp_path / "run"), "--device", "cpu"]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "run" / "model" / "config.json").is_file()
    assert callable(tysirai.train)  # tysirai.train(recipe, out) is the same function
    test = [
        "train",
        str(path),
        "--out",
        str(tmp_path / "test"),
        "--device",
        "cpu",
        "--overfit",
        "1",
    ]
    result = CliRunner().invoke(app, [*test, "--stop-after", "3"])  # #1101
    assert result.exit_code == 0 and "in 3 steps" in result.output, result.output
    assert not (tmp_path / "test" / "model").exists()
    assert CliRunner().invoke(app, [*test, "--check"]).exit_code == 2


@register_node("traintest.Classes@1")
class Classes(Node):
    """Two classes from the mean colour of an image: dark (0) or bright (1)."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {
        "logits": Tensor("B", 2),
        "score": Tensor("B", semantic="age.real"),
    }

    def __init__(self) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(3, 2)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        logits = self.linear(inputs["images"].float().mean(dim=(2, 3)) / 255)
        return {"logits": logits, "score": logits.argmax(1).float()}


def test_cross_entropy_on_class_ids(tmp_path: Path) -> None:
    graph = {
        "schema": "graph/1",
        "inputs": {"images": "image"},
        "nodes": {"cls": {"type": "traintest.Classes@1", "inputs": {"images": "images"}}},
        "outputs": {"age:score": "cls:score"},
    }
    (tmp_path / "classes.json").write_text(json.dumps(graph), encoding="utf-8")
    images = [PIL.fromarray(np.full((4, 4, 3), 20 if i % 2 == 0 else 240, np.uint8))
              for i in range(8)]  # fmt: skip
    rows = datasets.Dataset.from_dict({"image": images, "label": [i % 2 for i in range(8)]})
    recipe = _recipe(tmp_path, model=str(tmp_path / "classes.json"),
                     loss={"type": "cross_entropy", "logits": "cls:logits"},
                     data={"train": [{"dataset": "toy/Text@v1", "split": "train"}],
                           "target": "label"},
                     steps=60, checkpoint_every=100)  # fmt: skip
    train(recipe, tmp_path / "run", data=rows, device="cpu")
    losses = _losses(tmp_path / "run")
    assert sum(losses[-5:]) < 0.5 * sum(losses[:5])
    # smoothed targets of 0.8 and 0.2 (#822): the loss cannot fall below their entropy
    assert recipe.loss is not None
    recipe.loss.label_smoothing = 0.4
    train(recipe, tmp_path / "smooth", data=rows, device="cpu")
    floor = -(0.8 * math.log(0.8) + 0.2 * math.log(0.2))
    assert min(losses) < floor <= min(_losses(tmp_path / "smooth")) + 1e-6


def test_a_ctc_target_longer_than_the_frames_is_refused(tmp_path: Path) -> None:

    rows = _data(4).map(lambda r: {"text": "aaaaa"})  # 5 + 4 repeats > 8 frames
    with pytest.raises(TrainingError, match="it needs 9 frames"):
        train(_recipe(tmp_path, steps=1), tmp_path / "run", data=rows, device="cpu")


def test_resume_edge_cases(tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match="stop_after"):
        train(_recipe(tmp_path), tmp_path / "a", data=_data(), device="cpu", stop_after=0)
    out = tmp_path / "b"  # steps logged before a first checkpoint, then the process died
    out.mkdir()
    (out / "log.jsonl").write_text('{"step": 1, "loss": 1.0, "lr": 0.1}\n', encoding="utf-8")
    train(_recipe(tmp_path, steps=3), out, data=_data(), device="cpu", resume=True)
    assert [json.loads(x)["step"] for x in (out / "log.jsonl").read_text().splitlines()] == [
        1,
        2,
        3,
    ]


def test_the_log_is_cut_at_the_checkpoint(tmp_path: Path) -> None:
    from tysirai.train.trainer import _cut_log

    log = tmp_path / "log.jsonl"
    log.write_text('{"step": 1}\n{"step": 2}\n{"step": 3, "lo', encoding="utf-8")
    _cut_log(log, 2)  # the interrupted record of step 3 is dropped without being read
    assert log.read_text(encoding="utf-8") == '{"step": 1}\n{"step": 2}\n'
    log.write_text('{"step": 1}\nbroken\n', encoding="utf-8")
    with pytest.raises(TrainingError, match="line 2"):
        _cut_log(log, 2)


def test_a_malformed_recipe_file_is_a_value_error(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("steps: [1, 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a valid YAML"):
        Recipe.load(path)


def test_two_runs_with_different_precisions_in_one_process(tmp_path: Path) -> None:
    train(_recipe(tmp_path, steps=1), tmp_path / "a", data=_data(), device="cpu")
    train(_recipe(tmp_path, steps=1, precision="bf16"), tmp_path / "b", data=_data(), device="cpu")
    assert (tmp_path / "b" / "model").is_dir()


def test_resume_refuses_a_changed_recipe(tmp_path: Path) -> None:
    recipe = _recipe(tmp_path, steps=4)
    train(recipe, tmp_path / "run", data=_data(), device="cpu", stop_after=2)
    with pytest.raises(TrainingError, match=r"differs from the run in \['seed'\]"):
        train(_recipe(tmp_path, steps=4, seed=1), tmp_path / "run", data=_data(), device="cpu",
              resume=True)  # fmt: skip
    train(recipe, tmp_path / "run", data=_data(), device="cpu", resume=True)


def test_a_resume_may_add_the_flag_of_a_scored_validation_split(tmp_path: Path) -> None:
    recipe = _recipe(tmp_path, steps=4)
    train(recipe, tmp_path / "run", data=_data(), device="cpu", stop_after=2)
    flagged = recipe.model_copy(
        update={"data": recipe.data.model_copy(update={"val_on_test": True})}
    )
    train(flagged, tmp_path / "run", data=_data(), device="cpu", resume=True)
    saved = json.loads((tmp_path / "run" / "recipe.json").read_text(encoding="utf-8"))
    assert saved["data"]["val_on_test"] is True  # the run says what was permitted
    train(recipe, tmp_path / "whole", data=_data(), device="cpu")
    logs = [(tmp_path / r / "log.jsonl").read_text(encoding="utf-8") for r in ("run", "whole")]
    assert [json.loads(x)["loss"] for x in logs[0].splitlines()] == [
        json.loads(x)["loss"] for x in logs[1].splitlines()
    ]


def test_filter_targets_keeps_what_the_decoder_reads(tmp_path: Path) -> None:
    from tysirai.train.losses import LossError, target_filter

    texts = ["ab", "a-b", "AB", "abababababa", "aaaaa"]  # aaaaa needs 9 frames, the model has 8
    rows = _data(5).map(lambda r, i: {"text": texts[i]}, with_indices=True)
    messages: list[str] = []
    recipe = _recipe(tmp_path, steps=1, batch_size=2,
                     data={"train": [{"dataset": "toy/Text@v1", "split": "train"}],
                           "filter_targets": True},
                     optimizer={"name": "adadelta", "lr": 1.0, "rho": 0.95,
                                "eps": 1e-8})  # fmt: skip
    train(recipe, tmp_path / "run", data=rows, device="cpu", progress=messages.append)
    assert "filter_targets: kept 2 of 5 samples" in messages  # a-b, 11 > 8 characters, aaaaa
    model = GraphModel(GRAPH)
    with pytest.raises(LossError, match="ctc loss only"):
        target_filter("cross_entropy", model, "cols:logits")


def test_filter_targets_counts_the_frames_of_each_image(tmp_path: Path) -> None:
    wide = _data(1)["image"][0]  # 8 columns
    narrow = PIL.fromarray(np.full((4, 4, 3), 128, dtype=np.uint8))  # 4 columns
    rows = datasets.Dataset.from_dict(
        {"image": [wide, narrow, narrow], "text": ["ab", "ab", "aaa"]}  # aaa needs 5 frames
    )
    messages: list[str] = []
    recipe = _recipe(tmp_path, steps=1, batch_size=1,
                     data={"train": [{"dataset": "toy/Text@v1", "split": "train"}],
                           "filter_targets": True})  # fmt: skip
    train(recipe, tmp_path / "run", data=rows, device="cpu", progress=messages.append)
    assert "filter_targets: kept 2 of 3 samples" in messages  # 8 frames would keep aaa


def test_filter_targets_keeps_the_frames_when_a_transform_crops(tmp_path: Path) -> None:
    rows = _data(4).map(lambda r: {"text": "ababa"})  # 5 frames: fits 8 columns, not 4
    recipe = _recipe(tmp_path, steps=2, batch_size=2,
                     data={"train": [{"dataset": "toy/Text@v1", "split": "train"}],
                           "resize": [4, 8], "filter_targets": True,
                           "augment": {"transforms": [{"name": "RandomCrop",
                                                       "args": {"size": [4, 4]}}]}})  # fmt: skip
    train(recipe, tmp_path / "run", data=rows, device="cpu")  # the loss would refuse 4 frames


def test_recipe_transforms_must_give_a_uint8_image(tmp_path: Path) -> None:
    from tysirai.train.trainer import _augment

    to_image = {"transforms": [{"name": "ToPILImage", "args": {}}]}
    train_data = [{"dataset": "toy/Text@v1", "split": "train"}]
    recipe = _recipe(tmp_path, data={"train": train_data, "augment": to_image})
    with pytest.raises(TrainingError, match="must give a tensor"):
        _augment(torch.zeros(3, 4, 8, dtype=torch.uint8), recipe, row=0, epoch=0)
    blur = {"name": "GaussianBlur", "args": {"kernel_size": 9}}  # more than the image height
    for bad, match in [({"name": "Grayscale", "args": {}}, "must give a tensor"),
                       (blur, "cannot be applied")]:  # fmt: skip
        recipe = _recipe(tmp_path, data={"train": train_data, "augment": {"transforms": [bad]}})
        with pytest.raises(TrainingError, match=match):
            _augment(torch.zeros(3, 4, 8, dtype=torch.uint8), recipe, row=0, epoch=0)


def test_recipe_transforms_leave_the_accelerator_random_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seeded: list[str] = []
    monkeypatch.setattr(torch, "manual_seed", lambda s: seeded.append("all"))
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda s: seeded.append("cuda"))
    from tysirai.train.trainer import _augment

    rotate = {"transforms": [{"name": "RandomRotation", "args": {"degrees": 10}}]}
    train_data = [{"dataset": "toy/Text@v1", "split": "train"}]
    recipe = _recipe(tmp_path, data={"train": train_data, "augment": rotate})
    _augment(torch.zeros(3, 4, 8, dtype=torch.uint8), recipe, row=0, epoch=0)
    assert seeded == []  # torch.manual_seed would reseed CUDA too


def test_a_checkpoint_saves_weights_that_share_storage(tmp_path: Path) -> None:
    from tysirai.train import checkpoint

    class Tied(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            flat = torch.nn.Parameter(torch.arange(6.0))
            self.a = torch.nn.Parameter(flat.data[:3])  # two views of one buffer, as cuDNN does
            self.b = torch.nn.Parameter(flat.data[3:])

    model = Tied()
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    folder = checkpoint.save(tmp_path, 1, model, opt, sched)
    other = Tied()
    with torch.no_grad():
        other.a.zero_()
    assert checkpoint.load(folder, other, opt, sched) == 1
    assert torch.equal(other.a, torch.tensor([0.0, 1.0, 2.0]))


def test_the_curves_go_to_mlflow_and_a_resume_logs_into_the_same_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("mlflow")
    from mlflow.tracking import MlflowClient

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}")
    recipe = _recipe(tmp_path, steps=6)
    out = tmp_path / "run"
    train(recipe, out, data=_data(), device="cpu", stop_after=3, track="mlflow")
    run_id = json.loads((out / "mlflow.json").read_text(encoding="utf-8"))["run_id"]
    said: list[str] = []
    train(recipe, out, data=_data(), device="cpu", resume=True, progress=said.append)
    assert any("resuming the MLflow curves" in m for m in said)  # without --track again
    assert json.loads((out / "mlflow.json").read_text(encoding="utf-8"))["run_id"] == run_id
    client = MlflowClient()
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED" and run.info.run_name == "run"
    assert run.data.params["optimizer.lr"] == "0.1" and run.data.params["steps"] == "6"
    losses = client.get_metric_history(run_id, "loss")
    assert sorted({m.step for m in losses}) == [1, 2, 3, 4, 5, 6]
    logged = {m.step: m.value for m in losses}
    assert [logged[s] for s in range(1, 7)] == _losses(out)
    with pytest.raises(TrainingError, match="expected mlflow"):
        train(recipe, tmp_path / "other", data=_data(), device="cpu", track="tensorboard")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:9")  # nothing answers there
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "2")
    said = []
    folder = train(recipe, tmp_path / "down", data=_data(), device="cpu", track="mlflow",
                   progress=said.append)  # fmt: skip
    assert folder.is_dir() and any("without the curves" in m for m in said)


@register_node("traintest.NanColumns@1")
class NanColumns(Columns):
    """Columns whose scores are NaN: the node that a NaN loss names."""

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"logits": super().forward(**inputs)["logits"] * float("nan")}


def test_a_nan_loss_names_the_node_and_the_rows(tmp_path: Path) -> None:
    graph = json.loads(json.dumps(GRAPH))
    graph["nodes"]["cols"]["type"] = "traintest.NanColumns@1"
    recipe = _recipe(tmp_path, steps=3)
    (tmp_path / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    with pytest.raises(TrainingError) as caught:
        train(recipe, tmp_path / "run", data=_data(), device="cpu")
    message = str(caught.value)
    assert message.startswith("step 1: the loss is nan") and "node 'cols' (traintest." in message
    rows = message.split("its rows: ")[1].split(", ")
    assert len(rows) == 4 and all(0 <= int(r) < 16 for r in rows)  # the batch, by row number


@pytest.fixture
def compiled(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """`Module.compile` with a backend that runs the graphs as they are and counts the calls: no
    C++ compiler is needed."""
    made: list[int] = []

    def backend(graph: Any, examples: Any) -> Any:
        def run(*args: Any) -> Any:
            made.append(1)
            return graph(*args)

        return run

    real = torch.nn.Module.compile
    monkeypatch.setattr(torch.nn.Module, "compile", lambda self, **_: real(self, backend=backend))
    return made


def test_a_compiled_run_goes_on_without_it_and_the_other_way_round(
    tmp_path: Path, compiled: list[int]
) -> None:
    """#1100: the names and the values of the weights are those of a run without `compile`."""
    fields = {"steps": 12, "checkpoint_every": 100, "ema": {"decay": 0.9}}
    plain = _recipe(tmp_path, **fields)
    fast = _recipe(tmp_path, **fields, compile=["cols"])
    want = GraphModel.from_pretrained(train(plain, tmp_path / "whole", data=_data(), device="cpu"))
    assert not compiled
    for name, first, then in (("a", fast, plain), ("b", plain, fast)):
        out = tmp_path / name
        train(first, out, data=_data(), device="cpu", stop_after=5)
        before = len(compiled)
        folder = train(then, out, data=_data(), device="cpu", resume=True)
        assert (len(compiled) > before) == (then is fast)
        assert _losses(out) == pytest.approx(_losses(tmp_path / "whole"), rel=1e-5)
        got = GraphModel.from_pretrained(folder).state_dict()
        assert list(got) == list(want.state_dict())
        for key, value in want.state_dict().items():
            torch.testing.assert_close(got[key], value, rtol=1e-4, atol=1e-5)
        record = json.loads((out / "train.json").read_text(encoding="utf-8"))
        assert record.get("compile") == (["cols"] if then is fast else None)
        assert record["environment"]["libraries"]["torch"] == torch.__version__


@pytest.mark.skipif(
    shutil.which("cl" if os.name == "nt" else "g++") is None, reason="needs a C++ compiler"
)
def test_the_real_compiler_gives_the_same_model(tmp_path: Path) -> None:
    """The dropout of the node too: the default of the compiler draws other random numbers."""
    models = []
    for name, nodes in (("plain", []), ("compiled", ["cols"])):
        recipe = _recipe(tmp_path, steps=12, checkpoint_every=100, compile=nodes)
        models.append(train(recipe, tmp_path / name, data=_data(), device="cpu"))
    assert _losses(tmp_path / "compiled") == pytest.approx(_losses(tmp_path / "plain"), rel=1e-5)
    plain, compiled = (GraphModel.from_pretrained(m).state_dict() for m in models)
    for key, value in plain.items():
        torch.testing.assert_close(compiled[key], value, rtol=1e-4, atol=1e-5)


def test_a_node_that_cannot_be_compiled_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(TrainingError, match=r"compile: the graph has no node \['none'\]"):
        train(_recipe(tmp_path, compile=["none"]), tmp_path / "a", data=_data(), device="cpu")
    spare = {**GRAPH, "nodes": {**GRAPH["nodes"], "spare": GRAPH["nodes"]["cols"]}}
    (tmp_path / "spare.json").write_text(json.dumps(spare), encoding="utf-8")
    unread = _recipe(tmp_path, model=str(tmp_path / "spare.json"), compile=["cols", "spare"])
    with pytest.raises(TrainingError, match=r"no output reads the nodes \['spare'\]"):
        train(unread, tmp_path / "d", data=_data(), device="cpu")

    def broken(graph: Any, examples: Any) -> Any:
        raise RuntimeError("no compiler")

    real = torch.nn.Module.compile
    monkeypatch.setattr(torch.nn.Module, "compile", lambda self, **_: real(self, backend=broken))
    recipe = _recipe(tmp_path, compile=["cols"], ema={"decay": 0.9})
    with pytest.raises(RuntimeError, match=r"(?s)node 'cols' .* failed: .*no compiler"):
        train(recipe, tmp_path / "b", data=_data(), device="cpu")
    # a test of the recipe does not compile
    train(recipe, tmp_path / "c", data=_data(), device="cpu", overfit=1, stop_after=2)


@register_node("traintest.NanGrad@1")
class NanGrad(Columns):
    """Columns whose backward pass gives a NaN while the loss is finite: 0 times infinity."""

    def forward(self, **inputs: Any) -> dict[str, Any]:
        logits = super().forward(**inputs)["logits"]
        return {"logits": logits + (logits * 0).sqrt() * 0}


def _written(out: Path) -> set[str]:
    return {p.name for p in out.iterdir()}


@pytest.mark.parametrize("batches", [1, 2])
def test_overfit_tells_right_targets_from_wrong_ones(tmp_path: Path, batches: int) -> None:
    """#1101: wrong targets are those that the images do not decide: the same image has several."""
    recipe = _recipe(tmp_path, seeds=[3, 4], schedule={"name": "cosine", "warmup_steps": 5000})
    rows, found = _data(), {}
    wrong = datasets.Dataset.from_dict(
        {"image": [rows[0]["image"]] * 16, "text": rows["text"]}
    ).cast_column("image", datasets.Image())
    for name, data in (("right", rows), ("wrong", wrong)):
        said: list[str] = []
        out = tmp_path / name
        assert (
            train(recipe, out, data=data, device="cpu", overfit=batches, progress=said.append)
            == out
        )
        found[name] = json.loads((out / "test.json").read_text(encoding="utf-8"))
        assert found[name]["done"] and found[name]["steps"] == len(_losses(out)) == 200
        assert any("did not learn" in line for line in said) == (name == "wrong")
        assert not _written(out) & {"model", "checkpoints", "train.json", "val.jsonl"}
    assert found["right"]["loss"]["last"] < 0.25 * found["right"]["loss"]["first"]
    for one in (recipe, _recipe(tmp_path)):  # with several seeds and with one
        with pytest.raises(TrainingError, match="holds a test of a recipe"):
            train(one, tmp_path / "right", data=rows, device="cpu", resume=True)


def test_overfit_reads_the_rows_of_the_first_batches(tmp_path: Path) -> None:
    from tysirai.train.trainer import _first_batches

    rows = datasets.Dataset.from_dict({"text": ["a"] * 60 + ["b"] * 4, "n": list(range(64))})
    recipe = _recipe(tmp_path, batch_size=32)
    order = torch.randperm(64, generator=torch.Generator().manual_seed(0))
    assert _first_batches(rows, recipe, 1, False)["n"] == order[:32].tolist()
    assert _first_batches(rows, recipe, 1, True)["text"].count("b") > 8  # data.sample: balanced
    with pytest.raises(TrainingError, match="3 batches need 96 rows, there are 64"):
        _first_batches(rows, recipe, 3, False)


def test_detect_anomaly_names_the_operation(tmp_path: Path) -> None:
    graph = json.loads(json.dumps(GRAPH))
    graph["nodes"]["cols"]["type"] = "traintest.NanGrad@1"
    recipe = _recipe(tmp_path)
    (tmp_path / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    with (
        pytest.warns(UserWarning, match="SqrtBackward0"),
        pytest.raises(TrainingError, match=r"step 1: the backward pass of SqrtBackward0"),
    ):
        train(recipe, tmp_path / "nan", data=_data(), device="cpu", detect_anomaly=True)
    test = json.loads((tmp_path / "nan" / "test.json").read_text(encoding="utf-8"))
    assert test == {"overfit": None, "detect_anomaly": True, "done": False}
    assert not torch.is_anomaly_enabled()

    graph["nodes"]["cols"]["type"] = "traintest.NanColumns@1"  # of the forward pass: as in a run
    (tmp_path / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    with pytest.raises(TrainingError, match="node 'cols'"), pytest.warns(UserWarning):
        train(recipe, tmp_path / "forward", data=_data(), device="cpu", detect_anomaly=True)

    (tmp_path / "graph.json").write_text(json.dumps(GRAPH), encoding="utf-8")
    plain = train(recipe, tmp_path / "plain", data=_data(), device="cpu", stop_after=4)
    out = train(
        recipe, tmp_path / "ok", data=_data(), device="cpu", stop_after=4, detect_anomaly=True
    )
    assert _losses(out) == _losses(plain)  # the training of the recipe
    assert "model" not in _written(out) and "checkpoints" not in _written(out)


@pytest.mark.parametrize(
    ("given", "error"),
    [
        ({"overfit": 0}, "1 or more"),
        ({"overfit": 1, "resume": True}, "no resume or track"),
        ({"detect_anomaly": True, "track": "mlflow"}, "no resume or track"),
        ({"overfit": 5}, "5 batches need 20 rows, there are 16"),
    ],
)
def test_a_test_that_cannot_run_is_refused(
    tmp_path: Path, given: dict[str, Any], error: str
) -> None:
    with pytest.raises(TrainingError, match=error):
        train(_recipe(tmp_path), tmp_path / "run", data=_data(), device="cpu", **given)


def test_a_checkpoint_in_the_middle_that_is_held_does_not_stop_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Windows refuses to rename a folder while another program reads a file in it (#941)."""
    from tysirai.train import checkpoint

    recipe = _recipe(tmp_path, steps=6, checkpoint_every=2)
    train(recipe, tmp_path / "whole", data=_data(), device="cpu")
    real, held = checkpoint.replace, {"step-000000002"}

    def refuse(source: Path, target: Path, seconds: float) -> None:
        if target.name in held:
            raise PermissionError(13, "held")
        real(source, target, seconds)

    monkeypatch.setattr(checkpoint, "replace", refuse)
    said: list[str] = []
    train(recipe, tmp_path / "run", data=_data(), device="cpu", progress=said.append)
    folder = tmp_path / "run" / "checkpoints"
    assert sorted(p.name for p in folder.iterdir()) == ["step-000000004", "step-000000006"]
    assert _losses(tmp_path / "run") == _losses(tmp_path / "whole")
    assert any("no checkpoint" in s and "virus scanner" in s for s in said)
    held.add("step-000000006")  # the last one is needed
    with pytest.raises(checkpoint.HeldCheckpointError, match="step-000000006"):
        train(recipe, tmp_path / "last", data=_data(), device="cpu")


def test_a_checkpoint_that_cannot_be_replaced_is_kept(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.train import checkpoint

    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    schedule = torch.optim.lr_scheduler.ConstantLR(optimizer)
    first = checkpoint.save(tmp_path, 1, model, optimizer, schedule)
    before = (first / checkpoint.WEIGHTS).read_bytes()
    real = checkpoint.replace

    def refuse(source: Path, target: Path, seconds: float) -> None:
        if source.suffix == ".tmp":
            raise PermissionError(13, "held")
        real(source, target, seconds)

    def refuse_both(source: Path, target: Path, seconds: float) -> None:
        if target == first:
            raise PermissionError(13, "held")
        real(source, target, seconds)

    with monkeypatch.context() as patch, torch.no_grad():
        patch.setattr(checkpoint, "replace", refuse)
        model.weight.add_(1)
        with pytest.raises(checkpoint.HeldCheckpointError):
            checkpoint.save(tmp_path, 1, model, optimizer, schedule)
        assert (first / checkpoint.WEIGHTS).read_bytes() == before
        # the first one can not be put back either, and then the next save fails too
        patch.setattr(checkpoint, "replace", refuse_both)
        with pytest.raises(checkpoint.HeldCheckpointError):
            checkpoint.save(tmp_path, 1, model, optimizer, schedule)
        assert not first.exists()
        patch.setattr(checkpoint, "replace", refuse)
        with pytest.raises(checkpoint.HeldCheckpointError):
            checkpoint.save(tmp_path, 1, model, optimizer, schedule)
        assert (first / checkpoint.WEIGHTS).read_bytes() == before
    checkpoint.save(tmp_path, 1, model, optimizer, schedule)
    assert (first / checkpoint.WEIGHTS).read_bytes() != before
    assert [p.name for p in tmp_path.iterdir()] == ["step-000000001"]


def _steps(run: Path) -> list[int]:
    return sorted(int(p.name[5:]) for p in (run / "checkpoints").iterdir())


def test_a_run_is_resumed_with_another_number_of_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.train import checkpoint

    whole = _recipe(tmp_path, steps=12, checkpoint_every=2)
    train(whole, tmp_path / "whole", data=_data(), device="cpu")
    out = tmp_path / "run"
    train(whole, out, data=_data(), device="cpu", stop_after=8)
    assert _steps(out) == [2, 4, 6, 8]
    fewer = _recipe(tmp_path, steps=12, checkpoint_every=2, checkpoint_keep=2)
    real, there = checkpoint.save, []

    def save(folder: Path, *args: Any, **kwargs: Any) -> Path:
        there.append(_steps(out))
        return real(folder, *args, **kwargs)

    monkeypatch.setattr(checkpoint, "save", save)
    train(fewer, out, data=_data(), device="cpu", resume=True)
    assert there == [[6, 8], [8, 10]]  # deleted before the first one is written
    assert _steps(out) == [10, 12] and _losses(out) == _losses(tmp_path / "whole")
    with pytest.raises(ValueError, match="greater than or equal to 2"):
        _recipe(tmp_path, checkpoint_keep=1)


def test_a_checkpoint_that_cannot_be_deleted_waits_for_the_next_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.train import checkpoint

    paths = [tmp_path / f"step-{i:09d}" for i in (1, 2)]
    for path in paths:
        path.mkdir()
        (path / checkpoint.STATE).touch()
    real = checkpoint.os.replace

    def refuse(source: Path, target: Path) -> None:
        if Path(source) == paths[0]:
            raise PermissionError(13, "held")
        real(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint.os, "replace", refuse)
        checkpoint.delete(paths, tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["step-000000001"]
    (tmp_path / ".step-000000002.gone").mkdir()  # a stop in the middle of a deletion
    checkpoint.delete(paths[:1], tmp_path)
    assert not list(tmp_path.iterdir())


def test_a_damaged_last_checkpoint_resumes_from_the_one_before(tmp_path: Path) -> None:
    from tysirai.train import checkpoint

    recipe = _recipe(tmp_path, steps=12, checkpoint_every=4)
    whole = train(recipe, tmp_path / "whole", data=_data(), device="cpu")
    out = tmp_path / "run"
    train(recipe, out, data=_data(), device="cpu", stop_after=8)
    found = checkpoint.newest_first(out / "checkpoints")
    assert found[0].name == "step-000000008"
    weights = found[0] / checkpoint.WEIGHTS
    weights.write_bytes(weights.read_bytes()[:20])  # cut, as by a full disk
    parts = train(recipe, out, data=_data(), device="cpu", resume=True)
    a = GraphModel.from_pretrained(whole).state_dict()
    b = GraphModel.from_pretrained(parts).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)  # the run from step 4 is the same run
    stopped = tmp_path / "stopped"
    train(recipe, stopped, data=_data(), device="cpu", stop_after=8)
    for step in checkpoint.newest_first(stopped / "checkpoints"):
        (step / checkpoint.STATE).write_bytes(b"cut")
    with pytest.raises(
        TrainingError,
        match=r"every checkpoint of .* is damaged: step-000000008: .*; step-000000004: ",
    ):
        train(recipe, stopped, data=_data(), device="cpu", resume=True)
    assert len(checkpoint.newest_first(stopped / "checkpoints")) == 2  # not renamed: none is left


@pytest.mark.parametrize("name", ["state.pt", "model.safetensors"])
def test_a_damaged_checkpoint_is_not_taken_by_a_later_resume(tmp_path: Path, name: str) -> None:
    recipe = _recipe(tmp_path, steps=12, checkpoint_every=4)
    whole = train(recipe, tmp_path / "whole", data=_data(), device="cpu")
    out = tmp_path / "run"
    train(recipe, out, data=_data(), device="cpu", stop_after=8)
    file = out / "checkpoints" / "step-000000008" / name
    good = file.read_bytes()
    file.write_bytes(good[: len(good) // 2])
    train(recipe, out, data=_data(), device="cpu", resume=True, stop_after=1)  # step 5
    aside = out / "checkpoints" / "damaged-step-000000008"
    (aside / name).write_bytes(good)  # readable again: still not taken
    parts = train(recipe, out, data=_data(), device="cpu", resume=True)
    lines = (out / "log.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["step"] for line in lines] == list(range(1, 13))
    a = GraphModel.from_pretrained(whole).state_dict()
    b = GraphModel.from_pretrained(parts).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("error", [OSError(116, "Stale file handle"), MemoryError()])
def test_a_failed_read_of_a_checkpoint_stops_the_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    from tysirai.train import checkpoint

    recipe = _recipe(tmp_path, steps=12, checkpoint_every=4)
    out = tmp_path / "run"
    train(recipe, out, data=_data(), device="cpu", stop_after=8)

    def state() -> dict[str, bytes]:
        files = [*(out / "checkpoints").rglob("*.*"), out / "log.jsonl"]
        return {str(f): f.read_bytes() for f in files if f.is_file()}

    def fails(*args: Any, **kwargs: Any) -> Any:
        raise error

    before = state()
    with monkeypatch.context() as patch:
        patch.setattr(checkpoint, "load_file", fails)
        patch.setattr(Path, "read_bytes", fails)
        with pytest.raises(type(error)):
            train(recipe, out, data=_data(), device="cpu", resume=True)
    assert state() == before
    seen: list[str] = []
    with monkeypatch.context() as patch:  # one failed read: the second one passes
        patch.setattr(checkpoint, "load_file", fails)
        if isinstance(error, OSError):
            train(recipe, out, data=_data(), device="cpu", resume=True, stop_after=1,
                  progress=seen.append)  # fmt: skip
            assert any("resumed at step 8 from step-000000008" in line for line in seen)
    train(recipe, out, data=_data(), device="cpu", resume=True, progress=seen.append)
    lines = (out / "log.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["step"] for line in lines] == list(range(1, 13))


@pytest.mark.parametrize(
    "change",
    [
        {"steps": True},
        {"batch_size": False},
        {"optimizer": {"name": "adam", "lr": float("inf")}},
        {"optimizer": {"name": "adam", "lr": float("nan")}},
        {"optimizer": {"name": "adam", "lr": 0.1, "weight_decay": -0.1}},
        {"optimizer": {"name": "sgd", "lr": 0.1, "momentum": 1.0}},
        {"seed": -1},
        {"seeds": [1, -2]},
        {"grad_clip": float("inf")},
    ],
)
def test_the_recipe_refuses_numbers_that_cannot_be_meant(
    tmp_path: Path, change: dict[str, Any]
) -> None:
    with pytest.raises(ValueError):
        _recipe(tmp_path, **change)


def test_the_recipe_refuses_a_resize_that_is_not_positive(tmp_path: Path) -> None:
    data = {"train": [{"dataset": "toy/Text@v1", "split": "train"}]}
    _recipe(tmp_path, data={**data, "resize": [4, 8]})
    for resize in ([0, 8], [4, True]):
        with pytest.raises(ValueError):
            _recipe(tmp_path, data={**data, "resize": resize})


def test_train_json_records_the_thread_settings(tmp_path: Path) -> None:
    out = tmp_path / "run"
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OMP_NUM_THREADS", "3")
        mp.delenv("MKL_NUM_THREADS", raising=False)
        train(_recipe(tmp_path, steps=1), out, data=_data(), device="cpu")
    threads = json.loads((out / "train.json").read_text(encoding="utf-8"))["threads"]
    assert threads == {
        "torch": torch.get_num_threads(), "interop": torch.get_num_interop_threads(),
        "OMP_NUM_THREADS": "3", "MKL_NUM_THREADS": None,
    }  # fmt: skip


def test_a_batch_read_ahead_gives_the_same_training(tmp_path: Path) -> None:
    recipe = _recipe(tmp_path, steps=12, checkpoint_every=100)
    said: list[str] = []
    ahead = train(recipe, tmp_path / "ahead", data=_data(), device="cpu", progress=said.append)
    assert "data: the next batch is read ahead" in said
    # a transform of the dataset keeps the reading in the loop (#820)
    custom = _data().with_transform(lambda batch: batch)
    said.clear()
    loop = train(recipe, tmp_path / "loop", data=custom, device="cpu", progress=said.append)
    assert "data: read in the loop, the rows have a transform of the dataset" in said
    assert _losses(tmp_path / "ahead") == _losses(tmp_path / "loop")
    a = GraphModel.from_pretrained(ahead).state_dict()
    b = GraphModel.from_pretrained(loop).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_a_resume_with_a_random_transform_is_exact(tmp_path: Path) -> None:
    graph = {
        "schema": "graph/1", "inputs": {"images": "image"},
        "nodes": {
            "prepare": {"type": "cls.ImagePreprocess@1", "args": {"resize": 4, "crop": 4},
                        "inputs": {"images": "images"}},
            "flat": {"type": "torch.nn.Flatten", "inputs": {"x": "prepare:pixels"}},
            "head": {"type": "cls.LinearHead@1", "args": {"in_features": 48, "num_classes": 3},
                     "inputs": {"features": "flat:out"}},
        },
        "outputs": {"logits": "head:logits"},
    }  # fmt: skip
    recipe = _recipe(
        tmp_path, steps=6, loss={"type": "cross_entropy", "logits": "head:logits"},
        data={"train": [{"dataset": "toy/T@v1", "split": "train"}], "target": "label"},
    )  # fmt: skip
    (tmp_path / "graph.json").write_text(json.dumps(graph), encoding="utf-8")

    def rows(labels: list[int]) -> Any:
        def darker(batch: dict[str, Any]) -> dict[str, Any]:  # the check of the labels draws too
            made = [np.uint8(np.array(i) * float(torch.rand(()))) for i in batch["image"]]
            return {"image": [PIL.fromarray(i) for i in made], "label": batch["label"]}

        images = [PIL.new("RGB", (4, 4), (80 * (i % 3), 90, 120)) for i in range(len(labels))]
        return datasets.Dataset.from_dict({"image": images, "label": labels}).with_transform(darker)

    data = rows([0, 1, 2] * 8)
    whole = train(recipe, tmp_path / "whole", data=data, device="cpu")
    for out in ("parts", "wrong"):
        train(recipe, tmp_path / out, data=data, device="cpu", stop_after=3)
    parts = train(recipe, tmp_path / "parts", data=data, device="cpu", resume=True)
    assert _losses(tmp_path / "parts") == _losses(tmp_path / "whole")
    a = GraphModel.from_pretrained(whole).state_dict()
    b = GraphModel.from_pretrained(parts).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
    with pytest.raises(TrainingError, match="row 23: label 7 does not fit"):
        train(recipe, tmp_path / "wrong", data=rows([0, 1, 2] * 7 + [0, 1, 7]), device="cpu",
              resume=True)  # fmt: skip


def test_order_pair_gives_each_seed_and_epoch_its_own_order(tmp_path: Path) -> None:
    from tysirai.train.trainer import _order_seed

    def orders(**changes: Any) -> set[tuple[int, ...]]:
        found = set()
        for seed in range(42, 47):
            recipe = _recipe(tmp_path, seed=seed, **changes)
            for epoch in range(5):
                generator = torch.Generator().manual_seed(_order_seed(recipe, epoch))
                found.add(tuple(torch.randperm(32, generator=generator).tolist()))
        return found

    assert len(orders()) == 9  # the default keeps seed + epoch (#765): 42 at 1 is 43 at 0
    assert _order_seed(_recipe(tmp_path, seed=42), 1) == 43
    assert len(orders(order="pair")) == 25
    with pytest.raises(ValueError):
        _recipe(tmp_path, order="random")
