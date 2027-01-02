"""Data-parallel training (#209): the global batch of a step is split over the processes and
over accumulated batches, and the run gives the same steps as one process with one batch."""

from __future__ import annotations

import json
import sys
import uuid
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

    def __init__(self, dropout: float = 0.0) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(3, 2)
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        tones = inputs["images"].float().mean(dim=(2, 3)) / 255
        return {"logits": self.linear(self.dropout(tones))}


@register_node("trainpar.Recurrent@1")
class Recurrent(Node):
    """Two classes from the mean colour of an image, read by an LSTM over its three channels."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", 2, semantic="features")}

    def __init__(self) -> None:
        super().__init__()
        self.rnn = torch.nn.LSTM(1, 4, batch_first=True, bidirectional=True)
        self.linear = torch.nn.Linear(8, 2)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        tones = inputs["images"].float().mean(dim=(2, 3)) / 255
        return {"logits": self.linear(self.rnn(tones[..., None])[0][:, -1])}


@register_node("trainpar.Normed@1")
class Normed(Node):
    """One number from the mean colour of an image, after a batch normalization: its statistics
    are those of the rows that a process reads."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", 1, semantic="features")}

    def __init__(self) -> None:
        super().__init__()
        self.norm = torch.nn.BatchNorm1d(3)
        self.linear = torch.nn.Linear(3, 1)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        tones = inputs["images"].float().mean(dim=(2, 3)) / 255
        return {"logits": self.linear(self.norm(tones))}


def _rows() -> Any:
    tones = np.random.default_rng(0).integers(0, 256, size=(16, 3))
    images = [PIL.fromarray(np.full((4, 4, 3), t, np.uint8)) for t in tones]
    labels = [int(t.mean() > 128) for t in tones]
    return datasets.Dataset.from_dict({"image": images, "label": labels})


def _recipe(
    folder: Path,
    dropout: float = 0.0,
    recurrent: bool = False,
    normed: bool = False,
    skips: dict[str, Any] | None = None,
    **changes: Any,
) -> Recipe:
    cls = {
        "type": "trainpar.Classes@1",
        "args": {"dropout": dropout},
        "inputs": {"images": "images"},
    }
    if recurrent:
        cls = {"type": "trainpar.Recurrent@1", "inputs": {"images": "images"}}
    if skips:
        cls = {"type": "trainpar.Skips@1", "args": skips, "inputs": {"images": "images"}}
    if normed:
        cls = {"type": "trainpar.Normed@1", "inputs": {"images": "images"}}
    graph = {
        "schema": "graph/1",
        "inputs": {"images": "image"},
        "nodes": {"cls": cls},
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


def _same_run(a: Path, b: Path, rtol: float = 1e-5, atol: float = 1e-6) -> None:
    assert len(_losses(a)) == len(_losses(b)) == 12  # each step logged once
    assert np.allclose(_losses(a), _losses(b), rtol=rtol, atol=atol)
    assert _rates(a) == _rates(b)
    wa, wb = _weights(a / "model"), _weights(b / "model")
    assert all(torch.allclose(wa[k], wb[k], rtol=rtol, atol=atol) for k in wa)


def test_accumulated_batches_give_the_steps_of_one_batch(tmp_path: Path) -> None:
    train(_recipe(tmp_path), tmp_path / "one", data=_rows(), device="cpu")
    recipe = _recipe(tmp_path, device_batch_size=2)
    train(recipe, tmp_path / "two", data=_rows(), device="cpu")
    _same_run(tmp_path / "one", tmp_path / "two")


def test_a_batch_that_does_not_split_is_refused(tmp_path: Path) -> None:
    with pytest.raises(TrainingError, match="not a multiple"):
        train(_recipe(tmp_path, device_batch_size=3), tmp_path / "run", data=_rows(), device="cpu")


def _worker(
    rank: int, world: int, store: str, folder: str, changes: dict[str, Any], **run: Any
) -> None:
    import os

    import torch.distributed as dist

    # what `accelerate launch --use_fsdp --fsdp_version 2` sets; accelerate shards on GPUs only
    fsdp = changes.pop("fsdp", False)
    gpu = fsdp or changes.pop("gpu", False)
    if fsdp:
        os.environ.update(ACCELERATE_USE_FSDP="true", FSDP_VERSION="2")
    if changes.get("select") or changes.get("validate_every"):
        run["val_data"] = _rows()

    # what `accelerate launch` sets; the port is not opened, the group uses the file store
    ranks = {"RANK": rank, "LOCAL_RANK": rank, "WORLD_SIZE": world, "LOCAL_WORLD_SIZE": world}
    os.environ.update({k: str(v) for k, v in ranks.items()})
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT="29500")
    # a file store: torchrun needs libuv, which some Windows builds of torch lack
    backend = "nccl" if gpu else "gloo"
    if gpu:
        torch.cuda.set_device(rank)
    dist.init_process_group(backend, init_method=store, rank=rank, world_size=world)
    try:
        out = Path(folder)
        device = None if gpu else "cpu"
        train(_recipe(out.parent, **changes), out, data=_rows(), device=device, **run)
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


@pytest.mark.skipif(sys.platform == "darwin", reason="gloo over a file store: Linux and Windows")
@pytest.mark.parametrize("change", ["class_weight", "sample"])
def test_two_processes_balance_the_classes_as_one(tmp_path: Path, change: str) -> None:
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is not available")
    made = _recipe(tmp_path).model_dump(mode="json")
    changes: dict[str, Any] = (
        {"loss": {**made["loss"], "class_weight": [1.0, 6.0]}}  # the parts have other sums
        if change == "class_weight"
        else {"data": {**made["data"], "sample": "balanced"}}
    )
    train(_recipe(tmp_path, **changes), tmp_path / "one", data=_rows(), device="cpu")
    _spawn(tmp_path, "two", {**changes, "device_batch_size": 1}, {})
    _same_run(tmp_path / "one", tmp_path / "two")


two_gpus = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="FSDP2 under accelerate shards on GPUs: two are needed",
)


def _spawn(tmp_path: Path, folder: str, changes: dict[str, Any], *runs: dict[str, Any]) -> None:
    import torch.multiprocessing as mp

    for run in runs:  # a new file store for each group: one that is left has old addresses
        store = "file:///" + (tmp_path / f"store-{uuid.uuid4().hex}").as_posix().lstrip("/")
        mp.spawn(_run, args=(2, store, str(tmp_path / folder), changes, run), nprocs=2)


def _run(rank: int, world: int, store: str, folder: str, changes: dict[str, Any],
         run: dict[str, Any]) -> None:  # fmt: skip
    _worker(rank, world, store, folder, changes, **run)


@pytest.mark.skipif(sys.platform == "darwin", reason="gloo over a file store: Linux and Windows")
def test_two_processes_with_dropout_resume_exactly(tmp_path: Path) -> None:
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is not available")
    changes = {"dropout": 0.5, "ema": {"decay": 0.9}}
    _spawn(tmp_path, "whole", changes, {})
    _spawn(tmp_path, "parts", changes, {"stop_after": 5}, {"resume": True, "workers": 1})  # (#820)
    assert _losses(tmp_path / "parts") == _losses(tmp_path / "whole")
    wa, wb = _weights(tmp_path / "whole" / "model"), _weights(tmp_path / "parts" / "model")
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    last = tmp_path / "whole" / "checkpoints" / "step-000000012" / "state.pt"
    saved = torch.load(last, weights_only=True)["processes"]
    assert len(saved) == 2  # each process keeps its own states, and they differ
    assert not torch.equal(saved[0]["rng"], saved[1]["rng"])


def _ended(rank: int, world: int, store: str, folder: str) -> None:
    """Only the process 1 gets the signal, in its step 5."""
    import signal

    from tysirai.signals import exit_on_signals
    from tysirai.train import trainer

    exit_on_signals(wait=True)
    moved, calls = trainer._to, []  # in the step itself: _images may read ahead (#820)

    def hit(*args: Any, **more: Any) -> Any:
        calls.append(1)
        if rank == 1 and len(calls) == 5:
            signal.raise_signal(signal.SIGTERM)
        return moved(*args)

    trainer._to = hit
    with pytest.raises(SystemExit) as err:
        _worker(rank, world, store, folder, {"dropout": 0.5})
    assert err.value.code == 143


@pytest.mark.skipif(sys.platform == "darwin", reason="gloo over a file store: Linux and Windows")
def test_a_signal_to_one_process_ends_both_at_the_same_step(tmp_path: Path) -> None:
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is not available")
    _spawn(tmp_path, "whole", {"dropout": 0.5}, {})
    store = "file:///" + (tmp_path / "store").as_posix().lstrip("/")
    mp.spawn(_ended, args=(2, store, str(tmp_path / "parts")), nprocs=2)
    assert len(_losses(tmp_path / "parts")) == 5
    _spawn(tmp_path, "parts", {"dropout": 0.5}, {"resume": True})
    assert _losses(tmp_path / "parts") == _losses(tmp_path / "whole")


@two_gpus
def test_fsdp2_gives_the_steps_of_one_process_and_resumes_exactly(tmp_path: Path) -> None:
    from safetensors.torch import load_file

    from tysirai.train import checkpoint

    train(_recipe(tmp_path), tmp_path / "one", data=_rows())
    _spawn(tmp_path, "whole", {"fsdp": True}, {})
    _same_run(tmp_path / "one", tmp_path / "whole")
    _spawn(tmp_path, "parts", {"fsdp": True}, {"stop_after": 5}, {"resume": True})
    assert _losses(tmp_path / "parts") == _losses(tmp_path / "whole")
    wa, wb = _weights(tmp_path / "whole" / "model"), _weights(tmp_path / "parts" / "model")
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    # the checkpoint holds the whole weights, keyed as those of a run on one process
    last = tmp_path / "whole" / "checkpoints" / "step-000000012" / checkpoint.WEIGHTS
    one = tmp_path / "one" / "checkpoints" / "step-000000012" / checkpoint.WEIGHTS
    assert {k: v.shape for k, v in load_file(str(last)).items()} == {
        k: v.shape for k, v in load_file(str(one)).items()
    }
    state = torch.load(last.with_name("state.pt"), weights_only=True)["optimizer"]["state"]
    assert all(isinstance(k, str) for k in state)  # sharded: keyed by parameter name


@two_gpus
def test_fsdp2_validates_and_saves_the_selected_epoch(tmp_path: Path) -> None:
    from safetensors.torch import load_file

    data = {
        "train": [{"dataset": "toy/Tones@v1", "split": "train"}],
        "val": [{"dataset": "toy/Tones@v1", "split": "val"}],
        "target": "label",
    }
    changes = {"data": data, "select": {"metric": "accuracy"}}
    train(_recipe(tmp_path, **changes), tmp_path / "one", data=_rows(), val_data=_rows())
    _spawn(tmp_path, "two", {"fsdp": True, **changes}, {})
    read = lambda run: (tmp_path / run / "val.jsonl").read_text(encoding="utf-8")  # noqa: E731
    assert read("two") == read("one")
    chosen = json.loads((tmp_path / "two" / "train.json").read_text(encoding="utf-8"))
    step = chosen["selected"]["step"]
    saved = tmp_path / "two" / "checkpoints" / f"step-{step:09d}" / "model.safetensors"
    weights = _weights(tmp_path / "two" / "model")
    assert all(torch.equal(weights[k], v) for k, v in load_file(str(saved)).items())


def _resumed(rank: int, world: int, store: str, folder: str, case: str) -> None:
    """A resume where the process 1 has its own copy of the folder, or reads with an error."""
    import torch.distributed as dist

    from tysirai.train import checkpoint
    from tysirai.train.trainer import TrainingError

    if case == "other" and rank:
        folder += "-stale"
    read = checkpoint.read

    def failing(path: Path) -> Any:
        if rank and path.name == "step-000000012":
            if case == "damaged":
                raise checkpoint.DamagedCheckpointError(f"{path.name}: cut")
            raise OSError(116, "Stale file handle")
        return read(path)

    if case != "other":
        checkpoint.read = failing
    expected: dict[str, Any] = {
        "other": (TrainingError, "process 0: 2, the newest step-000000012; process 1: 1, the new"),
        "error": (OSError, "Stale") if rank else (TrainingError, "process 1 cannot read step-0"),
    }
    if case in expected:
        with pytest.raises(expected[case][0], match=expected[case][1]):
            _worker(rank, world, store, folder, {"steps": 18}, resume=True)
    else:
        _worker(rank, world, store, folder, {"steps": 18}, resume=True)
    assert not dist.is_initialized()


@pytest.mark.skipif(sys.platform == "darwin", reason="gloo over a file store: Linux and Windows")
def test_two_processes_resume_from_the_same_checkpoint(tmp_path: Path) -> None:
    import shutil

    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is not available")
    _spawn(tmp_path, "whole", {"steps": 18}, {})
    _spawn(tmp_path, "parts", {"steps": 18}, {"stop_after": 12})
    folder = tmp_path / "parts" / "checkpoints"
    shutil.copytree(tmp_path / "parts", tmp_path / "parts-stale")
    shutil.rmtree(tmp_path / "parts-stale" / "checkpoints" / "step-000000012")
    for case in ("other", "error", "damaged"):
        assert len(_losses(tmp_path / "parts")) == 12  # the refused resumes changed nothing
        store = "file:///" + (tmp_path / f"store-{case}").as_posix().lstrip("/")
        mp.spawn(_resumed, args=(2, store, str(tmp_path / "parts"), case), nprocs=2)
    assert (folder / "damaged-step-000000012").is_dir()  # damaged for one: both go back to 6
    assert _losses(tmp_path / "parts") == _losses(tmp_path / "whole")
    wa, wb = _weights(tmp_path / "whole" / "model"), _weights(tmp_path / "parts" / "model")
    assert all(torch.equal(wa[k], wb[k]) for k in wa)


def test_a_resume_on_another_number_of_processes_warns(tmp_path: Path) -> None:
    from tysirai.train import checkpoint

    model = torch.nn.Linear(2, 2)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    one = checkpoint.save(tmp_path, 1, model, opt, sched, processes=[checkpoint.process_rng()])
    assert checkpoint.load(one, model, opt, sched) == 1
    with pytest.warns(UserWarning, match="written by 1 processes, resumed on 2"):
        checkpoint.load(one, model, opt, sched, process=1, count=2)


@two_gpus
def test_fsdp2_trains_an_lstm_as_ddp(tmp_path: Path) -> None:
    # with cuDNN, the LSTM of a sharded model computed with stale weights after the first step;
    # without it, the LSTM rounds a little differently from the cuDNN one of DDP
    _spawn(tmp_path, "ddp", {"gpu": True, "recurrent": True}, {})
    _spawn(tmp_path, "fsdp", {"fsdp": True, "recurrent": True}, {})
    _same_run(tmp_path / "ddp", tmp_path / "fsdp", rtol=1e-4, atol=1e-3)  # off by 0.3 with cuDNN


VAL = {
    "train": [{"dataset": "toy/Tones@v1", "split": "train"}],
    "val": [{"dataset": "toy/Tones@v1", "split": "val"}],
    "target": "label",
}


def _scores(out: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (out / "val.jsonl").read_text(encoding="utf-8").splitlines()]


def _gloo() -> None:
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is not available")


@pytest.mark.skipif(sys.platform == "darwin", reason="gloo over a file store: Linux and Windows")
@pytest.mark.parametrize("batch", [2, 1])
def test_two_processes_divide_the_validation_and_give_the_scores_of_one(
    tmp_path: Path, batch: int
) -> None:
    _gloo()
    # 13 rows: the processes get another number of batches, and one batch is not full
    changes = {"data": {**VAL, "val_limit": 13}, "validate_every": 5}
    train(_recipe(tmp_path, **changes), tmp_path / "one", data=_rows(), val_data=_rows(),
          device="cpu")  # fmt: skip
    _spawn(tmp_path, "two", {**changes, "device_batch_size": batch}, {})
    _same_run(tmp_path / "one", tmp_path / "two")
    one, two = _scores(tmp_path / "one"), _scores(tmp_path / "two")
    assert [(r["epoch"], r["step"], r["n"]) for r in one] == [(2, 5, 13), (3, 10, 13), (3, 12, 13)]
    assert one == two
    kept = [(tmp_path / f / "val_rows.json").read_text(encoding="utf-8") for f in ("one", "two")]
    assert kept[0] == kept[1] and len(json.loads(kept[0])["rows"]) == 13


@pytest.mark.skipif(sys.platform == "darwin", reason="gloo over a file store: Linux and Windows")
def test_a_divided_validation_scores_the_statistics_that_are_saved(tmp_path: Path) -> None:
    _gloo()
    changes: dict[str, Any] = {
        "normed": True,
        "data": VAL,
        "validate_every": 6,
        "loss": {"type": "l1", "logits": "cls:logits"},
    }
    _spawn(tmp_path, "two", changes, {})
    model = GraphModel.from_pretrained(tmp_path / "two" / "model").eval()
    images = torch.stack([torch.from_numpy(np.array(i)).permute(2, 0, 1) for i in _rows()["image"]])
    with torch.no_grad():
        given = model(images=images)["logits"][:, 0].numpy()
    last = _scores(tmp_path / "two")[-1]
    mae = np.abs(given - np.array(_rows()["label"])).mean()
    assert last["n"] == 16 and last["mae"] == pytest.approx(mae, abs=1e-6)


def test_validations_between_the_epochs_change_no_step(tmp_path: Path) -> None:
    train(_recipe(tmp_path), tmp_path / "without", data=_rows(), device="cpu")
    recipe = _recipe(
        tmp_path, data=VAL, validate_every=5, select={"metric": "accuracy", "mode": "max"}
    )
    given: dict[str, Any] = {"data": _rows(), "val_data": _rows(), "device": "cpu"}
    train(recipe, tmp_path / "whole", **given)
    train(recipe, tmp_path / "stopped", stop_after=7, **given)
    train(recipe, tmp_path / "stopped", resume=True, **given)
    assert _losses(tmp_path / "without") == _losses(tmp_path / "whole")
    _same_run(tmp_path / "whole", tmp_path / "stopped")
    assert _scores(tmp_path / "whole") == _scores(tmp_path / "stopped")
    chosen = json.loads((tmp_path / "whole" / "train.json").read_text(encoding="utf-8"))
    best = max(_scores(tmp_path / "whole"), key=lambda r: r["accuracy"])
    assert chosen["selected"]["step"] == best["step"]


@pytest.mark.parametrize(
    ("every", "steps"),
    [
        (None, {30, 60, 70}),
        (25, {25, 50, 70}),
        (100, {70}),
        (0.5, {15, 30, 45, 60, 70}),
        (0.1, {*range(3, 70, 3), 70}),
        (0.001, set(range(1, 71))),
    ],
)
def test_the_steps_of_the_validations(tmp_path: Path, every: Any, steps: set[int]) -> None:
    from tysirai.train.trainer import validation_steps

    recipe = _recipe(tmp_path, data=VAL, validate_every=every)
    assert validation_steps(recipe, 30, 70) == steps
    assert validation_steps(_recipe(tmp_path), 30, 70) == set()


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        ({"validate_every": 5}, "validate_every needs validation splits"),
        ({"data": VAL, "validate_every": 1.5}, "a whole number of steps, or a part of an epoch"),
        ({"data": {**VAL, "val": [], "val_limit": 5}}, "val_limit needs validation splits"),
    ],
)
def test_a_validation_that_cannot_be_is_refused(
    tmp_path: Path, changes: dict[str, Any], said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        _recipe(tmp_path, **changes)


def _early(**rule: Any) -> dict[str, Any]:
    """A recipe whose validations never get better: its rate is 0."""
    return {
        "data": VAL,
        "optimizer": {"name": "adam", "lr": 1e-30},
        "validate_every": 2,
        "checkpoint_every": 100,
        "select": {"metric": "accuracy", "mode": "max"},
        "stop_early": rule,
    }


def _train_record(out: Path) -> dict[str, Any]:
    return dict(json.loads((out / "train.json").read_text(encoding="utf-8")))


def test_a_run_ends_when_the_validation_does_not_improve(tmp_path: Path) -> None:
    given: dict[str, Any] = {"data": _rows(), "val_data": _rows(), "device": "cpu"}
    recipe = _recipe(tmp_path, **_early(patience=3))
    train(recipe, tmp_path / "whole", **given)  # the first score, then three that are no better
    record = _train_record(tmp_path / "whole")
    assert record["steps"] == 8 and record["attempts"][-1]["state"] == "done"
    assert record["stopped_early"] == {"step": 8, "of": 12, "reason": "patience"}
    assert record["selected"]["step"] == 2  # the first of equal scores
    assert [r["step"] for r in _scores(tmp_path / "whole")] == [2, 4, 6, 8]
    # stopped and continued: the count goes on
    train(recipe, tmp_path / "parts", stop_after=5, **given)
    train(recipe, tmp_path / "parts", resume=True, **given)
    assert _train_record(tmp_path / "parts")["stopped_early"] == record["stopped_early"]
    assert _losses(tmp_path / "parts") == _losses(tmp_path / "whole")
    # lost between the last checkpoint and the model: no step is added
    (tmp_path / "parts" / "train.json").unlink()
    train(recipe, tmp_path / "parts", resume=True, **given)
    assert _train_record(tmp_path / "parts")["steps"] == 8 == len(_losses(tmp_path / "parts"))
    # the rate is that of the whole recipe
    plain = {k: v for k, v in _early().items() if k != "stop_early"}
    train(_recipe(tmp_path, **plain), tmp_path / "plain", **given)
    assert _rates(tmp_path / "plain")[:8] == _rates(tmp_path / "whole")
    assert "stopped_early" not in _train_record(tmp_path / "plain")


@pytest.mark.skipif(sys.platform == "darwin", reason="gloo over a file store: Linux and Windows")
def test_two_processes_end_and_save_at_the_same_step(tmp_path: Path) -> None:
    _gloo()
    # every step is later than the limit, so each one writes a checkpoint
    changes = {**_early(patience=2), "checkpoint_minutes": 1e-9, "device_batch_size": 1}
    _spawn(tmp_path, "two", changes, {"stop_after": 3}, {"resume": True})
    record = _train_record(tmp_path / "two")
    assert record["stopped_early"] == {"step": 6, "of": 12, "reason": "patience"}
    names = sorted(p.name for p in (tmp_path / "two" / "checkpoints").iterdir())
    assert names == [f"step-{s:09d}" for s in range(1, 7)]


def test_a_checkpoint_after_a_time_changes_no_weight(tmp_path: Path) -> None:
    given: dict[str, Any] = {"data": _rows(), "device": "cpu"}
    train(_recipe(tmp_path, checkpoint_minutes=60), tmp_path / "late", **given)
    names = sorted(p.name for p in (tmp_path / "late" / "checkpoints").iterdir())
    assert names == ["step-000000006", "step-000000012"]
    train(_recipe(tmp_path, checkpoint_minutes=1e-9), tmp_path / "often", stop_after=5, **given)
    assert len(list((tmp_path / "often" / "checkpoints").iterdir())) == 5
    # the time may change in a resume, and the deletion counts these checkpoints
    often = _recipe(tmp_path, checkpoint_minutes=2e-9, checkpoint_keep=2)
    train(often, tmp_path / "often", resume=True, **given)
    names = sorted(p.name for p in (tmp_path / "often" / "checkpoints").iterdir())
    assert names == ["step-000000011", "step-000000012"]
    assert _losses(tmp_path / "late") == _losses(tmp_path / "often")
    _same_run(tmp_path / "late", tmp_path / "often")


@pytest.mark.parametrize(
    ("rule", "mode", "scores", "ends"),
    [
        ({"patience": 2}, "max", [0.5, 0.5, 0.6, 0.6, 0.5], [5]),
        ({"patience": 2}, "min", [0.5, 0.4, 0.3, 0.3, 0.4], [5]),
        ({"patience": 2, "min_delta": 0.1}, "max", [0.5, 0.55, 0.59], [3]),  # small steps
        ({"patience": 2, "min_delta": 0.1}, "max", [0.5, 0.55, 0.65, 0.7], []),  # from 0.5
        ({"patience": 2}, "max", [None, None], [2]),  # undefined: no improvement
        ({"patience": 2}, "max", [None, 0.1, None, 0.2], []),
        ({"target": 0.9}, "max", [0.5, None, 0.9], [3]),
        ({"target": 0.1}, "min", [0.5, 0.2, 0.05], [3]),
    ],
)
def test_the_validation_that_ends_a_run(
    tmp_path: Path, rule: dict[str, Any], mode: str, scores: list[float | None], ends: list[int]
) -> None:
    from tysirai.train.trainer import stop_early_reason

    changes = {**_early(**rule), "select": {"metric": "accuracy", "mode": mode}}
    recipe = _recipe(tmp_path, **changes)
    records = [{"step": i, "accuracy": s} for i, s in enumerate(scores)]
    found = [n for n in range(len(scores) + 1) if stop_early_reason(records[:n], recipe)]
    assert found == ends
    if ends:
        assert stop_early_reason(records[: ends[0]], recipe) == next(iter(rule))


@pytest.mark.parametrize(
    ("changes", "said"),
    [
        ({**_early(), "stop_early": {}}, "give patience, target or both"),
        ({**_early(target=0.5, min_delta=0.1)}, "min_delta needs patience"),
        ({**_early(patience=2), "select": None}, "stop_early needs select"),
    ],
)
def test_an_early_stop_that_cannot_be_is_refused(
    tmp_path: Path, changes: dict[str, Any], said: str
) -> None:
    with pytest.raises(ValueError, match=said):
        _recipe(tmp_path, **changes)


@register_node("trainpar.Skips@1")
class Skips(Classes):
    """`Classes` with a layer that gets no gradient in the forward passes `calls`, counted from
    1, of the processes `ranks`."""

    def __init__(self, calls: list[int], ranks: list[int]) -> None:
        super().__init__()
        self.more = torch.nn.Linear(2, 2)
        self.skipped, self.ranks, self.calls = calls, ranks, 0

    def forward(self, **inputs: Any) -> dict[str, Any]:
        logits = super().forward(**inputs)["logits"]
        self.calls += 1
        skip = self.calls in self.skipped and torch.distributed.get_rank() in self.ranks
        return {"logits": logits if skip else self.more(logits)}


@pytest.mark.skipif(sys.platform == "darwin", reason="gloo over a file store: Linux and Windows")
def test_a_run_without_the_search_for_unused_weights_is_the_same(tmp_path: Path) -> None:
    """#1099"""
    _gloo()
    train(_recipe(tmp_path), tmp_path / "one", data=_rows(), device="cpu")
    _spawn(tmp_path, "off", {"find_unused_weights": False}, {"stop_after": 5})
    _spawn(tmp_path, "off", {}, {"resume": True})  # the resume may turn it on again
    _same_run(tmp_path / "one", tmp_path / "off")


@pytest.mark.skipif(sys.platform == "darwin", reason="gloo over a file store: Linux and Windows")
@pytest.mark.parametrize(
    ("calls", "ranks", "step", "changes"),
    [
        ([1], [0, 1], 1, {"steps": 1}),  # the last step: no later one can find it
        ([2], [0, 1], 2, {"steps": 4, "checkpoint_every": 2}),
        ([2], [0, 1], 1, {"steps": 1, "device_batch_size": 1}),  # the first part had a gradient
        ([1], [1], 1, {"steps": 1}),
    ],
)
def test_a_step_with_a_missing_gradient_is_not_applied(
    tmp_path: Path, calls: list[int], ranks: list[int], step: int, changes: dict[str, Any]
) -> None:
    _gloo()
    changes = {
        **changes,
        "schedule": {"name": "constant"},
        "skips": {"calls": calls, "ranks": ranks},
    }
    _spawn(tmp_path, "found", changes, {})
    assert (tmp_path / "found" / "model").is_dir()
    with pytest.raises(
        Exception, match=rf"step {step}: no gradient for .*more\.weight, .*; set find_"
    ):
        _spawn(tmp_path, "missed", {**changes, "find_unused_weights": False}, {})
    assert len(_losses(tmp_path / "missed")) == step - 1
    saved = {f.name for f in (tmp_path / "missed").rglob("*.safetensors")}
    assert not saved and not (tmp_path / "missed" / "model").exists()


@pytest.mark.skipif(sys.platform == "darwin", reason="gloo over a file store: Linux and Windows")
def test_batch_norms_are_not_synchronized_on_the_cpu(tmp_path: Path) -> None:
    _gloo()
    with pytest.raises(Exception, match="sync_batchnorm: PyTorch has it on GPUs only"):
        _spawn(tmp_path, "cpu", {"sync_batchnorm": True}, {})
    out = tmp_path / "one"  # one process has the whole batch: nothing to do
    train(_recipe(tmp_path, sync_batchnorm=True), out, data=_rows(), device="cpu", stop_after=2)
    with pytest.raises(TrainingError, match=r"the recipe differs from the run in \['sync_batch"):
        train(_recipe(tmp_path), out, data=_rows(), device="cpu", resume=True)


NORMED = {
    "normed": True,
    "loss": {"type": "mse", "logits": "cls:logits"},
}


@two_gpus
@pytest.mark.parametrize("more", [{}, {"recompute": ["cls"]}])
def test_synchronized_batch_norms_give_the_steps_of_one_process(
    tmp_path: Path, more: dict[str, Any]
) -> None:
    """#1099: the statistics are those of the whole batch."""
    train(_recipe(tmp_path, **NORMED), tmp_path / "one", data=_rows())
    _spawn(tmp_path, "two", {"gpu": True, "sync_batchnorm": True, **NORMED, **more}, {})
    _same_run(tmp_path / "one", tmp_path / "two", rtol=1e-4, atol=1e-5)
    _spawn(tmp_path, "apart", {"gpu": True, **NORMED}, {})
    assert not np.allclose(_losses(tmp_path / "one"), _losses(tmp_path / "apart"), rtol=1e-3)


def test_converted_batch_norms_keep_their_weights_and_their_activation() -> None:
    """Those of timm hold an activation, which the conversion of PyTorch drops."""
    timm = pytest.importorskip("timm")
    from types import SimpleNamespace

    from tysirai.train.trainer import _sync_batchnorm

    torch.manual_seed(0)
    net = timm.create_model("efficientnet_lite0", num_classes=2).eval()
    x = torch.rand(1, 3, 64, 64)
    want, names = net(x), list(net.state_dict())
    model: Any = SimpleNamespace(executor=SimpleNamespace(node=lambda name: net))
    _sync_batchnorm(model, ["cls"])
    norms = [m for m in net.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    assert norms and all(isinstance(m, torch.nn.SyncBatchNorm) for m in norms)
    assert list(net.state_dict()) == names and torch.equal(net(x), want)

    class Own(torch.nn.BatchNorm2d):
        pass

    net.bn1 = Own(3)
    with pytest.raises(TrainingError, match="sync_batchnorm: Own of node 'cls' cannot be conv"):
        _sync_batchnorm(model, ["cls"])
