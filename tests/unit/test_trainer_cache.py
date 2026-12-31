"""A frozen first part of the graph: its outputs are computed once and cached (#395), in files
that are read memory-mapped (#943)."""

from __future__ import annotations

import errno
import io
import json
import os
import shutil
import sys
import threading
import weakref
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch

pytest.importorskip("accelerate")
datasets = pytest.importorskip("datasets")
filelock = pytest.importorskip("filelock")
PIL = pytest.importorskip("PIL.Image")

from tysirai.core.model import GraphModel  # noqa: E402
from tysirai.core.node import Node  # noqa: E402
from tysirai.core.registry import register_node  # noqa: E402
from tysirai.core.types import Port, Tensor  # noqa: E402
from tysirai.train import trainer  # noqa: E402
from tysirai.train.recipe import Recipe  # noqa: E402
from tysirai.train.trainer import TrainingError, train  # noqa: E402

ALIVE: weakref.WeakSet[torch.Tensor] = weakref.WeakSet()
MOST = [0]
"""The most outputs of the backbone that were in memory at once."""
FAIL_AT: list[int] = []
"""The backbone raises at this call, counted from 1."""


@register_node("cachetest.Backbone@1")
class Backbone(Node):
    """Features of the pixels, with dropout (it must stay off while frozen)."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "D")}

    def __init__(self, pixels: int = 48, dim: int = 8) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(pixels, dim)
        self.dropout = torch.nn.Dropout(0.5)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = inputs["images"].float().flatten(1) / 255
        found = torch.tanh(self.linear(self.dropout(x)))
        ALIVE.add(found)
        MOST[0] = max(MOST[0], len(ALIVE))
        if FAIL_AT:
            FAIL_AT[0] -= 1
            if FAIL_AT[0] == 0:
                raise KeyboardInterrupt
        return {"features": found}


@register_node("cachetest.Head@1")
class Head(Node):
    """Two class scores from the features."""

    inputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {
        "logits": Tensor("B", 2),
        "score": Tensor("B", semantic="age.real"),
    }

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.linear = torch.nn.Linear(dim, 2)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        logits = self.linear(inputs["features"])
        return {"logits": logits, "score": logits.softmax(-1)[:, 1]}


GRAPH = {
    "schema": "graph/1",
    "inputs": {"images": "image"},
    "nodes": {
        "backbone": {"type": "cachetest.Backbone@1", "inputs": {"images": "images"}},
        "head": {"type": "cachetest.Head@1", "inputs": {"features": "backbone:features"}},
    },
    "outputs": {"age:score": "head:score"},
}  # fmt: skip


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    FAIL_AT.clear()
    return tmp_path / "cache" / "features"


def _rows(n: int = 16) -> Any:
    rng = np.random.default_rng(0)
    images = [PIL.fromarray(rng.integers(0, 255, (4, 4, 3), dtype=np.uint8)) for _ in range(n)]
    return datasets.Dataset.from_dict({"image": images, "label": [i % 2 for i in range(n)]})


def _recipe(tmp_path: Path, **changes: Any) -> Recipe:
    (tmp_path / "graph.json").write_text(json.dumps(GRAPH), encoding="utf-8")
    data = {
        "recipe": "recipe/1",
        "model": str(tmp_path / "graph.json"),
        "data": {"train": [{"dataset": "toy/Text@v1", "split": "train"}], "target": "label"},
        "loss": {"type": "cross_entropy", "logits": "head:logits"},
        "optimizer": {"name": "adam", "lr": 0.05},
        "steps": 20,
        "batch_size": 4,
        "checkpoint_every": 100,
        "freeze": ["backbone"],
    }
    return Recipe.model_validate({**data, **changes})


def _losses(out: Path) -> list[float]:
    lines = (out / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["loss"] for line in lines]


def _run(recipe: Recipe, out: Path) -> tuple[Path, list[str]]:
    said: list[str] = []
    folder = train(recipe, out, data=_rows(), device="cpu", progress=said.append)
    return folder, [m for m in said if m.startswith("feature cache")]


def test_the_cache_gives_the_same_losses_and_keeps_the_frozen_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache: Path
) -> None:
    recipe = _recipe(tmp_path)
    folder, said = _run(recipe, tmp_path / "cached")
    assert said == ["feature cache: computed 16 rows"] and len(list(cache.glob("*.npy"))) == 1
    with monkeypatch.context() as patch:  # the same run with the frozen nodes run every step
        patch.setattr(trainer, "_prefix", lambda *args: "turned off by the test")
        plain, said = _run(recipe, tmp_path / "plain")
    assert said == ["feature cache: off, turned off by the test"]
    assert np.allclose(_losses(tmp_path / "cached"), _losses(tmp_path / "plain"), atol=1e-5)
    torch.manual_seed(recipe.seed)  # the initial weights of the runs
    start = GraphModel(GRAPH)
    for trained in (folder, plain):
        weights = GraphModel.from_pretrained(trained).state_dict()
        for name, value in start.state_dict().items():
            assert torch.equal(weights[name], value) == (".backbone." in name)


def test_the_cache_is_read_again_and_follows_the_frozen_weights(
    tmp_path: Path, cache: Path
) -> None:
    _, said = _run(_recipe(tmp_path), tmp_path / "a")
    assert said == ["feature cache: computed 16 rows"]
    _, said = _run(_recipe(tmp_path), tmp_path / "b")
    assert len(said) == 1 and said[0].startswith("feature cache: read 16 rows")
    assert _losses(tmp_path / "a") == _losses(tmp_path / "b")
    _, said = _run(_recipe(tmp_path, seed=1), tmp_path / "c")  # other initial weights
    assert said == ["feature cache: computed 16 rows"] and len(list(cache.glob("*.npy"))) == 2
    whole = {path: path.read_bytes() for path in cache.glob("*.npy")}
    for i, bad in enumerate((b"broken", b"", next(iter(whole.values()))[:-1])):
        for path in whole:
            path.write_bytes(bad)
        _, said = _run(_recipe(tmp_path), tmp_path / f"d{i}")  # unreadable: computed again
        assert said == ["feature cache: computed 16 rows"]
    assert any(path.read_bytes() == content for path, content in whole.items())


def test_the_cache_is_bypassed_when_it_would_be_wrong(tmp_path: Path, cache: Path) -> None:
    _, said = _run(_recipe(tmp_path, data={
        "train": [{"dataset": "toy/Text@v1", "split": "train"}], "target": "label",
        "augment": {"hflip": 0.5},
    }), tmp_path / "augmented")  # fmt: skip
    assert said == ["feature cache: off, the training rows are augmented"]
    _, said = _run(_recipe(tmp_path, freeze=["head"]), tmp_path / "head")
    assert len(said) == 1 and said[0].startswith("feature cache: off")
    assert not cache.exists()
    with pytest.raises(TrainingError, match=r"no node \[.neck.\]"):
        _run(_recipe(tmp_path, freeze=["neck"]), tmp_path / "unknown")


def test_the_outputs_are_never_all_in_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept: list[dict[str, np.ndarray]] = []
    real = trainer._prefix_features

    def seen(*args: Any) -> Any:
        MOST[0] = 0
        found = real(*args)
        kept.append(found)
        return found

    monkeypatch.setattr(trainer, "_prefix_features", seen)
    recipe = _recipe(tmp_path, device_batch_size=1)
    for name in ("computed", "read"):
        _run(recipe, tmp_path / name)
        ((ref, features),) = kept.pop().items()
        assert ref == "backbone:features" and features.shape == (16, 8)
        # the pages of the file, shared: a private map would reserve memory for all of it
        assert isinstance(features, np.memmap) and features.mode == "r"
        assert MOST[0] == (2 if name == "computed" else 0)  # of 16: the last one and this one


def test_rows_without_a_fingerprint_are_kept_for_the_run(tmp_path: Path, cache: Path) -> None:
    class Rows:
        """A dataset in memory without a fingerprint."""

        def __init__(self) -> None:
            self.rows = _rows()

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, key: Any) -> Any:
            return self.rows[key]

    said: list[str] = []
    train(_recipe(tmp_path), tmp_path / "own", data=Rows(), device="cpu", progress=said.append)
    assert "feature cache: computed 16 rows" in said and not cache.exists()
    _run(_recipe(tmp_path), tmp_path / "files")
    assert _losses(tmp_path / "own") == _losses(tmp_path / "files")


def test_the_field_turns_the_cache_off_and_a_resume_may_change_it(
    tmp_path: Path, cache: Path
) -> None:
    off = _recipe(tmp_path, freeze_cache="off")
    text = json.dumps(off.model_dump(mode="json", exclude_unset=True), indent=1)
    (tmp_path / "recipe.yaml").write_text(
        text.replace('"freeze_cache": "off"', '"freeze_cache": off'), encoding="utf-8"
    )
    read = Recipe.load(tmp_path / "recipe.yaml")
    assert read.freeze_cache == "off"  # `off` without quotes is false in YAML
    said: list[str] = []
    given: dict[str, Any] = {"data": _rows(), "device": "cpu", "progress": said.append}
    train(off, tmp_path / "run", stop_after=8, **given)
    assert "feature cache: off, the recipe has freeze_cache: off" in said and not cache.exists()
    train(_recipe(tmp_path), tmp_path / "run", resume=True, **given)
    assert "feature cache: computed 16 rows" in said
    _run(_recipe(tmp_path), tmp_path / "whole")
    assert np.allclose(_losses(tmp_path / "run"), _losses(tmp_path / "whole"), atol=1e-5)
    for bad in ("on", "-1GB", True):
        with pytest.raises(ValueError, match="freeze_cache"):
            _recipe(tmp_path, freeze_cache=bad)


def test_the_cache_is_off_when_it_does_not_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache: Path
) -> None:
    _, said = _run(_recipe(tmp_path, freeze_cache="500B"), tmp_path / "limit")
    assert said == ["feature cache: off, the outputs need 512B, more than freeze_cache: 500B"]
    with monkeypatch.context() as patch:
        usage = shutil.disk_usage(tmp_path)
        patch.setattr(shutil, "disk_usage", lambda path: usage._replace(free=560))
        _, said = _run(_recipe(tmp_path), tmp_path / "disk")
    assert said == [
        "feature cache: off, the outputs need 512B, more than 90% (504B) of the free disk space"
    ]
    assert not list(cache.glob("*.npy"))
    _, said = _run(_recipe(tmp_path, freeze_cache="512B"), tmp_path / "fits")
    assert said == ["feature cache: computed 16 rows"]
    _, said = _run(_recipe(tmp_path, freeze_cache="500B"), tmp_path / "there")
    assert said[0].startswith("feature cache: read 16 rows")  # it takes no more space


def test_a_folder_that_does_not_give_its_free_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache: Path
) -> None:
    def refused(path: Any) -> Any:
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(shutil, "disk_usage", refused)
    _, said = _run(_recipe(tmp_path), tmp_path / "run")
    assert said == ["feature cache: off, it cannot be written (Input/output error)"]
    assert not list(cache.glob("*.npy"))


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such permissions")
def test_only_the_owner_reads_the_files(tmp_path: Path, cache: Path) -> None:
    before = os.umask(0o022)
    try:
        _run(_recipe(tmp_path), tmp_path / "run")
    finally:
        os.umask(before)
    (path,) = cache.glob("*.npy")
    assert path.stat().st_mode & 0o777 == 0o600


def test_a_run_that_reads_fewer_rows_does_not_fill_the_cache(tmp_path: Path, cache: Path) -> None:
    short = _recipe(tmp_path, steps=3)
    _, said = _run(short, tmp_path / "short")
    assert said == ["feature cache: off, the run reads 12 of the 16 rows"]
    assert not list(cache.glob("*.npy"))
    _run(_recipe(tmp_path, steps=4), tmp_path / "long")
    _, said = _run(short, tmp_path / "again")
    assert said[0].startswith("feature cache: read 16 rows")


def test_a_cache_that_is_not_finished_leaves_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache: Path
) -> None:
    FAIL_AT.append(3)
    with pytest.raises(KeyboardInterrupt):
        _run(_recipe(tmp_path), tmp_path / "stopped")
    assert {p.suffix for p in cache.iterdir()} <= {".lock"}
    with monkeypatch.context() as patch:

        def full(*args: Any) -> None:
            raise OSError(28, "No space left on device")

        patch.setattr(np.lib.format, "write_array_header_1_0", full)
        _, said = _run(_recipe(tmp_path), tmp_path / "full")
    assert said == ["feature cache: off, it cannot be written (No space left on device)"]
    assert {p.suffix for p in cache.iterdir()} <= {".lock"}
    _, said = _run(_recipe(tmp_path), tmp_path / "again")
    assert said == ["feature cache: computed 16 rows"]


class FullDisk(io.FileIO):
    """A file on a disk that has room for `room` more bytes."""

    room = 0

    def write(self, data: Any) -> int:
        if self.tell() + len(data) > self.room:
            raise OSError(errno.ENOSPC, "No space left on device")
        return super().write(data)


@pytest.mark.parametrize("room", [0, 128, 400])  # the header has 128 bytes, the file 640
def test_a_disk_that_gets_full_does_not_stop_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache: Path, room: int
) -> None:
    """The refused bytes stay in the buffer of the file, and its `close` writes them again."""

    def full(path: Path, mode: str, opener: Any) -> io.BufferedWriter:
        return io.BufferedWriter(FullDisk(path, mode, opener=opener))

    with monkeypatch.context() as patch:
        patch.setattr(FullDisk, "room", room)
        patch.setattr(trainer, "open", full, raising=False)
        _, said = _run(_recipe(tmp_path), tmp_path / "full")
    assert said == ["feature cache: off, it cannot be written (No space left on device)"]
    assert {p.suffix for p in cache.iterdir()} <= {".lock"}  # closed: Windows can delete it
    _run(_recipe(tmp_path, freeze_cache="off"), tmp_path / "off")
    assert _losses(tmp_path / "full") == _losses(tmp_path / "off")


def test_two_runs_do_not_fill_the_same_file(tmp_path: Path, cache: Path) -> None:
    _run(_recipe(tmp_path), tmp_path / "first")
    (path,) = cache.glob("*.npy")
    aside = path.rename(path.with_suffix(".aside"))
    waits = threading.Event()
    said: list[str] = []

    def heard(message: str) -> None:
        said.append(message)
        if "waiting" in message:
            waits.set()

    def second() -> None:
        train(_recipe(tmp_path), tmp_path / "second", data=_rows(), device="cpu", progress=heard)

    other = threading.Thread(target=second)
    with filelock.FileLock(
        str(path.with_name(path.name.replace("-0.npy", ".lock")))
    ):  # a run that fills it
        other.start()
        assert waits.wait(60)
        aside.rename(path)
    other.join(60)
    assert [m.partition(" (")[0] for m in said if m.startswith("feature cache")] == [
        "feature cache: another run computes it, waiting", "feature cache: read 16 rows",
    ]  # fmt: skip


def _worker(rank: int, store: str, folder: str) -> None:
    """One of two processes that train the recipe; the disk is too small for the second only."""
    import torch.distributed as dist

    ranks = {"RANK": rank, "LOCAL_RANK": rank, "WORLD_SIZE": 2, "LOCAL_WORLD_SIZE": 2}
    os.environ.update({k: str(v) for k, v in ranks.items()})
    os.environ.update(
        MASTER_ADDR="127.0.0.1", MASTER_PORT="29500", TYSIRAI_CACHE=f"{folder}/cache-{rank}"
    )
    if rank:
        usage = shutil.disk_usage(folder)
        shutil.disk_usage = lambda path: usage._replace(free=0)  # type: ignore[assignment]
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2)
    try:
        said: list[str] = []
        recipe = Recipe.model_validate_json(Path(folder, "recipe.json").read_text("utf-8"))
        train(recipe, Path(folder, "run"), data=_rows(), device="cpu", progress=said.append)
        if not rank:
            Path(folder, "said.json").write_text(json.dumps(said), encoding="utf-8")
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(sys.platform == "darwin", reason="gloo over a file store: Linux and Windows")
def test_all_processes_of_a_run_use_the_cache_or_none(tmp_path: Path) -> None:
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with gloo is not available")
    recipe = _recipe(tmp_path)
    (tmp_path / "recipe.json").write_text(recipe.model_dump_json(by_alias=True), encoding="utf-8")
    store = "file:///" + (tmp_path / "store").as_posix().lstrip("/")
    mp.spawn(_worker, args=(store, str(tmp_path)), nprocs=2)
    said = json.loads((tmp_path / "said.json").read_text(encoding="utf-8"))
    assert [m for m in said if m.startswith("feature cache: off")] == [
        "feature cache: off, the outputs need 512B, more than 90% (0B) of the free disk space"
    ]
    _run(recipe, tmp_path / "one")
    assert np.allclose(_losses(tmp_path / "run"), _losses(tmp_path / "one"), atol=1e-4)


def test_a_folder_that_is_read_only_is_still_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refused(*args: Any, **options: Any) -> None:
        raise PermissionError(13, "Permission denied")

    _run(_recipe(tmp_path), tmp_path / "first")
    monkeypatch.setattr(filelock.FileLock, "acquire", refused)
    _, said = _run(_recipe(tmp_path), tmp_path / "read")
    assert len(said) == 1 and said[0].startswith("feature cache: read 16 rows")
    _, said = _run(_recipe(tmp_path, seed=1), tmp_path / "other")
    assert said == ["feature cache: off, it cannot be written (Permission denied)"]
