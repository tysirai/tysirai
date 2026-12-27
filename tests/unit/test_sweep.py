"""Sweeps (#657) and the fields a recipe gets by `--set`."""

from __future__ import annotations

import json
import os
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from tysirai import signals
from tysirai.cli.main import app
from tysirai.train import sweep
from tysirai.train.recipe import Recipe, set_fields
from tysirai.train.sweep import SweepError, config_name, configurations, run_sweep

RECIPE = {
    "recipe": "recipe/1",
    "model": "./graph.json",
    "data": {
        "train": [{"dataset": "toy/Text@v1", "split": "train", "ids": "train.txt"}],
        "id": "sample_id",
    },
    "loss": {"type": "cross_entropy", "logits": "head:logits"},
    "optimizer": {"name": "adam", "lr": 0.1},
    "steps": 10,
    "batch_size": 4,
}


def _sweep(tmp_path: Path, grid: dict[str, list[Any]], retries: int = 1) -> Path:
    (tmp_path / "recipe.yaml").write_text(yaml.safe_dump(RECIPE), encoding="utf-8")
    file = tmp_path / "sweep.yaml"
    spec = {"sweep": "sweep/1", "recipe": "recipe.yaml", "grid": grid, "retries": retries}
    file.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    return file


def _trainer(fail: set[str] | None = None) -> tuple[list[list[str]], Any]:
    """A runner that writes `train.json` as a finished training does, or fails for the
    configurations whose `--set` values are in `fail`."""
    calls: list[list[str]] = []

    def run(command: list[str], log: Path) -> int:
        calls.append(command)
        folder = Path(command[command.index("--out") + 1])
        folder.mkdir(parents=True, exist_ok=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("log\n", encoding="utf-8")
        assert log.parent != folder
        if fail and any(v in command for v in fail):
            (folder / "log.jsonl").write_text("", encoding="utf-8")  # a run that stopped
            return 1
        (folder / "train.json").write_text("{}", encoding="utf-8")
        return 0

    return calls, run


def test_fields_are_set_by_their_dotted_names() -> None:
    data = set_fields(
        RECIPE, {"optimizer.lr": 0.01, "data.train.0.ids": "b.txt", "select.metric": "f1"}
    )
    assert data["optimizer"]["lr"] == 0.01 and data["data"]["train"][0]["ids"] == "b.txt"
    assert data["select"] == {"metric": "f1"} and RECIPE["optimizer"]["lr"] == 0.1  # a copy
    with pytest.raises(ValueError, match="not an index of a list of 1"):
        set_fields(RECIPE, {"data.train.3.ids": "x"})
    with pytest.raises(ValueError, match="inside a value"):
        set_fields(RECIPE, {"steps.x": 1})


def test_a_value_given_twice_in_the_grid_is_refused() -> None:
    with pytest.raises(SweepError, match=r"optimizer.lr: each value once, got 0.01 twice"):
        configurations({"optimizer.lr": [0.01, 0.01], "batch_size": [4]})
    with pytest.raises(SweepError, match="each value once"):  # lists as values, too
        configurations({"data.resize": [[4, 8], [4, 8]]})
    assert len(configurations({"optimizer.lr": [0.01, 0.1], "batch_size": [4, 8]})) == 4


def test_a_recipe_with_fields_set_reads_its_files_next_to_it(tmp_path: Path) -> None:
    (tmp_path / "recipe.yaml").write_text(yaml.safe_dump(RECIPE), encoding="utf-8")
    (tmp_path / "train.txt").write_text("a\n", encoding="utf-8")
    recipe = Recipe.load(tmp_path / "recipe.yaml", {"batch_size": 8})
    assert recipe.batch_size == 8 and recipe.file("train.txt") == tmp_path / "train.txt"


def test_a_sweep_trains_each_configuration_once(tmp_path: Path) -> None:
    file = _sweep(tmp_path, {"optimizer.lr": [0.1, 0.01], "batch_size": [4, 8]})
    calls, run = _trainer()
    summary = run_sweep(file, tmp_path / "out", runner=run)
    rows = summary["configurations"]
    assert [r["status"] for r in rows] == ["done"] * 4 and len(calls) == 4
    assert rows[1]["values"] == {"optimizer.lr": 0.1, "batch_size": 8}
    assert json.loads((tmp_path / "out" / "sweep.json").read_text(encoding="utf-8")) == summary
    assert calls[1][-4:] == ["--set", "optimizer.lr=0.1", "--set", "batch_size=8"]
    # again: every configuration is complete, nothing runs
    calls.clear()
    again = run_sweep(file, tmp_path / "out", runner=run)
    assert calls == [] and {r["status"] for r in again["configurations"]} == {"skipped"}


def test_sweep_json_gives_the_selected_score_of_each_configuration(tmp_path: Path) -> None:
    file = _sweep(tmp_path, {"optimizer.lr": [0.1, 0.01]})

    def run(command: list[str], log: Path) -> int:  # a training with select, as the trainer
        folder = Path(command[command.index("--out") + 1])
        folder.mkdir(parents=True, exist_ok=True)
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text("log\n", encoding="utf-8")
        best = 0.9 if "optimizer.lr=0.1" in command else 0.7
        record = {"selected": {"epoch": 2, "step": 20}}
        (folder / "train.json").write_text(json.dumps(record), encoding="utf-8")
        (folder / "recipe.json").write_text(json.dumps({"select": {"metric": "f1"}}), "utf-8")
        lines = [{"epoch": 1, "step": 10, "f1": 0.5}, {"epoch": 2, "step": 20, "f1": best}]
        (folder / "val.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), "utf-8")
        return 0

    rows = run_sweep(file, tmp_path / "out", runner=run)["configurations"]
    assert [r["selected"] for r in rows] == [
        {"metric": "f1", "value": 0.9, "epoch": 2, "step": 20},
        {"metric": "f1", "value": 0.7, "epoch": 2, "step": 20},
    ]
    _, plain = _trainer()  # a run without select has no score
    (row,) = run_sweep(_sweep(tmp_path, {"steps": [3]}), tmp_path / "p", runner=plain)[
        "configurations"
    ]
    assert "selected" not in row


@pytest.mark.parametrize("seeds", [None, [1, 2]])
def test_a_run_of_a_changed_recipe_is_not_taken_as_complete(
    tmp_path: Path, seeds: list[int] | None
) -> None:
    """#766: the folder has the name of the grid values, which stay when the recipe changes."""
    file = _sweep(tmp_path, {"optimizer.lr": [0.1, 0.01]})
    base = {**RECIPE, "seeds": seeds} if seeds else RECIPE
    for lr in (0.1, 0.01):  # finished runs, as the trainer leaves them
        folder = tmp_path / "out" / config_name({"optimizer.lr": lr})
        for seed in seeds or [None]:
            run = {**RECIPE, "optimizer": {"name": "adam", "lr": lr}, "seed": seed or 0}
            where = folder / f"seed-{seed}" if seed else folder
            where.mkdir(parents=True)
            text = Recipe.model_validate(run).model_dump_json(by_alias=True)
            (where / "recipe.json").write_text(text, encoding="utf-8")
            (where / "train.json").write_text("{}", encoding="utf-8")
    calls, run_one = _trainer()
    for steps, status in ((10, "skipped"), (20, "failed")):
        changed = yaml.safe_dump({**base, "steps": steps})
        (tmp_path / "recipe.yaml").write_text(changed, encoding="utf-8")
        rows = run_sweep(file, tmp_path / "out", runner=run_one)["configurations"]
        assert [r["status"] for r in rows] == [status] * 2 and calls == []
    assert all("differs from the run in ['steps']" in r["error"] for r in rows)


def test_a_failed_configuration_is_reported_and_the_others_complete(tmp_path: Path) -> None:
    file = _sweep(tmp_path, {"optimizer.lr": [0.1, 0.01], "batch_size": [4, 0]}, retries=2)
    calls, run = _trainer(fail={"optimizer.lr=0.01"})
    rows = run_sweep(file, tmp_path / "out", runner=run, devices=["cpu", "cpu"])["configurations"]
    by = {(r["values"]["optimizer.lr"], r["values"]["batch_size"]): r for r in rows}
    assert by[0.1, 4]["status"] == "done" and by[0.1, 4]["attempts"] == 1
    assert by[0.01, 4]["status"] == "failed" and by[0.01, 4]["attempts"] == 3  # 1 + 2 retries
    assert by[0.1, 0]["status"] == "failed" and by[0.1, 0]["attempts"] == 0  # not a valid recipe
    assert "batch_size" in by[0.1, 0]["error"] and len(calls) == 4
    retried = [c for c in calls if "optimizer.lr=0.01" in c]
    assert "--resume" not in retried[0] and "--resume" in retried[1]  # its folder has files
    assert all(c[c.index("--device") + 1] == "cpu" for c in calls)


@pytest.mark.parametrize("seeds", [None, [1, 2]])
def test_a_failure_that_cannot_pass_is_not_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seeds: list[int] | None
) -> None:
    from tysirai.hosts.base import HostError
    from tysirai.train.attempts import Attempt
    from tysirai.train.trainer import TrainingError

    if seeds:
        monkeypatch.setitem(RECIPE, "seeds", seeds)
    ends: dict[str, list[BaseException | None]] = {
        "0.1": [TrainingError("step 3: the loss is nan")],
        "0.2": [HostError("the Hub cannot be reached"), HostError("the Hub cannot be reached")],
        "0.3": [TrainingError("of an earlier sweep"), None],  # then killed: no end
    }

    def run(command: list[str], log: Path) -> int:
        folder = Path(command[command.index("--out") + 1])
        folder = folder / f"seed-{seeds[-1]}" if seeds else folder
        folder.mkdir(parents=True, exist_ok=True)
        lr = next(c for c in command if c.startswith("optimizer.lr=")).partition("=")[2]
        exc = ends[lr].pop(0) if ends[lr] else None
        attempt = Attempt()
        attempt.start(folder, {})
        if exc is not None:
            attempt.end(exc)
        return 1

    file = _sweep(tmp_path, {"optimizer.lr": [0.1, 0.2, 0.3]})
    rows = run_sweep(file, tmp_path / "out", runner=run)["configurations"]
    assert [r["attempts"] for r in rows] == [1, 2, 1]
    assert [r["category"] for r in rows] == ["invalid", "transient", "invalid"]
    assert rows[0]["error"] == "TrainingError: step 3: the loss is nan"
    # again: the failed ones are tried again, and the error of the earlier call is not read
    row = run_sweep(file, tmp_path / "out", runner=run)["configurations"][2]
    assert row["attempts"] == 2 and row["category"] == "unexpected" and "error" not in row


def test_a_retry_that_succeeds_has_no_error(tmp_path: Path) -> None:
    from tysirai.hosts.base import HostError
    from tysirai.train.attempts import Attempt

    def run(command: list[str], log: Path) -> int:
        folder = Path(command[command.index("--out") + 1])
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "attempts.jsonl").is_file():
            (folder / "train.json").write_text("{}", encoding="utf-8")
            return 0
        attempt = Attempt()
        attempt.start(folder, {})
        attempt.end(HostError("the Hub cannot be reached"))
        return 1

    (row,) = run_sweep(_sweep(tmp_path, {"batch_size": [4]}), tmp_path / "out", runner=run)[
        "configurations"
    ]
    assert row["status"] == "done" and row["attempts"] == 2
    assert "error" not in row and "category" not in row


def test_a_record_that_cannot_be_read_does_not_stop_the_sweep(tmp_path: Path) -> None:
    def run(command: list[str], log: Path) -> int:
        folder = Path(command[command.index("--out") + 1])
        (folder / "attempts.jsonl").mkdir(parents=True, exist_ok=True)  # read as an OSError
        return 1

    rows = run_sweep(_sweep(tmp_path, {"batch_size": [4, 8]}), tmp_path / "out", runner=run)
    assert [(r["category"], r["attempts"]) for r in rows["configurations"]] == [
        ("unexpected", 2), ("unexpected", 2),
    ]  # fmt: skip


def test_a_recipe_refused_before_its_training_starts_is_not_tried_again(tmp_path: Path) -> None:
    pytest.importorskip("accelerate")
    file = _sweep(tmp_path, {"device_batch_size": [3]})  # of a batch of 4; a real process
    (row,) = run_sweep(file, tmp_path / "out", devices=["cpu"])["configurations"]
    assert row["attempts"] == 1 and row["category"] == "invalid"
    log = (tmp_path / "out" / row["log"]).read_text(encoding="utf-8")
    assert "is not a multiple" in log


def test_an_unknown_dataset_is_invalid_and_an_unreachable_catalog_is_not() -> None:
    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.catalog.tiers import CatalogError
    from tysirai.train.attempts import category

    assert category(CatalogError("no dataset")) == "invalid"
    assert category(CatalogUnavailableError("no network")) == "transient"


def test_the_folder_of_a_configuration_does_not_depend_on_the_order() -> None:
    assert config_name({"a": 1, "b": 2}) == config_name({"b": 2, "a": 1})
    assert configurations({"a": [1, 2], "b": [3]}) == [{"a": 1, "b": 3}, {"a": 2, "b": 3}]
    with pytest.raises(SweepError, match="no values"):
        configurations({"a": []})


def test_set_needs_a_field_and_a_value(tmp_path: Path) -> None:
    (tmp_path / "recipe.yaml").write_text(yaml.safe_dump(RECIPE), encoding="utf-8")
    result = CliRunner().invoke(
        app, ["train", str(tmp_path / "recipe.yaml"), "--out", str(tmp_path / "o"), "--set", "lr"]
    )
    assert result.exit_code == 2 and "expected FIELD=VALUE" in result.output


@pytest.mark.skipif(os.name != "posix", reason="Windows has no SIGTERM for another process")
@pytest.mark.parametrize("broken", [False, True])  # True: while the sweep ends on an error
def test_a_signal_reaches_the_running_trainings_and_nothing_more_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, broken: bool
) -> None:
    code = (
        "import pathlib, sys, time\n"
        "from tysirai.signals import exit_on_signals\n"
        "out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True)\n"
        "exit_on_signals()\n"
        "try:\n    (out / 'started').touch(); time.sleep(60)\n"
        "finally:\n    time.sleep(0.3); (out / 'saved').touch()\n"
    )
    monkeypatch.setattr(
        sweep, "_command", lambda recipe, folder, *_: [sys.executable, "-c", code, str(folder)]
    )
    monkeypatch.setattr(signals, "_may_wait", False)
    out, said = tmp_path / "out", []
    drained = threading.Event()

    def say(line: str) -> None:
        said.append(line)
        if broken and line.startswith(config_name({"batch_size": 4})):  # the first result
            while not list(out.glob("*/started")):  # the other one runs
                time.sleep(0.1)
            raise OSError("the disk is full")

    end = sweep._Processes.end

    def ended(self: Any, terminate: bool) -> None:
        end(self, terminate)
        drained.set()

    monkeypatch.setattr(sweep._Processes, "end", ended)

    def ask() -> None:
        while len(list(out.glob("*/started"))) < (1 if broken else 2):
            time.sleep(0.1)
        assert not broken or drained.wait(30)
        os.kill(os.getpid(), signal.SIGTERM)

    before = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        signals.exit_on_signals(wait=True)
        threading.Thread(target=ask, daemon=True).start()
        file = _sweep(tmp_path, {"batch_size": [4, 8, 16, 32]})
        with pytest.raises(SystemExit) as err:
            run_sweep(file, out, devices=["cpu", "cpu"], say=say)
    finally:
        signal.signal(signal.SIGTERM, before)
    assert err.value.code == 143
    deadline = time.monotonic() + 20  # an interrupted wait leaves the runs a moment
    while len(list(out.glob("*/saved"))) < len(list(out.glob("*/started"))):
        assert time.monotonic() < deadline
        time.sleep(0.1)
    started = len(list(out.glob("*/started")))
    assert 1 <= started < 4 if broken else started == 2
    if not broken:
        assert sum("ended with the sweep" in line for line in said) == 2
    assert not any("failed" in line or "attempt 2" in line for line in said)
