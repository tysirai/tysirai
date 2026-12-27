"""Sweeps: one recipe trained with several sets of values (#657).

A sweep file names a `recipe/1` recipe and, under `grid`, the values of some of its fields; every
combination is one configuration, trained by `tysirai train RECIPE --set FIELD=VALUE ...` in a
process of its own:

    sweep: sweep/1
    recipe: recipe.yaml            # next to the sweep file
    grid:
      optimizer.lr: [0.001, 0.0003]
      batch_size: [32, 64]
    retries: 1                     # a failed configuration is tried again this many times

1. Each configuration trains into `OUT/cfg-<hash>/`, the hash of its values, so the folder of a
   configuration does not depend on the order of the grid. The recipe stays where it is, so
   the files it names are read as for `tysirai train`.
2. A configuration whose run is complete (`train.json`, or one per seed with `seeds`) is skipped,
   so a sweep that was stopped is started again with the same command. One that stopped in the
   middle resumes from its last checkpoint. A run of another recipe (the recipe changed since)
   is not taken for this one: the configuration is `failed`.
3. A failed configuration is tried again `retries` times, then reported; the others go on. One
   that cannot pass (`invalid` in `tysirai.train.attempts.category`: the recipe, the data, a loss
   that is not finite) is not tried again. `OUT/sweep.json` lists every configuration with its
   values, its status (`done`, `skipped`, `failed`), its error, the score that `select` kept
   and its log, `OUT/logs/cfg-<hash>.log` (outside the folder of the run, which the trainer
   wants empty or resumable).
4. The runs go one at a time, or one per device of `devices` at once (`cuda:0`, `cuda:1`).
5. On SIGTERM or SIGHUP, the sweep passes SIGTERM to the runs, waits for their checkpoints and
   starts nothing more.

Built on: `itertools.product` for the grid and a local queue of processes; schedulers such as
SLURM run `tysirai train --set` themselves. Hydra's multirun does the same expansion, but it
takes over the configuration and the command line of the program it runs.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import queue
import signal
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tysirai.core.schema import load_yaml
from tysirai.train import attempts

if TYPE_CHECKING:
    from tysirai.train.recipe import Recipe

__all__ = ["SweepError", "SweepFile", "configurations", "run_sweep"]

SUMMARY = "sweep.json"


class SweepError(ValueError):
    """A sweep file that cannot be run."""


class SweepFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sweep: Literal["sweep/1"]
    recipe: str
    """The `recipe/1` recipe, relative to the sweep file."""
    grid: dict[str, list[Any]] = Field(min_length=1)
    """Field of the recipe (dotted, as `--set`) to its values; every combination is run."""
    retries: int = Field(default=1, ge=0)


def configurations(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Every combination of the values of `grid`, in the order of its fields."""
    if empty := [k for k, v in grid.items() if not v]:
        raise SweepError(f"grid: no values for {empty}")
    for key, values in grid.items():  # twice, a value would train twice into one folder (#810)
        seen = Counter(json.dumps(v, sort_keys=True, default=str) for v in values)
        if twice := sorted(v for v, n in seen.items() if n > 1):
            raise SweepError(f"grid: {key}: each value once, got {', '.join(twice)} twice")
    keys = list(grid)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*grid.values())]


def config_name(values: dict[str, Any]) -> str:
    """The folder of a configuration: a hash of its values, whatever their order."""
    text = json.dumps(values, sort_keys=True, default=str)
    return "cfg-" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:10]


def _first_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        e = exc.errors()[0]
        return f"{'.'.join(str(p) for p in e['loc']) or 'recipe'}: {e['msg']}"
    return str(exc).splitlines()[0]


def _selected(run: Path) -> dict[str, Any] | None:
    """The epoch that `select` kept in a finished run: `metric`, `value`, `epoch`, `step`;
    None for a run without `select`."""
    try:
        chosen = json.loads((run / "train.json").read_text(encoding="utf-8")).get("selected")
        if not chosen:
            return None
        metric = json.loads((run / "recipe.json").read_text(encoding="utf-8"))["select"]["metric"]
        for line in (run / "val.jsonl").read_text(encoding="utf-8").splitlines():
            scores = json.loads(line)
            if scores.get("step") == chosen["step"]:
                return {"metric": metric, "value": scores.get(metric), **chosen}
    except (OSError, ValueError, KeyError, TypeError):  # a run without its files: no score
        return None
    return None


def _complete(folder: Path, seeds: list[int] | None) -> bool:
    if seeds:
        return all((folder / f"seed-{s}" / "train.json").is_file() for s in seeds)
    return (folder / "train.json").is_file()


def _changed(folder: Path, recipe: Recipe) -> str | None:
    """Why the complete runs in `folder` are not runs of `recipe`; `None` when they are. The
    same check as `tysirai train --resume`: the recipe, not the files it names."""
    from tysirai.train.trainer import TrainingError, check_folder

    runs = {folder: recipe}
    if recipe.seeds:
        runs = {
            folder / f"seed-{s}": recipe.model_copy(update={"seed": s, "seeds": None})
            for s in recipe.seeds
        }
    try:
        for where, one in runs.items():
            check_folder(where, one, resume=True)
    except TrainingError as exc:
        return str(exc)
    return None


def _attempts(folder: Path, seeds: list[int] | None) -> dict[Path, list[dict[str, Any]] | None]:
    """The recorded attempts of a configuration, by folder: one per seed with `seeds`. `None`
    for a record that cannot be read: the other configurations go on."""
    found: dict[Path, list[dict[str, Any]] | None] = {}
    for f in [folder / f"seed-{s}" for s in seeds] if seeds else [folder]:
        try:
            found[f] = attempts.read(f)
        except (OSError, ValueError):
            found[f] = None
    return found


def _command(recipe: Path, folder: Path, values: dict[str, Any], device: str | None,
             trust_code: bool) -> list[str]:  # fmt: skip
    command = [sys.executable, "-m", "tysirai", "train", str(recipe), "--out", str(folder)]
    for key, value in values.items():
        command += ["--set", f"{key}={json.dumps(value)}"]  # read back as JSON first (#809)
    if device is not None:
        command += ["--device", device]
    if trust_code:
        command.append("--trust-code")
    if folder.is_dir() and any(folder.iterdir()):
        command.append("--resume")
    return command


class _Processes:
    """The runs of a sweep, each a process that writes to its log."""

    def __init__(self) -> None:
        self.lock, self.ended = threading.Lock(), False
        self.running: set[subprocess.Popen[bytes]] = set()

    def run(self, command: list[str], log: Path) -> int:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("a", encoding="utf-8") as out:
            out.write("$ " + " ".join(command[1:]) + "\n")
            out.flush()
            with self.lock:  # no process starts after `end`
                if self.ended:
                    return 128 + signal.SIGTERM
                # a fixed argument list, no shell
                process = subprocess.Popen(
                    command, stdout=out, stderr=subprocess.STDOUT
                )  # nosemgrep
                self.running.add(process)
            try:
                return process.wait()
            finally:
                with self.lock:
                    self.running.discard(process)

    def end(self, terminate: bool) -> None:
        """Start no more processes; with `terminate`, also ask the running ones to end."""
        with self.lock:
            self.ended = True
            for process in self.running if terminate else ():
                process.terminate()


def run_sweep(
    path: Path,
    out: Path,
    *,
    devices: Sequence[str | None] = (None,),
    trust_code: bool = False,
    say: Callable[[str], None] = lambda _: None,
    runner: Callable[[list[str], Path], int] | None = None,
) -> dict[str, Any]:
    """Run the sweep of `path` into `out`; returns the summary written to `out/sweep.json`.
    `runner` runs one command into its log and gives its exit code (a test replaces it)."""
    from tysirai.train.recipe import Recipe

    try:
        spec = SweepFile.model_validate(load_yaml(path.read_text(encoding="utf-8-sig")))
    except (OSError, yaml.YAMLError) as exc:
        raise SweepError(f"{path}: not readable ({exc})") from exc
    except ValueError as exc:  # also a key given twice (#807)
        raise SweepError(f"{path}: {exc}") from exc
    recipe = (path.parent / spec.recipe).resolve()
    if not devices:
        raise SweepError("devices: give at least one")
    rows: list[dict[str, Any]] = []
    todo: list[tuple[dict[str, Any], list[int] | None]] = []
    for values in configurations(spec.grid):
        row: dict[str, Any] = {"name": config_name(values), "values": values}
        rows.append(row)
        try:
            wanted = Recipe.load(recipe, values)
        except (OSError, ValueError, ValidationError) as exc:  # this one only: the rest goes on
            row |= {
                "status": "failed", "attempts": 0,
                "category": "invalid", "error": _first_error(exc),
            }  # fmt: skip
            say(f"{row['name']}: not a valid recipe: {row['error']}")
            continue
        folder = out / row["name"]
        if not _complete(folder, wanted.seeds):
            todo.append((row, wanted.seeds))
        elif why := _changed(folder, wanted):
            row |= {"status": "failed", "attempts": 0, "category": "invalid", "error": why}
            say(f"{row['name']}: complete, but not of this recipe ({why}); give another --out")
        else:
            row |= {"status": "skipped", "attempts": 0}
            say(f"{row['name']}: complete; skipped")
    processes, stop = _Processes(), threading.Event()
    run = runner if runner is not None else processes.run
    free: queue.Queue[str | None] = queue.Queue()
    for device in devices:
        free.put(device)

    def work(item: tuple[dict[str, Any], list[int] | None]) -> None:
        row, seeds = item
        folder, device = out / row["name"], free.get()
        try:
            for attempt in range(1, spec.retries + 2):
                if stop.is_set():
                    return
                before = _attempts(folder, seeds)
                say(f"{row['name']}: attempt {attempt} on {device or 'the default device'}")
                code = run(_command(recipe, folder, row["values"], device, trust_code),
                           out / "logs" / f"{row['name']}.log")  # fmt: skip
                for key in ("category", "error"):  # of the attempt before
                    row.pop(key, None)
                if code == 0 and _complete(folder, seeds):
                    row |= {"status": "done", "attempts": attempt}
                    return
                if stop.is_set():
                    say(f"{row['name']}: ended with the sweep; the same command continues it")
                    return
                row |= {"status": "failed", "attempts": attempt, "category": "unexpected"}
                # what this process recorded; one that was killed has no error there
                for where, made in _attempts(folder, seeds).items():
                    known = before[where]
                    if made is None or known is None:
                        continue
                    for a in made[len(known) :]:
                        if error := a.get("error"):
                            row["category"] = error["category"]
                            row["error"] = f"{error['type']}: {error['message']}"
                if code == 2 and "error" not in row:  # `tysirai train` refused the request
                    row["category"] = "invalid"
                    row["error"] = "refused before the training started; the log has the reason"
                if row["category"] == "invalid":
                    break
            why = f" ({row['error']})" if "error" in row else ""
            say(f"{row['name']}: failed{why}; see {out / 'logs' / (row['name'] + '.log')}")
        finally:
            free.put(device)

    def end(exc: BaseException) -> None:
        stop.set()  # a terminal gives Ctrl+C to the runs itself: only a signal is passed on
        processes.end(terminate=isinstance(exc, SystemExit))

    try:
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            try:
                list(pool.map(work, todo))
            except BaseException as exc:  # the pool then waits for the runs
                end(exc)
                raise
    except SystemExit as exc:  # also a signal that comes while the pool waits
        end(exc)
        raise
    for row in rows:
        if (out / "logs" / f"{row['name']}.log").is_file():
            row["log"] = f"logs/{row['name']}.log"
        if row.get("status") in ("done", "skipped"):
            folder, seeds = out / row["name"], Recipe.load(recipe, row["values"]).seeds
            if seeds:
                found = {str(s): _selected(folder / f"seed-{s}") for s in seeds}
                if any(found.values()):
                    row["selected"] = found
            elif (one := _selected(folder)) is not None:
                row["selected"] = one
    summary = {"sweep": path.name, "recipe": spec.recipe, "configurations": rows}
    out.mkdir(parents=True, exist_ok=True)
    (out / SUMMARY).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
