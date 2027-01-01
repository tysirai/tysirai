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
5. With `select`, the summary ends with a `ranking` of the configurations by the score that
   `select` kept, the mean over the seeds with `seeds` (`rank`).
6. In place of `grid`, `sample: {n: 20, seed: 0}` draws configurations from the ranges and lists
   of a `space` (`random_values`).
7. On SIGTERM or SIGHUP, the sweep passes SIGTERM to the runs, waits for their checkpoints and
   starts nothing more.

Built on: `itertools.product` for the grid and a local queue of processes; schedulers such as
SLURM run `tysirai train --set` themselves. Hydra's multirun does the same expansion, but it
takes over the configuration and the command line of the program it runs.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import queue
import signal
import statistics
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from tysirai.core.schema import load_yaml
from tysirai.files import replace
from tysirai.train import attempts

if TYPE_CHECKING:
    from tysirai.train.recipe import Recipe

__all__ = [
    "SweepError",
    "SweepFile",
    "configurations",
    "random_values",
    "rank",
    "ranking_lines",
    "read_summary",
    "run_sweep",
]

SUMMARY = "sweep.json"


class SweepError(ValueError):
    """A sweep file that cannot be run."""


class Range(BaseModel):
    """The values of a field in a random search: any number between two, evenly (`uniform`) or
    evenly on a log scale (`log_uniform`: as many between 0.001 and 0.01 as between 0.01 and
    0.1)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    uniform: tuple[float, float] | None = None
    log_uniform: tuple[float, float] | None = None

    @model_validator(mode="after")
    def _one(self) -> Range:
        if (self.uniform is None) == (self.log_uniform is None):
            raise ValueError("give uniform or log_uniform")
        low, high = self.uniform or self.log_uniform or (0, 0)
        if low >= high:
            raise ValueError(f"{low} is not below {high}")
        if self.log_uniform is not None and low <= 0:
            raise ValueError("log_uniform needs numbers above 0")
        return self

    def value(self, part: float) -> float:
        """The number at `part` (0 to 1) of the range, with 4 digits: the last bits of `exp`
        differ between computers, and they would give a configuration another folder."""
        if self.uniform is not None:
            low, high = self.uniform
            found = low + part * (high - low)
        else:
            assert self.log_uniform is not None
            low, high = self.log_uniform
            found = math.exp(math.log(low) + part * (math.log(high) - math.log(low)))
        return min(max(float(f"{found:.4g}"), low), high)


class Sample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    n: int = Field(ge=1)
    """How many configurations; a larger one keeps the first ones and adds to them."""
    seed: int = Field(default=0, ge=0)


class SweepFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sweep: Literal["sweep/1"]
    recipe: str
    """The `recipe/1` recipe, relative to the sweep file."""
    grid: dict[str, list[Any]] = Field(default_factory=dict)
    """Field of the recipe (dotted, as `--set`) to its values; every combination is run."""
    sample: Sample | None = None
    """A random search: `n` configurations drawn from `space`, in place of a `grid`."""
    space: dict[str, list[Any] | Range] = Field(default_factory=dict)
    """Field of the recipe to its values (a list) or to a range of numbers."""
    retries: int = Field(default=1, ge=0)

    @model_validator(mode="after")
    def _grid_or_sample(self) -> SweepFile:
        random = (self.sample is not None, bool(self.space))
        if random != ((False, False) if self.grid else (True, True)):
            raise ValueError("give a grid, or sample and space")
        return self


def _check_values(what: str, fields: Mapping[str, Any]) -> None:
    lists = {k: v for k, v in fields.items() if isinstance(v, list)}
    if empty := [k for k, v in lists.items() if not v]:
        raise SweepError(f"{what}: no values for {empty}")
    for key, values in lists.items():  # twice, a value would train twice into one folder (#810)
        # 1 and 1.0 are one number, whichever the field makes of them
        same = [int(v) if isinstance(v, float) and v.is_integer() else v for v in values]
        seen = Counter(json.dumps(v, sort_keys=True, default=str) for v in same)
        if twice := sorted(v for v, n in seen.items() if n > 1):
            raise SweepError(f"{what}: {key}: each value once, got {', '.join(twice)} twice")


def configurations(grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """Every combination of the values of `grid`, in the order of its fields."""
    _check_values("grid", grid)
    keys = list(grid)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*grid.values())]


def random_values(spec: SweepFile) -> list[dict[str, Any]]:
    """The configurations of a random search. A value depends only on the seed, the number of
    the draw and the name of the field, so it is the same on every computer, and a larger `n`
    keeps the first configurations. A combination that was drawn before is drawn again."""
    assert spec.sample is not None
    _check_values("space", spec.space)
    n = spec.sample.n
    found: dict[str, dict[str, Any]] = {}
    for draw in range(100 * n):
        values = {}
        for key, choice in spec.space.items():
            text = json.dumps([spec.sample.seed, draw, key])
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            part = int.from_bytes(digest[:6], "big") / 2**48  # from 0, below 1
            values[key] = (
                choice[int(part * len(choice))] if isinstance(choice, list) else choice.value(part)
            )
        found.setdefault(config_name(values), values)
        if len(found) == n:
            return list(found.values())
    raise SweepError(f"sample: {100 * n} draws gave fewer than {n} different configurations: "
                     "the space is too small")  # fmt: skip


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


def _comparable(recipes: Sequence[Recipe]) -> str | None:
    """Why the scores of `select` of these recipes cannot be ranked; `None` when they can."""
    if not recipes:
        return "no configuration has a valid recipe"
    if all(r.select is None for r in recipes):
        return "the recipe has no `select`: its metric gives each configuration a score"
    fields: dict[str, Callable[[Recipe], Any]] = {
        "select.metric": lambda r: r.select and r.select.metric,
        "select.mode": lambda r: r.select and r.select.mode,
        "data.val": lambda r: r.data.val,
        "data.val_limit": lambda r: r.data.val_limit,
        "data.target": lambda r: r.data.target,
        # the column by which the `ids` files of `data.val` select their rows
        "data.id": lambda r: r.data.id if any(s.ids for s in r.data.val) else None,
        "seeds": lambda r: r.seeds and sorted(r.seeds),  # paired by seed in `_close`
        "objective": lambda r: r.objective,  # the loss of an objective is its score
    }
    for name, read in fields.items():
        if any(read(r) != read(recipes[0]) for r in recipes[1:]):
            return f"the configurations differ in {name}, so their scores are not comparable"
    return None


def _close(first: dict[str, float], other: dict[str, float]) -> bool | None:
    """If the scores of two configurations, by seed, are too near to tell them apart: their mean
    difference, paired by seed, is at most twice its standard error. `None` below two seeds."""
    gaps = [first[s] - other[s] for s in first if s in other]
    if len(gaps) < 2:
        return None
    error = statistics.stdev(gaps) / math.sqrt(len(gaps))
    return abs(statistics.fmean(gaps)) <= 2 * error


def rank(rows: list[dict[str, Any]], recipes: Mapping[str, Recipe], out: Path) -> dict[str, Any]:
    """The configurations of a sweep from the best to the worst, by the score that `select`
    kept: the mean over the seeds with `seeds`. One without a score for every seed is in
    `not_ranked` with the reason. `problem` says why there is no ranking at all."""
    first = next(iter(recipes.values()), None)
    select = None if first is None else first.select
    found: dict[str, Any] = {
        "metric": None if select is None else select.metric,
        "mode": None if select is None else select.mode,
        "ranked": [], "not_ranked": [],
        "problem": _comparable(list(recipes.values())),
    }  # fmt: skip
    if found["problem"] is not None:
        return found
    scores: dict[str, dict[str, float]] = {}
    for row in rows:
        name, selected = row["name"], row.get("selected") or {}
        seeds = recipes[name].seeds if name in recipes else None
        by_seed = selected if seeds else {"": selected}
        values = {s: (one or {}).get("value") for s, one in by_seed.items()}
        kept = {s: v for s, v in values.items() if v is not None and math.isfinite(v)}
        if row["status"] == "failed":
            why = "failed"
            if seeds:
                done = sum(_complete(out / name / f"seed-{s}", None) for s in seeds)
                why += f", {done} of {len(seeds)} seeds finished" if done < len(seeds) else ""
        elif len(kept) < len(seeds or [0]):
            why = f"a score for {len(kept)} of {len(seeds)} seeds" if seeds else "no score"
        else:
            scores[name] = kept
            continue
        found["not_ranked"].append({"name": name, "why": why})
    means = {name: statistics.fmean(kept.values()) for name, kept in scores.items()}
    best_first = sorted(means, key=lambda n: means[n], reverse=found["mode"] == "max")
    for name in best_first:
        kept = scores[name]
        found["ranked"].append({
            "rank": 1 + [means[n] for n in best_first].index(means[name]), "name": name,
            "value": means[name], "lowest": min(kept.values()), "highest": max(kept.values()),
            "seeds": len(kept) if recipes[name].seeds else None,
            "close": None if name == best_first[0] else _close(scores[best_first[0]], kept),
        })  # fmt: skip
    return found


def ranking_lines(summary: dict[str, Any]) -> list[str]:
    """The ranking of a summary as text: a table, and what it does not say."""
    found = summary["ranking"]
    if found["problem"] is not None:
        return [f"No ranking: {found['problem']}"]
    ranked, lines = found["ranked"], []
    if ranked:
        values = {row["name"]: row["values"] for row in summary["configurations"]}
        by_seed = any(r["seeds"] for r in ranked)
        title = found["metric"] + (", mean (lowest to highest) of the seeds" if by_seed else "")
        table = [["rank", "name", *values[ranked[0]["name"]], title]]
        for r in ranked:
            score = f"{r['value']:#.4g}"
            if r["seeds"]:
                score += f" ({r['lowest']:#.4g} to {r['highest']:#.4g}), {r['seeds']} seeds"
            table.append([str(r["rank"]), r["name"], *map(str, values[r["name"]].values()), score])
        widths = [max(map(len, column)) for column in zip(*table, strict=True)]
        for cells in table:
            line = "  ".join(c.ljust(w) for c, w in zip(cells, widths, strict=True))
            lines.append(line.rstrip())
    lines += [f"Not ranked: {r['name']} ({r['why']})" for r in found["not_ranked"]]
    if len(ranked) > 1:
        close = [r["name"] for r in ranked if r["close"]]
        if any(r["close"] is None for r in ranked[1:]):
            lines.append("One run cannot tell which configurations are close to the first: "
                         "give the recipe `seeds`.")  # fmt: skip
        if close:
            lines.append(f"Close to the first: {', '.join(close)}.")
        lines.append(f"The score of the first is the best of {len(ranked)}, so it is probably too "
                     "good: evaluate it on data that the sweep did not use.")  # fmt: skip
    return lines


def read_summary(out: Path) -> dict[str, Any]:
    """The summary that the last sweep into `out` wrote."""
    path = out / SUMMARY
    if not path.is_file():
        raise SweepError(f"no {SUMMARY} in {out}: a sweep writes it when it ends")
    try:
        summary: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        none: dict[str, Any] = {"metric": None, "mode": None, "ranked": [], "not_ranked": []}
        why = "made by an older version; run the sweep again, complete runs are skipped"
        summary = {"ranking": {**none, "problem": why}, **summary}
        for row in summary["configurations"]:  # all that the command prints
            _ = row["name"], row["status"], row["values"].items()
        ranking_lines(summary)
    except (OSError, ValueError, LookupError, TypeError, AttributeError) as exc:
        raise SweepError(f"{path}: not the summary of a sweep") from exc
    return summary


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
    recipes: dict[str, Recipe] = {}
    todo: list[tuple[dict[str, Any], list[int] | None]] = []
    for values in configurations(spec.grid) if spec.grid else random_values(spec):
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
        folder, recipes[row["name"]] = out / row["name"], wanted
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
            folder, seeds = out / row["name"], recipes[row["name"]].seeds
            if seeds:
                found = {str(s): _selected(folder / f"seed-{s}") for s in seeds}
                if any(found.values()):
                    row["selected"] = found
            elif (one := _selected(folder)) is not None:
                row["selected"] = one
    summary = {
        "sweep": path.name, "recipe": spec.recipe, "configurations": rows,
        "ranking": rank(rows, recipes, out),
    }  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    part = out / f"{SUMMARY}.part"  # `--show` reads the last summary until this one is complete
    part.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    replace(part, out / SUMMARY)
    return summary
