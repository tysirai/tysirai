"""Samples of a generative model, one seed per sample (#880).

`sample` draws `n` samples from a model trained with an `objective` (its folder has
`generation.json`) into a folder:

1. Sample `i` uses the seed `first_seed + i` for its first noise and for the noise of every step,
   from its own CPU generator, so it does not depend on the batch, the part or the shard. With a
   condition, it takes the class `i` of the list given, which starts again at its end.
2. The samples are written in parts of `PART`, `part-<K>.arrow`, with the columns `seed` and
   `sample`: a PNG image when the data are images, else a float32 array. A model with conditions
   adds `condition_<graph input>`, the class of the sample.
3. `sample.json` (`sample/1`) has what gives the samples (model, solver, steps, seeds, precision,
   and the step of a training checkpoint), and in `made_by` the parts of each call with its
   device, code and environment. A part counts as finished when it is listed there, so one that
   was cut off is drawn again.

Built on: diffusers (the solvers), datasets and pyarrow (the parts), filelock.
"""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from tysirai.core.model import GraphModel
from tysirai.files import replace

if TYPE_CHECKING:
    from datasets import Dataset

    from tysirai.train.recipe import Objective

__all__ = ["PART", "PRECISIONS", "SOLVERS", "Sampler", "SamplingError", "load_samples", "sample"]

PART = 128
"""Samples per file, and the most that `resume` draws again after an interruption."""
SOLVERS = {"flow_matching": "euler", "ddpm": "ancestral"}
"""The solver of each objective."""
PRECISIONS = {"no": None, "fp16": torch.float16, "bf16": torch.bfloat16}
"""The dtype of `torch.autocast` around the network, by the names of the recipes."""
NAME = "sample.json"
GENERATION = "generation.json"
"""What a sampler must know of the training, beside a generative model and in its run folder."""


class SamplingError(RuntimeError):
    """The model is not generative, or the folder has other samples."""


def not_generative(model: GraphModel) -> str:
    """Why `model`, which has no `generation`, cannot be sampled."""
    said = f"{model.loaded_from or 'the model'} is not generative: "
    if model.checkpoint is None:
        return said + (
            f"it has no {GENERATION}, which `tysirai train` writes beside a model trained with an "
            "objective"
        )
    return said + (
        f"its run folder has no {GENERATION}, which `tysirai train` writes for a recipe with an "
        "objective; a run started by an older version has it after its training is resumed or done"
    )


def _classes(o: Objective, given: Mapping[str, int | Sequence[int]]) -> dict[str, list[int]]:
    """The values `given` for the conditions of the model, each as a list, when they fit."""
    said = {
        k: f"0 to {c.classes - 1}" + (f", or {c.empty} for none" if c.empty is not None else "")
        for k, c in o.condition.items()
    }
    if unknown := sorted(set(given) - set(said)):
        raise SamplingError(f"the model has no condition {', '.join(map(repr, unknown))}")
    if missing := [f"{k} ({v})" for k, v in said.items() if k not in given]:
        raise SamplingError(f"the model needs a condition: {', '.join(missing)}")
    found = {}
    for name, value in given.items():
        c, many = o.condition[name], [value] if isinstance(value, int | np.integer) else value
        values = [v.tolist() if hasattr(v, "tolist") else v for v in many]
        if not values:
            raise ValueError(f"condition {name}: no value")
        fits = {*range(c.classes), c.empty} - {None}
        if bad := [v for v in values if not isinstance(v, int | float) or v not in fits]:
            raise ValueError(f"condition {name}: {bad[0]!r}, expected {said[name]}")
        found[name] = [int(v) for v in values]
    return found


class Sampler:
    """Draws samples of `model`, on the device it is on. `solver` is the one of its objective.
    `precision` is that of the network only: the noise, the solver and `restore` are float32.
    `guidance` is for a model trained with `drop_condition`: each step takes
    `none + guidance * (class - none)` of the outputs of the network with the class and with
    none. At 1, the default, the network runs with the class only."""

    def __init__(
        self,
        model: GraphModel,
        *,
        solver: str | None = None,
        steps: int = 50,
        precision: str = "no",
        guidance: float = 1.0,
    ) -> None:
        from tysirai.train.objectives import make_objective
        from tysirai.train.recipe import Objective
        from tysirai.train.trainer import _parts, _upstream

        if precision not in PRECISIONS:
            raise ValueError(f"precision {precision!r}: expected one of {', '.join(PRECISIONS)}")
        self.dtype = PRECISIONS[precision]
        record = model.generation
        if record is None:
            raise SamplingError(not_generative(model))
        if record.get("schema") != "generation/1":
            raise SamplingError(f"generation.json: unknown schema {record.get('schema')!r}")
        self.model, self.steps, self.shape = model, steps, list(record["shape"])
        self.spec = o = Objective.model_validate(record["objective"])
        fits = SOLVERS.get(o.type)
        if fits is None:
            raise SamplingError(f"no solver for the objective {o.type!r}; known: {SOLVERS}")
        if solver not in (None, fits):
            raise SamplingError(f"solver {solver!r}: the objective {o.type} needs {fits!r}")
        if not (math.isfinite(guidance) and guidance >= 0):
            raise ValueError(f"guidance: a number from 0, got {guidance}")
        if guidance != 1 and o.drop_condition is None:
            raise SamplingError(
                "guidance: the model was trained without `drop_condition`, so it has no output "
                "for none"
            )
        self.guidance = float(guidance)
        self.solver = fits
        self.objective = make_objective(o.type, o.settings)
        if o.type == "ddpm" and self.objective.betas is not None:
            # a record without them is from before #945, when they did not depend on the steps
            self.objective.betas = record.get("beta_start", 0.0001), record.get("beta_end", 0.02)
        if o.type == "ddpm" and steps > self.objective.steps:
            raise SamplingError(f"steps {steps}: the model was trained with {self.objective.steps}")
        self.net = _parts(model, o)[1]
        needed = _upstream(model, o.restore, o.clean)[0] if o.restore else set[str]()
        self.back = [n for n in model.graph.order if n in needed]
        for ref in filter(None, (o.output, o.restore)):  # no output of the graph may read them
            name, _, port = ref.partition(":")
            node = model.executor.node(name)
            node.wanted = frozenset({*node.wanted, port})
        semantic = model.graph.input_port(o.input)[0].semantic
        self.image = semantic in ("image", "face") and (o.restore is not None or o.prepare is None)
        """Whether a sample is an image of the values 0 to 255."""

    def _schedule(self) -> Any:
        """The solver at its first step. Its times are given: those that diffusers chooses do not
        end at the data for every number of steps."""
        try:
            from diffusers import DDPMScheduler, FlowMatchEulerDiscreteScheduler
        except ImportError as exc:
            raise ImportError(f"{exc}; sampling needs the generate extra") from None
        if self.solver == "euler":
            euler: Any = FlowMatchEulerDiscreteScheduler(num_train_timesteps=1)
            euler.set_timesteps(sigmas=np.linspace(1, 0, self.steps, endpoint=False).tolist())
            return euler
        # the clipping of diffusers holds for data in [-1, 1], which a recipe does not promise
        ddpm = DDPMScheduler.from_config(self.objective.scheduler.config, clip_sample=False)
        times = np.linspace(self.objective.steps - 1, 0, self.steps).round().astype(int)
        ddpm.set_timesteps(timesteps=times.tolist())
        return ddpm

    def autocast(self, device: str | torch.device) -> contextlib.AbstractContextManager[Any]:
        """The context that the network runs in, refused on a device that cannot do it."""
        if self.dtype is None:
            return contextlib.nullcontext()
        kind = torch.device(device).type
        if kind == "cpu" and self.dtype == torch.float16:  # as in a training
            raise ValueError("precision fp16 needs a GPU; the CPU draws with bf16 or no")
        return torch.autocast(kind, dtype=self.dtype)

    @torch.no_grad()
    def draw(
        self, seeds: Sequence[int], condition: Mapping[str, Sequence[int]] | None = None
    ) -> torch.Tensor:
        """One sample per seed, in the unit of the data, on the CPU. `condition` gives, for each
        condition of the model, the class of each sample."""
        o, step = self.spec, self.model.executor.step
        classes = _classes(o, condition or {})
        for name, chosen in classes.items():
            if len(chosen) != len(seeds):
                raise ValueError(f"condition {name}: {len(chosen)} values for {len(seeds)} seeds")
        device = next((p.device for p in self.model.parameters()), torch.device("cpu"))
        draws = [torch.Generator().manual_seed(s) for s in seeds]
        x = torch.stack([torch.randn(self.shape, generator=g) for g in draws]).to(device)
        wanted = {k: torch.tensor(v, device=device) for k, v in classes.items()}
        none = {k: torch.full_like(v, o.condition[k].empty or 0) for k, v in wanted.items()}

        def network(x: torch.Tensor, t: torch.Tensor, given: dict[str, Any]) -> torch.Tensor:
            values: dict[str, Any] = {o.clean: x, o.time: t.to(device).expand(len(seeds)), **given}
            with self.autocast(device):
                for name in self.net:
                    step(name, values)
            found: torch.Tensor = values[o.output]
            # the solver rounds the sample to the dtype of the output
            return found if self.dtype is None else found.float()

        solver = self._schedule()
        for t in solver.timesteps:
            given = network(x, t, wanted)
            if self.guidance != 1:
                free = network(x, t, none)
                given = free + self.guidance * (given - free)
            x = solver.step(given, t, x, generator=draws, return_dict=False)[0]
        values: dict[str, Any] = {o.clean: x}
        for name in self.back:
            step(name, values)
        found: torch.Tensor = values[o.restore or o.clean].float().cpu()
        if bad := [s for s, v in zip(seeds, found, strict=True) if not v.isfinite().all()]:
            raise SamplingError(
                f"the samples of the seeds {bad[:5]} have values that are not finite"
            )
        return found


def _features(sampler: Sampler, shape: Sequence[int]) -> Any:
    import datasets

    column: Any
    if sampler.image:
        if len(shape) != 3 or shape[0] not in (1, 3):
            raise SamplingError(f"an image needs the shape (1 or 3, H, W), got {tuple(shape)}")
        column = datasets.Image()
    elif len(shape) == 1:
        column = datasets.Sequence(datasets.Value("float32"), length=shape[0])
    elif 2 <= len(shape) <= 5:
        column = getattr(datasets, f"Array{len(shape)}D")(shape=tuple(shape), dtype="float32")
    else:
        raise SamplingError(f"samples of the shape {tuple(shape)} cannot be written")
    classes = {f"condition_{k}": datasets.Value("int64") for k in sampler.spec.condition}
    return datasets.Features({"seed": datasets.Value("int64"), **classes, "sample": column})


def _cell(value: torch.Tensor, image: bool) -> Any:
    if not image:
        return value.numpy()
    from PIL import Image

    pixels = value.round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()
    return Image.fromarray(pixels[:, :, 0] if pixels.shape[2] == 1 else pixels)


def _write_part(
    path: Path, sampler: Sampler, seeds: range, batch_size: int, classes: dict[str, list[int]]
) -> None:
    """The samples of `seeds`; `classes` has the class of each one for each condition."""
    import pyarrow as pa
    from datasets import Dataset

    part = path.with_suffix(".tmp")
    writer: Any = None
    with part.open("wb") as file:  # pyarrow keeps a file open that it opened itself
        for at in range(0, len(seeds), batch_size):
            chosen = list(seeds[at : at + batch_size])
            own = {k: v[at : at + batch_size] for k, v in classes.items()}
            found = sampler.draw(chosen, own)
            samples = [_cell(v, sampler.image) for v in found]
            features = _features(sampler, found.shape[1:])
            cells = {
                "seed": chosen,
                **{f"condition_{k}": v for k, v in own.items()},
                "sample": samples,
            }
            table = Dataset.from_dict(cells, features=features).data
            writer = writer or pa.ipc.new_stream(file, table.table.schema)
            writer.write_table(table.table)
        writer.close()
    replace(part, path)


def _read(out: Path) -> dict[str, Any]:
    found: dict[str, Any] = json.loads((out / NAME).read_text(encoding="utf-8"))
    return found


def _finished(record: dict[str, Any]) -> set[int]:
    return {k for made in record["made_by"] for k in made["parts"]}


def _parts_of(record: dict[str, Any]) -> int:
    return -(-int(record["n"]) // int(record["part"]))


def _file(out: Path, k: int) -> Path:
    return out / f"part-{k:05d}.arrow"


def _write(out: Path, record: dict[str, Any]) -> None:
    part = out / f"{NAME}.tmp"
    part.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    part.replace(out / NAME)


def sample(
    model: str | GraphModel,
    out: str | Path,
    *,
    n: int,
    first_seed: int = 0,
    solver: str | None = None,
    steps: int = 50,
    batch_size: int = 64,
    device: str | None = None,
    resume: bool = False,
    shard: tuple[int, int] | None = None,
    trust_code: bool = False,
    progress: Callable[[str], None] | None = None,
    precision: str = "no",
    condition: Mapping[str, int | Sequence[int]] | None = None,
    guidance: float = 1.0,
    backend: str | None = None,
) -> dict[str, Any]:
    """Draw `n` samples of a generative model into the folder `out`, with the seeds `first_seed`
    to `first_seed + n - 1`. `shard=(i, m)` draws the part of one of `m` processes, all with the
    same folder; `resume` keeps the finished parts. `precision` (`no`, `fp16` or `bf16`) is that
    of the network, and `backend` the build of a model with several. `condition` gives the class
    for each condition of the model, by its graph input: a number for all samples, or a list (a
    column of a dataset, for example) whose value `i` is for sample `i`, from the start again at
    its end. `guidance` above 1 follows the class more strongly (`Sampler`). Gives `path`, `n`,
    `parts`, `done` (the finished parts) and `complete`; `load_samples` reads the folder."""
    from filelock import FileLock

    from tysirai.api import load
    from tysirai.devices import default_device
    from tysirai.eval.evaluator import model_identity
    from tysirai.runs.provenance import code, environment
    from tysirai.runs.provenance import precision as precision_of

    for name, value in {"n": n, "steps": steps, "batch_size": batch_size}.items():
        if value < 1:
            raise ValueError(f"{name} must be at least 1")
    if first_seed < 0 or first_seed + n > 2**63:
        raise ValueError("the seeds must be between 0 and 2^63 - 1")
    total = -(-n // PART)
    index, count = shard or (1, 1)
    if not 1 <= index <= count:
        raise ValueError(f"shard {index}/{count}: expected I/N with I from 1 to N")
    if count > total:
        raise ValueError(f"{n} samples have {total} parts of {PART}, too few for {count} shards")

    device = device or default_device()
    if isinstance(model, str):
        model = load(model, trust_code=trust_code, backend=backend)
    elif backend is not None:
        raise ValueError("backend: choose the build when the model is loaded")
    if model.loaded_from is None:
        raise SamplingError(
            f"the model has no address for {NAME}; save it and load it with tysirai.load"
        )
    model.to(device).eval()
    sampler = Sampler(model, solver=solver, steps=steps, precision=precision, guidance=guidance)
    classes = _classes(sampler.spec, condition or {})
    with sampler.autocast(device):
        found = precision_of(model, device)
    if sampler.dtype is not None and found["autocast"] is None:  # torch only warns
        raise ValueError(f"precision {precision}: not supported on {device}")
    gives: dict[str, Any] = {
        "schema": "sample/1", **model_identity(model), "overrides": model.overrides,
        "generation": model.generation,
        "solver": sampler.solver, "steps": steps, "first_seed": first_seed, "n": n, "part": PART,
        "column": "image" if sampler.image else "array", "precision": found,
    }  # fmt: skip
    if classes:
        gives |= {"condition": classes, "guidance": sampler.guidance}
    if model.checkpoint is not None:
        gives["checkpoint"] = {"step": model.checkpoint["step"]}
    gives = json.loads(json.dumps(gives))

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(out / "sample.lock"))
    mine = range(index - 1, total, count)
    with lock:
        if (out / NAME).is_file():
            record = _read(out)
            if differs := sorted(k for k, v in gives.items() if record.get(k) != v):
                raise SamplingError(f"{out} has samples made with another {', '.join(differs)}")
        # a call cut off in its first write leaves only the temporary file of the record
        elif any(p.name not in ("sample.lock", f"{NAME}.tmp") for p in out.iterdir()):
            raise SamplingError(f"{out} is not empty and has no {NAME}")
        else:
            record = {**gives, "model": model.loaded_from, "made_by": []}
            _write(out, record)
    done = _finished(record)
    if done & set(mine) and not resume:
        raise SamplingError(f"{out} has finished parts of these samples; resume keeps them")
    made: dict[str, Any] = {
        "parts": [], "shard": f"{index}/{count}", "batch_size": batch_size, "device": device,
        "code": code(), "environment": environment(device),
    }  # fmt: skip
    entry = None
    for k in mine:
        if k in done:
            continue
        first = first_seed + k * PART
        seeds = range(first, min(first + PART, first_seed + n))
        own = {c: [v[(s - first_seed) % len(v)] for s in seeds] for c, v in classes.items()}
        _write_part(_file(out, k), sampler, seeds, batch_size, own)
        made["parts"].append(k)
        with lock:  # another shard may have written since
            record = _read(out)
            if entry is None:
                entry = len(record["made_by"])
                record["made_by"].append(made)
            record["made_by"][entry] = made
            _write(out, record)
        if progress is not None:
            progress(f"part {k + 1} of {total}: seeds {seeds[0]} to {seeds[-1]}")
    with lock:
        done = _finished(_read(out))
    return {
        "path": str(out), "n": n, "parts": total, "done": len(done), "complete": len(done) == total,
    }  # fmt: skip


def load_samples(folder: str | Path) -> Dataset:
    """The samples of a complete folder of `sample`, in the order of their seeds."""
    from datasets import Dataset, concatenate_datasets

    folder = Path(folder)
    record = _read(folder)
    if missing := sorted(set(range(_parts_of(record))) - _finished(record)):
        raise SamplingError(f"{folder} is not complete: {len(missing)} parts are missing")
    parts = [Dataset.from_file(str(_file(folder, k))) for k in range(_parts_of(record))]
    return concatenate_datasets(parts)
