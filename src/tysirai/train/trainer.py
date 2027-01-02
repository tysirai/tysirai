"""Training of a graph from a recipe.

`train(recipe, out)` loads the model, builds the loss on the graph output named by the recipe,
and runs `recipe.steps` optimizer steps, or `recipe.epochs` passes over the training rows. The
output folder holds:

1. `recipe.json`: the recipe as it was run;
2. `log.jsonl`: one line per step (`step`, `loss`, `lr`);
3. `checkpoints/step-<N>/`: the state for exact resume (`tysirai.train.checkpoint`);
4. `model/`: the trained model, saved with `save_pretrained` (load it with
   `GraphModel.from_pretrained` or evaluate it as `file://<out>/model`); `training.json` in
   it names the training splits of the recipe, for the leak check of an evaluation;
5. `train.json`: the model source, the framework version, the environment and the code
   (`code`: the git commit and whether the source was changed, `null` for a wheel); for a
   graph file, also its git blob id (`graph_blob`), so the run can be tied to the file at a
   commit, and the modules the graph uses (`modules`, their node to their source).
   `attempts` gives the start, the code and the end of each attempt of the run, from
   `attempts.jsonl` (`tysirai.train.attempts`); `error.txt` has the traceback of a failure;
6. `graph.blob`: that blob id (`hosted:<name>` for a hosted model), written when the run
   starts, so a resume after the graph file changed, or now resolves to another source, is
   refused;
7. `ids.json`: the sha256 of each `ids` file the run reads, written when the run starts, so a
   resume after a sample list changed is refused; `train.json` gives them as `ids`;
8. `val.jsonl`, with validation splits: the scores of each validation (`epoch`, `step`, `n` and
   the binary metrics of the argmax of the loss logits), at the end of each epoch or as
   `validate_every` says. A checkpoint is written after each of them, and with `select` the
   model of the best one is saved in `model/` (a tie keeps the earlier one); `train.json` names
   it. With `data.val_limit`, `val_rows.json` has the numbers of the scored rows;
9. `mlflow.json`, with `track="mlflow"`: the id of the MLflow run of the curves, so a resume
   logs into it (`tysirai.hosts.mlflow_tracker`).

10. `graph.json`: the graph, written when the run starts, so its checkpoints can be evaluated
   (`tysirai.train.progress`). With an `objective`, also `generation.json`, as in `model/`, so
   they can be sampled (`tysirai.sampling`).
11. `classes.json`, with `loss.class_weight` or `data.sample`: the training rows of each class
   and the weights of `class_weight` (`tysirai.train.balance`), written at the first step, so a
   resume after these numbers changed is refused; `train.json` gives them as `classes`.

With `seeds`, each seed runs into its own folder `seed-<seed>/`, as a recipe with that `seed`.

Under `accelerate launch` the run is data parallel (DDP): `batch_size` is the global batch of
a step, each process takes its own slice of it, and the gradients are averaged, so the steps
and the learning rate do not depend on the number of processes. `device_batch_size` splits
the slice of a process into smaller batches whose gradients are accumulated. The main process
writes the files; every process validates the same rows. Launched with FSDP2
(`accelerate launch --use_fsdp --fsdp_version 2`), the weights and the optimizer state are
sharded over the processes; the checkpoints and the model are gathered and written whole, as
by a run on one process.

The order of the samples depends only on the seed and the epoch, and a checkpoint keeps the
random states, so a run stopped and resumed (`resume=True`) gives the same steps as a run
that was never stopped. The augmentation draw of a row depends only on the seed, the row
number in the training rows and, with `redraw: per_epoch`, the epoch.

Built on: accelerate, torch, datasets.
"""

from __future__ import annotations

import bisect
import contextlib
import functools
import hashlib
import json
import math
import os
import pickle
import random
import re
import shutil
import signal
import time
import traceback
import types
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from fnmatch import fnmatch
from fractions import Fraction
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from pydantic import ByteSize
from safetensors.torch import load_file

from tysirai.catalog.cards import ArraySpec
from tysirai.core.executor import Executor
from tysirai.core.model import GraphModel, UntrustedCodeError, untrusted_types
from tysirai.core.node import has_files
from tysirai.core.schema.graph import load_document, parse_raw
from tysirai.data.arrays import ArrayError, read_array, read_rows
from tysirai.data.broken import Place, broken, raise_named
from tysirai.data.images import rgb
from tysirai.devices import set_rng_states
from tysirai.files import replace
from tysirai.modules import expand, is_module
from tysirai.sampling import GENERATION
from tysirai.signals import kept as kept_signals
from tysirai.train import attempts, checkpoint
from tysirai.train.balance import balanced_draws, class_weights, count_classes, empty_classes
from tysirai.train.losses import (
    counted,
    lost_characters,
    make_loss,
    target_fault,
    target_filter,
)
from tysirai.train.objectives import make_objective
from tysirai.train.recipe import (
    Adapter,
    Objective,
    Pretrained,
    Recipe,
    Schedule,
    TrainSplit,
    sensitive_media,
    training_data,
    val_on_test,
)

__all__ = ["TrainingError", "check_targets", "select_ids", "train"]


class TrainingError(RuntimeError):
    """The recipe does not fit the model or the data."""


def train(
    recipe: Recipe | str | Path,
    out: str | Path,
    *,
    resume: bool = False,
    device: str | None = None,
    data: Any = None,
    val_data: Any = None,
    stop_after: int | None = None,
    trust_code: bool = False,
    progress: Callable[[str], None] | None = None,
    seed: int | None = None,
    track: str | None = None,
    workers: int = 0,
    overfit: int | None = None,
    detect_anomaly: bool = False,
) -> Path:
    """Train the model of `recipe` into the folder `out`; return the folder of the model.

    `data` replaces the training data of the recipe (a `datasets.Dataset` with the media and
    target columns), and `val_data` its validation data. `stop_after` stops after that many
    steps of this call, with a checkpoint (for jobs with a time limit). On SIGTERM or SIGHUP,
    `tysirai train` ends after the step with a checkpoint (`tysirai.signals`). `resume=True`
    continues from the last checkpoint in `out`. A `pairs/1` recipe (`tysirai.train.pairs`)
    is trained by `train_pairs`; `seed` replaces its seed. A `probe/1` recipe
    (`tysirai.train.probe`) is fitted by `fit_probe`. `track="mlflow"` also logs the curves
    to MLflow (`tysirai.hosts.mlflow_tracker`), for a `recipe/1` recipe. `workers` processes
    read the batches ahead, for each training process; with 0, one thread does. It does not change
    the result, so it is not in the recipe.

    `overfit` and `detect_anomaly` make a test of the recipe: `out` gets `test.json` and no model,
    no checkpoint and no `training.json`, and `out` is returned. `overfit=N` trains on the first N
    batches only, `stop_after` steps long (default `OVERFIT_STEPS`), and says how far the loss
    fell. `detect_anomaly` names the operation of the backward pass that gave the first NaN.

    The end of a `recipe/1` run (done, stopped, cancelled or failed, with the error) is recorded
    in `attempts.jsonl` of its folder.
    """
    attempt = attempts.Attempt()
    try:
        folder = _train(
            recipe, out, attempt, resume=resume, device=device, data=data, val_data=val_data,
            stop_after=stop_after, trust_code=trust_code, progress=progress, seed=seed,
            track=track, workers=workers, overfit=overfit, detect_anomaly=detect_anomaly,
        )  # fmt: skip
    except BaseException as exc:
        attempt.end(exc)
        raise
    attempt.end()
    return folder


def _train(
    recipe: Recipe | str | Path,
    out: str | Path,
    attempt: attempts.Attempt,
    *,
    resume: bool,
    device: str | None,
    data: Any,
    val_data: Any,
    stop_after: int | None,
    trust_code: bool,
    progress: Callable[[str], None] | None,
    seed: int | None,
    track: str | None,
    workers: int,
    overfit: int | None,
    detect_anomaly: bool,
) -> Path:
    """`train`, which records how `attempt` ends."""
    testing = overfit is not None or detect_anomaly
    if overfit is not None and overfit < 1:
        raise TrainingError(f"overfit must be 1 or more batches, got {overfit}")
    if testing and (resume or track is not None):
        raise TrainingError("a test of a recipe (overfit, detect_anomaly) has no resume or track")
    if track not in (None, "mlflow"):
        raise TrainingError(f"track: expected mlflow, got {track!r}")
    if workers < 0:
        raise TrainingError(f"workers must be 0 or more, got {workers}")
    if track is not None:  # checked before any file of the run is written
        try:
            import mlflow  # noqa: F401
        except ImportError as exc:
            raise ImportError(f"{exc}; --track mlflow needs the mlflow extra") from None
    if not isinstance(recipe, Recipe):
        from tysirai.train.pairs import is_pairs_recipe, train_pairs
        from tysirai.train.probe import fit_probe, is_probe_recipe, load_probe_recipe

        if track is not None and (is_probe_recipe(recipe) or is_pairs_recipe(recipe)):
            raise TrainingError("--track logs the curves of a recipe/1 recipe only")
        if workers and (is_probe_recipe(recipe) or is_pairs_recipe(recipe)):
            raise TrainingError("--workers reads the batches of a recipe/1 recipe only")
        if testing and (is_probe_recipe(recipe) or is_pairs_recipe(recipe)):
            raise TrainingError("overfit and detect_anomaly test a recipe/1 recipe only")
        if is_probe_recipe(recipe):
            if resume or stop_after is not None or data is not None or val_data is not None:
                raise TrainingError("a probe/1 recipe has no resume, stop_after, data or val_data")
            if seed is not None:
                raise TrainingError("seed replaces the seed of a pairs/1 recipe only")
            return fit_probe(
                load_probe_recipe(recipe), out, device=device or "cpu", trust_code=trust_code
            )

        if is_pairs_recipe(recipe):
            if resume or stop_after is not None or data is not None or val_data is not None:
                raise TrainingError("a pairs/1 recipe has no resume, stop_after, data or val_data")
            return train_pairs(
                recipe, out, device=device or "cpu", seed=seed, trust_code=trust_code,
                progress=progress,
            )  # fmt: skip
    if seed is not None:
        raise TrainingError("seed replaces the seed of a pairs/1 recipe only; edit the recipe")
    from accelerate import Accelerator, DataLoaderConfiguration, DistributedDataParallelKwargs
    from accelerate.state import AcceleratorState
    from accelerate.utils import DistributedType

    say = progress or (lambda message: None)
    recipe = recipe if isinstance(recipe, Recipe) else Recipe.load(recipe)
    # a withdrawn dataset is refused before the output folder is written
    read = [
        *(recipe.data.train if data is None else []),
        *(recipe.data.val if val_data is None else []),
    ]
    if read:
        from tysirai.catalog.tiers import CatalogError
        from tysirai.data.loaders import check_withdrawn

        for s in read:
            with contextlib.suppress(CatalogError):  # an unknown name fails when it is read
                check_withdrawn(s.dataset)
    if stop_after is not None and stop_after < 1:
        raise TrainingError(f"stop_after must be positive, got {stop_after}")
    if (refused := val_on_test(recipe.data.val, recipe.data.val_on_test)) is not None:
        raise TrainingError(refused)
    # rows given in code have no card; `tysirai train --check` gives rows read from one
    of_card, val_of_card = (
        given is None or "sample_id" in getattr(given, "column_names", ())
        for given in (data, val_data)
    )
    of_cards = [*(recipe.data.train * of_card), *(recipe.data.val * val_of_card)]
    spec = _array_spec(recipe, of_cards)  # refused before a file is written
    try:
        sensitive_media(
            of_cards, recipe.data.media, recipe.data.allow_sensitive, conditions=_conditions(recipe)
        )
    except ValueError as exc:
        raise TrainingError(str(exc)) from exc
    array, val_array = spec if of_card else None, spec if val_of_card else None
    out = Path(out)
    balanced = recipe.data.sample is not None
    if testing:
        recipe, val_data = _test_recipe(recipe, overfit, stop_after), None
    if recipe.data.augment is not None and recipe.data.augment.transforms:  # refused before data
        _compose(json.dumps([t.model_dump() for t in recipe.data.augment.transforms]))
    if recipe.seeds is not None:
        _refuse_test(out)
        for each in recipe.seeds:
            say(f"seed {each}")
            one = recipe.model_copy(update={"seed": each, "seeds": None})
            train(one, out / f"seed-{each}", resume=resume, device=device, data=data,
                  val_data=val_data, stop_after=stop_after, trust_code=trust_code,
                  progress=progress, track=track, workers=workers)  # fmt: skip
        return out
    # the precision and the device are process-wide state in accelerate: reset them so each
    # call sets its own (an initialized process group is kept)
    AcceleratorState._reset_state(reset_partial_state=True)
    accelerator = Accelerator(
        cpu=device == "cpu",
        mixed_precision=recipe.precision,
        device_placement=True,
        # the loop splits the global batch itself: the schedule steps once per step, not
        # once per process
        dataloader_config=DataLoaderConfiguration(split_batches=True),
        # a node off the path of the loss has weights without gradients, and a wrapped model can
        # skip weights in some steps only (layer drop), which no check before training sees; so
        # the flag is set by default, at the cost of one more walk of the autograd graph per step
        kwargs_handlers=[
            DistributedDataParallelKwargs(find_unused_parameters=recipe.find_unused_weights)
        ],
    )
    fsdp = accelerator.distributed_type == DistributedType.FSDP
    main, world, rank = (
        accelerator.is_main_process,
        accelerator.num_processes,
        accelerator.process_index,
    )
    if not main:
        say = lambda message: None  # noqa: E731
    if detect_anomaly and world > 1:  # an error in one process leaves the others waiting
        raise TrainingError("detect_anomaly: on one process only; run it without accelerate launch")
    device_batch = device_batch_of(recipe, world)
    micro = recipe.batch_size // (device_batch * world)  # batches accumulated per step
    ckpt_dir = out / "checkpoints"
    if resume:
        recipe = with_redraw_of(out, recipe)
    check_folder(out, recipe, resume)
    accelerator.wait_for_everyone()  # every process checked the folder before anything is written
    saved = out / "recipe.json"
    out.mkdir(parents=True, exist_ok=True)
    if main:
        from tysirai.runs.plugins import plugins
        from tysirai.runs.provenance import code

        if earlier := attempts.read(out):
            previous = earlier[-1]
            at = f" at step {previous['step']}" if "step" in previous else ""
            error = previous.get("error")
            why = f": {error['type']}: {error['message']}" if error else ""
            if previous["state"] == "unknown":
                why = ": it has no recorded end (killed, or an older version)"
            say(f"last attempt: {previous['state']}{at}{why}")
        attempt.start(out, code())  # the code of each attempt (#697) and its end (#736)
        if testing:  # from the start: a test that is stopped is no run either
            _write_test(out, overfit, detect_anomaly)

    torch.manual_seed(recipe.seed)
    checkpoints = checkpoint.newest_first(ckpt_dir) if resume else []
    _same_checkpoints([c.name for c in checkpoints], world)
    restoring = bool(checkpoints)
    # a resumed run takes its weights from its checkpoint: the pretrained file is not needed,
    # unless the checkpoints hold the adapter weights only. The main process fetches it first;
    # the others then read it from the cache
    with accelerator.main_process_first():
        model, blob = _model(
            recipe, trust_code, pretrained=not restoring or recipe.adapter is not None
        )
    used_modules = getattr(model, "used_modules", {})
    own = [] if recipe.objective is None else [recipe.objective.type]
    outside = (
        plugins([model.graph], objectives=own) if main else []
    )  # now: the sources may change meanwhile
    drawn_file = out / "init_drawn.json"  # kept for train.json, also across a resume
    if main and not restoring:
        drawn_file.unlink(missing_ok=True)  # the counts of an earlier failed attempt
        if (drawn := getattr(model, "init_drawn", None)) is not None:
            drawn_file.write_text(json.dumps(drawn, indent=2) + "\n", encoding="utf-8")
    if rank:  # same weights everywhere, but each process its own dropout draws
        torch.manual_seed((recipe.seed + rank) % 2**64)  # torch takes 64-bit seeds only
    mark = out / "graph.blob"  # the model of the first step, for every resume
    source = blob if blob is not None else f"hosted:{recipe.model}"  # a graph file or a name
    if restoring and mark.is_file():
        if mark.read_text(encoding="utf-8").strip() != source:
            raise TrainingError(
                f"resume: {recipe.model} changed since the run started; restore it "
                "or train in another folder"
            )
    elif restoring:
        blob = None  # started before graph.blob existed: the first graph is unknown
    elif main:  # from step 0 (also over a failed attempt): this model is the first one
        part = mark.with_name(mark.name + ".tmp")
        part.write_text(source + "\n", encoding="utf-8")
        replace(part, mark)
    graph = out / "graph.json"
    if main and not (restoring and graph.is_file()):  # the graph of a resume is the same one
        part = graph.with_name(graph.name + ".tmp")
        part.write_text(model._pinned_json(), encoding="utf-8", newline="\n")
        replace(part, graph)
    lists = _read_ids(recipe, data, val_data)  # read once: the bytes hashed are those used
    ids = {k: hashlib.sha256(v).hexdigest() for k, v in lists.items()}
    _check_ids(out / "ids.json", ids, restoring, main)
    if data is not None and main:  # no name to record for the leak check, also after a resume
        (out / "data-in-code").touch()
    (input_name,) = _single_input(model, recipe.objective)
    _check_sensors(model, recipe, of_cards)
    if spec is not None and main:
        from tysirai.nodes.arrays import unhandled_missing

        warned = unhandled_missing(model.document, spec.missing, recipe.data.media)
        if warned is not None:
            say(f"warning: {warned}")
    rows = data if data is not None else _data(recipe.data.train, recipe, lists)
    checked = val_data
    if checked is None and recipe.data.val:
        checked = _data(recipe.data.val, recipe, lists)
    if recipe.data.val and len(checked) == 0:
        raise TrainingError("the validation splits have no row")
    if checked is not None and (few_rows := limited_rows(recipe, len(checked))) is not None:
        say(f"data.val_limit: {len(few_rows)} of {len(checked)} validation rows are scored")
        if main:
            (out / "val_rows.json").write_text(
                json.dumps({"of": len(checked), "rows": few_rows}) + "\n", encoding="utf-8"
            )
        checked = checked.select(few_rows)
    for some, what in ((rows, "training"), (checked, "validation")):
        # a transform in code may need the other columns: its labels are checked at their batch
        if some is not None and getattr(some, "format", {}).get("type") != "custom":
            read_conditions(some, recipe, range(len(some)), what)
    if recipe.data.filter_targets:
        before = len(rows)
        rows = _filter_targets(rows, model, recipe, input_name, array)
        say(f"filter_targets: kept {len(rows)} of {before} samples")
    if overfit is not None:
        rows = _first_batches(rows, recipe, overfit, balanced)
        say(f"overfit: {recipe.steps} steps on the same {len(rows)} rows")
    frozen = _freeze(model, recipe.freeze)
    if recipe.adapter is not None:
        if fsdp:  # shortcut: no adapters under FSDP2 yet; add them when a pack needs both
            raise TrainingError(
                "adapter: not with FSDP2 yet; train on one or several GPUs with DDP"
            )
        _adapt(model, recipe.adapter)
    if recipe.sync_batchnorm and world > 1:
        if fsdp:  # shortcut: not tested with sharded weights; add it when a pack needs both
            raise TrainingError("sync_batchnorm: not with FSDP2 yet; train with DDP")
        if accelerator.device.type == "cpu":
            raise TrainingError("sync_batchnorm: PyTorch has it on GPUs only, not on the CPU")
        _sync_batchnorm(model, [n for n in model.executor.order if n not in frozen])
    features: dict[str, np.ndarray] | None = None
    rest: list[str] = []
    if frozen:
        plan = _prefix(model, frozen, input_name, recipe)
        if isinstance(plan, str):
            say(f"feature cache: off, {plan}")
        else:
            boundary, rest = plan
            model.to(accelerator.device)
            off_for: str | None = None
            for turn in (True, False):  # the main process writes the files, the others read them
                if off_for is None and main == turn:
                    found = _prefix_features(
                        model, frozen, boundary, rows, recipe, input_name, device_batch,
                        accelerator.device, say, array,
                    )  # fmt: skip
                    features, off_for = (None, found) if isinstance(found, str) else (found, None)
                if world > 1:  # all processes train on the features, or none does
                    from accelerate.utils import gather_object

                    off_for = next((w for w in gather_object([off_for]) if w is not None), None)
            if off_for is not None:
                features = None
                say(f"feature cache: off, {off_for}")
    batches_per_epoch = len(rows) // recipe.batch_size
    if batches_per_epoch == 0:
        raise TrainingError(f"{len(rows)} samples: fewer than one batch of {recipe.batch_size}")
    total = recipe.steps or batches_per_epoch * (recipe.epochs or 0)
    validated = validation_steps(recipe, batches_per_epoch, total)
    kind = recipe.kind
    uncertain = None if recipe.loss is None else recipe.loss.uncertain
    smoothing = 0.0 if recipe.loss is None else recipe.loss.label_smoothing
    loss_fn = (
        None if recipe.loss is None else make_loss(kind, model, recipe.scored, uncertain, smoothing)
    )
    if fsdp and recipe.objective is not None:
        # shortcut: not tested with sharded weights; add it when a pack needs both
        raise TrainingError("objective: not with FSDP2 yet; train with DDP")
    if fsdp and (recipe.optimizer.groups or recipe.optimizer.no_decay):
        # shortcut: not tested with the sharded optimizer state; add it when a pack needs both
        raise TrainingError("optimizer.groups and no_decay: not with FSDP2 yet; train with DDP")
    if fsdp and recipe.ema is not None:
        # shortcut: an average of sharded weights is not tested; add it when a pack needs both
        raise TrainingError("ema: not with FSDP2 yet; train with DDP")
    if fsdp and recipe.compile:
        # shortcut: not tested with sharded weights; add it when a pack needs both
        raise TrainingError("compile: not with FSDP2 yet; train with DDP")
    if fsdp and recipe.recompute:
        # shortcut: not tested with sharded weights; add it when a pack needs both
        raise TrainingError("recompute: not with FSDP2 yet; train with DDP")
    recomputed = _recompute(model, recipe.recompute)
    if compiled := _compile(model, recipe.compile):
        say(f"compile: {', '.join(compiled)}; the first step takes longer")
    optimizer, groups = _optimizer(recipe, model)
    lr_factor = _lr_factor(recipe, total)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    # the wrapped module returns the loss scores, so DDP averages the gradients of the step
    # (of an objective: the loss itself)
    wrapped: torch.nn.Module = (
        _Noisy(model, recipe)
        if recipe.objective is not None
        else _Scores(model, input_name, recipe.scored)
        if features is None
        else _Rest(model, rest, recipe.scored)
    )
    model, optimizer, schedule = accelerator.prepare(wrapped, optimizer, schedule)
    inner: GraphModel = accelerator.unwrap_model(model).model
    # without the search DDP leaves the average of the gradients unfinished when a weight has none,
    # and says so at the next step only: this one would be applied, and maybe saved
    reached: set[str] = set()
    expected: list[str] = []
    if world > 1 and not fsdp and not recipe.find_unused_weights:
        for name, weight_ in inner.named_parameters():
            if weight_.requires_grad:
                expected.append(name)
                weight_.register_post_accumulate_grad_hook(lambda _, name=name: reached.add(name))
    average = None
    if recipe.data.augment is not None:
        draws = "a new draw in every epoch"
        if recipe.data.augment.redraw == "per_run":
            draws = "one draw per row for the whole run"
        say(f"augment: {draws} (redraw: {recipe.data.augment.redraw})")
    if recipe.ema is not None:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

        # every process keeps the same one, since their weights are the same
        average = AveragedModel(inner, multi_avg_fn=get_ema_multi_avg_fn(recipe.ema.decay))
        average.requires_grad_(False)
        say("ema: the validation, the selection and the saved model use the averaged weights")
    judged = inner if average is None else cast(GraphModel, average.module)
    # with adapters, the checkpoints hold the trained weights and the buffers only
    kept = None if recipe.adapter is None else _trained(inner)
    if kept is not None:  # the checkpoints do not hold the base: a resume must find the same one
        base, base_file = _base_hash(inner, kept), out / "adapter-base.sha256"
        if restoring and base_file.is_file():
            if base_file.read_text(encoding="utf-8").strip() != base:
                raise TrainingError(
                    "resume: the base weights (init) changed since the run started; restore "
                    "them or train in another folder"
                )
        elif main and not restoring:
            base_file.write_text(base + "\n", encoding="utf-8")
    if fsdp:
        _rnn_without_cudnn(inner)
    sampled_as = None  # `generation.json`: a sampler reads it for the checkpoints and the model
    if main and recipe.objective is not None:
        generation = out / GENERATION
        if not (restoring and generation.is_file()):

            def first_row() -> Any:
                few = _batch(rows, [0], recipe, array)[recipe.data.media]
                images = _images(few, recipe, inner, input_name, [0], array=array)
                return _to(images, accelerator.device)

            record = _generation_record(
                accelerator.unwrap_model(model), first_row, accelerator.device
            )
            part = generation.with_name(generation.name + ".tmp")
            part.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            replace(part, generation)
        sampled_as = generation.read_bytes()

    step, early = 0, None
    log, val_log = out / "log.jsonl", out / "val.jsonl"
    if restoring:
        last, content, damaged = _read_newest(checkpoints, world, say)
        with accelerator.main_process_first():  # the others: for a folder that is not shared
            for bad in damaged:
                if bad.is_dir():
                    checkpoint.set_aside(bad)
        step = checkpoint.load(
            last, inner, optimizer, schedule, accelerator.scaler, process=rank, count=world,
            sharded=model if fsdp else None, strict=kept is None, content=content,
            average=average,
        )  # fmt: skip
        del content
        if main:
            _cut_log(log, step)
            _cut_val(val_log, step)
            _prune(ckpt_dir, val_log, recipe)  # a full disk: room before the next one is written
        say(f"resumed at step {step} from {last.name}")
        if step < total:  # the run may have ended between its last checkpoint and its model
            early = _stop_reason(val_log, recipe, accelerator)
    elif resume:
        if main:
            for old in (log, val_log):  # steps logged before any checkpoint are run again
                old.unlink(missing_ok=True)
        say("no checkpoint: restarting from step 0")
    if main:
        tmp = saved.with_name(saved.name + ".tmp")  # an interrupted write keeps the old file
        dump = json.dumps(recipe.model_dump(mode="json", by_alias=True), indent=2)
        tmp.write_text(dump + "\n", encoding="utf-8")
        replace(tmp, saved)
    attempt.begin(step)
    end = total if stop_after is None else min(total, step + stop_after)
    if early is not None:
        end = step
    model.train()
    share = device_batch * micro  # rows of a step for one process
    # bce counts some labels of a row and not others, and class weights give the rows other
    # shares, so the parts are weighted by what they count (losses.counted). Torch averages mixed
    # rows over their number, also with class weights: equal parts. The column is read alone,
    # without the images, unless a transform of the dataset (with_transform) may need the others
    custom = getattr(rows, "format", {}).get("type") == "custom"
    rule = None if recipe.loss is None else recipe.loss.class_weight
    uneven = kind == "bce" or (rule is not None and not recipe.mixes)
    sampled = recipe.data.sample is not None
    labels: Any = None
    if sampled:  # read once, for the draws of every epoch
        # a transform of the dataset may draw from the generator of the steps
        with torch.random.fork_rng(devices=[]):
            labels = list(rows[recipe.data.target])
    elif uneven and not custom:
        labels = rows[recipe.data.target]
    weight = 0.0
    class_weight: list[float] | None = None
    balance = rule is not None or sampled  # the classes are counted at the first batch
    opened = log.open("a", encoding="utf-8", newline="\n") if main else contextlib.nullcontext()
    if track is None and resume and (out / "mlflow.json").is_file():
        track = "mlflow"  # the curves of a tracked run go on in its MLflow run
        say("resuming the MLflow curves of this run (mlflow.json)")
    tracker = None
    if main and track == "mlflow":
        from tysirai.hosts.mlflow_tracker import MLflowTracker
        from tysirai.hosts.names import redact_text

        try:
            tracker = MLflowTracker(out, recipe.model_dump(mode="json"), say)
        except Exception as exc:
            say(f"MLflow: {redact_text(str(exc))}; training goes on without the curves")
    failed = stopping = False
    fell: list[float] = []  # the loss of each step of a test
    limit = None if recipe.checkpoint_minutes is None else 60 * recipe.checkpoint_minutes
    saved_at = time.perf_counter()
    # a transform in code may need the other columns, so its targets are checked at their batch
    unchecked = loss_fn is not None and (kind == "cross_entropy" or not custom)
    val_custom = getattr(checked, "format", {}).get("type") == "custom"
    orders: dict[int, torch.Tensor] = {}

    def rows_of(at: int) -> tuple[int, torch.Tensor, list[int]]:
        """The epoch of step `at`, the rows of the step, and those of this process. They depend
        on the seed and the epoch only, so a batch can be read before its step. With
        `data.sample` they are draws (`balanced_draws`): the row is `draw % len(rows)`."""
        epoch, index = divmod(at, batches_per_epoch)
        if epoch not in orders:
            if len(orders) > 1:  # this epoch and the next one, which is read ahead
                orders.pop(min(orders))
            generator = torch.Generator().manual_seed(_order_seed(recipe, epoch))
            orders[epoch] = (
                torch.randperm(len(rows), generator=generator)
                if not sampled
                else balanced_draws(labels, generator)
            )
        picked = orders[epoch][index * recipe.batch_size : (index + 1) * recipe.batch_size]
        return epoch, picked, picked[rank * share : (rank + 1) * share].tolist()

    def read_part(at: int, start: int) -> tuple[Any, Any]:
        """The targets of part `start` of step `at`, and its images on the CPU."""
        epoch, _, mine = rows_of(at)
        few = mine[start : start + device_batch]
        if features is not None:
            few = [i % len(rows) for i in few]
            return (None if loss_fn is None else rows[few][recipe.data.target]), None
        return parts[epoch, few]

    def wanted() -> Iterator[tuple[int, list[int]]]:
        """The epoch and the rows of each part from now to the end, for the workers."""
        for at in range(step, end):
            epoch, _, mine = rows_of(at)
            for start in range(0, share, device_batch):
                yield epoch, mine[start : start + device_batch]

    ragged, frames = inner.graph.accepts_ragged(input_name), inner.graph.frames_kept(input_name)
    parts = _Parts(rows, recipe, ragged, array, frames)
    # parts read ahead while the step runs (#820), by one thread or by `workers` processes, where
    # that is safe: augment.transforms seeds the global generator of torch, which the step also
    # draws from (a process has its own), and a transform of the dataset runs code of the user
    in_loop: str | None = (
        "the feature cache is read instead" if features is not None
        else "augment.transforms draws from the generator of torch" if (
            not workers and recipe.data.augment is not None and recipe.data.augment.transforms
        )
        else "the rows have a transform of the dataset" if custom
        else None
    )  # fmt: skip
    if features is None or workers:
        how = f"read ahead by {workers} workers" if workers else "the next batch is read ahead"
        say(f"data: {how if in_loop is None else 'read in the loop, ' + in_loop}")
    reader = ThreadPoolExecutor(max_workers=1) if in_loop is None and not workers else None
    loader: Any = None  # the iterator over the parts of the workers, started in the loop below
    timed = 0
    waited = spent = 0.0  # seconds for the data and for the whole steps, since the last checkpoint
    first, held, whole = step, 0.0, 0.0  # of the steps that `WAIT_STEPS` names
    ahead: dict[tuple[int, int], Future[tuple[Any, Any]]] = {}

    def next_part(at: int, start: int) -> tuple[Any, Any]:
        """Part `start` of step `at`, read ahead or now; then the next part is asked for."""
        if loader is not None:
            found = next(loader)  # in the order of `wanted`, which is the order of the loop
            if isinstance(found, BaseException):
                raise found
            return found
        if reader is None:
            return read_part(at, start)
        asked_for = ahead.pop((at, start), None) or reader.submit(read_part, at, start)
        nxt = (at, start + device_batch) if start + device_batch < share else (at + 1, 0)
        if nxt[0] < end:
            ahead[nxt] = reader.submit(read_part, *nxt)
        return asked_for.result()

    try:
        anomalies = torch.autograd.detect_anomaly() if detect_anomaly else contextlib.nullcontext()
        with opened as lines, kept_signals() as asked, anomalies:
            if workers and in_loop is None and step < end:
                loader = iter(
                    torch.utils.data.DataLoader(
                        parts, batch_size=None, sampler=wanted(), num_workers=workers,
                        collate_fn=_as_read, worker_init_fn=_worker_signals,
                        generator=torch.Generator(),  # else it draws from the one of the step
                    )
                )  # fmt: skip
            while step < end:
                began, had = time.perf_counter(), waited
                epoch, picked, mine = rows_of(step)
                if uneven:  # every process knows the whole step: no exchange needed
                    step_labels = (
                        [labels[i] for i in picked.tolist()]
                        if labels is not None
                        else rows[picked.tolist()][recipe.data.target]
                    )
                total_loss = torch.zeros((), device=accelerator.device)
                for start in range(0, share, device_batch):
                    few = mine[start : start + device_batch]
                    asked_at = time.perf_counter()
                    targets, cpu_images = next_part(step, start)
                    waited += time.perf_counter() - asked_at
                    if features is None:
                        images = _to(cpu_images, accelerator.device)
                    else:  # the outputs of the frozen nodes, read from the cache
                        images = {
                            r: torch.from_numpy(np.asarray(v[[i % len(rows) for i in few]])).to(
                                accelerator.device
                            )
                            for r, v in features.items()
                        }
                    parents = None
                    if recipe.mixes:
                        images, parents = _mix(images, recipe, step, rank * share + start)
                    # an objective draws the times and the noise of these rows itself; it has no
                    # targets, but the values of its conditions
                    given = (images,) if loss_fn is not None else (images, few, epoch, targets)
                    last_part = start + device_batch >= share
                    # the gradients are averaged over the processes once, at the last batch
                    with contextlib.ExitStack() as syncing:
                        if not last_part:
                            syncing.enter_context(accelerator.no_sync(model))
                        with accelerator.autocast():
                            scores = model(*given)
                            if unchecked:  # every label, once, before a wrong one stops the run
                                unchecked = False
                                sizes = None
                                if recipe.data.resize is None:
                                    sizes = row_shapes(
                                        inner, rows, recipe, input_name, accelerator.device, array
                                    )
                                if not recipe.data.filter_targets:  # those that fit were kept
                                    # a random transform of the dataset draws here: a resume has
                                    # the random state from after the check of the first start
                                    with (
                                        torch.random.fork_rng(devices=[])
                                        if restoring
                                        else contextlib.nullcontext()
                                    ):
                                        warned = check_targets(
                                            rows, recipe, inner, scores.shape, sizes
                                        )
                                    if warned is not None:
                                        say(f"warning: {warned}")
                                if checked is not None and not val_custom:
                                    check_targets(
                                        checked, recipe, inner, scores.shape, what="validation"
                                    )
                            if balance:
                                balance = False
                                class_weight = _balance(
                                    recipe, rows, scores.shape[-1], out, restoring, main
                                )
                                loss_fn = make_loss(
                                    kind, inner, recipe.scored, uncertain, smoothing, class_weight
                                )
                            if parents is not None:  # a probability for each class
                                classes = torch.eye(scores.shape[-1], device=scores.device)
                                targets = parents @ classes[torch.as_tensor(targets).long()]
                            loss = scores if loss_fn is None else loss_fn(scores, targets)
                            if not uneven:  # every sample counts: equal parts
                                loss = loss / micro
                            else:  # weighted by its share of what the step counts, times the
                                # processes, since DDP averages the gradients
                                if start == 0:
                                    weight = counted(kind, step_labels, uncertain, class_weight)
                                here = counted(kind, targets, uncertain, class_weight)
                                loss = loss * (here * world / weight if weight else 0.0)
                        # the second forward pass updates the statistics of a batch norm again
                        buffers = [b.clone() for node in recomputed for b in node.buffers()]
                        reached.clear()
                        try:
                            accelerator.backward(loss)
                        except RuntimeError as exc:
                            operation = re.search(r"Function '(\w+)' returned nan", str(exc))
                            if not detect_anomaly or operation is None:
                                raise
                            if torch.isfinite(loss):  # else the forward pass is named below
                                raise TrainingError(
                                    f"step {step + 1}: the backward pass of {operation[1]} gave "
                                    "the first NaN, from a finite loss; the warning above shows "
                                    "the line of the forward pass"
                                ) from exc
                        for b, once in zip(
                            (b for node in recomputed for b in node.buffers()), buffers, strict=True
                        ):
                            b.copy_(once)
                    total_loss += loss.detach()
                # each process by itself: where another one lacks a gradient, the backward pass
                # waits for it, and an exchange here would be taken for a part of the average
                if missed := [name for name in expected if name not in reached]:
                    more = f" and {len(missed) - 3} more" if len(missed) > 3 else ""
                    raise TrainingError(
                        f"step {step + 1}: no gradient for {', '.join(missed[:3])}{more}; set "
                        "find_unused_weights: true in the recipe"
                    )
                # with the loss, whether a process was asked to end, and whether the main one finds
                # a checkpoint due: all of them stop and save at the same step
                flag = total_loss.new_tensor(float(bool(asked)))
                late = main and limit is not None and time.perf_counter() - saved_at >= limit
                shared = accelerator.reduce(
                    torch.stack([total_loss, flag, total_loss.new_tensor(float(late))]),
                    reduction="mean",
                )
                if recipe.grad_clip is not None:
                    accelerator.clip_grad_norm_(model.parameters(), recipe.grad_clip)
                value, ending, due = shared.tolist()
                stopping = ending > 0
                if not math.isfinite(value):  # raised before the step: the weights are kept
                    with accelerator.autocast():  # the last batch again, a check after each node
                        where = _not_finite_node(inner, functools.partial(model, *given))
                    found = (
                        f"node {where} gave the first value that is not finite"
                        if where is not None
                        else "every node gave finite values, so the loss itself is not finite"
                    )
                    raise TrainingError(
                        f"step {step + 1}: the loss is {value}; on the last batch of the step, "
                        f"{found}; its rows: "
                        f"{_row_names(rows, recipe, [i % len(rows) for i in few])}"
                    )
                # the rate of the recipe, whatever the scale of the groups
                lr = recipe.optimizer.lr * lr_factor(schedule.scheduler.last_epoch)
                optimizer.step()
                # fp16 skips a step whose gradients are not finite: the average waits as well
                if average is not None and not accelerator.optimizer_step_was_skipped:
                    average.update_parameters(inner)
                schedule.step()
                optimizer.zero_grad()
                step += 1
                attempt.step = step
                took = time.perf_counter() - began
                spent += took
                timed += 1
                if step - first in WAIT_STEPS:
                    held, whole = held + waited - had, whole + took
                    if step - first == WAIT_STEPS[-1] and held >= WAIT_SHARE * whole:
                        say(_waits(held / whole, recipe, workers, custom, features is not None))
                if lines is not None:
                    lines.write(json.dumps({"step": step, "loss": value, "lr": lr}) + "\n")
                    lines.flush()
                if tracker is not None:  # a resume logs the steps after its checkpoint again
                    tracker.log(step, {"loss": value, "lr": lr})
                if testing:
                    fell.append(value)
                    if step % max(1, end // 10) == 0 or step == end:
                        _check_finite(inner, step, accelerator)
                        say(f"step {step}: loss {value:.4f}")
                scored = step in validated
                if scored:  # logged before the checkpoint of the step: a resume cuts it
                    with _gathered(model) if fsdp else contextlib.nullcontext():
                        scores = _validate(
                            judged, checked, recipe, input_name, accelerator, device_batch,
                            val_array,
                        )  # fmt: skip
                    check_select(recipe, [k for k in scores if k != "n"])
                    scores = {  # an undefined score (NaN, inf) is null: the file stays strict JSON
                        k: None if isinstance(x, float) and not math.isfinite(x) else x
                        for k, x in scores.items()
                    }
                    record = {"epoch": math.ceil(step / batches_per_epoch), "step": step, **scores}
                    if main:
                        with val_log.open("a", encoding="utf-8", newline="\n") as v:
                            v.write(json.dumps(record, allow_nan=False) + "\n")
                    if tracker is not None:
                        tracker.log(step, {f"val/{k}": x for k, x in scores.items() if k != "n"})
                    say(f"{_when(record, recipe)}: " + ", ".join(
                        f"{k} {x:.4f}" for k, x in scores.items() if isinstance(x, float)
                    ))  # fmt: skip
                    if step < total:
                        early = _stop_reason(val_log, recipe, accelerator)
                if not testing and (
                    step % recipe.checkpoint_every == 0
                    or step == end or scored or stopping or due > 0
                ):  # fmt: skip
                    # gradients that overflowed leave a finite loss; every process checks
                    _check_finite(inner, step, accelerator)
                    states = checkpoint.process_rng(accelerator.device)
                    if world > 1:  # every process takes part: the main one writes them all
                        from accelerate.utils import gather_object

                        every = gather_object([states])
                    else:
                        every = [states]
                    # sharded: every process takes part in gathering the whole state
                    full = checkpoint.full_state(inner, model, optimizer) if fsdp else None
                    if main:
                        try:
                            checkpoint.save(
                                ckpt_dir,
                                step,
                                inner,
                                optimizer,
                                schedule,
                                accelerator.scaler,
                                accelerator.device,
                                every,
                                full=full,
                                keep=kept,
                                average=average,
                            )
                        except checkpoint.HeldCheckpointError as exc:
                            chosen_from = scored and recipe.select is not None
                            if step == end or stopping or chosen_from:
                                raise
                            say(f"step {step}: no checkpoint, the training goes on: {exc}")
                        _prune(ckpt_dir, val_log, recipe)  # after the new one is in place
                    accelerator.wait_for_everyone()  # a resume finds the same checkpoint everywhere
                    say(
                        f"step {step}: loss {value:.4f}; data: {waited / timed:.2f} s of "
                        f"{spent / timed:.2f} s per step"
                    )
                    waited, spent, timed = 0.0, 0.0, 0
                    saved_at = time.perf_counter()
                if stopping or early is not None:
                    break
        if testing and not (stopping or asked):
            if main:
                _write_test(out, overfit, detect_anomaly, fell, say)
            return out
        if testing:
            say(f"the test was ended by a signal at step {step} of {end}")
            raise SystemExit(128 + (asked[0] if asked else signal.SIGTERM))
        if stopping or asked:  # every step so far is in the checkpoint
            say(f"ended by a signal at step {step} of {total}, with a checkpoint; "
                "resume to continue")  # fmt: skip
            raise SystemExit(128 + (asked[0] if asked else signal.SIGTERM))
        if early is not None:
            say(f"stop_early: the run is done at step {step} of {total} ({early})")
        elif step < total:
            attempt.state = "stopped"
            say(f"stopped at step {step} of {total}; resume to continue")
            return out
        _check_finite(inner, step, accelerator)  # every process, before any of them waits
        if not main:
            accelerator.wait_for_everyone()  # the main process writes the model
            return out / "model"
        selected, inner = None, judged
        if recipe.select is not None:
            selected = _best(val_log, recipe)
            chosen = ckpt_dir / f"step-{selected['step']:09d}"
            weights = chosen / checkpoint.WEIGHTS
            if not fsdp:
                best = checkpoint.used_weights(chosen, average is not None)
                inner.load_state_dict(best, strict=kept is None)
            say(f"selected {_when(selected, recipe)} ({recipe.select.metric} "
                f"{selected[recipe.select.metric]})")  # fmt: skip
        if fsdp:  # the sharded weights are not whole here: a plain copy takes those of the
            # checkpoint of the selected step, or of the last one (written at the last step)
            if selected is None:
                weights = ckpt_dir / f"step-{step:09d}" / checkpoint.WEIGHTS
            inner = _plain(inner, recipe, load_file(str(weights)))
        if recipe.adapter is not None:
            _merge(inner)
        folder = _finish(
            out,
            inner,
            recipe,
            accelerator.device,
            blob,
            step,
            outside,
            selected,
            groups,
            None if early is None else {"step": step, "of": total, "reason": early},
            used_modules,
        )
        if sampled_as is not None:
            (folder / GENERATION).write_bytes(sampled_as)
        if not (out / "data-in-code").exists():
            _record_training(folder, recipe, out, inner)
        accelerator.wait_for_everyone()
        return folder

    except BaseException:
        failed = True
        raise
    finally:  # the selection and the model are part of the run: a failure there is FAILED
        if reader is not None:  # a part read ahead after a stop is dropped: the resume reads it
            reader.shutdown(cancel_futures=True)
        if loader is not None:  # now, not when the last reference to it is gone
            loader._shutdown_workers()
        if tracker is not None:
            tracker.end("FAILED" if failed else "FINISHED")


OVERFIT_STEPS = 200
"""The length of `overfit` without `stop_after`."""
TEST_FILE = "test.json"
"""The file of a folder that holds a test of a recipe, and no run."""


def _test_recipe(recipe: Recipe, overfit: int | None, steps: int | None) -> Recipe:
    """The recipe of a test: no validation, and one seed. To learn the same batches by heart, the
    rate is constant (the recipe may warm up for longer than the test), each image is augmented
    once, and nothing mixes the rows or weights the classes, which a few rows may not have."""
    seeds = recipe.seeds or [recipe.seed]
    changed: dict[str, Any] = {
        "seed": seeds[0], "seeds": None, "select": None, "stop_early": None, "freeze_cache": "off",
        "compile": [],  # a compiled node would hide the operation that gave a NaN
    }  # fmt: skip
    data: dict[str, Any] = {"val": []}
    if overfit is not None:
        steps = steps or OVERFIT_STEPS
        warmup = min(recipe.schedule.warmup_steps, steps // 10)
        changed |= {"steps": steps, "epochs": None, "schedule": Schedule(warmup_steps=warmup)}
        data["sample"] = None  # the rows are drawn once, in `_first_batches`
        if recipe.data.augment is not None:
            once = {"redraw": "per_run", "mixup": None, "cutmix": None}
            data["augment"] = recipe.data.augment.model_copy(update=once)
        if recipe.loss is not None:
            changed["loss"] = recipe.loss.model_copy(update={"class_weight": None})
    return recipe.model_copy(update={**changed, "data": recipe.data.model_copy(update=data)})


def _first_batches(rows: Any, recipe: Recipe, batches: int, balanced: bool) -> Any:
    """The rows of the first batches of the training: the first rows of a dataset may all be of
    one class."""
    count = batches * recipe.batch_size
    if len(rows) < count:
        raise TrainingError(f"overfit: {batches} batches need {count} rows, there are {len(rows)}")
    generator = torch.Generator().manual_seed(_order_seed(recipe, 0))
    if balanced:
        order = balanced_draws(list(rows[recipe.data.target]), generator) % len(rows)
    else:
        order = torch.randperm(len(rows), generator=generator)
    return rows.select(order[:count].tolist())


def _write_test(
    out: Path,
    overfit: int | None,
    detect_anomaly: bool,
    losses: list[float] | None = None,
    say: Callable[[str], None] = lambda message: None,
) -> None:
    """Write `test.json`: at the start, and with the result at the end (`done`)."""
    found: dict[str, Any] = {"overfit": overfit, "detect_anomaly": detect_anomaly}
    found["done"] = losses is not None
    if losses is not None:
        found["steps"] = len(losses)
        if detect_anomaly:
            say(f"detect_anomaly: no NaN in the backward passes of {len(losses)} steps")
    if losses and overfit is not None:
        first, last = (sum(x) / len(x) for x in (losses[:overfit], losses[-overfit:]))
        found["loss"] = {"first": first, "last": last}
        say(f"overfit: the loss went from {first:.4f} to {last:.4f} in {len(losses)} steps")
        if last > first / 2:
            say(
                "warning: the model did not learn these batches by heart: look at the targets, "
                "the loss and the learning rate, or give more steps (--stop-after)"
            )
    (out / TEST_FILE).write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")


def device_batch_of(recipe: Recipe, world: int) -> int:
    """The rows that each of `world` processes puts on its device at once."""
    device_batch = recipe.device_batch_size or recipe.batch_size // world
    if device_batch < 1 or recipe.batch_size % (device_batch * world):
        raise TrainingError(
            f"batch_size {recipe.batch_size} is not a multiple of {world} processes times "
            f"device_batch_size {device_batch}"
        )
    if recipe.mixes and device_batch < 2:
        raise TrainingError(
            "augment.mixup and cutmix mix the rows of one forward pass, which has one row here: "
            "use a device_batch_size of 2 or more"
        )
    return device_batch


def _refuse_test(out: Path) -> None:
    if (out / TEST_FILE).is_file():
        raise TrainingError(f"{out} holds a test of a recipe, not a run; give another folder")


def check_folder(out: Path, recipe: Recipe, resume: bool) -> None:
    """Refuse a folder that holds another run, or on `resume` a run of another recipe."""
    # the record of an attempt that failed before it wrote anything else is not a run
    records = {attempts.FILE, attempts.ERROR_FILE}
    if not resume and out.exists() and any(p.name not in records for p in out.iterdir()):
        raise TrainingError(f"{out} is not empty; give another folder or resume=True")
    _refuse_test(out)
    saved = out / "recipe.json"
    if resume and saved.is_file():
        run, recipe = _run_recipe(saved), with_redraw_of(out, recipe)
        was, now = (
            run.model_dump(mode="json", by_alias=True),
            recipe.model_dump(mode="json", by_alias=True),
        )
        for one in (was, now):  # it permits a run and changes no step; a stricter rule may ask
            one["data"].pop("val_on_test")  # for it after the run started (#876)
            one["data"].pop("allow_sensitive")
            one.pop("checkpoint_minutes")  # it changes when the run is saved
            one.pop("checkpoint_keep")  # no step either: a full disk may ask for it (#938)
            one.pop("freeze_cache")  # it changes the speed only (#943)
            one.pop("compile")  # so does this, up to the last digits (#1100)
            one.pop("recompute")  # and this (#1098)
            one.pop("find_unused_weights")  # an error or the same step (#1099)
        changed = sorted(k for k in was.keys() | now.keys() if was.get(k) != now.get(k))
        if changed:
            raise TrainingError(f"resume: the recipe differs from the run in {changed}")


def _run_recipe(saved: Path) -> Recipe:
    """The recipe of a started run, read with the current schema: fields added since the run take
    their defaults, but `redraw`, whose default was `per_run` before v0.1.9."""
    try:
        data = json.loads(saved.read_text(encoding="utf-8"))
        if (augment := data["data"].get("augment")) is not None:
            augment.setdefault("redraw", "per_run")
        return Recipe.model_validate(data)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise TrainingError(f"{saved}: not readable ({exc}); restore it to resume") from None


def with_redraw_of(out: Path, recipe: Recipe) -> Recipe:
    """`recipe` with the `redraw` of the run in `out` when it gives none: a run started with the
    older default goes on as it began."""
    augment, saved = recipe.data.augment, out / "recipe.json"
    if augment is None or "redraw" in augment.model_fields_set or not saved.is_file():
        return recipe
    if (was := _run_recipe(saved).data.augment) is None or was.redraw == augment.redraw:
        return recipe
    data = recipe.data.model_copy(
        update={"augment": augment.model_copy(update={"redraw": was.redraw})}
    )
    return recipe.model_copy(update={"data": data})


def _order_seed(recipe: Recipe, epoch: int) -> int:
    """The seed of the order of the rows of an epoch (`recipe.order`, #765)."""
    if recipe.order == "pair":
        return int(np.random.SeedSequence([recipe.seed, epoch]).generate_state(1, np.uint64)[0])
    return recipe.seed + epoch


def check_select(recipe: Recipe, scores: list[str]) -> None:
    """Refuse a `select.metric` that is not in the scores of the validation."""
    if recipe.select is not None and recipe.select.metric not in scores:
        raise TrainingError(
            f"select.metric {recipe.select.metric!r} is not a score of this model; "
            f"its validation gives {sorted(scores)}"
        )


def check_targets(
    rows: Any,
    recipe: Recipe,
    model: GraphModel,
    shape: Sequence[int],
    row_shape: Callable[[int], Sequence[int]] | None = None,
    what: str = "training",
) -> str | None:
    """Refuse a target that does not fit the loss (`losses.target_fault`): the error has the
    first row, by its sample id or its number, and the count of the rows. `shape` is that of the
    loss scores of a batch. Without `data.resize` the frames of a `ctc` model may differ between
    images: `row_shape` then gives the shape for the image of one row. Returns a warning."""
    kind, column = recipe.kind, rows[recipe.data.target]
    fault = target_fault(kind, model, recipe.scored, shape)
    bad = [(i, v, why) for i, v in enumerate(column) if (why := fault(v)) is not None]
    if kind == "ctc" and row_shape is not None:
        bad = [
            (i, v, why)
            for i, v, _ in bad
            if (why := target_fault(kind, model, recipe.scored, row_shape(i))(v)) is not None
        ]
    if bad:
        i, value, why = bad[0]
        names = getattr(rows, "column_names", ())
        name = next((n for n in (recipe.data.id, "sample_id") if n in names), None)
        where = f"{what} row {i}" if name is None else f"sample {rows[name][i]!r}"
        raise TrainingError(
            f"{where}: {recipe.data.target} {value!r} does not fit the {kind} loss: {why}; "
            f"{len(bad)} of the {len(rows[recipe.data.target])} {what} rows do not fit"
        )
    if kind == "ctc" and (lost := lost_characters(model, recipe.scored, column)):
        return (
            f"{lost} of the {len(column)} targets have characters that are not in the alphabet "
            "of the model; the loss leaves them out"
        )
    return None


def _conditions(recipe: Recipe) -> list[str]:
    """The columns that a generative model takes as a condition."""
    return (
        [] if recipe.objective is None else [c.field for c in recipe.objective.condition.values()]
    )


def read_conditions(
    batch: Any, recipe: Recipe, few: Sequence[int], what: str = "training"
) -> dict[str, torch.Tensor]:
    """The class of each row for the conditions of an objective, by their graph input. `batch`
    has the columns of the rows `few`; a class out of range is refused, with its first row."""
    found: dict[str, torch.Tensor] = {}
    columns = getattr(batch, "column_names", batch)
    for name, c in {} if recipe.objective is None else recipe.objective.condition.items():
        if c.field not in columns:
            raise TrainingError(f"condition {name}: the {what} data has no column {c.field!r}")
        given = [v.tolist() if hasattr(v, "tolist") else v for v in batch[c.field]]
        if bad := [i for i, v in enumerate(given) if v not in range(c.classes)]:
            at = bad[0]
            own = next((n for n in (recipe.data.id, "sample_id") if n in columns), None)
            where = f"{what} row {few[at]}" if own is None else f"sample {batch[own][at]!r}"
            raise TrainingError(
                f"condition {name}: {where}: {c.field} {given[at]!r} is not a class from 0 to "
                f"{c.classes - 1}; {len(bad)} of {len(given)} rows do not fit"
            )
        found[name] = torch.tensor([int(v) for v in given], dtype=torch.int64)
    return found


def _balance(
    recipe: Recipe, rows: Any, classes: int, out: Path, restoring: bool, main: bool
) -> list[float] | None:
    """The weights of the classes for the loss, None with `data.sample`. The count of each class
    and the weights go to `classes.json`; a resume counts again, and refuses other numbers."""
    # a transform of the dataset may draw from the generator of the steps
    with torch.random.fork_rng(devices=[]):
        found = class_balance(recipe, rows, classes)
    saved = out / "classes.json"
    if restoring and saved.is_file():
        was = json.loads(saved.read_text(encoding="utf-8"))
        if was != found:
            raise TrainingError(
                f"resume: the training rows of the classes changed since the run started: {was}, "
                f"now {found}; restore the data or train in another folder"
            )
    elif main:
        part = saved.with_name(saved.name + ".tmp")
        part.write_text(json.dumps(found) + "\n", encoding="utf-8")
        replace(part, saved)
    return found.get("weights")


def class_balance(recipe: Recipe, rows: Any, classes: int) -> dict[str, Any]:
    """The training rows of each class, and with `loss.class_weight` the `weights`. A class
    that cannot be balanced is refused."""
    rule = None if recipe.loss is None else recipe.loss.class_weight
    if isinstance(rule, list) and len(rule) != classes:
        raise TrainingError(
            f"loss.class_weight: {len(rule)} weights for the {classes} classes of {recipe.scored}"
        )
    uncertain = None if recipe.loss is None else recipe.loss.uncertain
    counts = count_classes(recipe.kind, rows[recipe.data.target], classes, uncertain)
    if not isinstance(rule, list) and (empty := empty_classes(counts)):
        what = "data.sample" if rule is None else "loss.class_weight"
        raise TrainingError(f"{what}: {', '.join(empty)}, so it cannot be balanced")
    return counts if rule is None else {**counts, "weights": class_weights(rule, counts)}


def row_shapes(
    model: GraphModel, rows: Any, recipe: Recipe, input_name: str, device: Any, array: Any
) -> Callable[[int], Sequence[int]]:
    """The shape of the loss scores for the image of one row, run once per input size."""
    seen: dict[tuple[int, ...], Sequence[int]] = {}

    def shape(i: int) -> Sequence[int]:
        images = _images(
            _batch(rows, [i], recipe, array)[recipe.data.media],
            recipe,
            model,
            input_name,
            array=array,
            at=[i],
        )
        size = tuple(images[0].shape)
        if size not in seen:
            training = model.training
            model.eval()
            try:
                with torch.no_grad():
                    found = model.executor.run({input_name: _to(images, device)})["values"]
            finally:
                model.train(training)
            seen[size] = tuple(found[recipe.scored].shape)
        return seen[size]

    return shape


class _Scores(torch.nn.Module):
    """The loss scores of a graph for one input: the module that DDP wraps."""

    def __init__(self, model: GraphModel, input_name: str, logits: str) -> None:
        super().__init__()
        self.model, self.input_name, self.logits = model, input_name, logits

    def forward(self, images: Any) -> Any:
        return self.model.executor.run({self.input_name: images})["values"][self.logits]


def _upstream(model: GraphModel, ref: str, cut: str | None = None) -> tuple[set[str], set[str]]:
    """The nodes that `ref` needs, and the graph inputs (and `cut`) that they read; the search
    stops at the value `cut`."""
    nodes, read, todo = set[str](), set[str](), [ref]
    while todo:
        at = todo.pop()
        if at == cut or ":" not in at:
            read.add(at)
        elif (name := at.partition(":")[0]) not in nodes:
            nodes.add(name)
            todo += model.graph.nodes[name].inputs.values()
    return nodes, read


def _parts(model: GraphModel, o: Objective) -> tuple[list[str], list[str]]:
    """The nodes before the noise is added, and those of the network, in their order. A graph
    whose network sees the data without the noise is refused: its loss would mean nothing."""
    inputs, conditions = sorted(model.document.inputs), sorted(o.condition)
    if inputs != sorted([o.input, o.time, *conditions]):
        wanted = f"{o.input!r} and {o.time!r}"
        if conditions:
            wanted = f"{o.input!r}, {o.time!r} and the conditions {conditions}"
        raise TrainingError(f"objective: the graph inputs must be {wanted}, got {inputs}")
    before, read = _upstream(model, o.clean) if o.prepare is not None else (set(), {o.input})
    if read != {o.input}:
        raise TrainingError(f"objective.prepare: {o.clean} must read {o.input!r} only")
    net, read = _upstream(model, o.output, o.clean)
    if read != {o.clean, o.time, *conditions}:
        also = f", the conditions {conditions}" if conditions else ""
        raise TrainingError(
            f"objective.output: {o.output} must read the noisy value of {o.clean!r} and the time "
            f"{o.time!r}{also}, and nothing else; it reads {sorted(read)}"
        )
    if o.restore is not None and _upstream(model, o.restore, o.clean)[1] != {o.clean}:
        raise TrainingError(f"objective.restore: {o.restore} must read {o.clean!r} only")
    return [n for n in model.graph.order if n in before], [n for n in model.graph.order if n in net]


def _draws(seed: int, epoch: int, rows: list[int], tag: int) -> list[torch.Generator]:
    """One generator per row. The tag (1 in training, 2 in validation, 3 for the conditions that
    are dropped) keeps the draws apart from those of the augmentation and of the other tags."""
    key = [np.random.SeedSequence([seed, row, epoch, tag]) for row in rows]
    return [torch.Generator().manual_seed(int(k.generate_state(1, np.uint64)[0])) for k in key]


class _Noisy(torch.nn.Module):
    """The loss of an objective on a batch: the module that DDP wraps."""

    def __init__(self, model: GraphModel, recipe: Recipe) -> None:
        super().__init__()
        assert recipe.objective is not None
        self.model, self.seed, self.spec = model, recipe.seed, recipe.objective
        self.objective = make_objective(self.spec.type, self.spec.settings)
        self.before, self.net = _parts(model, self.spec)

    def clean(self, images: Any) -> torch.Tensor:
        """The batch in the space of the model."""
        values: dict[str, Any] = {self.spec.input: images}
        with torch.no_grad():
            for name in self.before:
                self.model.executor.step(name, values)
        x = values[self.spec.clean]
        if not isinstance(x, torch.Tensor) or not x.is_floating_point():
            got = x.dtype if isinstance(x, torch.Tensor) else type(x).__name__
            raise TrainingError(
                f"objective: noise is added to one float tensor, but {self.spec.clean!r} is {got}; "
                "scale the data in a node and name its output in objective.prepare"
            )
        return x

    def forward(
        self,
        images: Any,
        rows: list[int],
        epoch: int,
        conditions: dict[str, torch.Tensor],
        tag: int = 1,
    ) -> Any:
        batch, share = self.clean(images), self.spec.drop_condition
        conditions = {k: v.to(batch.device) for k, v in conditions.items()}
        if tag == 1 and share is not None:
            # generators of their own: the times and the noise are those of a run without it
            draws = [torch.rand((), generator=g) for g in _draws(self.seed, epoch, rows, 3)]
            lost = torch.stack(draws).to(batch.device) < share
            for k, v in conditions.items():
                conditions[k] = v.masked_fill(lost, cast(int, self.spec.condition[k].empty))

        def run(x: torch.Tensor, t: torch.Tensor) -> Any:
            values: dict[str, Any] = {self.spec.clean: x, self.spec.time: t, **conditions}
            for name in self.net:
                self.model.executor.step(name, values)
            return values[self.spec.output]

        return self.objective(run, batch, _draws(self.seed, epoch, rows, tag))


class _Rest(torch.nn.Module):
    """The loss scores from the cached outputs of the frozen nodes: the other nodes only."""

    def __init__(self, model: GraphModel, rest: list[str], logits: str) -> None:
        super().__init__()
        self.model, self.rest, self.logits = model, rest, logits

    def forward(self, values: dict[str, torch.Tensor]) -> Any:
        values = dict(values)
        for name in self.rest:
            self.model.executor.step(name, values)
        return values[self.logits]


def _freeze(model: GraphModel, names: list[str]) -> list[str]:
    """Stop training the nodes `names`: no gradients, and eval mode for the whole run."""
    unknown = sorted(set(names) - set(model.graph.nodes))
    if unknown:
        raise TrainingError(f"freeze: the graph has no node {unknown}")
    built = [n for n in model.executor.order if n in names]  # a node nobody reads is not built
    for name in built:
        node = model.executor.node(name)
        node.requires_grad_(False)
        node.eval()
        # kept in eval mode when the model is set to train (dropout off, batch statistics kept)
        node.train = types.MethodType(  # type: ignore[method-assign]
            lambda self, mode=True: torch.nn.Module.train(self, False), node
        )
    return built


def _sync_batchnorm(model: GraphModel, names: list[str]) -> None:
    """Let the batch normalizations of the nodes `names` use the rows of all processes. The names
    of the weights stay; the saved model is a fresh one, with the usual layers."""
    from torch.nn.modules.batchnorm import _BatchNorm

    convert: Callable[[torch.nn.Module], torch.nn.Module]
    nn = torch.nn
    known: list[type] = [nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm]
    try:  # it knows the batch norms of timm too, which hold an activation
        from timm.layers import BatchNormAct2d, convert_sync_batchnorm

        convert = convert_sync_batchnorm
        known.append(BatchNormAct2d)
    except ImportError:
        convert = torch.nn.SyncBatchNorm.convert_sync_batchnorm
    for name in names:
        node = model.executor.node(name)
        for module in node.modules():  # another kind would become a plain one
            if isinstance(module, _BatchNorm) and type(module) not in known:
                raise TrainingError(
                    f"sync_batchnorm: {type(module).__name__} of node {name!r} cannot be converted"
                )
        convert(node)


def _run_nodes(model: GraphModel, names: list[str], field: str) -> list[str]:
    """The nodes `names` of a recipe `field`, in the order they run; refused when one does not."""
    unknown = sorted(set(names) - set(model.graph.nodes))
    if unknown:
        raise TrainingError(f"{field}: the graph has no node {unknown}")
    built = [n for n in model.executor.order if n in names]
    if unread := sorted(set(names) - set(built)):
        raise TrainingError(f"{field}: no output reads the nodes {unread}")
    return built


def _recompute(model: GraphModel, names: list[str]) -> list[torch.nn.Module]:
    """Let the nodes `names` compute their activations again in the backward pass: with the switch
    of `timm` and `transformers`, which works per block, else the node as one piece."""

    def switched(module: Any) -> bool:
        try:
            if hasattr(module, "set_grad_checkpointing"):
                module.set_grad_checkpointing()
                return True
            # two names of one method of transformers; the second one is removed in its version 6
            for name in ("activation_checkpointing_enable", "gradient_checkpointing_enable"):
                if hasattr(module, name):
                    getattr(module, name)({"use_reentrant": False})
                    return True
        except (AssertionError, ValueError):  # a model that does not support it
            pass
        return any([switched(child) for child in module.children()])  # all of them

    def forward(self: torch.nn.Module, **inputs: Any) -> Any:
        from torch.utils.checkpoint import checkpoint

        return checkpoint(
            functools.partial(type(self).forward, self), use_reentrant=False, **inputs
        )

    nodes: list[torch.nn.Module] = [
        model.executor.node(name) for name in _run_nodes(model, names, "recompute")
    ]
    for node in nodes:
        if not switched(node):
            node.forward = types.MethodType(forward, node)
    return nodes


def _compile(model: GraphModel, names: list[str]) -> list[str]:
    """Compile the nodes `names` in place, which keeps the names of their weights. The work is
    done at the first batch; a copy of the model (`ema`, the saved one) is not compiled."""
    built = _run_nodes(model, names, "compile")
    for name in built:
        # the random numbers of a run without it: else another dropout, and no exact resume
        model.executor.node(name).compile(options={"fallback_random": True})
    return built


def _adapt(model: GraphModel, adapter: Adapter) -> None:
    """Add the LoRA adapters of `adapter` to its nodes; only their weights are then trained."""
    unknown = sorted(set(adapter.nodes) - set(model.graph.nodes))
    if unknown:
        raise TrainingError(f"adapter: the graph has no node {unknown}")
    try:
        from peft import LoraConfig, inject_adapter_in_model
    except ImportError as exc:
        raise ImportError(f"{exc}; adapter needs the peft extra") from None
    unbuilt = sorted(set(adapter.nodes) - set(model.executor.order))
    if unbuilt:
        raise TrainingError(f"adapter: no output reads the nodes {unbuilt}")
    for name in [n for n in model.executor.order if n in adapter.nodes]:
        config = LoraConfig(
            r=adapter.r,
            lora_alpha=adapter.alpha,
            lora_dropout=adapter.dropout,
            target_modules=list(adapter.target_modules),
        )
        node = model.executor.node(name)
        try:  # also stops the gradients of the other weights of the node
            inject_adapter_in_model(config, node)
        except ValueError as exc:
            raise TrainingError(f"adapter: node {name}: {exc}") from None
        for wanted in adapter.train:
            found = [m for k, m in node.named_modules() if k == wanted or k.endswith(f".{wanted}")]
            if not found:
                raise TrainingError(f"adapter.train: node {name} has no layer {wanted!r}")
            for module in found:
                module.requires_grad_(True)


def _trained(model: torch.nn.Module) -> set[str]:
    """The names of the trained weights and of the buffers of `model`."""
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return names | {n for n, _ in model.named_buffers()}


def _base_hash(model: torch.nn.Module, kept: set[str]) -> str:
    """The SHA-256 of the weights of `model` that are not trained (the base of the adapters)."""
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        if name not in kept:
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().flatten().view(torch.uint8).numpy())
    return digest.hexdigest()


def _merge(model: torch.nn.Module) -> None:
    """Merge each LoRA adapter into its layer and put the plain layer back in its place."""
    from peft.tuners.lora import LoraLayer

    for name, module in list(model.named_modules()):
        if isinstance(module, LoraLayer):
            module.merge()
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent), child, module.get_base_layer())


def _prefix(
    model: GraphModel, frozen: list[str], input_name: str, recipe: Recipe
) -> tuple[list[str], list[str]] | str:
    """The outputs of the frozen nodes that the other nodes read, and the other nodes in their
    order; or why the outputs of the frozen nodes are not cached."""
    if recipe.freeze_cache == "off":
        return "the recipe has freeze_cache: off"
    if recipe.objective is not None:
        return "an objective changes the input of the network in each step"
    if recipe.data.augment is not None:
        return "the training rows are augmented"
    graph = model.graph
    for name in frozen:
        for ref in graph.nodes[name].inputs.values():
            if ":" in ref and ref.partition(":")[0] not in frozen:
                return f"the frozen node {name!r} reads {ref!r}, an output of a trained node"
    rest = [n for n in model.executor.order if n not in frozen]
    boundary: list[str] = []
    for name in rest:
        for ref in graph.nodes[name].inputs.values():
            if ":" not in ref:
                return f"the trained node {name!r} reads the input {ref!r}"
            if ref.partition(":")[0] in frozen and ref not in boundary:
                boundary.append(ref)
    if recipe.scored.partition(":")[0] in frozen or not boundary:
        return "no trained node lies between the frozen nodes and the loss"
    return boundary, rest


class _NotCachedError(Exception):
    """Why the outputs of the frozen nodes are not cached."""


def _prefix_features(
    model: GraphModel,
    frozen: list[str],
    boundary: list[str],
    rows: Any,
    recipe: Recipe,
    input_name: str,
    batch: int,
    device: Any,
    say: Callable[[str], None],
    array: ArraySpec | None = None,
) -> dict[str, np.ndarray] | str:
    """The outputs `boundary` of the frozen nodes on every training row, in row order, or why
    they are not cached. They are computed in float32 and written batch by batch to
    `TYSIRAI_CACHE/features/`, one file per output, and read memory-mapped from there, also by a
    later run with the same nodes, weights and rows. Rows without a fingerprint (a dataset given
    in memory without one) are computed for this run only and kept in memory."""
    from filelock import FileLock, Timeout

    from tysirai.eval.prefix import weights_hash
    from tysirai.eval.prefix_cache import prefix_key
    from tysirai.hosts.config import cache_dir

    if len(rows) == 0:
        return "there is no training row"
    executor = model.executor
    nodes = torch.nn.ModuleDict()
    nodes._modules.update({executor.keys[n]: executor.node(n) for n in frozen})  # as Executor
    fingerprint = getattr(rows, "_fingerprint", None)
    read: dict[str, Any] = {
        "outputs": boundary,
        "media": recipe.data.media,
        "resize": recipe.data.resize,
    }
    if array is not None:  # the rows hold the stored values: the card scales them
        read["array"] = array.model_dump(mode="json")
    key = prefix_key(
        {n: model.document.nodes[n].model_dump(mode="json") for n in frozen},
        {n: model.graph.nodes[n].node_type.name for n in frozen},
        read,
        {"rows": fingerprint},
        torch.device(device).type,
        weights=weights_hash(nodes),
    )
    folder = cache_dir() / "features"

    @torch.no_grad()  # not inference mode: the trained nodes take these as inputs
    def outputs() -> Iterator[list[np.ndarray]]:
        """The outputs of each batch; the first one gives the size of them all."""
        if recipe.steps is not None and recipe.steps * recipe.batch_size < len(rows):
            used = recipe.steps * recipe.batch_size
            raise _NotCachedError(f"the run reads {used} of the {len(rows)} rows")
        shapes: list[tuple[int, ...]] | None = None
        for start in range(0, len(rows), batch):
            few = _batch(rows, slice(start, start + batch), recipe, array)
            images = _to(
                _images(
                    few[recipe.data.media],
                    recipe,
                    model,
                    input_name,
                    names=few.get("sample_id"),
                    array=array,
                    at=range(start, min(start + batch, len(rows))),
                ),
                device,
            )
            values: dict[str, Any] = {input_name: images}
            for name in frozen:
                executor.step(name, values)
            now = []
            for ref in boundary:
                value = values[ref]
                if not isinstance(value, torch.Tensor) or value.shape[0] != len(images):
                    raise _NotCachedError(f"{ref} is not a tensor with one row per image")
                now.append(np.ascontiguousarray(value.float().cpu().numpy()))
            found = [v.shape[1:] for v in now]
            if shapes is None:
                shapes = found
                need = len(rows) * sum(v[0].nbytes for v in now)
                _check_room(need, recipe, None if fingerprint is None else folder)
            elif found != shapes:
                raise _NotCachedError(
                    "the outputs of the frozen nodes differ in shape between batches"
                )
            yield now

    try:
        if fingerprint is None:
            kept = _in_memory(outputs(), len(rows))
            say(f"feature cache: computed {len(rows)} rows")
            return dict(zip(boundary, kept, strict=True))
        paths = [folder / f"prefix-{key}-{i}.npy" for i in range(len(boundary))]
        computed = False
        if (saved := _mapped(paths, len(rows))) is None:  # read without a lock: files are whole
            lock = FileLock(str(folder / f"prefix-{key}.lock"))
            with _writing():
                folder.mkdir(parents=True, exist_ok=True)
                try:
                    lock.acquire(timeout=0)
                except Timeout:
                    say("feature cache: another run computes it, waiting")
                    lock.acquire()
            try:
                if computed := (saved := _mapped(paths, len(rows))) is None:
                    _write_arrays(paths, outputs(), len(rows))
                    saved = _mapped(paths, len(rows))
            finally:
                lock.release()
        if saved is None:
            raise _NotCachedError("its files cannot be read again")
    except _NotCachedError as exc:
        return str(exc)
    where = "" if computed else f" ({paths[0].name})"
    say(f"feature cache: {'computed' if computed else 'read'} {len(rows)} rows{where}")
    return dict(zip(boundary, saved, strict=True))


def _check_room(need: int, recipe: Recipe, folder: Path | None) -> None:
    """Refuse outputs of `need` bytes that are above the limit of the recipe, or that `folder`
    has no space for: a tenth of the free space is left, for the checkpoints of the run."""
    limit, size = recipe.freeze_cache, _size(need)
    if isinstance(limit, int) and need > limit:
        raise _NotCachedError(f"the outputs need {size}, more than freeze_cache: {_size(limit)}")
    if folder is not None:
        with _writing():
            free = shutil.disk_usage(folder).free
        if need > (most := free * 9 // 10):
            raise _NotCachedError(
                f"the outputs need {size}, more than 90% ({_size(most)}) of the free disk space"
            )


def _size(count: int) -> str:
    return ByteSize(count).human_readable(decimal=True)


def _in_memory(batches: Iterator[list[np.ndarray]], count: int) -> list[np.ndarray]:
    """The arrays of `batches` joined to `count` rows each, without a second copy of them."""
    whole: list[np.ndarray] = []
    at = 0
    for now in batches:
        whole = whole or [np.empty((count, *v.shape[1:]), v.dtype) for v in now]
        for to, v in zip(whole, now, strict=True):
            to[at : at + len(v)] = v
        at += len(now[0])
    return whole


def _write_arrays(paths: list[Path], batches: Iterator[list[np.ndarray]], count: int) -> None:
    """Write the arrays of `batches`, of `count` rows in all, one `.npy` file per array. The
    files get their names when all are whole. Plain writes, not `np.lib.format.open_memmap`: a
    full disk is then an error here, and not a signal that ends the process."""
    staged = [p.with_name(f".{p.name}.tmp") for p in paths]  # the lock is held: one writer
    try:
        with contextlib.ExitStack() as opened:
            files: list[Any] = []
            for now in batches:
                with _writing():
                    if not files:
                        files = [opened.enter_context(_closing(p)) for p in staged]
                        for file, v in zip(files, now, strict=True):
                            np.lib.format.write_array_header_1_0(file, {
                                "descr": np.lib.format.dtype_to_descr(v.dtype),
                                "fortran_order": False,
                                "shape": (count, *v.shape[1:]),
                            })  # fmt: skip
                    for file, v in zip(files, now, strict=True):
                        file.write(v.data)
                        file.flush()
            with _writing():
                for file in files:  # on the disk before the name says that it is whole
                    os.fsync(file.fileno())
        with _writing():
            for part, path in zip(staged, paths, strict=True):
                replace(part, path)
    except BaseException:
        for part in staged:
            with contextlib.suppress(OSError):  # the reason to stop is the first error
                part.unlink(missing_ok=True)
        raise


@contextlib.contextmanager
def _closing(path: Path) -> Iterator[Any]:
    """A new file at `path`, whose `close` does not raise: it writes again what a full disk
    refused. The caller flushes every write, so no other error is lost."""
    file = open(path, "wb", opener=_private)  # noqa: SIM115
    try:
        yield file
    finally:
        with contextlib.suppress(OSError):
            file.close()


def _private(path: str, flags: int) -> int:
    """An `opener` of `open`: only the owner may read the file, which tells of the images."""
    return os.open(path, flags, 0o600)


@contextlib.contextmanager
def _writing() -> Iterator[None]:
    """A cache that cannot be written is not used; the training goes on without it."""
    try:
        yield
    except OSError as exc:
        raise _NotCachedError(f"it cannot be written ({exc.strerror or exc})") from exc


def _mapped(paths: list[Path], count: int) -> list[np.ndarray] | None:
    """The arrays of `paths`, memory-mapped, or None when one is missing or not readable. Read
    only: Windows reserves memory for the whole of a map that may be written (`c`)."""
    try:
        found = [np.load(p, mmap_mode="r", allow_pickle=False) for p in paths]
    except (OSError, EOFError, ValueError):
        return None
    if any(v.dtype != np.float32 or v.shape[:1] != (count,) for v in found):
        return None
    return found


def _not_finite(value: Any) -> bool:
    if isinstance(value, torch.Tensor):
        return value.is_floating_point() and not bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return any(_not_finite(v) for v in value.values())
    if isinstance(value, list | tuple):
        return any(_not_finite(v) for v in value)
    return False


def _not_finite_node(model: GraphModel, run: Callable[[], Any]) -> str | None:
    """`'name' (type)` of the first node whose outputs hold a value that is not finite when
    `run` runs `model` once without gradients, or None."""
    executor, first = model.executor, list[str]()

    def checker(name: str) -> Callable[..., None]:
        def check(module: Any, args: Any, output: Any) -> None:
            if not first and _not_finite(output):
                first.append(f"{name!r} ({executor.graph.nodes[name].node_type.name})")

        return check

    handles = [executor.node(name).register_forward_hook(checker(name)) for name in executor.order]
    try:
        with torch.no_grad():
            run()
    except Exception:  # the search must not hide the error of the loss
        pass
    finally:
        for handle in handles:
            handle.remove()
    return first[0] if first else None


def _row_names(rows: Any, recipe: Recipe, few: list[int], most: int = 16) -> str:
    """The sample ids (`data.id`) or the training row numbers of `few`, at most `most`."""
    if recipe.data.id in getattr(rows, "column_names", ()):
        names = [repr(i) for i in rows[few[:most]][recipe.data.id]]
    else:
        names = [str(i) for i in few[:most]]
    return ", ".join(names) + (f" and {len(few) - most} more" if len(few) > most else "")


def _check_finite(model: torch.nn.Module, step: int, accelerator: Any) -> None:
    """Raise when a parameter or a persistent buffer of the model is NaN or infinite: such
    weights are never saved. The flags of the processes are summed, so all of them raise
    together and none waits for another at a barrier."""
    # sharded (FSDP2): each process checks its own shards, the sum below covers them all
    states = (getattr(t, "to_local", lambda t=t: t)() for t in model.state_dict().values())
    saved = [t for t in states if t.is_floating_point()]
    bad = torch.zeros((), device=accelerator.device)
    if saved:
        bad = (~torch.stack([torch.isfinite(t).all() for t in saved])).sum().float().to(bad)
    if accelerator.num_processes > 1:
        bad = accelerator.reduce(bad, reduction="sum")
    if bad.item():
        raise TrainingError(f"step {step}: some weights are not finite (NaN or infinite)")


def _rnn_without_cudnn(model: torch.nn.Module) -> None:
    """Run the recurrent layers of a model sharded with FSDP2 without cuDNN.

    Measured on torch 2.16: with cuDNN, an LSTM of a sharded model computes with weights other
    than its gathered ones after the first step, while without cuDNN it does not (#395)."""
    # shortcut: slower recurrent layers under FSDP2; drop when a torch release fixes cuDNN RNNs
    for module in model.modules():
        if isinstance(module, torch.nn.RNNBase):
            module.forward = functools.partial(_without_cudnn, module.forward)


def _without_cudnn(forward: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    with torch.backends.cudnn.flags(enabled=False):
        return forward(*args, **kwargs)


@contextlib.contextmanager
def _gathered(module: torch.nn.Module) -> Any:
    """Hold the whole weights of a module sharded with FSDP2 on every process, for a forward
    pass that bypasses the hooks of the root module (validation calls the executor)."""
    from torch.distributed.fsdp import FSDPModule

    units = [m for m in module.modules() if isinstance(m, FSDPModule)]
    for unit in units:
        unit.unshard()
    try:
        yield
    finally:
        for unit in units:
            unit.reshard()


def _plain(model: GraphModel, recipe: Recipe, weights: dict[str, Any]) -> GraphModel:
    """An unsharded copy of the training model `model` (its executor also returns the loss
    scores), with the whole `weights`."""
    plain = GraphModel(model.document)
    plain.keep_components(model)
    plain.executor = Executor(plain.graph, extra_outputs=recipe.read_outputs)
    plain.load_state_dict(weights)
    return plain


def git_blob(data: bytes) -> str:
    """The git blob id of a text file, with CRLF read as LF as git stores it."""
    data = data.replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def _model(
    recipe: Recipe, trust_code: bool, pretrained: bool = True
) -> tuple[GraphModel, str | None]:
    """The model of the recipe, with an executor that also returns the scores of the loss,
    and the git blob id of the graph file it was built from (None for a hosted model)."""
    source = recipe.file(recipe.model)
    blob = None
    if source.suffix in (".json", ".yaml", ".yml") and source.is_file():
        content = source.read_bytes()  # read once: the blob is of the graph that is built
        blob = git_blob(content)
        given = load_document(parse_raw(content, source))
        document, _ = expand(given)  # before the check: a module may name code too
        risky = [] if trust_code else untrusted_types(document)
        if risky:
            raise UntrustedCodeError(
                f"{source.name} names code that building it would run: {risky}. "
                "Review the file, then train with trust_code=True"
            )
        model = GraphModel(document)
        used = {name: spec.source for name, spec in given.nodes.items() if is_module(spec)}
        object.__setattr__(model, "used_modules", used)  # a plain attribute, as init_drawn
    else:
        from tysirai.api import load

        model = load(recipe.model, trust_code=trust_code)
    for ref in recipe.read_outputs:
        node, _, port = ref.partition(":")
        if node not in model.graph.nodes or port not in model.graph.nodes[node].outputs:
            where = "loss.logits" if recipe.objective is None else "objective"
            raise TrainingError(f"{where}: the graph has no output {ref!r}")
    if recipe.objective is not None:
        # refused before the weights are drawn. The saved model holds only the nodes that a public
        # output needs: without this check, the trained network could be left out of it
        needed = set[str]().union(*_parts(model, recipe.objective))
        needed |= {ref.partition(":")[0] for ref in recipe.read_outputs}
        if lost := sorted(needed - set(model.executor.order)):
            raise TrainingError(
                f"objective: no output of the graph needs the nodes {lost}, so the saved model "
                "would not have them; add objective.output and objective.restore to its outputs"
            )
    torch.manual_seed(recipe.seed)
    trained = Executor(model.graph, extra_outputs=recipe.read_outputs)  # new random weights
    if kept := [name for name in trained.keys if has_files(trained.node(name))]:
        # shortcut: a checkpoint holds tensors only; save the files there once one is trained
        raise TrainingError(f"the nodes {kept} keep files of their own, which training cannot save")
    if recipe.init == "loaded":
        _copy_nodes(model.executor, trained)
    elif isinstance(recipe.init, Pretrained) and pretrained:
        drawn = _load_pretrained(recipe.init, trained)
        # read by _finish for train.json: the weights left to the seed, counted per graph node
        name = {key: node for node, key in trained.keys.items()}  # `training_node` -> `training`
        counts = dict(sorted(Counter(name[k.split(".")[1]] for k in drawn).items()))
        object.__setattr__(model, "init_drawn", counts)  # a plain attribute, not a module
    model.executor = trained
    return model, blob


def _load_pretrained(init: Pretrained, executor: Executor) -> list[str]:
    """Replace the weights that the map of `init` makes from its checkpoint; the others keep
    the draw of the seed and are returned. A node of `init.cover` must get all its weights.
    The checkpoint is fetched at its pinned revision and checked against its SHA-256, and read
    safely (`tysirai.models.safety`)."""
    from tysirai.hosts.pinned import fetch_hub, fetch_url
    from tysirai.models.remap import RemapError, WeightMap, apply_map, check_state
    from tysirai.models.safety import load_checkpoint

    source = init.from_
    if source.hub is not None:
        hub = source.hub
        path = fetch_hub(hub.repo, hub.revision, hub.file, source.sha256)
    else:
        path = fetch_url(str(source.url), source.sha256)
    wmap = WeightMap.parse(init.map, source="init.map")
    try:
        state = apply_map(load_checkpoint(path, key=wmap.key), wmap)
    except RemapError as exc:
        raise TrainingError(f"init: {exc}") from None
    expected = executor.state_dict()
    problems = [f"tensors the graph does not have: {sorted(set(state) - set(expected))}"]
    if set(state) <= set(expected):
        problems = check_state(state, {k: v for k, v in expected.items() if k in state})
    if not state:
        problems = ["the map gives no tensor"]
    drawn = sorted(set(expected) - set(state))
    for node in init.cover:
        prefix = f"nodes.{executor.keys.get(node, node)}."
        if not any(k.startswith(prefix) for k in expected):
            problems.append(f"cover: the graph has no node {node!r} with weights")
        elif missing := [k for k in drawn if k.startswith(prefix)]:
            problems.append(
                f"cover: the map does not give {len(missing)} weights of {node!r}: {missing[:3]}"
            )
    if problems:
        raise TrainingError("init: " + "; ".join(problems))
    executor.load_state_dict(state, strict=False)
    return drawn


def _filter_targets(
    rows: Any, model: GraphModel, recipe: Recipe, input_name: str, array: ArraySpec | None = None
) -> Any:
    """The rows whose target fits the frames of the loss scores of their own image. With
    `data.resize` every image gives the same count, measured on the first one; without it the
    count is measured once per input size, so each image is decoded."""
    checks: dict[int, Callable[[str], bool]] = {}

    def fits(target: str, frames: int) -> bool:
        if frames not in checks:
            checks[frames] = target_filter(recipe.kind, model, recipe.scored, frames)
        return checks[frames](target)

    seen: dict[tuple[int, ...], int] = {}

    def count(value: Any, row: int, name: Any = "") -> int:
        images = _images([value], recipe, model, input_name, names=[name], array=array, at=[row])
        shape = tuple(images[0].shape)
        if shape not in seen:
            with torch.no_grad():
                out = model.executor.run({input_name: images})["values"][recipe.scored]
            seen[shape] = int(out.shape[1])
        return seen[shape]

    media, target = recipe.data.media, recipe.data.target
    if recipe.data.resize is not None:
        frames = count(_batch(rows, [0], recipe, array)[media][0], 0)
        return rows.filter(lambda t: fits(t, frames), input_columns=target)
    named = ["sample_id"] if "sample_id" in rows.column_names else []
    try:
        return rows.filter(
            lambda t, v, *more: fits(t, count(v, more[-1], *more[:-1])),
            with_indices=True,  # the last argument
            input_columns=[target, media, *named],
        )
    except (OSError, ValueError, SyntaxError) as exc:  # what Pillow raises
        raise_named(exc, rows, range(len(rows)), _place(recipe))


def _single_input(model: GraphModel, objective: Objective | None = None) -> list[str]:
    names = list(model.document.inputs)
    if objective is not None:  # `_parts` checked the two inputs
        return [objective.input]
    if len(names) != 1:
        raise TrainingError(f"training feeds one graph input; the graph has {names}")
    return names


def _array_specs(
    recipe: Recipe, splits: list[TrainSplit] | None = None
) -> dict[str, ArraySpec | None]:
    """What the card of each dataset of `splits` (default: all of the recipe) says of `data.media`
    in `samples.arrays`. An unknown dataset fails when it is read."""
    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.catalog.tiers import CatalogError, find_card

    d = recipe.data
    found: dict[str, ArraySpec | None] = {}
    splits = [*d.train, *d.val] if splits is None else splits
    for name in dict.fromkeys(s.dataset for s in splits):
        with contextlib.suppress(CatalogError, CatalogUnavailableError):
            found[name] = find_card(name).card.samples.arrays.get(d.media)
    return found


def _array_spec(recipe: Recipe, splits: list[TrainSplit] | None = None) -> ArraySpec | None:
    """How the cards of `splits` (default: all of the recipe) describe `data.media` when it is an
    array, None for images and clips. Their sensors can differ, for a model of points."""
    d, found = recipe.data, _array_specs(recipe, splits)

    def read_as(spec: ArraySpec | None) -> ArraySpec | None:
        return None if spec is None else spec.model_copy(update={"sensor": None})

    first = next(iter(found.values()), None)
    if differ := [name for name, spec in found.items() if read_as(spec) != read_as(first)]:
        raise TrainingError(
            f"data.media: {differ} and {next(iter(found))} do not describe {d.media!r} the same "
            "way in `samples.arrays` of their cards"
        )
    if first is not None:
        for field in ("resize", "augment"):
            if getattr(d, field) is not None:
                raise TrainingError(
                    f"data.{field}: {d.media!r} is an array, not an image; its values are not "
                    "interpolated or changed"
                )
    return first


def _data(
    splits: list[TrainSplit],
    recipe: Recipe,
    lists: dict[str, bytes],
    say: Callable[[str], None] | None = None,
) -> Any:
    """The rows of `splits`, joined; `say` gets how many rows each `ids` file keeps."""
    from tysirai.data.loaders import load_dataset
    from tysirai.data.photos import joined

    parts = []
    for s in splits:
        needs = [*recipe.data_fields, *([recipe.data.id] if s.ids else [])]
        rows = load_dataset(s.dataset, s.split, needs=[n for n in needs if n is not None])
        if s.ids is not None:
            text = lists[s.ids].decode("utf-8")
            kept = _select(rows, str(recipe.data.id), text, Path(s.ids).name)
            if say is not None:
                name = Path(s.ids).name
                say(f"{name} keeps {len(kept)} of the {len(rows)} rows of {s.dataset} {s.split}")
            rows = kept
        parts.append(rows)
    return parts[0] if len(parts) == 1 else joined(parts)


def _read_ids(recipe: Recipe, data: Any, val_data: Any) -> dict[str, bytes]:
    """The bytes of each `ids` file the run reads, by its path in the recipe."""
    splits = (recipe.data.train if data is None else []) + (
        recipe.data.val if val_data is None else []
    )
    return {s.ids: recipe.file(s.ids).read_bytes() for s in splits if s.ids is not None}


def _check_ids(mark: Path, ids: dict[str, str], restoring: bool, write: bool = True) -> None:
    """Write the hashes of the ids files from step 0; on resume, refuse changed files. A run
    started before `ids.json` existed is resumed without the check."""
    if restoring:
        if mark.is_file() and (was := json.loads(mark.read_text(encoding="utf-8"))) != ids:
            changed = sorted(k for k in was.keys() | ids.keys() if was.get(k) != ids.get(k))
            raise TrainingError(f"resume: the ids files changed since the run started: {changed}")
        return
    if not write:
        return
    part = mark.with_name(mark.name + ".tmp")
    part.write_text(json.dumps(ids, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    replace(part, mark)


def select_ids(rows: Any, column: str, path: Path) -> Any:
    """The rows whose `column` value is one of the ids of `path` (one per line), in the order
    of the rows. An id of the file that no row has is refused."""
    return _select(rows, column, path.read_text(encoding="utf-8"), path.name)


def _select(rows: Any, column: str, text: str, name: str) -> Any:
    if column not in rows.column_names:
        raise TrainingError(f"data.id: no column {column!r}; the data has {rows.column_names}")
    wanted = [line.strip() for line in text.splitlines()]
    wanted = [w for w in wanted if w]
    if len(set(wanted)) != len(wanted):
        raise TrainingError(f"{name}: an id is listed more than once")
    values = [str(v) for v in rows[column]]
    missing = sorted(set(wanted) - set(values))
    if missing:
        raise TrainingError(f"{name}: {len(missing)} ids are not in the data: {missing[:3]}")
    keep = set(wanted)
    return rows.select([i for i, v in enumerate(values) if v in keep])


def _validate(
    model: GraphModel,
    rows: Any,
    recipe: Recipe,
    input_name: str,
    accelerator: Any,
    batch_size: int | None = None,
    array: ArraySpec | None = None,
) -> dict[str, Any]:
    """The scores of the validation rows: for `cross_entropy`, the argmax of the loss logits
    with the binary metrics (two classes) or `accuracy` and `f1_macro`, and with
    `balanced_accuracy`; for `l1` and `mse`, the MAE of the values; for `bce`, `auroc_mean` and
    the AUROC of each class (`auroc_<k>`, by class index), on the labels 0 and 1. The processes
    divide the batches, and each of them computes the scores of all the rows."""
    if accelerator.num_processes > 1:  # the buffers, such as the statistics of a batch
        for buffer in model.buffers():  # normalization, differ: those of the saved model count
            torch.distributed.broadcast(buffer, src=0)
    if recipe.objective is not None:
        return _validate_objective(
            model, rows, recipe, input_name, accelerator, batch_size or recipe.batch_size, array
        )
    from tysirai.eval.metrics.classification import multiclass_metrics, score_binary
    from tysirai.eval.metrics.regression import mae
    from tysirai.train.losses import values

    regression = recipe.kind in ("l1", "mse")
    multilabel = recipe.kind == "bce"
    parts: list[tuple[int, list[Any], list[Any]]] = []  # of this process: start, scores, labels
    classes = 0
    model.eval()
    try:
        with torch.no_grad():
            size = batch_size or recipe.batch_size
            for start in _own_batches(rows, size, accelerator):
                # the labels are read with the images: a custom transform needs whole rows
                batch = _batch(rows, slice(start, start + size), recipe, array)
                inputs = _images(
                    batch[recipe.data.media],
                    recipe,
                    model,
                    input_name,
                    names=batch.get("sample_id"),
                    array=array,
                    at=range(start, min(start + size, len(rows))),
                )
                inputs = _to(inputs, accelerator.device)
                with accelerator.autocast():
                    logits = model.executor.run({input_name: inputs})["values"]
                scores = logits[recipe.scored]
                if regression:
                    given = values(scores).tolist()
                elif multilabel:
                    given = scores.float().cpu().tolist()
                else:
                    classes = scores.shape[-1]
                    given = scores.argmax(-1).tolist()
                parts.append((start, given, list(batch[recipe.data.target])))
    finally:
        model.train()
    parts = _of_all(parts, accelerator)
    classes = max(_of_all([classes], accelerator))  # a process may have no batch
    predicted = [p for _, given, _ in parts for p in given]
    truth = [y for _, _, labels in parts for y in labels]
    if multilabel:
        from tysirai.eval.metrics.multilabel import multilabel_metrics
        from tysirai.train.losses import multilabel_targets

        found = multilabel_targets(truth).numpy()  # only 0 and 1 are scored
        names = [str(k) for k in range(found.shape[1])]
        return {"n": len(found), **multilabel_metrics(np.array(predicted), found, names)}
    labels = [float(y) for y in truth]
    n = len(labels)
    if regression:
        return {"n": n, "mae": mae(np.array(predicted), np.array(labels))}
    p, y = np.array(predicted), np.array(labels)
    # the mean recall over the classes that are a label, as the protocols score it
    balanced = {
        "balanced_accuracy": float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))
    }
    if classes > 2:
        return {"n": n, **multiclass_metrics(p, y), **balanced}
    names = ["accuracy", "precision", "recall", "f1", "specificity"]
    binary = score_binary([*predicted], labels, metrics=names)
    return {"n": binary.n, **binary.values, **balanced}


def _own_batches(rows: Any, size: int, accelerator: Any) -> range:
    """The first rows of the validation batches of this process: every n-th one of n processes."""
    return range(0, len(rows), size)[accelerator.process_index :: accelerator.num_processes]


def _of_all(parts: list[Any], accelerator: Any) -> list[Any]:
    """The `parts` of every process, sorted: with the first row in front, in the order of the
    rows."""
    if accelerator.num_processes > 1:
        from accelerate.utils import gather_object

        parts = [part for some in gather_object([parts]) for part in some]
    return sorted(parts, key=lambda part: part[0] if isinstance(part, tuple) else part)


def _validate_objective(
    model: GraphModel,
    rows: Any,
    recipe: Recipe,
    input_name: str,
    accelerator: Any,
    size: int,
    array: ArraySpec | None,
) -> dict[str, Any]:
    """The mean loss of an objective on the validation rows. Each row keeps its time and its
    noise, so the epochs are compared on the same task."""
    noisy = _Noisy(model, recipe)
    parts: list[tuple[int, float]] = []
    model.eval()
    try:
        with torch.no_grad():
            for start in _own_batches(rows, size, accelerator):
                few = list(range(start, min(start + size, len(rows))))
                batch = _batch(rows, few, recipe, array)
                images = _images(
                    batch[recipe.data.media], recipe, model, input_name,
                    names=batch.get("sample_id"), array=array, at=few,
                )  # fmt: skip
                with accelerator.autocast():
                    loss = noisy(
                        _to(images, accelerator.device),
                        few,
                        0,
                        read_conditions(batch, recipe, few, "validation"),
                        tag=2,
                    )
                parts.append((start, float(loss) * len(few)))
    finally:
        model.train()
    total = sum(part for _, part in _of_all(parts, accelerator))
    return {"n": len(rows), "loss": total / len(rows)}


def _best(val_log: Path, recipe: Recipe) -> dict[str, Any]:
    """The record of the epoch chosen by `select`: the best value, the earlier epoch on a
    tie; an epoch whose metric is undefined (missing or NaN) is never chosen."""
    assert recipe.select is not None
    if (best := _best_until(_scored(val_log, recipe), recipe)) is None:
        raise TrainingError(
            f"select: no epoch has a value of {recipe.select.metric} in {val_log.name}"
        )
    return best


def _scored(val_log: Path, recipe: Recipe) -> list[dict[str, Any]]:
    """The records of the epochs with a value of the metric of `select`."""
    assert recipe.select is not None
    lines = val_log.read_text(encoding="utf-8").splitlines() if val_log.is_file() else []
    metric = recipe.select.metric
    records = [json.loads(line) for line in lines]
    return [r for r in records if r.get(metric) is not None and math.isfinite(r[metric])]


def _best_until(
    scored: list[dict[str, Any]], recipe: Recipe, step: float = math.inf
) -> dict[str, Any] | None:
    """The best of the epochs that ended at `step` or before."""
    assert recipe.select is not None
    metric, sign = recipe.select.metric, 1 if recipe.select.mode == "max" else -1
    past = [r for r in scored if r["step"] <= step]
    return max(past, key=lambda r: (sign * r[metric], -r["step"]), default=None)


def stop_early_reason(records: list[dict[str, Any]], recipe: Recipe) -> str | None:
    """Why `stop_early` ends the run at the last of these validations, `target` or `patience`;
    None: it goes on."""
    rule, select = recipe.stop_early, recipe.select
    if rule is None or select is None:
        return None
    sign = 1 if select.mode == "max" else -1
    best, without = -math.inf, 0
    for record in records:
        value = record.get(select.metric)  # null: undefined
        score = -math.inf if value is None else sign * value
        if rule.target is not None and value is not None and score >= sign * rule.target:
            return "target"
        better = score > best and score - best >= rule.min_delta
        best, without = (score, 0) if better else (best, without + 1)
        if without == rule.patience:
            return "patience"
    return None


def _stop_reason(val_log: Path, recipe: Recipe, accelerator: Any) -> str | None:
    """`stop_early_reason` of the records in `val_log`, as the main process reads them. The count
    is not in the checkpoint: a resume cuts the file at its step."""
    if recipe.stop_early is None:
        return None
    found: list[str | None] = [None]
    if accelerator.is_main_process and val_log.is_file():
        lines = val_log.read_text(encoding="utf-8").splitlines()
        found = [stop_early_reason([json.loads(line) for line in lines], recipe)]
    if accelerator.num_processes > 1:
        from accelerate.utils import broadcast_object_list

        broadcast_object_list(found)
    return found[0]


def _prune(ckpt_dir: Path, val_log: Path, recipe: Recipe) -> None:
    """Delete the checkpoints that `checkpoint_keep` does not keep: all but the newest ones and,
    with `select`, the best epoch as each of these knew it. A resume from the older one, when the
    newest is damaged, can then still choose the best epoch of its past."""
    if recipe.checkpoint_keep is None:
        return
    found = {s: p for p in checkpoint.newest_first(ckpt_dir) if (s := checkpoint.step_of(p))}
    keep = set(sorted(found, reverse=True)[: recipe.checkpoint_keep])
    if recipe.select is not None:
        scored = _scored(val_log, recipe)
        keep |= {b["step"] for s in set(keep) if (b := _best_until(scored, recipe, s))}
    checkpoint.delete([p for s, p in found.items() if s not in keep], ckpt_dir)


def validation_steps(recipe: Recipe, epoch: int, total: int) -> set[int]:
    """The steps of a run of `total` steps, with `epoch` steps in an epoch, after which the
    validation rows are scored."""
    if not recipe.data.val:
        return set()
    every = recipe.validate_every
    if isinstance(every, float):  # exact, so that 0.1 of 30 steps is 3; each step at most once
        gap = max(Fraction(str(every)) * epoch, Fraction(1))
        return {total, *(math.ceil(k * gap) for k in range(1, int(total / gap) + 1))}
    return {total, *range(every or epoch, total + 1, every or epoch)}


def limited_rows(recipe: Recipe, rows: int) -> list[int] | None:
    """The rows of `rows` validation rows that `data.val_limit` keeps; None: all of them."""
    limit = recipe.data.val_limit
    if limit is None or limit >= rows:
        return None
    return sorted(random.Random(0).sample(range(rows), limit))


WAIT_STEPS = range(11, 61)
"""The steps of a start whose wait for the data is measured. The first ones are slower: the
workers start, and the GPU prepares its kernels."""
WAIT_SHARE = 0.2
"""The part of these steps from which the wait is a warning (measured in #1102)."""


def _waits(share: float, recipe: Recipe, workers: int, custom: bool, cached: bool) -> str:
    """The warning that the model waits for its data, with what can help in this run."""
    helps = ["smaller files of the images or arrays", "a faster disk"]
    if custom:
        helps.insert(0, "a faster transform of the dataset")
    elif not cached:
        helps.insert(0, f"more than {workers} --workers" if workers else "--workers 4")
        if recipe.freeze:
            helps.append("the feature cache of the frozen nodes (freeze_cache)")
    return (
        f"warning: the model waits for its data for {share:.0%} of the time of a step; "
        f"what can help: {', '.join(helps)}"
    )


def _when(record: dict[str, Any], recipe: Recipe) -> str:
    """The name of a validation in the messages."""
    step = "" if recipe.validate_every is None else f", step {record['step']}"
    return f"epoch {record['epoch']}{step}"


def checkpoints_of(recipe: Recipe, rows: int) -> int:
    """How many checkpoints a run on `rows` training rows leaves, if it is not interrupted and
    does not stop early. Those of `checkpoint_minutes` are counted only with `checkpoint_keep`."""
    epoch = rows // recipe.batch_size
    total = recipe.steps or epoch * (recipe.epochs or 0)
    steps = {total, *range(recipe.checkpoint_every, total + 1, recipe.checkpoint_every)}
    steps |= validation_steps(recipe, epoch, total)
    if recipe.checkpoint_keep is None:
        return len(steps)
    most = total if recipe.checkpoint_minutes is not None else len(steps)
    return min(most, recipe.checkpoint_keep + (recipe.select is not None))


def _cut_val(val_log: Path, step: int) -> None:
    """Keep the validation records of the steps up to `step`, the resumed checkpoint."""
    if not val_log.is_file():
        return
    lines = [line for line in val_log.read_text(encoding="utf-8").splitlines() if line.strip()]
    kept = []
    for i, line in enumerate(lines):
        try:
            record = json.loads(line)
            done = int(record["step"])
        except (ValueError, KeyError, TypeError):
            if i == len(lines) - 1:  # an interrupted last write: after every checkpoint
                break
            raise TrainingError(f"{val_log}: line {i + 1} is not a validation record") from None
        if done <= step:
            kept.append(line)
    tmp = val_log.with_name(val_log.name + ".tmp")
    tmp.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8", newline="\n")
    replace(tmp, val_log)


def _to(inputs: Any, device: Any) -> Any:
    if isinstance(inputs, torch.Tensor):
        return inputs.to(device)
    return [t.to(device) for t in inputs]


def _augment(tensor: torch.Tensor, recipe: Recipe, row: int, epoch: int) -> torch.Tensor:
    """The augmentation of a row (an image `(3, H, W)` or a clip `(T, 3, H, W)`, uint8): one
    draw, from the seed, the row and, with `redraw: per_epoch`, the epoch."""
    from torchvision.transforms.v2.functional import adjust_brightness, adjust_contrast, hflip

    a = recipe.data.augment
    assert a is not None
    key = [recipe.seed, row, epoch if a.redraw == "per_epoch" else 0]
    draw = np.random.default_rng(key)
    flip, bright, contrast = draw.random(), draw.random(), draw.random()  # always three draws
    if flip < a.hflip:
        tensor = hflip(tensor)
    if a.brightness is not None:
        low, high = a.brightness
        tensor = adjust_brightness(tensor, low + (high - low) * bright)
    if a.contrast is not None:
        low, high = a.contrast
        tensor = adjust_contrast(tensor, low + (high - low) * contrast)
    if a.transforms:  # torchvision draws from torch: seed it from the same draw, then restore
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(int(draw.integers(2**63)))  # CPU only
            try:
                out = _compose(json.dumps([t.model_dump() for t in a.transforms]))(tensor)
            except (TypeError, ValueError, RuntimeError) as exc:
                raise TrainingError(f"augment.transforms cannot be applied: {exc}") from None
        if (
            not isinstance(out, torch.Tensor)
            or out.dtype != tensor.dtype
            or out.shape[:-2] != tensor.shape[:-2]  # the height and width alone may change
        ):
            raise TrainingError(  # ToPILImage or ToDtype, for example: the graph reads uint8
                "augment.transforms must give a tensor of the dtype, frames and channels "
                "of the image"
            )
        tensor = out
    return tensor


def _mix(
    images: Any, recipe: Recipe, step: int, position: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """The images of a forward pass after Mixup or CutMix, and `(B, B)` weights: the part of each
    row in each mixed one. One draw, from the seed, the step and the position of the first row in
    the global batch."""
    from torchvision import tv_tensors
    from torchvision.transforms import v2

    if not isinstance(images, torch.Tensor):
        raise TrainingError(
            "augment.mixup and cutmix: the images of a batch differ in size; set data.resize"
        )
    draw = np.random.default_rng([recipe.seed, step, position, 3])  # 3: apart from `_draws`
    name, alpha = list(recipe.mixes.items())[int(draw.integers(len(recipe.mixes)))]
    batch = images.float() if name == "MixUp" else images
    clips = batch.ndim == 5
    rows = torch.eye(len(images), device=images.device)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(draw.integers(2**63)))  # CPU only
        mixed, rows = getattr(v2, name)(alpha=alpha)(
            tv_tensors.Video(batch) if clips else batch, rows
        )
    if not images.is_floating_point():  # the graph reads uint8
        mixed = mixed.round()
    return mixed.as_subclass(torch.Tensor).to(images.dtype), rows


@functools.cache
def _compose(spec: str) -> Any:
    """`v2.Compose` of the recipe transforms (JSON, so the result can be cached). Only classes
    of `torchvision.transforms.v2` and `HorizontalFlipSwap` are allowed."""
    from torchvision.transforms import v2

    from tysirai.data import transforms

    steps = []
    for t in json.loads(spec):
        name = t["name"]
        cls = (
            transforms.HorizontalFlipSwap
            if name == "HorizontalFlipSwap"
            else getattr(v2, name, None)
        )
        if not (isinstance(cls, type) and issubclass(cls, v2.Transform)) or cls is v2.Lambda:
            raise TrainingError(f"augment.transforms: {name!r} is not a torchvision v2 transform")
        if cls in (v2.FiveCrop, v2.TenCrop):  # several images per image: not one row
            raise TrainingError(f"augment.transforms: {name} gives several images")
        try:
            steps.append(cls(**t["args"]))
        except (TypeError, ValueError, ImportError) as exc:
            raise TrainingError(f"augment.transforms: {name}: {exc}") from None
    return v2.Compose(steps)


class _Parts(torch.utils.data.Dataset[Any]):
    """The parts of the steps, by their epoch and rows: the targets (of an objective, the values
    of its conditions), and the images on the CPU. A copy of it goes to each worker process
    (#820), so it holds no model."""

    def __init__(
        self, rows: Any, recipe: Recipe, ragged: bool, array: ArraySpec | None, kept: int | None
    ) -> None:
        self.rows, self.recipe, self.ragged, self.array = rows, recipe, ragged, array
        self.kept = kept

    def read(self, epoch: int, few: list[int]) -> tuple[Any, Any]:
        data = self.recipe.data
        numbers = [i % len(self.rows) for i in few]  # with data.sample, `few` are draws
        batch = _batch(self.rows, numbers, self.recipe, self.array)
        if data.augment is not None and data.augment.redraw == "per_run":
            few = numbers  # one augmentation of a row, however often it is drawn
        images = _read_images(
            batch[data.media], self.recipe, self.ragged, few, epoch, batch.get("sample_id"),
            self.array, self.kept, numbers,
        )  # fmt: skip
        if self.recipe.objective is not None:
            return read_conditions(batch, self.recipe, few), images
        return batch[data.target], images

    def __getitem__(self, key: tuple[int, list[int]]) -> Any:
        if torch.utils.data.get_worker_info() is None:
            return self.read(*key)
        try:
            return self.read(*key)
        except Exception as exc:  # given back whole: torch would put its own text around it
            exc.add_note("in a worker process:\n" + traceback.format_exc())
            try:
                pickle.loads(pickle.dumps(exc))
            except Exception:
                raise exc from None  # it cannot be sent: torch sends its text
            return exc


def _as_read(part: Any) -> Any:
    """The collate function of the workers: a part is a batch already."""
    return part


def _worker_signals(_: int) -> None:
    """A signal to the whole group (Ctrl+C, a scheduler that ends a job) reaches the workers too.
    The trainer still needs them to end its step with a checkpoint, and stops them then."""

    def second(number: int, frame: object) -> None:
        signal.signal(number, signal.SIG_DFL)  # a worker that hangs can still be ended

    signal.signal(signal.SIGINT, signal.SIG_IGN)
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), second)


def _batch(rows: Any, key: Any, recipe: Recipe, array: ArraySpec | None) -> Any:
    """`rows[key]`, with the arrays of a parquet column as NumPy arrays."""
    try:
        return rows[key] if array is None else read_rows(rows, key, recipe.data.media)
    except Exception as exc:
        raise_named(exc, rows, range(len(rows))[key] if isinstance(key, slice) else key,
                    _place(recipe))  # fmt: skip


def _place(recipe: Recipe) -> Place:
    """The splits of the recipe, for the error of a sample that cannot be read."""
    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.catalog.tiers import CatalogError, find_card

    places = []
    for s in [*recipe.data.train, *recipe.data.val]:
        try:
            places.append(Place.of(find_card(s.dataset).card, s.split))
        except (CatalogError, CatalogUnavailableError):  # rows given in code
            places.append(Place(f"{s.dataset} {s.split}"))
    return Place.any_of(places)


def _images(
    values: list[Any],
    recipe: Recipe,
    model: GraphModel,
    input_name: str,
    rows: list[int] | None = None,
    epoch: int = 0,
    names: list[str] | None = None,
    array: ArraySpec | None = None,
    at: Sequence[int] | None = None,
) -> Any:
    """`_read_images` for the input `input_name` of `model`."""
    ragged = model.graph.accepts_ragged(input_name)
    kept = model.graph.frames_kept(input_name)
    return _read_images(values, recipe, ragged, rows, epoch, names, array, kept, at)


def _read_images(
    values: list[Any],
    recipe: Recipe,
    ragged: bool,
    rows: list[int] | None,
    epoch: int,
    names: list[str] | None,
    array: ArraySpec | None,
    kept: int | None,
    at: Sequence[int] | None,
) -> Any:
    """A batch of images or clips (`names`: their sample ids) as uint8 tensors: decoded (a clip
    with `tysirai.data.video`), resized, augmented when `rows` gives the training row numbers, and
    stacked, or a list if the graph accepts items of different sizes. With `array`, the values
    are arrays, read as float32 (`tysirai.data.arrays`). `kept`: the frames that the graph keeps
    of a clip (`Graph.frames_kept`), which are then the only ones read. `at`: the rows of the data,
    for an error; `rows` can be draws."""
    from torchvision.transforms.functional import pil_to_tensor
    from torchvision.transforms.v2.functional import resize

    from tysirai.data.video import decode_video

    if rows is not None and recipe.data.augment is not None and recipe.data.augment.transforms:
        kept = None  # some draw for every frame (GaussianNoise): fewer frames, another draw

    def tensor(at: int, v: Any, name: Any) -> torch.Tensor:
        if array is not None:  # before the tensors: rows in torch format hold stored values too
            try:
                return read_array(v, array, str(name))
            except ArrayError as exc:
                raise TrainingError(str(exc)) from exc
        if isinstance(v, torch.Tensor):
            return v
        if isinstance(v, dict | bytes | bytearray):  # a clip read without decoding
            try:
                return decode_video(v, kept)
            except Exception as exc:
                broken(exc, name or None, at, _place(recipe))
        return pil_to_tensor(rgb(v, str(name)))

    if at is None:
        at = rows if rows is not None else range(len(values))
    tensors = [tensor(*v) for v in zip(at, values, names or [""] * len(values), strict=True)]
    if recipe.data.resize is not None:
        tensors = [resize(t, list(recipe.data.resize), antialias=True) for t in tensors]
    if rows is not None and recipe.data.augment is not None:
        augmented = [_augment(t, recipe, row, epoch) for t, row in zip(tensors, rows, strict=True)]
        if recipe.data.filter_targets:  # targets were filtered for the size before augmenting
            augmented = [
                a if a.shape[-2:] == t.shape[-2:] else resize(a, list(t.shape[-2:]), antialias=True)
                for a, t in zip(augmented, tensors, strict=True)
            ]
        tensors = augmented
    if len({tuple(t.shape) for t in tensors}) == 1:
        return torch.stack(tensors)
    if ragged:
        return tensors
    if array is not None:
        raise TrainingError("the arrays of a batch differ in shape, and the graph takes no list")
    raise TrainingError("the images of a batch differ in size: set data.resize in the recipe")


def _layer_scales(name: str, node: torch.nn.Module, decay: float) -> dict[int, float]:
    """The factor of the rate of each weight of the timm model in `node`, by the id of the
    weight, from timm: 1 for its last layer, `decay` for the one before, and so on."""
    found = [m for m in node.modules() if hasattr(m, "group_matcher")]
    if len(found) != 1:
        raise TrainingError(
            f"optimizer.groups: layer_decay is for a node with one timm model; node {name} has "
            f"{len(found)}"
        )
    from timm.optim import param_groups_layer_decay

    made = param_groups_layer_decay(found[0], layer_decay=decay)
    return {id(p): float(g["lr_scale"]) for g in made for p in g["params"]}


def named_without_decay(model: torch.nn.Module) -> list[str]:
    """The trained weights that a module of `model` names in its method `no_weight_decay()`, by
    their names in `model`. The names are relative to that module and can be patterns, as in
    timm, which asks a whole model once: a module inside one that has the method is not asked."""
    asked: list[str] = []
    found: set[int] = set()
    for prefix, module in model.named_modules():
        listed = getattr(module, "no_weight_decay", None)
        # "" is the model itself, which every other module is inside of
        if not callable(listed) or any(not a or prefix.startswith(f"{a}.") for a in asked):
            continue
        asked.append(prefix)
        patterns = list(listed())
        found |= {
            id(p)
            for name, p in module.named_parameters()
            if any(fnmatch(name, pattern) for pattern in patterns)
        }
    return [n for n, p in model.named_parameters() if p.requires_grad and id(p) in found]


def _param_groups(
    recipe: Recipe, model: GraphModel
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """The groups of the optimizer, and what `train.json` says of them: one group for each node
    of `optimizer.groups` (`null`: the other nodes), rate and weight decay."""
    o = recipe.optimizer
    scales: dict[int, tuple[str, float]] = {}
    for group in o.groups:
        for name in group.nodes:
            if name not in model.executor.order:
                raise TrainingError(f"optimizer.groups: the graph has no node {name!r} in use")
            node = model.executor.node(name)
            layers = {}
            if group.layer_decay is not None:
                layers = _layer_scales(name, node, group.layer_decay)
            trained = [id(p) for p in node.parameters() if p.requires_grad]
            if not trained:
                raise TrainingError(f"optimizer.groups: node {name} has no trained weight")
            if any(p in scales for p in trained):
                raise TrainingError(f"optimizer.groups: node {name} shares weights with another")
            scales |= {p: (name, group.lr_scale * layers.get(p, 1.0)) for p in trained}
    groups: dict[tuple[str | None, float, float], list[torch.nn.Parameter]] = {}
    matched = set()
    named = set(named_without_decay(model)) if "model" in o.no_decay else set()
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        kind = "bias" if name.rpartition(".")[2] == "bias" else "norm" if p.ndim <= 1 else None
        kinds = {kind, "model"} if name in named else {kind}
        matched |= kinds
        decay = 0.0 if kinds & set(o.no_decay) else o.weight_decay
        node_name, scale = scales.get(id(p), (None, 1.0))
        groups.setdefault((node_name, scale, decay), []).append(p)
    if "model" in o.no_decay and not named:
        raise TrainingError(
            "optimizer.no_decay: model: no module of the graph names a trained weight in a method "
            "no_weight_decay()"
        )
    if missing := [k for k in o.no_decay if k not in matched]:
        raise TrainingError(f"optimizer.no_decay: no trained weight is a {' or a '.join(missing)}")
    made, record = [], []
    for (node_name, scale, decay), params in groups.items():
        made.append({"params": params, "lr": o.lr * scale, "weight_decay": decay})
        count = {"tensors": len(params), "weights": sum(p.numel() for p in params)}
        record.append({"node": node_name, **count, "lr": o.lr * scale, "weight_decay": decay})
    return made, record


def _optimizer(
    recipe: Recipe, model: GraphModel
) -> tuple[torch.optim.Optimizer, list[dict[str, Any]]]:
    """The optimizer, and the record of its groups when the recipe asks for some."""
    o = recipe.optimizer
    params: list[Any] = [p for p in model.parameters() if p.requires_grad]
    record: list[dict[str, Any]] = []
    if o.groups or o.no_decay:
        params, record = _param_groups(recipe, model)
    made: torch.optim.Optimizer
    if o.name in ("adam", "adamw"):
        kind: Any = torch.optim.AdamW if o.name == "adamw" else torch.optim.Adam
        made = kind(params, lr=o.lr, betas=o.betas, eps=o.eps, weight_decay=o.weight_decay)
    elif o.name == "adadelta":
        made = torch.optim.Adadelta(
            params, lr=o.lr, rho=o.rho, eps=o.eps, weight_decay=o.weight_decay
        )
    else:
        made = torch.optim.SGD(params, lr=o.lr, momentum=o.momentum, weight_decay=o.weight_decay)
    return made, record


def _lr_factor(recipe: Recipe, total: int) -> Callable[[int], float]:
    """Factor of the learning rate at a step: linear warmup, then constant, cosine or linear
    decay to zero at the last step (`total`), or the values of MultiStepLR, of
    CosineAnnealingWarmRestarts (restarts) and of OneCycleLR with the defaults of torch."""
    warmup, name = recipe.schedule.warmup_steps, recipe.schedule.name
    milestones, drop = recipe.schedule.milestones or [], recipe.schedule.factor or 1.0
    parts = 1 + (recipe.schedule.restarts or 0)
    if parts > max(1, total - warmup):
        raise TrainingError(
            f"schedule.restarts: {parts} parts do not fit in {total - warmup} steps"
        )

    def cosine(start: float, end: float, done: float) -> float:
        return end + (start - end) / 2 * (1 + math.cos(math.pi * done))

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if name == "constant":
            return 1.0
        if name == "step":
            return float(drop ** bisect.bisect_right(milestones, step))
        if name == "one_cycle":  # from 1/25 up to 1 in 30% of the steps, then down to 1/250,000
            top = 0.3 * total - 1
            if step <= top:
                return cosine(1 / 25, 1, step / top)
            return cosine(1, 1 / 250_000, (step - top) / (total - 1 - top))
        if parts > 1:  # whole numbers, so that a part starts exactly at the full rate
            span = total - warmup
            return cosine(1, 0, (step - warmup) * parts % span / span)
        done = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * done)) if name == "cosine" else max(0.0, 1 - done)

    return factor


def _copy_nodes(source: Executor, target: Executor) -> None:
    """Copy the weights of each node built in both executors, matched by graph node name (the
    module keys of a node can differ between executors that build different nodes)."""
    for name in target.keys:
        if name in source.keys:
            target.node(name).load_state_dict(source.node(name).state_dict())


def _from_each(value: Any, world: int) -> list[Any]:
    """`value` of each process of the run, by process index. Every process must call it."""
    if world == 1:
        return [value]
    from accelerate.utils import gather_object

    return list(gather_object([value]))


def _same_checkpoints(names: list[str], world: int) -> None:
    """Refuse a resume whose processes see different checkpoints (newest first): each would go
    on from its own step."""
    every = _from_each(names, world)
    if any(other != every[0] for other in every):
        seen = "; ".join(
            f"process {i}: {len(found)}, the newest {found[0]}" if found else f"process {i}: none"
            for i, found in enumerate(every)
        )
        raise TrainingError(
            f"resume: the processes see different checkpoints ({seen}); without a shared folder, "
            "copy the run folder of the main process to every machine first"
        )


def _read_newest(
    checkpoints: list[Path], world: int, say: Callable[[str], None]
) -> tuple[Path, tuple[dict[str, Any], dict[str, Any]], list[Path]]:
    """The newest checkpoint that every process can read, with its content, and the damaged ones
    passed over: one damaged for a process is passed over by all. An error that is not damage (the
    disk, the memory) stops the resume: the checkpoint may be good."""
    problems: list[str] = []
    for i, last in enumerate(checkpoints):
        content, damage, failure = None, None, None
        try:
            content = checkpoint.read(last)
        except checkpoint.DamagedCheckpointError as exc:
            damage = str(exc)
        except Exception as exc:  # told to the other processes first: they would wait
            failure = exc
        every = _from_each((damage, failure and f"{type(failure).__name__}: {failure}"), world)
        if failure is not None:
            raise failure
        for process, (_, error) in enumerate(every):
            if error:
                raise TrainingError(f"resume: process {process} cannot read {last.name}: {error}")
        found = [(process, text) for process, (text, _) in enumerate(every) if text]
        if not found and content is not None:
            return last, content, checkpoints[:i]
        process, text = found[0]
        problems.append(text if world == 1 else f"{text} (process {process})")
        say(f"checkpoint {problems[-1]}; taking the one before")
    raise TrainingError(
        f"resume: every checkpoint of {checkpoints[0].parent} is damaged: {'; '.join(problems)}. "
        "Restore one of them from a copy, or train in another folder"
    )


def _cut_log(log: Path, step: int) -> None:
    """Keep the first `step` log lines (steps 1 to `step`), so a resumed run logs each step
    once. The lines after them may be an interrupted record and are not read."""
    if not log.is_file():
        return
    kept = log.read_text(encoding="utf-8").splitlines()[:step]
    for i, line in enumerate(kept, 1):
        try:
            ok = json.loads(line)["step"] == i
        except (ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            raise TrainingError(f"{log}: line {i} is not the record of step {i}")
    tmp = log.with_name(log.name + ".tmp")
    tmp.write_text("".join(f"{line}\n" for line in kept), encoding="utf-8", newline="\n")
    replace(tmp, log)  # the log is replaced whole or not at all


def restore_error(model: GraphModel, recipe: Recipe, images: Any) -> float:
    """How far `objective.restore` is from giving the data back after `objective.prepare`: the
    root mean square of the difference, over the standard deviation of the data."""
    noisy = _Noisy(model, recipe)
    assert noisy.spec.restore is not None
    values: dict[str, Any] = {noisy.spec.clean: noisy.clean(images)}
    nodes, _ = _upstream(model, noisy.spec.restore, noisy.spec.clean)
    with torch.no_grad():
        for name in model.executor.order:
            if name in nodes:
                model.executor.step(name, values)
    back, data = values[noisy.spec.restore].double(), images.double()
    if back.shape != data.shape:
        raise TrainingError(
            f"objective.restore gives {tuple(back.shape)} for data of {tuple(data.shape)}"
        )
    size = float(data.square().mean().sqrt())
    error = float((back - data).square().mean().sqrt())
    return error / max(float(data.std()), 1e-3 * size, 1e-6)


def _generation_record(noisy: _Noisy, read: Callable[[], Any], device: Any) -> dict[str, Any]:
    """The content of `generation.json`: what a sampler must know of the training. `read` gives
    one row, augmented as in the training, which does not count it: it moves no random state and
    no statistics. The model is left in eval mode."""
    states, of_python, of_numpy = (
        checkpoint.process_rng(device), random.getstate(), np.random.get_state()
    )  # fmt: skip
    noisy.eval()
    shape = list(noisy.clean(read()).shape[1:])
    torch.set_rng_state(states["rng"])
    set_rng_states(states["device_rng"])
    random.setstate(of_python)  # a transform of the dataset may draw from these two
    np.random.set_state(of_numpy)
    o = noisy.spec
    # without a condition, the two fields are left out: older versions would refuse the record
    out = set() if o.condition else {"condition", "drop_condition"}
    record = {
        "schema": "generation/1",
        "objective": o.model_dump(mode="json", exclude=out),
        "times": getattr(noisy.objective, "times", None),
        "shape": shape,
    }
    if o.type == "ddpm" and noisy.objective.betas is not None:
        record["beta_start"], record["beta_end"] = noisy.objective.betas
    return record


def _record_training(folder: Path, recipe: Recipe, out: Path, model: GraphModel) -> None:
    """Write the training splits beside the model, for the leak check of an evaluation of a
    model that has no card yet (`tysirai.eval.evaluator.TRAINING_RECORD`)."""
    from tysirai.eval.evaluator import TRAINING_RECORD

    text = json.dumps(training_record(recipe, out, model), indent=2) + "\n"
    (folder / TRAINING_RECORD).write_text(text, encoding="utf-8")


def _check_sensors(model: GraphModel, recipe: Recipe, splits: list[TrainSplit]) -> None:
    """Refuse a lidar node whose sensor is not the one of the card of each dataset."""
    from tysirai.nodes.lidar import check_sensors

    for name, spec in _array_specs(recipe, splits).items():
        if spec is not None:
            try:
                check_sensors(model.document, spec, f"{recipe.data.media!r} of {name}")
            except ValueError as exc:
                raise TrainingError(str(exc)) from exc


def training_record(recipe: Recipe, out: Path, model: GraphModel) -> dict[str, Any]:
    """The splits that trained and chose the model of the run in `out`, with the hashes of its
    ids files. Without `select`, the validation chooses nothing. The sensor of the scans is
    recorded when the graph of `model` converts them."""
    from tysirai.nodes.lidar import model_meaning

    ids = out / "ids.json"
    hashes = json.loads(ids.read_text(encoding="utf-8")) if ids.is_file() else {}

    def named(splits: list[TrainSplit]) -> list[dict[str, Any]]:
        return [
            {
                "dataset": s.dataset,
                "split": s.split,
                "ids": hashes.get(s.ids, "unknown") if s.ids else None,
            }
            for s in splits
        ]

    init = recipe.init if isinstance(recipe.init, str) else "pretrained"
    chosen = named(recipe.data.val) if recipe.select is not None else []
    spec, splits = _array_spec(recipe), [*recipe.data.train, *recipe.data.val]
    read = sensitive_media(  # refused before the training
        splits, recipe.data.media, None, conditions=_conditions(recipe)
    )
    arrays = None if spec is None else {recipe.data.media: model_meaning(model.document, spec)}
    return training_data(recipe.model, init, named(recipe.data.train), chosen, arrays, read)


def _finish(
    out: Path,
    model: GraphModel,
    recipe: Recipe,
    device: Any,
    blob: str | None,
    steps: int,
    outside: list[Any],
    selected: dict[str, Any] | None = None,
    groups: list[dict[str, Any]] | None = None,
    early: dict[str, Any] | None = None,
    used_modules: dict[str, str] | None = None,
) -> Path:
    """Save the trained model (as a plain graph model) and the record of the run."""
    from tysirai import __version__
    from tysirai.runs.provenance import code, environment

    final = GraphModel(model.document)
    final.keep_components(model)
    _copy_nodes(model.executor, final.executor)
    folder = final.save_pretrained(out / "model")
    record: dict[str, Any] = {
        "model": recipe.model,
        "init": recipe.init
        if isinstance(recipe.init, str)
        else recipe.init.model_dump(by_alias=True),
        "steps": steps,
        **({} if early is None else {"stopped_early": early}),
        "tysirai": __version__,
        "environment": environment(str(device)),
        # a CPU run is repeated exactly only with the same thread settings
        "threads": {
            "torch": torch.get_num_threads(),
            "interop": torch.get_num_interop_threads(),
            **{v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        },
        "code": code(),
        **({"plugins": outside} if outside else {}),
    }
    if made := attempts.published(out, steps):
        record["attempts"] = made
    if (drawn_file := out / "init_drawn.json").is_file():
        record["init_drawn"] = json.loads(drawn_file.read_text(encoding="utf-8"))
    if groups:
        record["param_groups"] = groups
    if recipe.epochs is not None:
        record["epochs"] = recipe.epochs
    if recipe.compile:  # the version of PyTorch is in `environment`
        record["compile"] = recipe.compile
    if recipe.recompute:
        record["recompute"] = recipe.recompute
    if recipe.sync_batchnorm:
        record["sync_batchnorm"] = True
    if recipe.ema is not None:  # the saved weights are the averaged ones
        record["ema"] = recipe.ema.model_dump()
    if selected is not None:
        record["selected"] = {"epoch": selected["epoch"], "step": selected["step"]}
    if (balanced := out / "classes.json").is_file():
        record["classes"] = json.loads(balanced.read_text(encoding="utf-8"))
    if blob:
        record["graph_blob"] = blob
    if used_modules:
        record["modules"] = used_modules
    ids = out / "ids.json"
    if ids.is_file() and (hashes := json.loads(ids.read_text(encoding="utf-8"))):
        record["ids"] = hashes
    (out / "train.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return folder
