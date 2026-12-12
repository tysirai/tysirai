"""Training of a graph from a recipe (TYSIR.md, Section 8; step 1.1).

`train(recipe, out)` loads the model, builds the loss on the graph output named by the recipe,
and runs `recipe.steps` optimizer steps. The output folder holds:

1. `recipe.json`: the recipe as it was run;
2. `log.jsonl`: one line per step (`step`, `loss`, `lr`);
3. `checkpoints/step-<N>/`: the state for exact resume (`tysirai.train.checkpoint`);
4. `model/`: the trained model, saved with `save_pretrained` (load it with
   `GraphModel.from_pretrained` or evaluate it as `file://<out>/model`);
5. `train.json`: the model source, the framework version and the environment; for a graph
   file, also its git blob id (`graph_blob`), so the run can be tied to the file at a commit;
6. `graph.blob`: that blob id, written when the run starts, so a resume after the graph
   file changed is refused.

The order of the samples depends only on the seed and the epoch, and a checkpoint keeps the
random states, so a run stopped and resumed (`resume=True`) gives the same steps as a run
that was never stopped.

Built on: accelerate, torch, datasets.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from tysirai.core.executor import Executor
from tysirai.core.model import GraphModel, UntrustedCodeError, untrusted_types
from tysirai.core.schema.graph import load_document, parse_raw
from tysirai.train import checkpoint
from tysirai.train.losses import make_loss, target_filter
from tysirai.train.recipe import Recipe

__all__ = ["TrainingError", "train"]


class TrainingError(RuntimeError):
    """The recipe does not fit the model or the data."""


def train(
    recipe: Recipe | str | Path,
    out: str | Path,
    *,
    resume: bool = False,
    device: str | None = None,
    data: Any = None,
    stop_after: int | None = None,
    trust_code: bool = False,
    progress: Callable[[str], None] | None = None,
    seed: int | None = None,
) -> Path:
    """Train the model of `recipe` into the folder `out`; return the folder of the model.

    `data` replaces the training data of the recipe (a `datasets.Dataset` with the media and
    target columns). `stop_after` stops after that many steps of this call, with a checkpoint
    (for jobs with a time limit); `resume=True` continues from the last checkpoint in `out`.
    A `pairs/1` recipe (`tysirai.train.pairs`) is trained by `train_pairs`; `seed` replaces
    its seed.
    """
    if not isinstance(recipe, Recipe):
        from tysirai.train.pairs import is_pairs_recipe, train_pairs

        if is_pairs_recipe(recipe):
            if resume or stop_after is not None or data is not None:
                raise TrainingError("a pairs/1 recipe has no resume, stop_after or data")
            return train_pairs(
                recipe, out, device=device or "cpu", seed=seed, trust_code=trust_code,
                progress=progress,
            )  # fmt: skip
    if seed is not None:
        raise TrainingError("seed replaces the seed of a pairs/1 recipe only; edit the recipe")
    from accelerate import Accelerator
    from accelerate.state import AcceleratorState

    say = progress or (lambda message: None)
    recipe = recipe if isinstance(recipe, Recipe) else Recipe.load(recipe)
    if stop_after is not None and stop_after < 1:
        raise TrainingError(f"stop_after must be positive, got {stop_after}")
    out = Path(out)
    ckpt_dir = out / "checkpoints"
    if out.exists() and any(out.iterdir()) and not resume:
        raise TrainingError(f"{out} is not empty; give another folder or resume=True")
    saved = out / "recipe.json"
    if resume and saved.is_file():
        try:
            before = json.loads(saved.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise TrainingError(f"{saved}: not readable ({exc}); restore it to resume") from None
        now = recipe.model_dump(mode="json")
        changed = sorted(k for k in before.keys() | now.keys() if before.get(k) != now.get(k))
        if changed:
            raise TrainingError(f"resume: the recipe differs from the run in {changed}")
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(recipe.seed)
    model, blob = _model(recipe, trust_code)
    mark = out / "graph.blob"  # the graph of the first step, for every resume
    if blob is not None:
        restoring = resume and checkpoint.latest(ckpt_dir) is not None
        if restoring and mark.is_file():
            if mark.read_text(encoding="utf-8").strip() != blob:
                raise TrainingError(
                    f"resume: {recipe.model} changed since the run started; restore it "
                    "or train in another folder"
                )
        elif restoring:
            blob = None  # started before graph.blob existed: the first graph is unknown
        else:  # from step 0: this graph is the first one
            part = mark.with_name(mark.name + ".tmp")
            part.write_text(blob + "\n", encoding="utf-8")
            os.replace(part, mark)
    (input_name,) = _single_input(model)
    rows = data if data is not None else _data(recipe)
    if recipe.data.filter_targets:
        fits = target_filter(
            recipe.loss.type, model, recipe.loss.logits, _frames(model, rows, recipe, input_name)
        )
        before = len(rows)
        rows = rows.filter(fits, input_columns=recipe.data.target)
        say(f"filter_targets: kept {len(rows)} of {before} samples")
    batches_per_epoch = len(rows) // recipe.batch_size
    if batches_per_epoch == 0:
        raise TrainingError(f"{len(rows)} samples: fewer than one batch of {recipe.batch_size}")
    loss_fn = make_loss(recipe.loss.type, model, recipe.loss.logits)
    optimizer = _optimizer(recipe, model)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_factor(recipe))
    # the precision and the device are process-wide state in accelerate: reset them so each
    # call sets its own
    AcceleratorState._reset_state(reset_partial_state=True)
    accelerator = Accelerator(
        cpu=device == "cpu", mixed_precision=recipe.precision, device_placement=True
    )
    model, optimizer, schedule = accelerator.prepare(model, optimizer, schedule)
    inner: GraphModel = accelerator.unwrap_model(model)

    step = 0
    log = out / "log.jsonl"
    if resume and (last := checkpoint.latest(ckpt_dir)) is not None:
        step = checkpoint.load(last, inner, optimizer, schedule, accelerator.scaler)
        _cut_log(log, step)
        say(f"resumed at step {step} from {last.name}")
    elif resume and log.is_file():
        log.unlink()  # steps logged before any checkpoint are run again
        say("no checkpoint: restarting from step 0")
    tmp = saved.with_name(saved.name + ".tmp")  # an interrupted write keeps the old file
    tmp.write_text(json.dumps(recipe.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, saved)
    end = recipe.steps if stop_after is None else min(recipe.steps, step + stop_after)
    model.train()
    order_epoch, order = -1, torch.empty(0, dtype=torch.long)
    with log.open("a", encoding="utf-8", newline="\n") as lines:
        while step < end:
            epoch, index = divmod(step, batches_per_epoch)
            if epoch != order_epoch:
                generator = torch.Generator().manual_seed(recipe.seed + epoch)
                order_epoch, order = epoch, torch.randperm(len(rows), generator=generator)
            picked = order[index * recipe.batch_size : (index + 1) * recipe.batch_size]
            batch = rows[picked.tolist()]
            images = _images(batch[recipe.data.media], recipe, inner, input_name)
            images = (
                images.to(accelerator.device)
                if isinstance(images, torch.Tensor)
                else [t.to(accelerator.device) for t in images]
            )
            with accelerator.autocast():
                scores = inner.executor.run({input_name: images})["values"][recipe.loss.logits]
                loss = loss_fn(scores, batch[recipe.data.target])
            accelerator.backward(loss)
            if recipe.grad_clip is not None:
                accelerator.clip_grad_norm_(model.parameters(), recipe.grad_clip)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            value = float(loss.detach())
            if not math.isfinite(value):
                raise TrainingError(f"step {step}: the loss is {value}")
            lines.write(json.dumps({"step": step, "loss": value, "lr": lr}) + "\n")
            lines.flush()
            if step % recipe.checkpoint_every == 0 or step == end:
                checkpoint.save(
                    ckpt_dir,
                    step,
                    inner,
                    optimizer,
                    schedule,
                    accelerator.scaler,
                    accelerator.device,
                )
                say(f"step {step}: loss {value:.4f}")
    if step < recipe.steps:
        say(f"stopped at step {step} of {recipe.steps}; resume to continue")
        return out
    return _finish(out, inner, recipe, accelerator.device, blob)


def git_blob(data: bytes) -> str:
    """The git blob id of a text file, with CRLF read as LF as git stores it."""
    data = data.replace(b"\r\n", b"\n")
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def _model(recipe: Recipe, trust_code: bool) -> tuple[GraphModel, str | None]:
    """The model of the recipe, with an executor that also returns the scores of the loss,
    and the git blob id of the graph file it was built from (None for a hosted model)."""
    source = Path(recipe.model)
    blob = None
    if source.suffix in (".json", ".yaml", ".yml") and source.is_file():
        content = source.read_bytes()  # read once: the blob is of the graph that is built
        blob = git_blob(content)
        document = load_document(parse_raw(content, source))
        risky = [] if trust_code else untrusted_types(document)
        if risky:
            raise UntrustedCodeError(
                f"{source.name} names code that building it would run: {risky}. "
                "Review the file, then train with trust_code=True"
            )
        model = GraphModel(document)
    else:
        from tysirai.api import load

        model = load(recipe.model, trust_code=trust_code)
    node, _, port = recipe.loss.logits.partition(":")
    if node not in model.graph.nodes or port not in model.graph.nodes[node].outputs:
        raise TrainingError(f"loss.logits: the graph has no output {recipe.loss.logits!r}")
    torch.manual_seed(recipe.seed)
    trained = Executor(model.graph, extra_outputs=[recipe.loss.logits])  # new random weights
    if recipe.init == "loaded":
        _copy_nodes(model.executor, trained)
    model.executor = trained
    return model, blob


def _frames(model: GraphModel, rows: Any, recipe: Recipe, input_name: str) -> int:
    """Frames of the scores of the loss, measured on the first sample.

    shortcut: one count for all samples, exact with `data.resize`; without it, wider images
    can have more frames. Measure per sample if a recipe needs it.
    """
    images = _images(rows[[0]][recipe.data.media], recipe, model, input_name)
    with torch.no_grad():
        scores = model.executor.run({input_name: images})["values"][recipe.loss.logits]
    return int(scores.shape[1])


def _single_input(model: GraphModel) -> list[str]:
    names = list(model.document.inputs)
    if len(names) != 1:
        raise TrainingError(f"training feeds one graph input; the graph has {names}")
    return names


def _data(recipe: Recipe) -> Any:
    from datasets import concatenate_datasets

    from tysirai.data.loaders import load_dataset

    parts = [load_dataset(s.dataset, s.split) for s in recipe.data.train]
    return parts[0] if len(parts) == 1 else concatenate_datasets(parts)


def _images(values: list[Any], recipe: Recipe, model: GraphModel, input_name: str) -> Any:
    """A batch of images as uint8 tensors: resized and stacked, or a list if the graph
    accepts images of different sizes."""
    from torchvision.transforms.functional import pil_to_tensor
    from torchvision.transforms.v2.functional import resize

    tensors = [
        v if isinstance(v, torch.Tensor) else pil_to_tensor(v.convert("RGB")) for v in values
    ]
    if recipe.data.resize is not None:
        tensors = [resize(t, list(recipe.data.resize), antialias=True) for t in tensors]
    if len({tuple(t.shape) for t in tensors}) == 1:
        return torch.stack(tensors)
    if model.graph.accepts_ragged(input_name):
        return tensors
    raise TrainingError("the images of a batch differ in size: set data.resize in the recipe")


def _optimizer(recipe: Recipe, model: GraphModel) -> torch.optim.Optimizer:
    o = recipe.optimizer
    params = [p for p in model.parameters() if p.requires_grad]
    if o.name == "adamw":
        return torch.optim.AdamW(params, lr=o.lr, weight_decay=o.weight_decay)
    if o.name == "adam":
        return torch.optim.Adam(params, lr=o.lr, weight_decay=o.weight_decay)
    if o.name == "adadelta":
        return torch.optim.Adadelta(
            params, lr=o.lr, rho=o.rho, eps=o.eps, weight_decay=o.weight_decay
        )
    return torch.optim.SGD(params, lr=o.lr, momentum=o.momentum, weight_decay=o.weight_decay)


def _lr_factor(recipe: Recipe) -> Callable[[int], float]:
    """Factor of the learning rate at a step: linear warmup, then constant, cosine or linear
    decay to zero at the last step."""
    warmup, total, name = recipe.schedule.warmup_steps, recipe.steps, recipe.schedule.name

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        if name == "constant":
            return 1.0
        done = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * done)) if name == "cosine" else max(0.0, 1 - done)

    return factor


def _copy_nodes(source: Executor, target: Executor) -> None:
    """Copy the weights of each node built in both executors, matched by graph node name (the
    module keys of a node can differ between executors that build different nodes)."""
    for name in target.keys:
        if name in source.keys:
            target.node(name).load_state_dict(source.node(name).state_dict())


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
    os.replace(tmp, log)  # the log is replaced whole or not at all


def _finish(out: Path, model: GraphModel, recipe: Recipe, device: Any, blob: str | None) -> Path:
    """Save the trained model (as a plain graph model) and the record of the run."""
    from tysirai import __version__
    from tysirai.runs.provenance import environment

    final = GraphModel(model.document)
    _copy_nodes(model.executor, final.executor)
    folder = final.save_pretrained(out / "model")
    record = {
        "model": recipe.model,
        "init": recipe.init,
        "steps": recipe.steps,
        "tysirai": __version__,
        "environment": environment(str(device)),
    }
    if blob:
        record["graph_blob"] = blob
    (out / "train.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return folder
