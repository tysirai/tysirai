"""`tysirai train --check` and `tysirai evaluate --check`: what can be known before a long run
(#733).

Each check calls the function that the run itself calls, so there is no second copy of a rule.
The separate checks (the device, the output folder, the batch size, the model, the local copies)
are all made in one call. When the model and the data are there, the last one is the run itself
on one batch, in a temporary folder that is removed: a training step with its validation, or an
evaluation of the first samples of each dataset.

A check that cannot be made is `not checked`, never `ok`. Nothing is downloaded: a model that is
not in the cache is `not checked`. The output folder and the run store are not changed; the
caches can be (`datasets` keeps the rows it reads).

Built on: tysirai.doctor (the machine), tysirai.train.trainer, tysirai.eval.evaluator.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from collections.abc import Callable, Collection, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from tysirai.doctor import Check, _extra, diagnose
from tysirai.eval.classes import Given, match_model

__all__ = ["check_evaluation", "check_training"]

SKIPPED = "not checked"


class _Checks(list[Check]):
    """The checks made so far."""

    def make(self, area: str, call: Callable[[], Any], fix: str | None = None) -> Any:
        """The result of `call`, or `None` after a failed or impossible check."""
        try:
            return call()
        except Exception as exc:  # any error of the run is what the check is for
            text = (str(exc).strip() or type(exc).__name__).splitlines()[0]
            if _not_cached(exc):
                from tysirai.catalog.source import CatalogUnavailableError

                command = (
                    "tysirai catalog refresh"
                    if isinstance(exc, CatalogUnavailableError)
                    else "tysirai models get NAME for a model"
                )
                fix = f"fetch it first ({command}), then check again"
                self.append(Check(area, SKIPPED, text, fix))
            elif isinstance(exc, ImportError):
                module = (exc.name or "").split(".")[0]
                self.append(Check(area, "fail", text, _extra(module) if module else fix))
            else:
                self.append(Check(area, "fail", text, fix))
            return None

    def ok(self, area: str, detail: str) -> None:
        self.append(Check(area, "ok", detail))

    def skip(self, area: str, detail: str) -> None:
        self.append(Check(area, SKIPPED, detail))

    def failed(self, area: str) -> bool:
        return any(c.area == area and c.status == "fail" for c in self)


def _not_cached(exc: BaseException) -> bool:
    """True when the check failed for a file that only a download would give."""
    from tysirai.hosts.base import NotFoundError
    from tysirai.hosts.pinned import needs_download
    from tysirai.train.attempts import category

    seen: BaseException | None = exc
    while seen is not None:  # transformers and datasets raise their own error from it
        if isinstance(seen, NotFoundError) or needs_download(seen):
            return True
        if category(seen) == "transient":
            return True
        seen = seen.__cause__
    return False


def _data(
    checks: _Checks,
    splits: Sequence[tuple[str, str]],
    catalogs: Any = None,
    needs: Collection[str] = (),
    fields: Any = None,
) -> bool:
    """Check the local copy of each split; True when all are there, with the fields `needs`."""
    from tysirai.data.loaders import resolve_split

    fine = True
    for dataset, split in dict.fromkeys(splits):
        found = checks.make(
            "data",
            partial(resolve_split, dataset, split, catalogs=catalogs, needs=needs, fields=fields),
        )
        if found is None:
            fine = False
        else:
            card = found.card
            checks.ok("data", f"{card.name}@{card.version} {split}: {found.size} rows")
    return fine


def check_training(
    recipe: str | Path,
    out: str | Path,
    *,
    resume: bool = False,
    device: str | None = None,
    trust_code: bool = False,
    overrides: Mapping[str, Any] | None = None,
) -> list[Check]:
    """The checks of `tysirai train RECIPE --out OUT` for a `recipe/1` recipe."""
    from tysirai.hosts.pinned import no_downloads
    from tysirai.train import trainer
    from tysirai.train.pairs import is_pairs_recipe
    from tysirai.train.probe import is_probe_recipe
    from tysirai.train.recipe import Recipe, val_on_test

    if is_pairs_recipe(recipe) or is_probe_recipe(recipe):
        raise ValueError("--check reads a recipe/1 recipe; pairs/1 and probe/1 have no check yet")
    out = Path(out)
    checks = _Checks(diagnose(None, device=device))
    checks.make("packages", lambda: __import__("accelerate"))
    read = checks.make("recipe", lambda: Recipe.load(recipe, overrides or None))
    if read is None:
        return checks
    if (refused := val_on_test(read.data.val, read.data.val_on_test)) is not None:
        checks.append(Check("recipe", "fail", refused))
    else:
        checks.ok("recipe", f"{Path(recipe).name} is a valid recipe")

    def folders() -> None:
        for folder in [out / f"seed-{s}" for s in read.seeds] if read.seeds else [out]:
            trainer.check_folder(folder, read, resume)

    checks.make("output", folders, "give another --out, or continue with --resume")
    if not checks.failed("output"):
        checks.ok("output", "the output folder can be used")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    each = checks.make("batch size", lambda: trainer.device_batch_of(read, world))
    if each is not None:
        checks.ok("batch size", f"{read.batch_size}: {world} process(es) times {each}")

    with no_downloads():
        model = checks.make("model", lambda: trainer._model(read, trust_code)[0])
        if model is not None:
            checks.ok("model", f"{read.model}, loss on {read.scored}")
        splits = [(s.dataset, s.split) for s in (*read.data.train, *read.data.val)]
        there = _data(checks, splits, needs=read.data_fields)
        lists = checks.make("data", lambda: trainer._read_ids(read, None, None))
        if checks.failed("machine") or model is None or not there or lists is None or not each:
            checks.skip("one batch", "it needs the device, the model, the data and the batch size")
            return checks
        checks.make(
            "one batch", lambda: _one_step(checks, read, lists, out, device, trust_code, model)
        )
    return checks


def _one_step(
    checks: _Checks, recipe: Any, lists: dict[str, bytes], out: Path, device: str | None,
    trust_code: bool, model: Any,
) -> None:  # fmt: skip
    """Train one step on the first rows and validate, in a temporary folder."""
    import copy
    import json

    from tysirai.nodes.arrays import unhandled_missing
    from tysirai.train import trainer

    say = partial(checks.ok, "ids")
    rows = trainer._data(recipe.data.train, recipe, lists, say)
    val = trainer._data(recipe.data.val, recipe, lists, say) if recipe.data.val else None
    if val is not None and (scored := trainer.limited_rows(recipe, len(val))) is not None:
        val = val.select(scored)
    epochs = recipe.epochs or recipe.steps / max(1, len(rows) // recipe.batch_size)
    before = " before filter_targets" if recipe.data.filter_targets else ""
    checks.ok("training rows", f"{len(rows)}{before}, read in {epochs:.3g} epochs")
    # shortcut: filter_targets may drop rows, so it gets four batches; a recipe that drops more
    # than three rows in four of these fails here
    few = recipe.batch_size * (4 if recipe.data.filter_targets else 1)
    # the selection needs a defined score, which a few rows may not give: its name is checked below
    one = recipe.model_copy(update={"steps": 1, "epochs": None, "seeds": None, "select": None})
    # nor have a few rows every class: all of them are counted below
    one.data = recipe.data.model_copy(update={"sample": None})
    if recipe.loss is not None:
        one.loss = recipe.loss.model_copy(update={"class_weight": None})
    with tempfile.TemporaryDirectory(prefix="tysirai-check-", ignore_cleanup_errors=True) as tmp:
        run = Path(tmp) / "run"
        trainer.train(
            one, run, device=device, trust_code=trust_code,
            data=rows.select(range(min(few, len(rows)))),
            val_data=None if val is None else val.select(range(min(recipe.batch_size, len(val)))),
        )  # fmt: skip
        if recipe.select is not None:
            scores = json.loads((run / "val.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            trainer.check_select(recipe, [k for k in scores if k not in ("epoch", "step")])
        trained = json.loads((run / "train.json").read_text(encoding="utf-8"))
        size = sum(f.stat().st_size for f in (run / "checkpoints").rglob("*") if f.is_file())
    checks.ok("one batch", "one training step passed" + (", with a validation" if val else ""))
    if "model" in recipe.optimizer.no_decay:
        trained_model = copy.deepcopy(model)  # frozen and adapted as in the training
        trainer._freeze(trained_model, recipe.freeze)
        if recipe.adapter is not None:
            trainer._adapt(trained_model, recipe.adapter)
        names = trainer.named_without_decay(trained_model)
        checks.ok("no weight decay", f"named by the model: {', '.join(names)}")
    spec = trainer._array_spec(recipe)
    if spec is not None:
        said = unhandled_missing(model.document, spec.missing, recipe.data.media)
        if said is not None:
            checks.append(Check("missing values", "warn", said, "add an array.Prepare@1 node"))
    augment = recipe.data.augment
    if augment is not None and augment.redraw == "per_run" and epochs > 1:
        said = "redraw: per_run: every epoch sees the same changed rows, never the original ones"
        fix = "leave redraw out for a new draw in every epoch"
        checks.append(Check("augment", "warn", said, fix))
    for g in trained.get("param_groups", []):
        checks.ok(
            "parameter group",
            f"{g['node'] or 'the other nodes'}: {g['tensors']} tensors, {g['weights']:,} weights, "
            f"lr {g['lr']:.3g}, weight decay {g['weight_decay']:g}",
        )
    if recipe.objective is not None and recipe.objective.restore is not None:
        checks.make("restore", lambda: _restored(checks, recipe, rows, model))
    if recipe.objective is not None and recipe.objective.condition:
        checks.make("conditions", lambda: _conditions(checks, recipe, rows, val))
    # the step read a few rows: now every target; filter_targets leaves out those that do not fit
    if recipe.loss is not None and not recipe.data.filter_targets:
        said = checks.make("targets", lambda: _targets(recipe, rows, val, model))
        if said is not None:
            checks.append(said)
            if recipe.kind in ("cross_entropy", "bce"):
                checks.make("classes", lambda: _classes(checks, recipe, rows, model))
    if (place := _existing(out)) is None:
        said = f"the drive of {out.absolute()} does not exist"
        checks.append(Check("disk", "fail", said, "give another --out"))
    else:
        checks.append(_disk(recipe, len(rows), size, shutil.disk_usage(place).free, out))


def _existing(out: Path) -> Path | None:
    """The output folder, or the nearest folder above it that exists. None on a drive that does
    not exist."""
    place = out.absolute()
    return next((p for p in (place, *place.parents) if p.exists()), None)


def _disk(recipe: Any, rows: int, size: int, free: int, out: Path) -> Check:
    """Whether the checkpoints of the whole run fit in the output disk, each of `size` bytes, with
    room for one more: the next one is written before an old one is deleted, and the model comes
    after the last one. A resumed run has some of them already."""
    from tysirai.train import checkpoint, trainer

    folders = [out / f"seed-{s}" for s in recipe.seeds] if recipe.seeds else [out]
    each = trainer.checkpoints_of(recipe, rows)
    there = sum(min(each, len(checkpoint.newest_first(f / "checkpoints"))) for f in folders)
    number = each * len(folders)
    need = (number - there + 1) * size
    written = f" ({there} are written)" if there else ""
    if recipe.checkpoint_minutes is not None and recipe.checkpoint_keep is None:
        written += ", without those of checkpoint_minutes,"
    text = (
        f"{number} checkpoints of {size / 2**20:.0f} MB{written} and room for one more need "
        f"{need / 2**30:.1f} GB; {free / 2**30:.1f} GB free in the output disk"
    )
    if free > need:
        return Check("disk", "ok", text)
    fewer = recipe.checkpoint_keep is None and each > 3
    fix = "set checkpoint_keep in the recipe" if fewer else "free some space, or give another --out"
    return Check("disk", "fail", text, fix)


def _restored(checks: _Checks, recipe: Any, rows: Any, model: Any) -> None:
    """Whether the restore node of an objective undoes the prepare node, on one row: a wrong
    inverse would only be seen in the samples."""
    from tysirai.train import trainer

    array, name = trainer._array_spec(recipe), recipe.objective.input
    images = trainer._images(rows[[0]][recipe.data.media], recipe, model, name, array=array)
    error = trainer.restore_error(model.eval(), recipe, images)
    said = f"prepare, then restore, changes the first row by {error:.2%} of its deviation"
    checks.append(Check("restore", "ok" if error <= 0.1 else "fail", said))


def _conditions(checks: _Checks, recipe: Any, rows: Any, val: Any) -> None:
    """Every class of the conditions of an objective, in the training and validation rows."""
    from tysirai.train import trainer

    trainer.read_conditions(rows, recipe, range(len(rows)))
    if val is not None:
        trainer.read_conditions(val, recipe, range(len(val)), "validation")
    names = ", ".join(recipe.objective.condition)
    checks.ok("conditions", f"every class of the {len(rows)} training rows fits: {names}")


def _classes(checks: _Checks, recipe: Any, rows: Any, model: Any) -> None:
    """The share of each class in the training rows, and whether they can be balanced."""
    from tysirai.train import trainer
    from tysirai.train.balance import count_classes

    (name,) = trainer._single_input(model)
    array = trainer._array_spec(recipe)
    classes = trainer.row_shapes(model, rows, recipe, name, "cpu", array)(0)[-1]
    if recipe.loss.class_weight is not None or recipe.data.sample is not None:
        found = trainer.class_balance(recipe, rows, classes)
        if "weights" in found:
            shown = ", ".join(f"{k}: {w:.3g}" for k, w in enumerate(found["weights"]))
            checks.ok("class weights", shown)
    counted = count_classes(recipe.kind, rows[recipe.data.target], classes, recipe.loss.uncertain)
    multilabel = recipe.kind == "bce"
    counts = counted["positive" if multilabel else "rows"]
    of = counted["negative"] if multilabel else [len(rows) - n for n in counts]
    order = sorted(range(classes), key=lambda k: -counts[k])
    # with many classes, the ends are enough
    shown = ", ".join(f"{k}: {counts[k] / max(1, counts[k] + of[k]):.1%}" for k in (
        order if classes <= 10 else [*order[:3], *order[-3:]]
    ))  # fmt: skip
    what = "the positives of each class" if multilabel else "each class"
    said = f"share of {what} in the {len(rows)} training rows, the most common first: {shown}"
    if classes > 10:
        said += f" (the 3 most common and the 3 rarest of {classes})"
    metric = None if recipe.select is None else recipe.select.metric
    if metric == "accuracy" and max(counts) > 10 * min(counts):
        other = "balanced_accuracy or f1_macro" if classes > 2 else "balanced_accuracy"
        fix = f"select {other}; see also loss.class_weight and data.sample"
        said += "; `accuracy` hardly counts the rare ones"
        checks.append(Check("classes", "warn", said, fix))
    else:
        checks.ok("classes", said)


def _targets(recipe: Any, rows: Any, val: Any, model: Any) -> Check:
    """Every target of the training and validation rows against the loss and the model."""
    from tysirai.train import trainer

    (name,) = trainer._single_input(model)
    shapes = trainer.row_shapes(model, rows, recipe, name, "cpu", trainer._array_spec(recipe))
    each = shapes if recipe.data.resize is None else None
    warned = trainer.check_targets(rows, recipe, model, shapes(0), each)
    if val is not None:
        trainer.check_targets(val, recipe, model, shapes(0), what="validation")
    if warned is not None:
        return Check("targets", "warn", warned)
    return Check(
        "targets", "ok", f"every {recipe.data.target} of the {len(rows)} training rows fits"
    )


def check_evaluation(
    name: str,
    protocol: str,
    *,
    device: str | None = None,
    batch_size: int = 64,
    limit: int | None = None,
    trust_code: bool = False,
    datasets: Sequence[str] | None = None,
    overrides: Mapping[str, Any] | None = None,
    backend: str | None = None,
    corruptions: str | None = None,
    task: str | None = None,
    classes: Given | None = None,
) -> list[Check]:
    """The checks of `tysirai evaluate NAME --protocol PROTOCOL`."""
    from tysirai.api import load
    from tysirai.catalog.derived import trusting_code
    from tysirai.catalog.scanner import Registry
    from tysirai.eval import evaluator
    from tysirai.eval.protocol import load_protocol
    from tysirai.hosts.pinned import no_downloads
    from tysirai.runs.store import RunStore

    checks = _Checks(diagnose(None, device=device))

    def read() -> Any:
        found = load_protocol(protocol)
        found = found.subset(list(datasets)) if datasets else found
        return found if corruptions is None else found.corrupted(corruptions)

    with no_downloads(), trusting_code(trust_code):
        plan = checks.make("protocol", read)
        there = False
        if plan is not None:
            problems = checks.make("protocol", plan.check_datasets)
            if problems:
                checks.extend(Check("protocol", "fail", p) for p in problems)
            elif problems is not None:
                checks.ok("protocol", f"{plan.ref} fits the cards of its datasets")
            there = _data(
                checks,
                [(e.dataset, s) for e in plan.datasets for s in e.splits],
                needs=plan.media | plan.layers,
                fields={k: v for e in plan.datasets for k, v in e.fields.items()},
            )
        model = checks.make(
            "model",
            lambda: (
                evaluator.load_model(name, trust_code=trust_code, overrides=overrides)
                if backend is None and task is None
                else load(
                    name, trust_code=trust_code, overrides=overrides, backend=backend, task=task
                )
            ),
        )
        if model is not None:
            checks.ok("model", model.loaded_from or name)
        if model is None or not there or checks.failed("protocol"):
            checks.skip("training data", "it needs the model, the protocol and the data")
            checks.skip("run", "it needs the model, the protocol and the data")
            checks.skip("one batch", "it needs the model, the protocol and the data")
            return checks

        said: list[str] = []
        matched = checks.make("classes", lambda: [match_model(model, plan, classes, said.append)])
        if matched is None:
            checks.skip("training data", "it needs the classes of the model")
            checks.skip("run", "it needs the classes of the model")
            checks.skip("one batch", "it needs the classes of the model")
            return checks
        (match,) = matched
        if match is not None:
            kept = f"the {len(match.order)} classes of {plan.ref} are classes of the model"
            checks.ok("classes", "; ".join([kept, *said]))

        def stored() -> str:
            sources = evaluator.resolve_sources(plan, Registry(), None)
            identity, _ = evaluator.run_identity(model, plan, sources, limit, trust_code, match)
            rid = evaluator.run_id(identity)
            if RunStore().get(rid) is not None:
                return f"run {rid} is in the store: evaluate gives it without running the model"
            return f"run {rid} is not in the store"

        if (text := checks.make("run", stored)) is not None:
            checks.ok("run", text)

        statuses = set()  # of the leak check of each dataset

        def leaks() -> str:
            if plan.family in evaluator._DATASET_RECORDS:
                return ""
            unknown = []
            names = evaluator.known_names()
            for entry, srcs in evaluator.resolve_sources(plan, Registry(), None):
                ids = evaluator._read_all(srcs, Registry())["sample_id"][:limit]
                evaluator._check_training_data(model, entry, srcs, list(ids), names)
                check = evaluator._leak_check(model, srcs, names)
                statuses.add(check["status"])
                if reasons := check.get("reasons"):
                    unknown.append(f"{check['status']} for {entry.name} ({'; '.join(reasons)})")
            return ", ".join(unknown) or "no test sample is in it"

        def arrays() -> list[str]:
            said: list[str] = []
            sources = evaluator.resolve_sources(plan, Registry(), None)
            evaluator._check_arrays(model, plan, sources, said.append)
            return said

        checks.extend(Check("arrays", SKIPPED, s) for s in checks.make("arrays", arrays) or [])

        text = checks.make("training data", leaks)
        if text == "":
            checks.skip("training data", "the evaluation checks the samples that it compares")
        elif text is not None and "selected" in statuses:
            fix = "the score is not a test score; choose the model on another split"
            checks.append(Check("training data", "warn", text, fix))
        elif text is not None:
            checks.append(Check("training data", SKIPPED if "unknown" in statuses else "ok", text))
        if any(checks.failed(area) for area in ("machine", "training data", "arrays")):
            checks.skip("one batch", "it needs the device, and test data that fit the training")
            return checks

        def one_batch() -> bool:
            few = min(batch_size, limit or math.inf)
            with tempfile.TemporaryDirectory(
                prefix="tysirai-check-", ignore_cleanup_errors=True
            ) as tmp:
                evaluator.evaluate(
                    model, plan, device=device, batch_size=batch_size, limit=int(few),
                    store=RunStore(Path(tmp)), trust_code=trust_code, classes=classes,
                )  # fmt: skip
            return True

        if checks.make("one batch", one_batch):
            checks.ok("one batch", "one batch of each dataset was predicted and scored")
    return checks
