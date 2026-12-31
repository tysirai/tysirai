"""Evaluation of the checkpoints of a training (#740).

`load_checkpoint_model` makes a model of `<out>/checkpoints/step-<N>/`: the graph is `graph.json`
of the run folder, written when the training starts, and the weights are those of the checkpoint
(with `ema`, the averaged ones, as in the final model). With an `objective`, `generation.json` of
the run folder makes it generative, so `tysirai sample` and a generation protocol read it too.
`tysirai.load` calls it for a `file://` address of a checkpoint, so every command reads one.

`evaluate_checkpoints` evaluates the checkpoints of a run folder on one protocol, with the
evaluator as it is. The trainer does not wait for it: a checkpoint is renamed into place when it
is whole, so it can run on another device while the training goes on. The runs go to the run
store, so a second call predicts only the new checkpoints.

A curve on test samples makes it easy to choose the best step on them. So the splits of the
protocol must be validation splits, or `allow_test` must be given, and the record of each run made
says so (`model.checkpoint`). No checkpoint is chosen here.

Built on: tysirai.eval.evaluator, tysirai.train.trainer, safetensors.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from tysirai.core.model import CONFIG_NAME, GraphModel, UntrustedCodeError, untrusted_types
from tysirai.core.schema.graph import load_document, parse_raw
from tysirai.sampling import GENERATION
from tysirai.train import checkpoint
from tysirai.train.recipe import Recipe

__all__ = ["GRAPH", "evaluate_checkpoints", "is_checkpoint", "load_checkpoint_model"]

GRAPH = "graph.json"
"""The graph of the run, in its output folder."""


def is_checkpoint(folder: Path) -> bool:
    return (folder / checkpoint.STATE).is_file() and not (folder / CONFIG_NAME).exists()


def load_checkpoint_model(folder: Path, *, trust_code: bool = False) -> GraphModel:
    """The model of a checkpoint, as the trainer saves its final model."""
    from tysirai.train.trainer import _copy_nodes, _plain, training_record

    folder = folder.resolve()
    out = folder.parent.parent
    # the model of a finished training, for a run made before graph.json was written
    source = next((f for f in (out / GRAPH, out / "model" / CONFIG_NAME) if f.is_file()), None)
    if source is None or not (out / "recipe.json").is_file():
        raise FileNotFoundError(
            f"{folder.name}: a checkpoint is read with {GRAPH} and recipe.json of its run folder; "
            "a run started by an older version has its graph after its training is resumed or done"
        )
    document = load_document(parse_raw(source.read_bytes(), source))
    if risky := [] if trust_code else untrusted_types(document):
        raise UntrustedCodeError(
            f"{source.name} names code that building the model would run: {risky}. "
            "Review the file, then load with trust_code=True"
        )
    recipe = Recipe.model_validate_json((out / "recipe.json").read_text(encoding="utf-8"))
    weights = checkpoint.used_weights(folder, recipe.ema is not None)
    if recipe.adapter is None:
        trained = _plain(GraphModel(document), recipe, weights)
    else:
        trained = _adapted(recipe, source, out, weights, trust_code)
    model = GraphModel(document)  # without the extra output of the loss
    _copy_nodes(trained.executor, model.executor)
    known = not (out / "data-in-code").exists()
    model.checkpoint = {
        "step": int(folder.name.removeprefix("step-")),
        # this step was not chosen by the validation, whatever the final model was
        "training": training_record(recipe, out, model) | {"selected_on": []} if known else None,
    }
    # that of a finished training, for a run made before it was written when the training starts
    records = (out / GENERATION, out / "model" / GENERATION)
    if (made := next((f for f in records if f.is_file()), None)) is not None:
        model.generation = json.loads(made.read_text(encoding="utf-8"))
    return model.eval()


def _adapted(
    recipe: Recipe, graph: Path, out: Path, weights: dict[str, Any], trust_code: bool
) -> GraphModel:
    """The model of a checkpoint that holds the adapters only: the base is built again from
    `init` and checked against the hash the run recorded, as a resume does, then the adapters
    are merged into it."""
    from tysirai.train import trainer

    adapter = recipe.adapter
    assert adapter is not None
    if recipe.init != "loaded":  # the recipe may name its graph relative to another folder
        recipe = recipe.model_copy(update={"model": str(graph)})
    with torch.random.fork_rng(devices=[]):  # the seed of the run draws the base
        model, _ = trainer._model(recipe, trust_code)
        trainer._adapt(model, adapter)
    base = trainer._base_hash(model, trainer._trained(model))
    if (out / "adapter-base.sha256").read_text(encoding="utf-8").strip() != base:
        raise ValueError(
            f"{out.name}: the base weights (init) changed since the run started, so its "
            "adapters do not fit them; restore them"
        )
    if unknown := model.load_state_dict(weights, strict=False).unexpected_keys:
        raise ValueError(f"{out.name}: weights the model does not have: {unknown[:5]}")
    trainer._merge(model)
    return model


def _not_validation(protocol: Any) -> list[str]:
    """The splits of the protocol that may be test samples: the test part of a benchmark, and
    every split that is not named as a validation split, since most datasets have no benchmark
    file that says which part is the test."""
    from tysirai.catalog.benchmarks import test_parts

    return [
        f"{e.dataset} {split}"
        for e in protocol.datasets
        for split in e.splits
        if not re.match(r"(val|dev)", split, re.IGNORECASE) or test_parts(e.dataset, split)
    ]


def _chosen(out: Path, every: int) -> list[Path]:
    """Every `every`-th checkpoint of the run folder by step, and always the last one."""
    found = sorted(
        (p for p in (out / "checkpoints").glob("step-*") if (p / checkpoint.STATE).is_file()),
        key=lambda p: int(p.name.removeprefix("step-")),
    )
    if not found:
        hint = "; give the folder of one seed" if any(out.glob("seed-*")) else ""
        raise FileNotFoundError(f"{out} has no checkpoint{hint}")
    chosen = found[every - 1 :: every]
    return chosen if found[-1] in chosen else [*chosen, found[-1]]


def evaluate_checkpoints(
    out: str | Path,
    protocol: str | Any,
    *,
    every: int = 1,
    allow_test: bool = False,
    trust_code: bool = False,
    progress: Callable[[str], None] | None = None,
    **options: Any,
) -> list[dict[str, Any]]:
    """Evaluate the checkpoints of the run folder `out`; one row per checkpoint, by step:
    `step`, `run`, `reused`, and the primary metric of the protocol by dataset (`datasets`) and
    by averaged group (`averages`). `options` go to `tysirai.evaluate`."""
    from tysirai.eval.evaluator import EvaluationError, evaluate
    from tysirai.eval.protocol import load_protocol

    if every < 1:
        raise ValueError(f"every must be positive, got {every}")
    if isinstance(protocol, str):
        protocol = load_protocol(protocol, options.get("catalogs"))
    on_test = _not_validation(protocol)
    if on_test and not allow_test:
        raise EvaluationError(
            f"{protocol.ref} is not on validation splits only ({', '.join(on_test)}): a curve on "
            "test samples would choose the step on them. Use a protocol on a validation split, or "
            "allow it (--allow-test); the runs then record it"
        )
    say = progress or (lambda message: None)
    rows = []
    for folder in _chosen(Path(out), every):
        say(f"{folder.name}:")
        model = load_checkpoint_model(folder, trust_code=trust_code)
        assert model.checkpoint is not None
        model.loaded_from = f"file://{folder.resolve()}"  # as `tysirai.load`: samples name it
        model.checkpoint["curve_on_test"] = bool(on_test)
        run = evaluate(model, protocol, trust_code=trust_code, progress=progress, **options)
        assert run is not None  # not a shard
        primary = protocol.primary
        rows.append(
            {
                "step": model.checkpoint["step"],
                "run": run.id,
                "reused": run.reused,
                "metric": primary,
                "datasets": {k: v.get(primary) for k, v in run.metrics["datasets"].items()},
                "averages": {k: v.get(primary) for k, v in run.metrics["averages"].items()},
            }
        )
    return rows
