"""Build a board from runs: one checked run per model, written as rows and predictions.

    report = build_board(load_board("catalog/boards/str.yaml"), [RunStore()], Path("out"))

For each model of the specification, the build takes a run of the run stores that:

1. was made with that model version: the run records the name `org/name@v1` and the
   SHA-256 of every file of the model, which must be the files the host publishes for that
   version (so a run of other weights under the same name cannot enter);
2. follows the board's protocol: the same name and version, and the same content (hash);
3. covers every sample (no `limit`), keeps the published graph (no `overrides`), and is complete
   (its files match its record);
4. when the specification names a `data_variant`, read every dataset from that variant of its
   card (the official images, for example).

When several runs qualify (for example made with two framework versions), the run made with
the newest framework version is taken, then the one finished last; the id and the files
break ties, so the choice does not depend on the order of the stores. A model without such a
run makes the build fail; every problem is reported.

The output folder:

    board.json                          the specification, the protocol and its hash, and
                                        how the statistics were computed
    results.jsonl                       one row per model, ranked by the primary value, with
                                        its confidence interval (`ci`) and rank group
    predictions/<org>/<name>/<version>/<dataset>.jsonl
                                        sample_id, prediction (null where the prefix found no
                                        face; no label: the labels belong
                                        to the datasets, whose terms do not allow
                                        redistribution); with `sample_ids: sha256` the id is
                                        `hashed_id` of the card and the sample id

A board on several protocols (`protocols` of the specification) takes one such run per model
and protocol; its rows hold the scores of every dataset of every protocol, `run` maps each
protocol to its run, and `groups` maps each protocol name to the mean of its averaged datasets.
An error metric (MAE) ranks the rows lowest first; its per-sample value is the absolute error,
and a sample without a prediction (no face found, no number given) has none.
A multi-label board (AUROC, ECE, Brier score) resamples the images and computes its metric again
on each resample. So does a board with a metric of a `multiclass` section. A sample that the
prefix dropped (`not_found: drop`) is not scored, as in the run.
A VQA board (`exact_match`, `token_recall`, and their `_closed` and `_open` parts) takes the
value of each question; a question outside the part of the metric has none. When the primary
metric is a VQA metric, the runs must have read the same data (card, variant and files), so
that the rows pair the same questions.

The scores of a single-label dataset have `error_at_coverage`, the error on the 5%, 10%, ... 100%
of the samples with the highest confidence, which the page of the board draws.

Each row lists the training datasets of its card (`training`) and flags a training dataset
that is a test dataset of the board without a declared benchmark part (`test_overlap`).

Each row has the percentile bootstrap interval of its primary value (`ci`, [low, high]) and
a rank group (`rank_group`): rows whose paired difference with the first row of the group is
not significant share it (`tysirai.eval.stats`). Both are computed from the
per-sample scores of the predictions, with the seed of the specification. `made_with` of a row
says what its runs were made with, and that of `board.json` what differs between the rows.

The files hold no time, path or name of a machine: the same runs give the same files.

Built on: the run store, the protocol, the model cards, the hosts and `tysirai.eval.stats`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import uuid
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from filelock import FileLock
from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, ConfigDict, ValidationError

from tysirai.catalog.benchmarks import BenchmarkError, find_benchmark
from tysirai.catalog.cards import Cluster, ClusterList, DatasetCard
from tysirai.catalog.names import load_names
from tysirai.core.graph import Graph, GraphError
from tysirai.core.model import CONFIG_NAME, untrusted_types
from tysirai.core.schema import SchemaError, load_document
from tysirai.core.taxonomy import TaxonomyError, TaxonomyRecord, taxonomy_record
from tysirai.eval.metrics import coco
from tysirai.eval.metrics.card import card_for, in_family, pack_values, per_sample_of
from tysirai.eval.metrics.detection import image_curves, normalized, resampled_ap
from tysirai.eval.metrics.multiclass import fill_missing as fill_multiclass
from tysirai.eval.metrics.multiclass import quadratic_kappa, score_multiclass
from tysirai.eval.metrics.multilabel import class_aurocs, metric_name
from tysirai.eval.metrics.multilabel import fill_missing as fill_multilabel
from tysirai.eval.metrics.selective import SELECTIVE, selective
from tysirai.eval.protocol import Protocol, load_protocol, pack_card
from tysirai.eval.stats import (
    NoCommonSamples,
    Shared,
    _draw_batches,
    mean_of_means_ci,
    proportion_ci,
    rank_groups,
    resampled_ci,
    resampled_rank_groups,
)
from tysirai.hosts.names import COMMIT
from tysirai.models.cards import Licenses, ModelCard, build_folder, build_prefix
from tysirai.runs.leaderboard.spec import BoardError, BoardProtocol, BoardSpec
from tysirai.runs.provenance import code_key, run_codes, run_parts
from tysirai.runs.renamed import current_data, protocol_hashes
from tysirai.runs.store import Run, RunError, RunStore, canonical_hash

__all__ = [
    "BOARD_RESULTS",
    "BoardReport",
    "PublishedModel",
    "build_board",
    "hashed_id",
    "paper_links",
    "published_model",
]

BOARD_RESULTS = "board-results/2"
"""Schema of `board.json` in a built board (2: rows have `ci` and `rank_group`)."""
BUILT_SCHEMAS = frozenset({"board-results/1", BOARD_RESULTS})
"""Schemas of earlier builds that a new build may replace."""
STATISTICS_METHOD = "percentile bootstrap, samples resampled within each dataset"
DETECTION_METHOD = (
    "percentile bootstrap, images resampled within each dataset and the metric computed again "
    "on each resample"
)
MULTILABEL_METHOD = (
    "percentile bootstrap, images resampled within each dataset and AUROC computed again on "
    "each resample"
)

MULTICLASS_METHOD = (  # also of the multi-label metrics other than an AUROC
    "percentile bootstrap, samples resampled within each dataset and the metric computed again "
    "on each resample"
)
RANK_GROUPS = "step-down max-T over all pairs of rows"
"""The rule of the rank groups, in every method text (`scripts/release_check.py` looks for it)."""
METHOD_NOTE = (
    f"; rank groups by {RANK_GROUPS}, on the same resamples (family-wise level 1 - confidence): "
    "a row starts a group when it differs from the first row of the group before it"
    "; a dataset whose resample_unit is not sample is resampled by whole clusters of that unit; "
    "a sample without an answer is scored by the missing rule of its metric "
    "card (wrong, the worst answer, lowest score, or excluded); "
    "a row that answers less than 95% of a dataset, "
    "or whose training data include a test dataset of the board (test_overlap), "
    "or that was chosen on a scored split, or whose training data share samples with the test by a "
    "reviewed overlap report (the reasons are in not_ranked), is shown but not ranked"
)
"""Appended to every method text of `board.json`."""
SHARED_NOTE = "; samples that two averaged datasets share are drawn once"
"""Added to the method of a board on which it happens."""
PROPORTION_NOTE = (
    "; ci is not from the bootstrap: every sample is right or wrong, so it is the exact binomial "
    "interval (Clopper-Pearson), with the effective sample size of Korn and Graubard for clusters"
)
"""Added to the method of a board with these intervals (#923)."""
COVERAGE = 0.95
"""Share of the samples of each averaged dataset a row must answer to be ranked (decision 64)."""


@dataclass(frozen=True)
class PublishedModel:
    """What the build needs to know about a published model version."""

    card: ModelCard
    files: dict[str, str]
    """SHA-256 of every file of the version, as the host publishes them."""
    revision: str | None = None
    seeds: list[int] | None = None
    """The seeds that TysirAI trained the version with; None when no training record says so."""
    input: dict[str, Any] | None = None
    """What the encoder sees of an image (`_input_of`)."""
    outside: bool = False
    """A model of another library, whose card says only what its repository says."""


def _outside_model(name: str) -> PublishedModel:
    """A model of another library at its commit, from its repository."""
    from tysirai.api import find_outside

    found = find_outside(name)
    if found is None:
        raise BoardError([f"{name}: not a model of another library"])
    unknown = "unknown"
    card = ModelCard.model_construct(  # not validated: its version is a commit
        name=found.about.repo,
        version=found.about.commit,
        task=unknown,
        licenses=Licenses(
            code=unknown, weights=found.about.license or unknown, training_data=unknown
        ),
    )
    return PublishedModel(card, found.all_files, found.about.commit, outside=True)


def published_model(name: str) -> PublishedModel:
    """The card and the files of a published model version, or of a model of another library at
    a commit (fetched from its host)."""
    from tysirai.api import fetch

    if COMMIT.fullmatch(name.rpartition("@")[2]):
        return _outside_model(name)
    folder, resolved = fetch(name)
    if resolved is None:
        raise BoardError([f"{name}: not a published model"])
    card = ModelCard.load(folder)
    build = build_folder(folder, card)  # the default build, which the board ranks
    if card.taxonomy is None:  # a model-card/2 card: the record is derived from its graph
        card = card.model_copy(update={"taxonomy": _derived_record(build)})
    seeds = _seeds(name, card)
    if seeds is None and _copies_outside(build):
        raise BoardError(
            [
                f"{name}: a copy of a model of another library, which TysirAI did not train: name "
                "the original in `outside`"
            ]
        )
    return PublishedModel(card, dict(resolved.files), resolved.revision, seeds, _input_of(build))


def _copies_outside(folder: Path) -> bool:
    """Whether the graph is a classifier of another library (the full form of
    `GraphModel.save_pretrained`)."""
    try:
        nodes = load_document(folder / CONFIG_NAME).nodes.values()
    except SchemaError:
        return False
    return any(n.type.startswith("cls.LibraryClassifier@") for n in nodes)


_INPUTS = {
    "retina.FLAIRPreprocess@1": ("size", "full frame"),
    "histo.Preprocess@2": ("crop", "center crop"),
}
"""Preprocessing node to its argument with the pixels of a side, and the part of the image."""


def _input_of(folder: Path) -> dict[str, Any] | None:
    """The input of the encoder, from the graph (#789): `{"pixels": 512, "view": "full frame"}`.
    None when the graph does not have exactly one node of `_INPUTS`."""
    try:
        nodes = load_document(folder / CONFIG_NAME).nodes.values()
    except SchemaError:
        return None
    found = [n for n in nodes if n.type in _INPUTS]
    if len(found) != 1:
        return None
    argument, view = _INPUTS[found[0].type]
    return {"pixels": found[0].args[argument], "view": view}


def _seeds(name: str, card: ModelCard) -> list[int] | None:
    """The seed in the training record beside a model that TysirAI trained (`training.json`), if
    the record is of this version."""
    from tysirai.api import resolve_ref
    from tysirai.hosts.base import NoteReader
    from tysirai.hosts.exporters.huggingface import TRAINING_NAME
    from tysirai.hosts.names import parse_ref

    ref = parse_ref(name)
    store, _ = resolve_ref(ref)
    data = store.read_note(ref.repo, TRAINING_NAME) if isinstance(store, NoteReader) else None
    if data is None:
        return None
    record = json.loads(data)
    if (record.get("model"), record.get("version")) != (card.name, card.version):
        return None
    return [int(record["recipe"]["seed"])]


def _derived_record(folder: Path) -> TaxonomyRecord | None:
    """The taxonomy record of a published graph; None if the graph names code that building
    it would run (the trust rule of loading), or cannot be built."""
    try:
        document = load_document(folder / CONFIG_NAME)
        if untrusted_types(document):
            return None
        return taxonomy_record(Graph.build(document))
    except (SchemaError, GraphError, TaxonomyError):
        return None


@dataclass
class BoardReport:
    """What `build_board` wrote."""

    out: Path
    rows: list[dict[str, Any]]
    skipped: list[str] = field(default_factory=list)
    """Run folders that could not be read or do not match their record."""


@dataclass(frozen=True)
class _Part:
    """One protocol of a board: its entry, the protocol, its hash, and its averaged datasets
    (those of the averaged groups of the protocol)."""

    entry: BoardProtocol
    protocol: Protocol
    sha: str
    own_averaged: list[str]
    names: dict[str, str] = field(default_factory=dict)
    """Name of each dataset on the board to its name in the runs (`_board_names`)."""
    accepted: frozenset[str] = frozenset()
    """The hashes that a run of the protocol can record: `sha`, and those under the old names of
    its datasets."""

    @property
    def ref(self) -> str:
        return self.entry.ref


_ARXIV = re.compile(r"arXiv:\s*(\d{4}\.\d{4,5})(v\d+)?", re.IGNORECASE)
_YEAR = re.compile(r"(?<![\d.])(19\d\d|20\d\d)(?![\d.])")


def paper_links(paper: str) -> dict[str, Any]:
    """arXiv id and year read from the free-text paper reference of a card.

    The year is the first four-digit year outside an arXiv id; `None` when absent.
    """
    match = _ARXIV.search(paper)
    rest = _ARXIV.sub(" ", paper)
    year = _YEAR.search(rest)
    return {
        "arxiv": match.group(1) if match else None,
        "year": int(year.group(1)) if year else None,
    }


def dataset_card(ref: str) -> DatasetCard:
    """The card of a pinned dataset (`org/name@v1`) from the catalogs."""
    from tysirai.catalog.tiers import find_card

    return find_card(ref).card


def _datasets(
    protocol: Protocol,
    averaged: list[str],
    cards: Callable[[str], DatasetCard],
    extra: dict[str, Any] | None = None,
    clusters: dict[str, Cluster | ClusterList] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """The datasets of the protocol, in table order, with the details of their cards; the
    cluster of each dataset whose card names one goes into `clusters`."""
    entries: list[dict[str, Any]] = []
    problems: list[str] = []
    for d in protocol.datasets:
        try:
            card = cards(d.dataset)
        except Exception as exc:  # a catalog error names the dataset; the build reports all
            problems.append(f"{d.name}: {exc}")
            continue
        sizes = [card.splits[s].size for s in d.splits if s in card.splits]
        cluster = card.cluster
        if cluster is not None and clusters is not None:
            clusters[d.name] = cluster
        entries.append(
            {
                "name": d.name,
                "card": d.dataset,
                "split": d.split,
                "group": d.group,
                "averaged": d.name in averaged,
                "title": card.title,
                "samples": sum(sizes) if len(sizes) == len(d.splits) else None,
                "paper": card.lineage.paper,
                **paper_links(card.lineage.paper),
                "source": card.lineage.source,
                "license": card.license.name,
                "redistribution": card.license.redistribution,
                "commercial": card.license.commercial,
                # only averaged datasets are resampled
                "resample_unit": (cluster.unit if cluster else "sample")
                if d.name in averaged
                else None,
                **(extra or {}),
            }
        )
    return entries, problems


def _framework(run: Run) -> Version:
    try:
        return Version(str(run.record["identity"].get("tysirai", "0")))
    except InvalidVersion:
        return Version("0")


class _Section(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)


class _ModelSection(_Section):
    name: str | None = None
    provenance: dict[str, Any] | None = None
    overrides: dict[str, Any] | None = None


class _Identity(_Section):
    tysirai: str | None = None
    limit: int | None = None
    protocol: dict[str, Any] | None = None
    model: dict[str, Any] | None = None
    data: list[dict[str, Any]] | None = None


class _Complexity(_Section):
    parameters: int | None = None
    weights_bytes: int | None = None
    flops: int | float | None = None
    flops_counter: str | None = None


class _RunPart(_Section):
    code: dict[str, Any] | None = None
    settings: dict[str, Any] | None = None
    environment: dict[str, Any] | None = None


class _Record(_RunPart):
    """The fields of a run record that the board build reads, with their types; `check_run`
    has already checked `identity` and `files` as mappings."""

    identity: _Identity
    model: _ModelSection | None = None
    protocol: str | None = None
    files: dict[str, str]
    finished: str | None = None
    oracles: list[str] | None = None
    complexity: _Complexity | None = None
    leak_check: dict[str, dict[str, Any]] | None = None
    metric_cards: dict[str, str] | None = None
    shards: list[_RunPart] | None = None
    attempts: list[_RunPart] | None = None


def _check_record(record: dict[str, Any], models: Sequence[dict[str, Any]] = ()) -> None:
    """Raise `ValueError` naming the first field of `record`, or of the model sections of the
    models that reused the run, that the build cannot read."""
    checks: list[tuple[type[_Section], dict[str, Any], str]] = [
        (_Record, record, "run.json"),
        *((_ModelSection, m, "the model section of a reuse") for m in models),
    ]
    for schema, value, where in checks:
        try:
            schema.model_validate(value)
        except ValidationError as exc:
            error = exc.errors()[0]
            field = ".".join(str(x) for x in error["loc"])
            raise ValueError(f"the field {field} of {where}: {error['msg']}") from None


def _collect(stores: Sequence[RunStore]) -> tuple[list[Run], list[str]]:
    """Every readable run of the stores, and the folders that are not.

    A run id found in several stores is kept once per store: two evaluations of the same
    identity have the same id but may differ (finish time, predictions on other hardware), so
    `_choose` compares every copy. A run reused under another model (`Run.models`) is one
    candidate per model, each with that model as its `model` section.
    """
    runs: list[Run] = []
    skipped: list[str] = []
    for store in stores:
        for rid in store.ids():
            try:
                run = store.get(rid)
                if run is not None:
                    _check_record(run.record, run.models[1:])
            except (RunError, OSError, ValueError) as exc:
                skipped.append(f"{rid}: {exc}")
                continue
            if run is not None:  # one candidate per model that made or reused the run
                runs.extend(
                    run if i == 0 else replace(run, record={**run.record, "model": model})
                    for i, model in enumerate(run.models)
                )
    return runs, skipped


def _order(run: Run) -> tuple[Version, str, str, str]:
    """Newest framework version, then last finished; the id and files break ties, so the
    choice does not depend on the order of the stores."""
    files = canonical_hash(run.record.get("files") or {})
    return (_framework(run), str(run.record.get("finished", "")), run.id, files)


def _choose(
    name: str,
    model: PublishedModel,
    runs: list[Run],
    ref: str,
    protocol_shas: Collection[str],
    variant: str | None = None,
) -> tuple[Run | None, str | None]:
    """The run of one model on the protocol `ref`, or why there is none."""
    of_model = [r for r in runs if (r.record.get("model") or {}).get("name") == name]
    if not of_model:
        return None, f"{name}: no run"
    of_protocol = [r for r in of_model if r.record.get("protocol") == ref]
    if not of_protocol:
        others = sorted({str(r.record.get("protocol")) for r in of_model})
        return None, f"{name}: no run of {ref} (runs of {others})"
    usable, why = [], []
    for r in of_protocol:
        identity = r.record["identity"]
        provenance = (r.record.get("model") or {}).get("provenance") or {}
        overrides = (r.record.get("model") or {}).get("overrides")
        if r.record.get("oracles"):
            why.append(f"{r.id} gave {name} the ground truth {r.record['oracles']} (an oracle)")
        elif r.record.get("scored_from_file"):  # #705: shown apart until a model reproduces it
            why.append(f"{r.id} was scored from a prediction file; no model ran")
        elif r.record.get("combined"):  # #961
            why.append(f"{r.id} combines the predictions of several runs; no model ran")
        elif r.record.get("folds"):
            why.append(f"{r.id} joins the folds of several models; a board names each model")
        elif identity.get("limit"):
            why.append(f"{r.id} is limited to {identity['limit']} samples")
        elif any(c.get("commit") and c.get("dirty") is not False for c in run_codes(r.record)):
            # code that no commit holds, or a checkout whose state git could not tell (#469),
            # in the run or in any of its shards
            why.append(f"{r.id} was made by a checkout with changed source files")
        elif any(
            code_key(s) != code_key(r.record["shards"][0]) for s in r.record.get("shards") or []
        ):
            why.append(f"{r.id} has shards made by different versions of the code")
        elif overrides:
            why.append(f"{r.id} changed node arguments of {name}: {sorted(overrides)}")
        elif (
            made := (identity.get("model") or {}).get("backend", "torch")
        ) != model.card.backend():
            why.append(
                f"{r.id} ran the build {made!r} of {name}; the board ranks its default, "
                f"{model.card.backend()!r}"
            )
        elif (identity.get("protocol") or {}).get("sha256") not in protocol_shas:
            why.append(f"{r.id} was made with another content of {ref}")
        elif provenance.get("files") != model.files:
            why.append(f"{r.id} was made with other files than the published {name}")
        elif provenance.get("weights") not in (None, (identity.get("model") or {}).get("weights")):
            # runs made before #470 record no such hash: they keep the check of the files
            why.append(f"{r.id} ran weights changed after the published {name} was loaded")
        elif variant is not None and any(
            d.get("variant") != variant for d in identity.get("data") or [{}]
        ):
            why.append(f"{r.id} did not read every dataset from the variant {variant}")
        else:
            usable.append(r)
    if not usable:
        return None, f"{name}: no usable run of {ref}: " + "; ".join(why)
    return max(usable, key=_order), None


def _mean(values: dict[str, Any], names: list[str], weights: dict[str, float], metric: str) -> Any:
    """The weighted mean of `metric` over the datasets `names`; None if one has no value."""
    if any(values[d].get(metric) is None for d in names):
        return None
    total = sum(weights[d] for d in names)
    return sum(values[d][metric] * weights[d] for d in names) / total


def _row(
    name: str,
    models: dict[str, tuple[str, PublishedModel]],
    runs: dict[str, Run],
    parts: list[_Part],
    spec: BoardSpec,
    averaged: list[str],
    weights: dict[str, float],
) -> dict[str, Any]:
    datasets: dict[str, Any] = {}
    for part in parts:
        run = runs[part.ref]
        scores = run.metrics["datasets"]
        missing = sorted(d.name for d in part.protocol.datasets if d.name not in scores)
        if missing:
            raise BoardError([f"{name}: run {run.id} has no scores for {missing}"])
        datasets |= {
            d.name: _with_curve(run, part.protocol, d.name, scores[d.name])
            for d in part.protocol.datasets
        }
    ranked = [p for p in parts if p.entry.average]
    metrics = [
        m for m in ranked[0].protocol.metrics if all(m in p.protocol.metrics for p in ranked)
    ]
    average = {m: _mean(datasets, averaged, weights, m) for m in metrics}
    if average.get(spec.primary.metric) is None:
        raise BoardError([f"{name}: no {spec.primary.metric} on every averaged dataset"])
    single = spec.protocols is None
    first = runs[parts[0].ref]
    if single:
        groups = first.metrics["averages"]
    else:  # each protocol: the mean of its own averaged datasets, for each of its metrics
        groups = {
            p.protocol.name: {
                m: _mean(datasets, p.own_averaged, dict.fromkeys(p.own_averaged, 1.0), m)
                for m in p.protocol.metrics
            }
            for p in parts
            if p.own_averaged  # a protocol without averaged group has no summary
        }
    names = {ref: n for ref, (n, _) in models.items()}
    model = models[parts[0].ref][1]
    several = len(set(names.values())) > 1
    card = model.card
    if several:  # each model with the protocol it is scored on: the folds of the others differ
        training = _merged_training(
            [_training(models[p.ref][1].card, [p], [runs[p.ref]]) for p in parts]
        )
    else:
        training = _training(card, parts, list(runs.values()))
    complexity = first.record.get("complexity") or {}
    seeds = [m.seeds for _, m in models.values()]
    # a VLM scored without generation: what its counted answers hold, None when not recorded (#953)
    mass = {
        d.name: (runs[p.ref].metrics.get("answer_mass") or {}).get(d.name)
        for p in parts
        if p.protocol.family in ("multilabel", "multiclass")
        and models[p.ref][1].card.model_type == "vlm"
        for d in p.protocol.datasets
    }
    org_name, version = name.rsplit("@", 1)
    return {
        "model": org_name,
        "version": version,
        **({"models": names} if several else {}),
        "run": first.id if single else {p.ref: runs[p.ref].id for p in parts},
        "tysirai": first.record["identity"].get("tysirai"),
        "made_with": _made_with(list(runs.values())),
        "revision": model.revision,
        "primary": average[spec.primary.metric],
        "average": average,
        "groups": groups,
        "datasets": datasets,
        **({"answer_mass": mass} if mass else {}),
        # 0 is "not counted" (torch cannot see inside an ONNX or OpenCV network): unknown, not 0
        "complexity": {
            k: complexity.get(k) or None
            for k in ("parameters", "weights_bytes", "flops", "flops_counter")
        },
        **(
            {"outside": True, "source": first.record["model"].get("source")}
            if model.outside
            else {}
        ),
        "task": parts[0].protocol.task if model.outside else card.task,
        "type": card.model_type,
        "families": {
            role: sorted({e.family for e in entries})
            for role, entries in (card.taxonomy.roles if card.taxonomy else {}).items()
        },
        "paper": card.lineage.paper,
        **paper_links(card.lineage.paper),
        "code": card.lineage.original_code,
        "licenses": card.licenses.model_dump(mode="json"),
        **training,
        "regime": next((k for k, names_ in (spec.regimes or {}).items() if name in names_), None),
        # None: not trained by TysirAI, or without a record
        "seeds": None if None in seeds else sorted({s for own in seeds for s in own or []}),
        **({"input": model.input} if model.input else {}),
    }


def _with_curve(
    run: Run, protocol: Protocol, dataset: str, scores: dict[str, Any]
) -> dict[str, Any]:
    """The `scores` of a single-label dataset with `error_at_coverage`, computed from the
    predictions for a run whose protocol has no metric that saves it (#965). It counts the
    samples that the scores count: not those that the prefix dropped."""
    if protocol.multiclass is None or "error_at_coverage" in scores:
        return scores
    records = [
        r for r in run.predictions(dataset) if not protocol.prefix_found or r.get("found", True)
    ]
    found = score_multiclass(
        [r["prediction"] for r in records],
        [int(r["label"]) for r in records],
        k=len(protocol.multiclass.classes),
        metrics=["aurc"],
        primary="aurc",
        resamples=0,
    )
    return {**scores, "error_at_coverage": found.curve} if found.curve else scores


def _made_with(runs: Sequence[Run]) -> dict[str, list[str | None]]:
    """What the runs of a row were made with, for what changes predictions and is not in the
    run id (#787), and the commit: every value of each field, `None` when a run does not
    record it (an installed package has no commit; older runs have no precision)."""

    def values(part: dict[str, Any]) -> dict[str, Any]:
        settings, environment = part.get("settings") or {}, part.get("environment") or {}
        device, dtypes = settings.get("device"), settings.get("dtype")
        cast = settings.get("autocast")
        return {
            "device": str(device).partition(":")[0] if device else None,
            "torch": (environment.get("libraries") or {}).get("torch"),
            "precision": "+".join(dtypes) + (f", autocast {cast}" if cast else "")
            if dtypes
            else None,
            "commit": (part.get("code") or {}).get("commit"),
        }

    parts = [values(p) for run in runs for p in run_parts(run.record)]
    return {
        "tysirai": _distinct(r.record["identity"].get("tysirai") for r in runs),
        **{key: _distinct(p[key] for p in parts) for key in parts[0]},
    }


def _distinct(values: Iterable[str | None]) -> list[str | None]:
    """The different values, sorted, `None` last."""
    return sorted(set(values), key=lambda v: (v is None, v or ""))


def _mixed(rows: Sequence[dict[str, Any]]) -> dict[str, list[str | None]]:
    """The versions, devices and precisions that are not the same in all the rows; the commits
    stay in the rows."""
    found = {
        key: _distinct(v for r in rows for v in r["made_with"][key])
        for key in ("tysirai", "torch", "device", "precision")
    }
    return {key: values for key, values in found.items() if len(values) > 1}


def _training(card: ModelCard, parts: list[_Part], runs: Sequence[Run] = ()) -> dict[str, Any]:
    """The training datasets of the card (None: undisclosed) and `test_overlap`: true when one
    of them is a test dataset of the board (any version, under any of its names) without a
    benchmark part on the same samples, or shares its source (`derived_from` of
    `tysirai.catalog.names`); false only when every training dataset is such a part, which the
    evaluator keeps apart by sample ids; None (unknown) otherwise, for example another training
    dataset, which may hold the test images, or a run whose `leak_check` is unknown (#472)."""
    data = card.lineage.training_data
    if data == "undisclosed":
        return {"training": None, "test_overlap": None}
    tested = {d.dataset for p in parts for d in p.protocol.datasets}
    names = load_names()

    def kept_apart(item: Any, ref: str) -> bool:
        if item.benchmark is None or item.part is None:
            return False
        if "@" in item.dataset and not names.same_version(item.dataset, ref):  # other samples
            return False
        try:
            return names.same_version(find_benchmark(item.benchmark, item.dataset).dataset, ref)
        except BenchmarkError:  # not in this catalog: warn rather than fail the build
            return False

    overlap = any(
        names.related(t.dataset, ref) or (names.same(t.dataset, ref) and not kept_apart(t, ref))
        for t in data
        for ref in tested
    )
    unknown = any(not any(names.same(t.dataset, ref) for ref in tested) for t in data) or any(
        check.get("status") in ("unknown", "selected")
        for run in runs
        for check in (run.record.get("leak_check") or {}).values()
    )
    return {
        "training": [t.dataset for t in data],
        "test_overlap": True if overlap else None if unknown else False,
    }


def _not_ranked(
    row: dict[str, Any], runs: dict[str, Run], where: dict[str, _Part], scores_all: bool
) -> list[str]:
    """Why the row is shown without a rank (decisions 64, 91 and 168). An overlap that is not
    known gives no reason. `scores_all`: the metric scores every sample, answered or not."""
    checks = []
    for name in row["coverage"]:  # the averaged datasets
        run = runs[where[name].ref]
        own = run.names[name] if isinstance(run, _Renamed) else name
        checks.append((run.record.get("leak_check") or {}).get(own) or {})
    found = {
        "test_overlap": row["test_overlap"] is True,
        "coverage": not scores_all
        and any(answered < COVERAGE * total for answered, total in row["coverage"].values()),
        "selected_on_test": any(c.get("status") == "selected" for c in checks),
        "shared_samples": any((c.get("overlap") or {}).get("samples") for c in checks),
    }
    return [why for why, holds in found.items() if holds]


def _merged_training(found: list[dict[str, Any]]) -> dict[str, Any]:
    """`_training` of a row of several models, from that of each on its own protocol."""
    lists, overlaps = [f["training"] for f in found], [f["test_overlap"] for f in found]
    return {
        "training": None if None in lists else sorted({n for own in lists for n in own}),
        "test_overlap": True if True in overlaps else None if None in overlaps else False,
    }


def _errors(protocol: Protocol, records: list[dict[str, Any]]) -> list[float]:
    """The absolute error of each sample, as the protocol scores it (clipped prediction); NaN
    for a sample without a prediction or where the prefix found no face."""
    import math

    out = []
    for r in records:
        prediction = r["prediction"]
        if r.get("found", True) is False or prediction is None or not math.isfinite(prediction):
            out.append(math.nan)
            continue
        if protocol.clip is not None:
            prediction = min(max(prediction, protocol.clip[0]), protocol.clip[1])
        out.append(abs(float(prediction) - float(r["label"])))
    return out


def _sample_errors(
    protocol: Protocol, dataset: str, records: list[dict[str, Any]], metric: str
) -> tuple[list[float], list[str] | None]:
    return _errors(protocol, records), None


def _sample_answers(
    protocol: Protocol, dataset: str, records: list[dict[str, Any]], metric: str
) -> tuple[list[float], list[str] | None]:
    assert protocol.vqa is not None
    kinds = None if protocol.vqa.kind is None else [r["kind"] for r in records]
    answers = [r["prediction"] for r in records]
    vqa = protocol.score_vqa(answers, [r["label"] for r in records], kinds)
    # rows are paired by these keys: the same id must be the same question (label and
    # kind), or two copies of a dataset could pair different questions
    keys = [json.dumps([r["sample_id"], r["label"], r.get("kind")]) for r in records]
    return vqa.samples[metric], keys


def _sample_texts(
    protocol: Protocol, dataset: str, records: list[dict[str, Any]], metric: str
) -> tuple[list[float], list[str] | None]:
    entry = next(d for d in protocol.datasets if d.name == dataset)
    scores = protocol.score(
        entry, [r["prediction"] for r in records], [r["label"] for r in records]
    )
    return [float(v) for v in getattr(scores, str(per_sample_of(metric)))], None


_PER_SAMPLE = {"number": _sample_errors, "vqa": _sample_answers, "text": _sample_texts}
"""Per family whose metrics are means of per-sample values (`per_sample` of the metric card):
the values of a dataset from its records, and the keys that pair the rows when the sample ids
do not."""


def _per_sample(
    name: str,
    runs: dict[str, Run],
    where: dict[str, _Part],
    averaged: list[str],
    weights: dict[str, float],
    metric: str,
    primary: float,
) -> tuple[list[list[str]], list[list[float]]]:
    """Sample ids and per-sample values of `metric` on each averaged dataset, in sample id
    order (so the rows are paired by sample, whatever the reading order of their runs), scored
    again from the predictions; their weighted mean of means must be the primary value."""
    import math

    ids: list[list[str]] = []
    values: list[list[float]] = []
    for dataset in averaged:
        part = where[dataset]
        run = runs[part.ref]
        records = sorted(run.predictions(dataset), key=lambda r: str(r["sample_id"]))
        ids.append([str(r["sample_id"]) for r in records])
        if len(set(ids[-1])) != len(ids[-1]):  # the pairing by sample id must be unambiguous
            raise BoardError([f"{name}: run {run.id} repeats sample ids in {dataset}"])
        card = pack_card(part.protocol.family, metric)
        found: list[float]
        if card is not None:  # a pack metric: the values of its scorer (decision 62, item 12)
            found, keys = pack_values(card, part.protocol, records), None
        else:
            found, keys = _PER_SAMPLE[part.protocol.family](part.protocol, dataset, records, metric)
        values.append(found)
        if keys is not None:
            ids[-1] = keys
    means = []
    for dataset, v in zip(averaged, values, strict=True):
        kept = [x for x in v if not math.isnan(x)]
        if not kept:
            raise BoardError([f"{name}: no {metric} value on {dataset}"])
        means.append(sum(kept) / len(kept) * weights[dataset])
    again = sum(means) / sum(weights[d] for d in averaged)
    if abs(again - primary) > 1e-9:
        raise BoardError([f"{name}: scores {again} from its predictions, not {primary}"])
    return ids, values


def _detection_curves(
    name: str, run: Run, protocol: Protocol, averaged: list[str], metric: str, primary: float
) -> tuple[list[list[str]], list[tuple[Any, ...]]]:
    """Sample ids and, on each averaged dataset, what `_resampled_ap` takes: the per-image AP
    counts (`image_curves`), or the matches of a COCO metric. The images are in sample id order,
    scored again from the predictions; the mean must be the primary value."""
    import numpy as np

    _, _, subset = metric.partition("@")
    ids: list[list[str]] = []
    curves: list[tuple[Any, ...]] = []
    values = []
    for dataset in averaged:
        given = list(run.predictions(dataset))
        records = sorted(given, key=lambda r: str(r["sample_id"]))
        ids.append([str(r["sample_id"]) for r in records])
        if len(set(ids[-1])) != len(ids[-1]):
            raise BoardError([f"{name}: run {run.id} repeats sample ids in {dataset}"])
        if metric in coco.METRICS:  # equal scores keep the order of the run, as in its scores
            place = {s: i for i, s in enumerate(ids[-1])}
            matches = coco.match([r["prediction"] for r in given], [r["label"] for r in given])
            matches = matches.moved(np.array([place[str(r["sample_id"])] for r in given], int))
            curves.append((matches.counts, matches, metric))
        else:
            preds = normalized([np.asarray(r["prediction"], dtype=float) for r in records])
            faces = [np.asarray(r["label"], dtype=float).reshape(-1, 4) for r in records]
            keep = [r["subsets"][subset] for r in records] if subset else None
            curves.append(image_curves(preds, faces, keep))
        values.append(float(_resampled_ap(curves[-1], np.ones((1, len(records))))[0]))
    again = sum(values) / len(values)
    if not abs(again - primary) <= 1e-9:
        raise BoardError(
            [f"{name}: run {run.id} scores {again} from its predictions, not {primary}"]
        )
    return ids, curves


def _multilabel_scores(
    name: str, run: Run, protocol: Protocol, averaged: list[str], metric: str, primary: float
) -> tuple[list[list[str]], list[tuple[Any, ...]]]:
    """Sample ids and `(scores, labels, answered, column, kind)` on each averaged dataset, in
    sample id order, scored again from the predictions; their mean must be the primary value.
    `answered` marks the samples with a prediction (the AUROC gives the others the worst scores,
    as the scorer does); `column` is the class of the metric (None: the mean), and `kind` its
    name without the class (`auroc`, `ece`, `brier`)."""
    import numpy as np

    assert protocol.multilabel is not None  # a multi-label metric validates only with it
    classes = protocol.multilabel.classes
    kind = metric.split("_")[0]
    names = [metric_name(c, kind) for c in classes]
    column = None if metric == f"{kind}_mean" else names.index(metric)
    ids: list[list[str]] = []
    parts: list[tuple[Any, ...]] = []
    for dataset in averaged:
        records = sorted(run.predictions(dataset), key=lambda r: str(r["sample_id"]))
        ids.append([str(r["sample_id"]) for r in records])
        if len(set(ids[-1])) != len(ids[-1]):
            raise BoardError([f"{name}: run {run.id} repeats sample ids in {dataset}"])
        k = len(classes)
        given = [r["prediction"] for r in records]
        scored = np.array(
            [
                p is not None and len(p) == k and np.isfinite(np.asarray(p, float)).all()
                for p in given
            ]
        )
        scores = np.array([p if ok else [0.0] * k for p, ok in zip(given, scored, strict=True)])
        labels = np.array(
            [[np.nan if v is None else v for v in r["label"]] for r in records], dtype=float
        )
        scores = fill_multilabel(scores, labels, scored)
        parts.append((scores, labels, scored.astype(float), column, kind))
    ones = [_resampled_multilabel(p, np.ones((1, len(p[0]))))[0] for p in parts]
    again = sum(float(v) for v in ones) / len(parts)
    if not abs(again - primary) <= 1e-9:
        raise BoardError(
            [f"{name}: run {run.id} scores {again} from its predictions, not {primary}"]
        )
    return ids, parts


def _resampled_multilabel(part: tuple[Any, ...], weights: Any) -> Any:
    """The multi-label metric on each resample of `weights`. The calibration metrics leave out a
    sample without a prediction, as the scorer does (`missing: excluded`)."""
    import numpy as np

    from tysirai.eval.metrics.calibration import binary_brier, binary_ece

    probs, labels, answered, column, kind = part
    if kind == "auroc":
        return _resampled_auroc(part[:4], weights)
    score: Callable[..., float] = binary_ece if kind == "ece" else binary_brier
    classes = range(probs.shape[1]) if column is None else [column]
    counted = np.where((labels == 0) | (labels == 1), answered[:, None], 0.0)
    out = []
    for w in np.asarray(weights, dtype=np.float64):
        # a label that is not scored has the weight 0, and no NaN may reach the sum
        found = np.array(
            [score(probs[:, k], np.nan_to_num(labels[:, k]), weights=w * counted[:, k])
             for k in classes]
        )  # fmt: skip
        out.append(np.nan if np.isnan(found).all() else float(np.nanmean(found)))
    return np.array(out)


def _resampled_auroc(part: tuple[Any, ...], weights: Any) -> Any:
    """`auroc_mean` (or the AUROC of one class) on each resample of `weights`; a sample
    without a prediction has the worst scores (`_multilabel_scores`), so every row is resampled
    on the same images."""
    import numpy as np

    scores, labels, _, column = part
    # shortcut: one roc_auc_score per class and resample (minutes for 1000 resamples of the NIH
    # test split); rank the scores once per class if boards get slow
    out = []
    for w in weights:
        aurocs = class_aurocs(scores, labels, w)
        chosen = aurocs if column is None else aurocs[column : column + 1]
        out.append(np.nan if np.isnan(chosen).all() else float(np.nanmean(chosen)))
    return np.array(out)


def _multiclass_scores(
    name: str, run: Run, protocol: Protocol, averaged: list[str], metric: str, primary: float
) -> tuple[list[list[str]], list[tuple[Any, ...]]]:
    """Sample ids and `(probs, labels, answered, metric, kept)` on each averaged dataset, in
    sample id order, scored again from the predictions; their mean must be the primary value.
    `answered` marks the samples with a prediction; the others are filled as the card of the
    metric says (`fill_missing` of the scorer). `kept` is 0 for a sample that the prefix of the
    protocol dropped: no metric counts it (`without_dropped`)."""
    import numpy as np

    assert protocol.multiclass is not None  # checked by the caller
    k = len(protocol.multiclass.classes)
    ids: list[list[str]] = []
    parts: list[tuple[Any, ...]] = []
    for dataset in averaged:
        records = sorted(run.predictions(dataset), key=lambda r: str(r["sample_id"]))
        ids.append([str(r["sample_id"]) for r in records])
        if len(set(ids[-1])) != len(ids[-1]):
            raise BoardError([f"{name}: run {run.id} repeats sample ids in {dataset}"])
        given = [r["prediction"] for r in records]
        scored = np.array(
            [
                p is not None and len(p) == k and np.isfinite(np.asarray(p, float)).all()
                for p in given
            ]
        )
        probs = np.array([p if ok else [0.0] * k for p, ok in zip(given, scored, strict=True)])
        lost = [_dropped(protocol, r) for r in records]
        # nothing scores a dropped sample, and its label may be empty: class 0 in its place
        labels = np.array(
            [0 if gone else int(r["label"]) for r, gone in zip(records, lost, strict=True)]
        )
        if labels.size and (labels.min() < 0 or labels.max() >= k):
            raise BoardError([f"{name}: run {run.id} has labels outside 0 to {k - 1} in {dataset}"])
        probs = fill_multiclass(probs, labels, scored, metric)
        kept = 1.0 - np.array(lost, dtype=float)
        parts.append((probs, labels, scored * kept, metric, kept))
    ones = [_resampled_multiclass(p, np.ones((1, len(p[0]))))[0] for p in parts]
    again = sum(float(v) for v in ones) / len(parts)
    if not abs(again - primary) <= 1e-9:
        raise BoardError(
            [f"{name}: run {run.id} scores {again} from its predictions, not {primary}"]
        )
    return ids, parts


def _dropped(protocol: Protocol, record: dict[str, Any]) -> bool:
    """The prefix of the protocol found nothing in the sample, which is then not scored."""
    return protocol.prefix_found and record.get("found", True) is False


def without_dropped(
    scored: list[tuple[list[list[str]], list[tuple[Any, ...]]]],
) -> list[tuple[list[list[str]], list[tuple[Any, ...]]]]:
    """The rows of `_multiclass_scores` (the same sample ids) without the samples that the prefix
    dropped in all of them, so that the bootstrap draws from the scored samples, as the scorer of
    the run does. A sample that only some rows dropped stays, with the weight 0 in those rows."""
    import numpy as np

    out: list[tuple[list[list[str]], list[tuple[Any, ...]]]] = [([], []) for _ in scored]
    for d in range(len(scored[0][0]) if scored else 0):
        keep = np.any([parts[d][4] > 0 for _, parts in scored], axis=0)
        for (ids, parts), (new_ids, new_parts) in zip(scored, out, strict=True):
            probs, labels, answered, metric, kept = parts[d]
            new_ids.append([i for i, k in zip(ids[d], keep, strict=True) if k])
            new_parts.append((probs[keep], labels[keep], answered[keep], metric, kept[keep]))
    return out


def _resampled_multiclass(part: tuple[Any, ...], weights: Any) -> Any:
    """The single-label metric (`tysirai.eval.metrics.multiclass`) on each resample of
    `weights`; a sample without a prediction is filled by `_multiclass_scores`. A class without
    a drawn sample has no recall, as a class that is not a label of the dataset."""
    import numpy as np

    from tysirai.eval.metrics.calibration import brier, ece

    probs, labels, _, metric, kept = part
    w = np.asarray(weights, dtype=np.float64) * kept
    if metric == "auroc":
        onehot = np.eye(probs.shape[1])[labels]
        out = []
        for row in w:
            aurocs = class_aurocs(probs, onehot, row)
            if probs.shape[1] == 2:  # the column of class 1, as the protocol
                out.append(aurocs[1])
            else:
                out.append(np.nan if np.isnan(aurocs).all() else float(np.nanmean(aurocs)))
        return np.array(out)
    if metric == "quadratic_kappa":
        predicted = probs.argmax(axis=1)
        return np.array([quadratic_kappa(labels, predicted, probs.shape[1], row) for row in w])
    if metric in ("ece", "brier"):
        score: Callable[..., float] = ece if metric == "ece" else brier
        return np.array([score(probs, labels, weights=row) for row in w])
    if SELECTIVE.fullmatch(metric):
        rows = np.arange(len(labels))
        drawn = (np.repeat(rows, row.astype(np.int64)) for row in w)
        return np.array([selective(metric, probs[i], labels[i]) for i in drawn])
    predicted = probs.argmax(axis=1)
    correct = (predicted == labels).astype(np.float64)

    def share(part: Any, total: Any) -> Any:  # NaN for a resample without such a sample
        return np.where(total > 0, part / np.where(total > 0, total, 1.0), np.nan)

    if metric == "accuracy":
        return share(w @ correct, w.sum(axis=1))
    if metric not in ("balanced_accuracy", "f1_macro"):
        raise BoardError([f"the metric {metric!r} is not computed again from the predictions"])
    found_of = []
    for c in np.union1d(predicted, labels):
        member = (labels == c).astype(np.float64)
        hit = w @ (correct * member)
        if metric == "f1_macro":  # a class that is neither a label nor an answer has no F1
            found_of.append(share(2 * hit, w @ member + w @ (predicted == c).astype(np.float64)))
        else:
            found_of.append(share(hit, w @ member))
    stacked = np.stack(found_of)
    found = np.isfinite(stacked).any(axis=0)
    values = np.full(len(w), np.nan)
    values[found] = np.nanmean(stacked[:, found], axis=0)
    return values


def _resampled_ap(part: tuple[Any, ...], weights: Any) -> Any:
    if len(part) == 3:  # a COCO metric (`_detection_curves`)
        return coco.resampled(part[1], part[2], weights)
    return resampled_ap(part[0], part[1], weights)


def _resampled(
    rows: list[list[tuple[Any, ...]]],
    resamples: int,
    seed: int,
    names: Sequence[str],
    score: Callable[[tuple[Any, ...], Any], Any],
    clusters: Sequence[Any] | None = None,
    weights_of: Sequence[float] | None = None,
) -> list[Any]:
    """The value of each row (the mean over the datasets of `score`, AP or AUROC, weighted by
    `weights_of` when given) on the same image resamples. The weights are drawn in batches
    (memory stays bounded at any number of resamples), in the same order for every seed, and
    every row gets the same batch. A dataset with cluster ids (`_cluster_ids`) draws whole
    clusters: each image gets the count of its cluster."""
    import numpy as np

    rng = np.random.default_rng(seed)
    out = [np.zeros(resamples) for _ in rows]
    share = [] if weights_of is None else [w / sum(weights_of) for w in weights_of]
    for d, name in enumerate(names):
        n = len(rows[0][d][0])
        own = None if clusters is None else clusters[d]
        index = own.ids if isinstance(own, Shared) else own
        drawn = n if index is None else int(np.max(index)) + 1
        for at, weights in _draw_batches(drawn, resamples, rng, own, seed):
            if index is not None:
                weights = weights[:, index]
            for value, row in zip(out, rows, strict=True):
                found = score(row[d], weights)
                if np.isnan(found).any():  # e.g. no face of the subset: AP is undefined
                    raise BoardError(
                        [
                            f"{name}: a resample of its images leaves the metric undefined "
                            "(no face of the scored subset, or no positive of a class), so the "
                            "image bootstrap is undefined (too few images)"
                        ]
                    )
                value[at] += found * share[d] if share else found / len(names)
    return out


_RESAMPLED = {
    "detection": (_detection_curves, _resampled_ap, DETECTION_METHOD),
    "multilabel": (_multilabel_scores, _resampled_multilabel, MULTILABEL_METHOD),
    "multiclass": (_multiclass_scores, _resampled_multiclass, MULTICLASS_METHOD),
}
"""Per family whose metrics are not means of per-sample values: what a row keeps of each
dataset, the metric on resamples of its samples, and the method written to `board.json`."""


def _resampling_method(family: str, metric: str) -> str:
    """What `board.json` says of the statistics of a board of `metric`."""
    if family == "multilabel" and not metric.startswith("auroc"):
        return MULTICLASS_METHOD
    return _RESAMPLED[family][2]


def _coverage(family: str, values: Any) -> list[int]:
    """`[answered, total]` of one row on one dataset: the samples with a value (a prediction
    for the resampled families; for a per-sample metric, a value of that metric) and all."""
    import numpy as np

    if family in ("multilabel", "multiclass"):
        scored = np.asarray(values[2])
        total = values[4].sum() if family == "multiclass" else scored.size  # not the dropped ones
        return [int(scored.sum()), int(total)]
    if family == "detection":
        n = len(values[0])
        return [n, n]
    answered = getattr(values, "answered", None)  # a pack metric scores missing answers
    if answered is not None:
        return [sum(answered), len(answered)]
    found = np.asarray(values, dtype=np.float64)
    return [int(np.isfinite(found).sum()), int(found.size)]


def _cluster_ids(
    chosen: list[tuple[str, Any, dict[str, Run]]],
    where: dict[str, _Part],
    averaged: list[str],
    clusters: dict[str, Cluster | ClusterList],
    scored: list[tuple[list[list[str]], list[Any]]],
    resampled_metric: bool,
) -> list[Any] | None:
    """What the bootstrap draws of each averaged dataset (`dataset_clusters`), in the order of the
    rows; None when every dataset draws single samples of its own."""
    from tysirai.eval.stats import dataset_clusters

    if not chosen:
        return None

    def ids(d: int) -> list[str]:
        if resampled_metric:
            return scored[0][0][d]
        # the rows are paired by keys (VQA); the clusters come from the sample ids
        run = chosen[0][2][where[averaged[d]].ref]
        return sorted(str(r["sample_id"]) for r in run.predictions(averaged[d]))

    entries = [
        next(e for e in where[name].protocol.datasets if e.name == name) for name in averaged
    ]
    try:
        return dataset_clusters(entries, [clusters.get(name) for name in averaged], ids)
    except ValueError as exc:
        raise BoardError([str(exc)]) from None


def right_answers(part: tuple[Any, ...]) -> Any:
    """Per sample of a single-label dataset (`_multiclass_scores`), 1 for a right answer and 0
    for a wrong one; NaN for a sample that the prefix dropped."""
    import numpy as np

    probs, labels, _, _, kept = part
    return np.where(kept > 0, (probs.argmax(axis=1) == labels).astype(float), np.nan)


def _right_or_wrong(samples: list[list[Any]], family: str, metric: str) -> list[Any] | None:
    """Per row, 1 or 0 for each sample of the averaged dataset, when the primary value is a share of
    right samples of one dataset; else None (several datasets, or another metric)."""
    import numpy as np

    if any(len(row) != 1 for row in samples) or card_for(family, metric).unit != "share":
        return None
    if family == "multiclass" and pack_card(family, metric) is None:
        if metric != "accuracy":
            return None
        return [right_answers(row[0]) for row in samples]
    if family in _RESAMPLED and pack_card(family, metric) is None:
        return None
    values = [np.asarray(row[0], dtype=np.float64) for row in samples]
    known = (v[~np.isnan(v)] for v in values)
    return values if all(np.isin(v, (0, 1)).all() for v in known) else None


def _statistic(protocol: Protocol, metric: str) -> str | None:
    """How a board of `metric` gets its statistics: a family of `_RESAMPLED` (from the first
    protocol: such a board has one), `per_sample` when the metric is a mean of per-sample
    values (each protocol then gives them by its own family), or `None`."""
    family = protocol.family
    card = pack_card(family, metric)
    if card is not None:  # before the family: `in_family` matches the cards of packs too
        return None if card.per_sample is None else "per_sample"
    if family in _RESAMPLED and in_family(family, metric):
        return family
    return None if per_sample_of(metric) is None else "per_sample"


def _different_data(chosen: list[tuple[str, Any, dict[str, Run]]], parts: list[Any]) -> list[str]:
    """For each protocol, the runs that read other data than the first run: the rows of a board
    are ranked against each other, so every run must read the same card, variant and files
    (#470); paired statistics also pair the samples by their place in the files read. A card that
    changed in its name or cluster only is the same card (`current_data`)."""
    problems = []
    known: dict[str, Any] = {}  # many rows record the same data, and a card is slow to read

    def current(data: Any) -> Any:
        key = canonical_hash(data)
        if key not in known:
            known[key] = current_data(data)
        return known[key]

    for part in parts:
        if not chosen:
            continue
        first_name, _, first = chosen[0]
        want = first[part.ref].record["identity"].get("data")
        problems += [
            f"{name}: run {runs[part.ref].id} records no data (identity.data) on {part.ref}"
            for name, _, runs in chosen
            if not runs[part.ref].record["identity"].get("data")
        ]
        for name, _, runs in chosen[1:]:
            data = runs[part.ref].record["identity"].get("data")
            if data == want or current(data) == current(want):
                continue
            what = _data_differences(current(data), current(want))
            problems.append(
                f"{name}: run {runs[part.ref].id} read other data than run {first[part.ref].id} of "
                f"{first_name} on {part.ref} (different {', '.join(what)})"
                + ("; set data_variant" if "variant" in what else "")
            )
    return problems


def _data_differences(a: Any, b: Any) -> list[str]:
    """The fields of `identity.data` that differ, `card` for the hash of the card."""
    if not a or not b or len(a) != len(b):
        return ["datasets"]
    fields = {k for x, y in zip(a, b, strict=True) for k in x | y if x.get(k) != y.get(k)}
    return sorted("card" if k == "card_sha256" else k for k in fields)


def _answer(value: Any) -> bool:
    """True for a usable prediction: not missing, and every number of it finite."""
    if value is None:
        return False
    if isinstance(value, bool | str | dict):
        return True
    if isinstance(value, int | float):
        return math.isfinite(value)
    return all(_answer(v) for v in value)


_UNANSWERED: dict[tuple[str, tuple[str, ...]], list[str]] = {}
"""`_unanswered` by run id and datasets: a run id fixes its predictions, and the check is asked
once per metric of the protocol."""


def _unanswered(run: Run, protocol: Protocol) -> list[str]:
    """The datasets of `protocol` on which `run` left a sample without a usable answer (no
    prediction, a value that is not finite, or a face that the prefix did not find)."""
    key = (run.id, tuple(entry.name for entry in protocol.datasets))
    if key not in _UNANSWERED:
        if len(_UNANSWERED) >= 4096:  # a long-lived process (the HTTP API) builds many boards
            _UNANSWERED.clear()
        _UNANSWERED[key] = [
            name
            for name in key[1]
            if not all(
                r.get("found", True) is not False and _answer(r.get("prediction"))
                for r in run.predictions(name)
            )
        ]
    return _UNANSWERED[key]


def _metric_cards(run: Run, protocol: Protocol) -> dict[str, str]:
    """The metric cards that scored `run`, as its record lists them. A run made before the
    record listed them was scored with version 1 of each card: the cards described the code as
    it was. A version that the installed card lists in `same_when_answered` counts as the
    installed one when the run answered every sample of the protocol, since both give the same
    value then (decision 62, item 13)."""
    cards = run.record.get("metric_cards") or {
        name: f"{card_for(protocol.family, name).name}@1" for name in protocol.metrics
    }
    out = dict(cards)
    complete: bool | None = None  # the predictions are read once, and only when needed
    for name, ref in cards.items():
        card = card_for(protocol.family, name)
        own, _, version = ref.rpartition("@")
        if own != card.name or not version.isdigit() or int(version) == card.version:
            continue
        if int(version) in card.same_when_answered:
            if complete is None:
                complete = not _unanswered(run, protocol)
            if complete:
                out[name] = f"{card.name}@{card.version}"
    return out


def _different_cards(chosen: list[tuple[str, Any, dict[str, Run]]], parts: list[Any]) -> list[str]:
    """For each protocol, the runs scored with other metric cards (name or version) than the
    first run: two versions of a card are two computations, and their numbers do not rank
    against each other."""
    problems = []
    for part in parts:
        if not chosen:
            continue
        first_name, _, first = chosen[0]
        want = _metric_cards(first[part.ref], part.protocol)
        for name, _, runs in chosen[1:]:
            own = _metric_cards(runs[part.ref], part.protocol)
            differ = sorted(f"{m} ({own.get(m)}, not {want.get(m)})" for m in want.keys() | own
                            if own.get(m) != want.get(m))  # fmt: skip
            if differ:
                problems.append(
                    f"{name}: run {runs[part.ref].id} was scored with other metric cards than "
                    f"run {first[part.ref].id} of {first_name} on {part.ref}: "
                    f"{', '.join(differ)}; evaluate again with one version of the cards"
                )
    return problems


def _old_cards(chosen: list[tuple[str, Any, dict[str, Run]]], parts: list[Any]) -> list[str]:
    """The runs scored with a card other than the installed one, for any metric of the board:
    the build scores the primary again with the installed card, and shows the stored values of
    the other metrics, so a run scored with another version (a run without `metric_cards` counts
    as version 1) would not match its own numbers or would show the old ones."""
    problems = []
    for part in parts:
        for metric in part.protocol.metrics:
            card = card_for(part.protocol.family, metric)
            want = f"{card.name}@{card.version}"
            for name, _, runs in chosen:
                own = _metric_cards(runs[part.ref], part.protocol).get(metric)
                if own != want:
                    why = ""
                    version = str(own).rpartition("@")[2]
                    if version.isdigit() and int(version) in card.same_when_answered:
                        missing = ", ".join(_unanswered(runs[part.ref], part.protocol))
                        why = f" (it left samples without an answer on {missing})"
                    problems.append(
                        f"{name}: run {runs[part.ref].id} was scored with {own}, not the "
                        f"installed {want}, on {part.ref}{why}; evaluate again (a new edition)"
                    )
    return problems


def hashed_id(dataset: str, sample_id: str) -> str:
    """The published id of a sample under `sample_ids: sha256`: the SHA-256 (hex) of
    `<card name>/<sample id>`, the card name without its organization and version."""
    card = dataset.rsplit("/", 1)[-1].split("@", 1)[0]
    return hashlib.sha256(f"{card}/{sample_id}".encode()).hexdigest()


HARDEST = 50
"""Samples listed per dataset in `samples.json` (`_sample_views`)."""
_VIEW_TYPES = {
    "vqa": [["empty", "No answer"], ["closed", "Closed, wrong"], ["open", "Open, wrong"]],
    "multiclass": [["no_answer", "No answer"], ["wrong", "Wrong class"]],
}
_VIEW_TITLES = {"right": "Answered right by", "answer": "Most common answer", "one": "Answer"}


def _answers(
    protocol: Protocol, records: list[dict[str, Any]]
) -> list[tuple[bool, str, str, bool]]:
    """Per record of a VQA or single-label dataset: right, the answer shown, the type of a wrong
    answer (`_VIEW_TYPES`), and whether the answers shown can be listed without telling the
    label (an open question; for single-label, decided per sample by `_sample_views`)."""
    import math

    if protocol.family == "vqa":
        from tysirai.eval.metrics.vqa import CLOSED, normalize_answer, score_answers

        assert protocol.vqa is not None
        answers = ["" if r["prediction"] is None else str(r["prediction"]) for r in records]
        labels = [str(r["label"]) for r in records]
        if protocol.vqa.kind is None:  # as the scorer: closed when the label is yes or no
            kinds = [CLOSED if normalize_answer(y) in ("yes", "no") else "open" for y in labels]
        else:
            kinds = [protocol.vqa.values[r["kind"]] for r in records]
        right = score_answers(answers, labels, metrics=["exact_match"], kinds=kinds)
        out = []
        for a, ok, kind in zip(answers, right.samples["exact_match"], kinds, strict=True):
            kept = ok == 1.0
            out.append((kept, a, "empty" if not a.strip() else kind, kind != CLOSED))
        return out
    assert protocol.multiclass is not None
    classes = protocol.multiclass.classes
    out = []
    for r in records:
        p = r["prediction"]
        if p is None or len(p) != len(classes) or not all(math.isfinite(float(x)) for x in p):
            out.append((False, "", "no_answer", True))
            continue
        c = max(range(len(classes)), key=lambda i: float(p[i]))
        ok = c == int(r["label"])
        out.append((ok, classes[c], "wrong", True))
    return out


def _sample_views(
    parts: list[_Part], models: list[tuple[str, dict[str, Run]]], hashed: bool
) -> dict[str, Any] | None:
    """The per-sample views of a VQA or single-label board (`samples.json`, #423), from the
    records of the ranked models (`models`, in rank order): per dataset how many models answer
    each sample right, and up to `HARDEST` samples that no model answers right, with the answer
    of each model; per model the wrong answers by type, and for single-label the confusion of
    each dataset. No label and no image: a sample is listed only when its answers cannot tell
    the label (an open question; a single-label sample whose wrong answers leave more than one
    class), since every answer listed is wrong."""
    family = parts[0].protocol.family
    if family not in _VIEW_TYPES or not models:
        return None
    from collections import Counter

    keys = [k for k, _ in models]
    errors: dict[str, Counter[str]] = {k: Counter() for k in keys}
    out: dict[str, Any] = {
        "models": keys,
        "types": _VIEW_TYPES[family],
        "titles": _VIEW_TITLES,
        "datasets": {},
    }
    for part in parts:
        protocol = part.protocol
        classes = protocol.multiclass.classes if protocol.multiclass is not None else None
        if classes is not None:
            out["classes"] = classes
        for entry in protocol.datasets:
            per: dict[str, dict[str, tuple[bool, str, str, bool]]] = {}
            confusion: dict[str, list[list[int]]] = {}
            for key, runs in models:
                given = runs[part.ref].predictions(entry.name)
                records = [r for r in given if not _dropped(protocol, r)]
                found = _answers(protocol, records)
                per[key] = {str(r["sample_id"]): a for r, a in zip(records, found, strict=True)}
                if classes is not None:
                    matrix = [[0] * (len(classes) + 1) for _ in classes]  # last: no answer
                    for r, (_, shown, _, _) in zip(records, found, strict=True):
                        col = classes.index(shown) if shown else len(classes)
                        matrix[int(r["label"])][col] += 1
                    confusion[key] = matrix
                for ok, _, kind, _ in found:
                    if not ok:
                        errors[key][kind] += 1
            ids = sorted(set().union(*(set(a) for a in per.values())))
            counts = Counter(sum(per[k][i][0] for k in keys if i in per[k]) for i in ids)
            hardest: list[dict[str, Any]] = []
            for i in ids:
                answers = [per[k][i] for k in keys if i in per[k]]
                if len(answers) != len(keys) or any(a[0] for a in answers):
                    continue
                if not all(a[3] for a in answers):  # a closed question
                    continue
                if classes is not None and len({a[1] for a in answers if a[1]}) >= len(classes) - 1:
                    continue  # the wrong classes shown would leave only the label
                hardest.append(
                    {
                        "sample_id": hashed_id(entry.dataset, i) if hashed else i,
                        "right": 0,
                        "predictions": {k: per[k][i][1] for k in keys},
                    }
                )
            hardest.sort(key=lambda h: str(h["sample_id"]))
            view: dict[str, Any] = {
                "n": len(ids),
                "right": [counts.get(k, 0) for k in range(len(keys) + 1)],
                "hardest": hardest[:HARDEST],
            }
            if classes is not None:
                view["confusion"] = confusion
            out["datasets"][entry.name] = view
    out["errors"] = {k: {t: errors[k].get(t, 0) for t, _ in _VIEW_TYPES[family]} for k in keys}
    return out


def _prediction_folder(name: str) -> str:
    """`org/name/v1` for `org/name@v1`: distinct for every pinned model."""
    repo, version = name.rsplit("@", 1)
    return f"{repo}/{version}"


@dataclass
class _Renamed(Run):
    """A run whose datasets have other names on the board than in its protocol."""

    names: dict[str, str] = field(default_factory=dict)
    """Name on the board to the name in the run."""

    def predictions(self, name: str) -> list[dict[str, Any]]:
        return super().predictions(self.names[name])


def _renamed(run: Run, names: dict[str, str]) -> Run:
    if list(names) == list(names.values()):
        return run
    own = {f.name: getattr(run, f.name) for f in fields(Run)}
    scores = run.metrics["datasets"]
    shown = {board: scores[name] for board, name in names.items() if name in scores}
    return _Renamed(**{**own, "metrics": {**run.metrics, "datasets": shown}}, names=names)


def _different_graphs(of_row: dict[str, str], published: dict[str, PublishedModel]) -> list[str]:
    """The models of one row that are not the same graph as the first: they may differ in their
    weights only, else the row would not be one method."""
    first, *others = dict.fromkeys(of_row.values())

    def graph(name: str) -> str | None:
        model = published[name]
        return model.files.get(build_prefix(model.card) + CONFIG_NAME)

    want = graph(first)
    return [
        f"{name}: another {CONFIG_NAME} than {first}, the first model of its row"
        for name in others
        if want is None or graph(name) != want
    ]


def _board_names(protocols: list[Protocol]) -> list[dict[str, str]]:
    """Per protocol, the name of each dataset on the board to its name in the protocol. A name
    that several protocols use (the folds of one dataset) gets its split: `Figshare-fold2`."""
    used = [d.name.casefold() for p in protocols for d in p.datasets]
    return [
        {
            (d.name if used.count(d.name.casefold()) == 1 else f"{d.name}-{d.split}"): d.name
            for d in p.datasets
        }
        for p in protocols
    ]


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in records)
    path.write_text(text, encoding="utf-8", newline="\n")


def _is_board(folder: Path) -> bool:
    try:
        data = json.loads((folder / "board.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("schema") in BUILT_SCHEMAS


def build_board(
    spec: BoardSpec,
    stores: Sequence[RunStore],
    out: str | Path,
    *,
    models: Callable[[str], PublishedModel] | None = None,
    protocol: Protocol | None = None,
    cards: Callable[[str], DatasetCard] | None = None,
    protocols: dict[str, Protocol] | None = None,
) -> BoardReport:
    """Build the board of `spec` from the runs of `stores` into the folder `out`.

    `out` must not exist, or hold an earlier build: it is then replaced under a lock, and the
    earlier build is kept until the new one is in place. `models` gives the
    card and files of a published model version (the hosts by default). `protocol` replaces
    the loading of `spec.protocol` (its name and version must be the same); `protocols` does
    the same for the protocols of a board on several, by reference. `cards` gives the
    card of a pinned dataset of the protocols (the catalogs by default).
    """
    out = Path(out)
    _check_out(out)
    try:
        import scipy.stats  # noqa: F401  (the statistics of the rows)
    except ImportError:
        raise BoardError(['building a board needs scipy: pip install "tysirai[report]"']) from None
    given = dict(protocols or {})
    if protocol is not None:
        if spec.protocol is None or protocol.ref != spec.protocol:
            raise BoardError([f"the protocol {protocol.ref} is not {spec.protocol}"])
        given[protocol.ref] = protocol
    parts: list[_Part] = []
    read: list[Protocol] = []
    for entry in spec.entries:
        read.append(given.get(entry.ref) or load_protocol(entry.ref))
        if read[-1].ref != entry.ref:
            raise BoardError([f"the protocol {read[-1].ref} is not {entry.ref}"])
    for entry, loaded, shown in zip(spec.entries, read, _board_names(read), strict=True):
        sha = canonical_hash(loaded.identity())  # of the protocol as published
        accepted = protocol_hashes(loaded)
        if list(shown) != list(shown.values()):
            renamed = zip(loaded.datasets, shown, strict=True)
            loaded = loaded.model_copy(
                update={"datasets": [d.model_copy(update={"name": n}) for d, n in renamed]}
            )
        own = [d.name for d in loaded.datasets if loaded.groups[d.group].average]
        if not own and entry.average:
            raise BoardError([f"{entry.ref} has no averaged dataset to rank the rows"])
        parts.append(_Part(entry, loaded, sha, own, shown, accepted))
    for part in parts:
        if part.entry.average and spec.primary.metric not in part.protocol.metrics:
            raise BoardError(
                [f"primary.metric {spec.primary.metric!r} is not a metric of {part.ref}"]
            )
    names = [p.protocol.name for p in parts]
    if len(set(names)) != len(names):  # the summaries of the rows are keyed by protocol name
        raise BoardError([f"two versions of one protocol on a board: {sorted(names)}"])
    where: dict[str, _Part] = {}
    folded: set[str] = set()
    for part in parts:
        for d in part.protocol.datasets:
            if d.name.casefold() in folded:  # one predictions file per name on any file system
                raise BoardError([f"the dataset name {d.name} is in two protocols"])
            folded.add(d.name.casefold())
            where[d.name] = part
    if len({tuple(p.protocol.multiclass.classes) for p in parts if p.protocol.multiclass}) > 1:
        raise BoardError(["the protocols have different classes"])  # the board shows one list
    if pooled := [p.ref for p in parts if p.protocol.folds == "pooled"]:
        raise BoardError([f"{pooled}: pooled folds, and a board has the mean of its datasets"])
    averaged = [d for p in parts if p.entry.average for d in p.own_averaged]
    weights = {  # the weight of each averaged dataset in the primary value
        d: 1.0 if spec.primary.aggregate == "mean_over_datasets" else 1.0 / len(p.own_averaged)
        for p in parts
        if p.entry.average
        for d in p.own_averaged
    }
    runs, skipped = _collect(stores)
    datasets: list[dict[str, Any]] = []
    problems: list[str] = []
    clusters: dict[str, Cluster | ClusterList] = {}
    for part in parts:
        extra = {"protocol": part.ref} if spec.protocols is not None else None
        found, missing = _datasets(part.protocol, averaged, cards or dataset_card, extra, clusters)
        datasets += found
        problems += missing
    published: dict[str, PublishedModel] = {}
    for name in spec.model_names:
        try:
            published[name] = (models or published_model)(name)
        except Exception as exc:  # a host error names the model; the build reports all
            problems.append(f"{name}: {exc}")
    chosen: list[tuple[str, dict[str, tuple[str, PublishedModel]], dict[str, Run]]] = []
    for of_row in spec.rows:
        if any(name not in published for name in of_row.values()):
            continue
        name = next(iter(of_row.values()))  # a row of several models has the name of the first
        problems += _different_graphs(of_row, published)
        of_model: dict[str, Run] = {}
        for part in parts:
            own_name = of_row[part.ref]
            run, why = _choose(
                own_name, published[own_name], runs, part.ref, part.accepted, spec.data_variant
            )
            if run is None:
                problems.append(str(why))
            else:
                of_model[part.ref] = _renamed(run, part.names)
        if len(of_model) == len(parts):
            chosen.append((name, {r: (m, published[m]) for r, m in of_row.items()}, of_model))
    averaged_parts = [p for p in parts if p.entry.average]
    families = {_statistic(p.protocol, spec.primary.metric) for p in averaged_parts}
    if len(families) > 1:
        raise BoardError([f"the protocols do not score {spec.primary.metric!r} the same way"])
    (family,) = families
    problems += _different_data(chosen, parts)  # rows ranked together read the same data
    problems += _different_cards(chosen, parts)  # and are scored by the same metric cards
    problems += _old_cards(chosen, parts)  # the ones the build uses
    if problems:  # a skipped run may be why a model has none
        raise BoardError(problems + [f"skipped {why}" for why in skipped], spec.name)
    rows = [
        _row(name, of_model, model_runs, parts, spec, averaged, weights)
        for name, of_model, model_runs in chosen
    ]
    sign = 1 if spec.primary.lower_is_better else -1
    order = sorted(range(len(rows)), key=lambda i: (sign * rows[i]["primary"], rows[i]["model"]))
    rows = [rows[i] for i in order]
    chosen = [chosen[i] for i in order]
    stats = spec.statistics
    if family is None:
        raise BoardError([f"no per-sample values for the metric {spec.primary.metric!r}"])
    resampled_metric = family in _RESAMPLED
    scored: list[tuple[list[list[str]], list[Any]]]
    if resampled_metric:
        prepare, score, _ = _RESAMPLED[family]
        scored = []
        for (name, _, model_runs), row in zip(chosen, rows, strict=True):
            found_ids, found_values = [], []
            for p in averaged_parts:
                equal = dict.fromkeys(p.own_averaged, 1.0)
                value = _mean(row["datasets"], p.own_averaged, equal, spec.primary.metric)
                own_ids, own_values = prepare(
                    name,
                    model_runs[p.ref],
                    p.protocol,
                    p.own_averaged,
                    spec.primary.metric,
                    value,
                )
                found_ids += own_ids
                found_values += own_values
            scored.append((found_ids, found_values))
    else:
        scored = [
            _per_sample(
                name, model_runs, where, averaged, weights, spec.primary.metric, row["primary"]
            )
            for (name, _, model_runs), row in zip(chosen, rows, strict=True)
        ]
    differ = [
        f"{name}: run {model_runs[where[dataset].ref].id} has other samples than run "
        f"{chosen[0][2][where[dataset].ref].id} on {dataset}"
        for (name, _, model_runs), (ids, _) in zip(chosen, scored, strict=True)
        for dataset, own, first in zip(averaged, ids, scored[0][0], strict=True)
        if own != first
    ]
    if differ:  # the rank groups compare rows sample by sample
        raise BoardError(differ, spec.name)
    if family == "multiclass":
        scored = without_dropped(scored)
    samples = [values for _, values in scored]
    for row, values in zip(rows, samples, strict=True):
        row["coverage"] = {d: _coverage(family, v) for d, v in zip(averaged, values, strict=True)}
    ids = _cluster_ids(chosen, where, averaged, clusters, scored, resampled_metric)
    settings = {"confidence": stats.confidence, "resamples": stats.resamples, "seed": stats.seed}
    weighted = (
        None if spec.primary.aggregate == "mean_over_datasets" else [weights[d] for d in averaged]
    )
    # a metric whose card scores every sample (an empty answer is scored) has no missing answer;
    # its coverage counts the questions of the other part of `_open`, `_closed` as without value
    first_family = where[averaged[0]].protocol.family  # an averaged protocol lists the metric
    scores_all = card_for(first_family, spec.primary.metric).missing == "scored"
    for (_, _, model_runs), row in zip(chosen, rows, strict=True):
        if reasons := _not_ranked(row, model_runs, where, scores_all):
            row["not_ranked"] = reasons
    ranked = [i for i, row in enumerate(rows) if "not_ranked" not in row]
    if resampled_metric:  # AP, AUROC, balanced accuracy: not means of per-sample values
        resampled = _resampled(samples, stats.resamples, stats.seed, averaged, score, ids, weighted)
        groups = resampled_rank_groups(
            [rows[i]["primary"] for i in ranked],
            [resampled[i] for i in ranked],
            confidence=stats.confidence,
        )
        cis: list[tuple[float, float] | None] = [
            resampled_ci(r, confidence=stats.confidence) for r in resampled
        ]
    else:
        try:
            groups = rank_groups(
                [samples[i] for i in ranked],
                confidence=stats.confidence,
                resamples=stats.resamples,
                seed=stats.seed,
                weights=weighted,
                clusters=ids,
            )
        except NoCommonSamples as exc:
            a, b = (rows[ranked[i]]["model"] + "@" + rows[ranked[i]]["version"] for i in exc.rows)
            raise BoardError(
                [
                    f"{a} and {b} score no common sample on {averaged[exc.dataset]}: no paired "
                    "difference, so no rank group"
                ],
                spec.name,
            ) from None
        cis = [
            mean_of_means_ci(
                values,
                confidence=stats.confidence,
                resamples=stats.resamples,
                seed=stats.seed,
                weights=weighted,
                clusters=ids,
            )
            for values in samples
        ]
    right = _right_or_wrong(samples, first_family, spec.primary.metric)
    if right is not None:
        groups_of = None if ids is None else ids[0]
        cis = [proportion_ci(r, groups_of, confidence=stats.confidence) for r in right]
    group_of = dict(zip(ranked, groups, strict=True))
    for i, (row, ci) in enumerate(zip(rows, cis, strict=True)):
        row["ranked"] = i in group_of
        row["rank"] = ranked.index(i) + 1 if i in group_of else None
        row["rank_group"] = group_of.get(i)
        # no width: every resample gives the same value, which says nothing about the error
        row["ci"] = None if ci is None or ci[1] - ci[0] < 1e-12 else list(ci)
    views = _sample_views(  # the ranked rows, in rank order (rows are in primary order here)
        parts,
        [(f"{rows[i]['model']}@{rows[i]['version']}", chosen[i][2]) for i in ranked],
        spec.sample_ids == "sha256",
    )
    rows.sort(key=lambda r: not r["ranked"])  # the unranked rows after the ranked ones

    tmp = out.parent / f".{out.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.mkdir(parents=True)
        board: dict[str, Any] = {
            "schema": BOARD_RESULTS,
            # without these options, board.json stays as before they existed
            "spec": spec.model_dump(
                mode="json",
                exclude={
                    k for k in ("sample_ids", "outside", "regimes") if getattr(spec, k) is None
                },
            ),
            **(
                {"protocol": {"ref": parts[0].ref, "sha256": parts[0].sha}}
                if spec.protocols is None
                else {
                    "protocols": [
                        {"ref": p.ref, "sha256": p.sha, "average": p.entry.average} for p in parts
                    ]
                }
            ),
            "averaged": averaged,
            "datasets": datasets,
            "made_with": _mixed(rows),
            "statistics": {
                "method": (
                    _resampling_method(family, spec.primary.metric)
                    if resampled_metric
                    else STATISTICS_METHOD
                )
                + METHOD_NOTE
                + (SHARED_NOTE if any(isinstance(c, Shared) for c in ids or []) else "")
                + (PROPORTION_NOTE if right is not None else ""),
                **settings,
            },
        }
        (tmp / "board.json").write_text(
            json.dumps(board, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        _write_jsonl(tmp / "results.jsonl", rows)
        if views is not None:
            (tmp / "samples.json").write_text(
                json.dumps(views, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
            )
        for name, _, model_runs in chosen:
            folder = tmp / "predictions" / _prediction_folder(name)
            for item, run in ((d, model_runs[p.ref]) for p in parts for d in p.protocol.datasets):
                records = run.predictions(item.name)
                scores = run.metrics["datasets"][item.name]
                if len(records) != scores.get("total", scores["n"]):  # total: age, all samples
                    raise BoardError(
                        [f"{name}: run {run.id} has a wrong number of {item.name} predictions"]
                    )
                ids = [str(r["sample_id"]) for r in records]
                if spec.sample_ids == "sha256":
                    ids = [hashed_id(item.dataset, i) for i in ids]
                _write_jsonl(
                    folder / f"{item.name}.jsonl",
                    [
                        # no face found: the model saw no face, and the sample is not scored
                        {
                            "sample_id": i,
                            "prediction": None
                            if r.get("found", True) is False
                            else r["prediction"],
                        }
                        for i, r in zip(ids, records, strict=True)
                    ],
                )
        with FileLock(str(out.parent / f".{out.name}.lock")):  # one writer per output
            _check_out(out)
            old = None
            if out.exists():  # kept until the new board is in place
                old = out.parent / f".{out.name}.{uuid.uuid4().hex}.old"
                os.replace(out, old)
            try:
                os.replace(tmp, out)
            except BaseException:
                if old is not None:
                    os.replace(old, out)
                raise
            if old is not None:
                shutil.rmtree(old, ignore_errors=True)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return BoardReport(out, rows, skipped)


def _check_out(out: Path) -> None:
    """`out` must be absent, empty, or an earlier build."""
    if out.exists() and not (out.is_dir() and (not any(out.iterdir()) or _is_board(out))):
        raise BoardError([f"{out} exists and is not a built board; it is not replaced"])
