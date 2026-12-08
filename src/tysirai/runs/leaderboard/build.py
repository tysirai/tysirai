"""Build a board from runs: one checked run per model, written as rows and predictions.

    report = build_board(load_board("catalog/boards/str.yaml"), [RunStore()], Path("out"))

For each model of the specification, the build takes a run of the run stores that:

1. was made with that model version: the run records the name `org/name@v1` and the
   SHA-256 of every file of the model, which must be the files the host publishes for that
   version (so a run of other weights under the same name cannot enter);
2. follows the board's protocol: the same name and version, and the same content (hash);
3. covers every sample (no `limit`), keeps the published graph (no `overrides`), and is complete
   (its files match its record).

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
                                        sample_id, prediction (no label: the labels belong
                                        to the datasets, whose terms do not allow
                                        redistribution)

Each row has the percentile bootstrap interval of its primary value (`ci`, [low, high]) and
a rank group (`rank_group`): rows whose paired difference with the first row of the group is
not significant share it (TYSIR.md 9.4.5; `tysirai.eval.stats`). Both are computed from the
per-sample scores of the predictions, with the seed of the specification.

The files hold no time, path or machine: the same runs give the same files.

Built on: the run store, the protocol, the model cards, the hosts and `tysirai.eval.stats`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from filelock import FileLock
from packaging.version import InvalidVersion, Version

from tysirai.catalog.cards import DatasetCard
from tysirai.core.graph import Graph, GraphError
from tysirai.core.model import CONFIG_NAME, untrusted_types
from tysirai.core.schema import SchemaError, load_document
from tysirai.core.taxonomy import TaxonomyError, TaxonomyRecord, taxonomy_record
from tysirai.eval.metrics.detection import image_curves, normalized, resampled_ap
from tysirai.eval.protocol import DETECTION_METRIC, Protocol, load_protocol
from tysirai.eval.stats import (
    mean_of_means_ci,
    rank_groups,
    resampled_ci,
    resampled_rank_groups,
)
from tysirai.models.cards import ModelCard
from tysirai.runs.leaderboard.spec import BoardError, BoardSpec
from tysirai.runs.store import Run, RunError, RunStore, canonical_hash

__all__ = [
    "BOARD_RESULTS",
    "BoardReport",
    "PublishedModel",
    "build_board",
    "paper_links",
    "published_model",
]

BOARD_RESULTS = "board-results/2"
"""Schema of `board.json` in a built board (2: rows have `ci` and `rank_group`)."""
BUILT_SCHEMAS = frozenset({"board-results/1", BOARD_RESULTS})
"""Schemas of earlier builds that a new build may replace."""
PER_SAMPLE = {"word_accuracy": "correct", "one_minus_ned": "ned"}
"""Field of `TextScores` that holds the per-sample values of each metric."""
STATISTICS_METHOD = (
    "percentile bootstrap, samples resampled within each dataset; rank groups by paired "
    "bootstrap of the difference with the first row of the group"
)
DETECTION_METHOD = (
    "percentile bootstrap, images resampled within each dataset and AP computed again on each "
    "resample; rank groups by paired bootstrap (the same resamples) of the difference with the "
    "first row of the group"
)


@dataclass(frozen=True)
class PublishedModel:
    """What the build needs to know about a published model version."""

    card: ModelCard
    files: dict[str, str]
    """SHA-256 of every file of the version, as the host publishes them."""
    revision: str | None = None


def published_model(name: str) -> PublishedModel:
    """The card and the files of a published model version (fetched from its host)."""
    from tysirai.api import fetch

    folder, resolved = fetch(name)
    if resolved is None:
        raise BoardError([f"{name}: not a published model"])
    card = ModelCard.load(folder)
    if card.taxonomy is None:  # a model-card/2 card: the record is derived from its graph
        card = card.model_copy(update={"taxonomy": _derived_record(folder)})
    return PublishedModel(card, dict(resolved.files), resolved.revision)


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
    protocol: Protocol, averaged: list[str], cards: Callable[[str], DatasetCard]
) -> tuple[list[dict[str, Any]], list[str]]:
    """The datasets of the protocol, in table order, with the details of their cards."""
    entries: list[dict[str, Any]] = []
    problems: list[str] = []
    for d in protocol.datasets:
        try:
            card = cards(d.dataset)
        except Exception as exc:  # a catalog error names the dataset; the build reports all
            problems.append(f"{d.name}: {exc}")
            continue
        sizes = [card.splits[s].size for s in d.splits if s in card.splits]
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
            }
        )
    return entries, problems


def _framework(run: Run) -> Version:
    try:
        return Version(str(run.record["identity"].get("tysirai", "0")))
    except InvalidVersion:
        return Version("0")


def _collect(stores: Sequence[RunStore]) -> tuple[list[Run], list[str]]:
    """Every readable run of the stores, and the folders that are not.

    A run id found in several stores is kept once per store: two evaluations of the same
    identity have the same id but may differ (finish time, predictions on other hardware), so
    `_choose` compares every copy.
    """
    runs: list[Run] = []
    skipped: list[str] = []
    for store in stores:
        for rid in store.ids():
            try:
                run = store.get(rid)
            except (RunError, OSError, ValueError) as exc:
                skipped.append(f"{rid}: {exc}")
                continue
            if run is not None:
                runs.append(run)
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
    spec: BoardSpec,
    protocol_sha: str,
) -> tuple[Run | None, str | None]:
    """The run of one model, or why there is none."""
    of_model = [r for r in runs if (r.record.get("model") or {}).get("name") == name]
    if not of_model:
        return None, f"{name}: no run"
    of_protocol = [r for r in of_model if r.record.get("protocol") == spec.protocol]
    if not of_protocol:
        others = sorted({str(r.record.get("protocol")) for r in of_model})
        return None, f"{name}: no run of {spec.protocol} (runs of {others})"
    usable, why = [], []
    for r in of_protocol:
        identity = r.record["identity"]
        provenance = (r.record.get("model") or {}).get("provenance") or {}
        overrides = (r.record.get("model") or {}).get("overrides")
        if identity.get("limit"):
            why.append(f"{r.id} is limited to {identity['limit']} samples")
        elif overrides:
            why.append(f"{r.id} changed node arguments of {name}: {sorted(overrides)}")
        elif (identity.get("protocol") or {}).get("sha256") != protocol_sha:
            why.append(f"{r.id} was made with another content of {spec.protocol}")
        elif provenance.get("files") != model.files:
            why.append(f"{r.id} was made with other files than the published {name}")
        else:
            usable.append(r)
    if not usable:
        return None, f"{name}: no usable run of {spec.protocol}: " + "; ".join(why)
    return max(usable, key=_order), None


def _row(
    name: str,
    model: PublishedModel,
    run: Run,
    protocol: Protocol,
    spec: BoardSpec,
    averaged: list[str],
) -> dict[str, Any]:
    datasets = run.metrics["datasets"]
    missing = sorted(d.name for d in protocol.datasets if d.name not in datasets)
    if missing:
        raise BoardError([f"{name}: run {run.id} has no scores for {missing}"])
    average: dict[str, float] = {
        metric: sum(datasets[d][metric] for d in averaged) / len(averaged)
        for metric in protocol.metrics
    }
    card = model.card
    complexity = run.record.get("complexity") or {}
    org_name, version = name.rsplit("@", 1)
    return {
        "model": org_name,
        "version": version,
        "run": run.id,
        "tysirai": run.record["identity"].get("tysirai"),
        "revision": model.revision,
        "primary": average[spec.primary.metric],
        "average": average,
        "groups": run.metrics["averages"],
        "datasets": {d.name: datasets[d.name] for d in protocol.datasets},
        # 0 is "not counted" (torch cannot see inside an ONNX or OpenCV network): unknown, not 0
        "complexity": {
            k: complexity.get(k) or None
            for k in ("parameters", "weights_bytes", "flops", "flops_counter")
        },
        "task": card.task,
        "type": card.model_type,
        "families": {
            role: sorted({e.family for e in entries})
            for role, entries in (card.taxonomy.roles if card.taxonomy else {}).items()
        },
        "paper": card.lineage.paper,
        **paper_links(card.lineage.paper),
        "code": card.lineage.original_code,
        "licenses": card.licenses.model_dump(mode="json"),
    }


def _per_sample(
    name: str, run: Run, protocol: Protocol, averaged: list[str], metric: str, primary: float
) -> tuple[list[list[str]], list[list[float]]]:
    """Sample ids and per-sample values of `metric` on each averaged dataset, in sample id
    order (so the rows are paired by sample, whatever the reading order of their runs), scored
    again from the predictions; their mean of means must be the primary value of the row."""
    entries = {d.name: d for d in protocol.datasets}
    ids: list[list[str]] = []
    values: list[list[float]] = []
    for dataset in averaged:
        records = sorted(run.predictions(dataset), key=lambda r: str(r["sample_id"]))
        scores = protocol.score(
            entries[dataset], [r["prediction"] for r in records], [r["label"] for r in records]
        )
        ids.append([str(r["sample_id"]) for r in records])
        if len(set(ids[-1])) != len(ids[-1]):  # the pairing by sample id must be unambiguous
            raise BoardError([f"{name}: run {run.id} repeats sample ids in {dataset}"])
        values.append([float(v) for v in getattr(scores, PER_SAMPLE[metric])])
    again = sum(sum(v) / len(v) for v in values) / len(values)
    if abs(again - primary) > 1e-9:
        raise BoardError(
            [f"{name}: run {run.id} scores {again} from its predictions, not {primary}"]
        )
    return ids, values


def _detection_curves(
    name: str, run: Run, protocol: Protocol, averaged: list[str], metric: str, primary: float
) -> tuple[list[list[str]], list[tuple[Any, Any]]]:
    """Sample ids and per-image AP counts (`image_curves`) on each averaged dataset, in sample
    id order, scored again from the predictions; their mean AP must be the primary value."""
    import numpy as np

    _, _, subset = metric.partition("@")
    ids: list[list[str]] = []
    curves: list[tuple[Any, Any]] = []
    values = []
    for dataset in averaged:
        records = sorted(run.predictions(dataset), key=lambda r: str(r["sample_id"]))
        ids.append([str(r["sample_id"]) for r in records])
        if len(set(ids[-1])) != len(ids[-1]):
            raise BoardError([f"{name}: run {run.id} repeats sample ids in {dataset}"])
        preds = normalized([np.asarray(r["prediction"], dtype=float) for r in records])
        faces = [np.asarray(r["label"], dtype=float).reshape(-1, 4) for r in records]
        keep = [r["subsets"][subset] for r in records] if subset else None
        image, counts = image_curves(preds, faces, keep)
        curves.append((image, counts))
        values.append(float(resampled_ap(image, counts, np.ones((1, len(records))))[0]))
    again = sum(values) / len(values)
    if not abs(again - primary) <= 1e-9:
        raise BoardError(
            [f"{name}: run {run.id} scores {again} from its predictions, not {primary}"]
        )
    return ids, curves


def _resampled(
    rows: list[list[tuple[Any, Any]]], resamples: int, seed: int, names: Sequence[str]
) -> list[Any]:
    """The value of each row (mean AP over the datasets) on the same image resamples. The
    weights are drawn in batches (memory stays bounded at any number of resamples), in the
    same order for every seed, and every row gets the same batch."""
    import numpy as np

    rng = np.random.default_rng(seed)
    out = [np.zeros(resamples) for _ in rows]
    for d, name in enumerate(names):
        n = len(rows[0][d][1])
        for start in range(0, resamples, _BATCH):
            size = min(_BATCH, resamples - start)
            weights = rng.multinomial(n, np.full(n, 1 / n), size=size).astype(float)
            for value, row in zip(out, rows, strict=True):
                ap = resampled_ap(*row[d], weights)
                if np.isnan(ap).any():  # no face of the subset in a resample: AP is undefined
                    raise BoardError(
                        [
                            f"{name}: a resample of its images has no face of the scored "
                            "subset, so the image bootstrap is undefined (too few images)"
                        ]
                    )
                value[start : start + size] += ap / len(names)
    return out


_BATCH = 100
"""Resamples drawn at once by `_resampled`."""


def _prediction_folder(name: str) -> str:
    """`org/name/v1` for `org/name@v1`: distinct for every pinned model."""
    repo, version = name.rsplit("@", 1)
    return f"{repo}/{version}"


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
) -> BoardReport:
    """Build the board of `spec` from the runs of `stores` into the folder `out`.

    `out` must not exist, or hold an earlier build: it is then replaced under a lock, and the
    earlier build is kept until the new one is in place. `models` gives the
    card and files of a published model version (the hosts by default). `protocol` replaces
    the loading of `spec.protocol` (its name and version must be the same). `cards` gives the
    card of a pinned dataset of the protocol (the catalogs by default).
    """
    out = Path(out)
    _check_out(out)
    try:
        import scipy.stats  # noqa: F401  (the statistics of the rows)
    except ImportError:
        raise BoardError(['building a board needs scipy: pip install "tysirai[report]"']) from None
    if protocol is None:
        protocol = load_protocol(spec.protocol)
    elif protocol.ref != spec.protocol:
        raise BoardError([f"the protocol {protocol.ref} is not {spec.protocol}"])
    if spec.primary.metric not in protocol.metrics:
        raise BoardError(
            [f"primary.metric {spec.primary.metric!r} is not a metric of {spec.protocol}"]
        )
    protocol_sha = canonical_hash(protocol.identity())
    averaged = [d.name for d in protocol.datasets if protocol.groups[d.group].average]
    if not averaged:
        raise BoardError([f"{spec.protocol} has no averaged dataset to rank the rows"])
    runs, skipped = _collect(stores)
    datasets, problems = _datasets(protocol, averaged, cards or dataset_card)
    chosen: list[tuple[str, PublishedModel, Run]] = []
    for name in spec.models:
        try:
            model = (models or published_model)(name)
        except Exception as exc:  # a host error names the model; the build reports all
            problems.append(f"{name}: {exc}")
            continue
        run, why = _choose(name, model, runs, spec, protocol_sha)
        if run is None:
            problems.append(str(why))
        else:
            chosen.append((name, model, run))
    if problems:
        raise BoardError(problems, spec.name)
    rows = [_row(name, model, run, protocol, spec, averaged) for name, model, run in chosen]
    order = sorted(range(len(rows)), key=lambda i: (-rows[i]["primary"], rows[i]["model"]))
    rows = [rows[i] for i in order]
    chosen = [chosen[i] for i in order]
    stats = spec.statistics
    detection = bool(DETECTION_METRIC.match(spec.primary.metric))
    if not detection and spec.primary.metric not in PER_SAMPLE:
        raise BoardError([f"no per-sample values for the metric {spec.primary.metric!r}"])
    score: Callable[..., tuple[list[list[str]], list[Any]]] = (
        _detection_curves if detection else _per_sample
    )
    scored = [
        score(name, run, protocol, averaged, spec.primary.metric, row["primary"])
        for (name, _, run), row in zip(chosen, rows, strict=True)
    ]
    differ = [
        f"{name}: run {run.id} has other samples than run {chosen[0][2].id} on {dataset}"
        for (name, _, run), (ids, _) in zip(chosen, scored, strict=True)
        for dataset, own, first in zip(averaged, ids, scored[0][0], strict=True)
        if own != first
    ]
    if differ:  # the rank groups compare rows sample by sample
        raise BoardError(differ, spec.name)
    samples = [values for _, values in scored]
    settings = {"confidence": stats.confidence, "resamples": stats.resamples, "seed": stats.seed}
    if detection:  # AP is not a mean of per-sample values: the images are resampled
        resampled = _resampled(samples, stats.resamples, stats.seed, averaged)
        groups = resampled_rank_groups(resampled, confidence=stats.confidence)
        cis = [resampled_ci(r, confidence=stats.confidence) for r in resampled]
    else:
        groups = rank_groups(
            samples, confidence=stats.confidence, resamples=stats.resamples, seed=stats.seed
        )
        cis = [
            mean_of_means_ci(
                values, confidence=stats.confidence, resamples=stats.resamples, seed=stats.seed
            )
            for values in samples
        ]
    for rank, (row, ci, group) in enumerate(zip(rows, cis, groups, strict=True), 1):
        row["rank"] = rank
        row["rank_group"] = group
        row["ci"] = list(ci)

    tmp = out.parent / f".{out.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.mkdir(parents=True)
        board = {
            "schema": BOARD_RESULTS,
            "spec": spec.model_dump(mode="json"),
            "protocol": {"ref": protocol.ref, "sha256": protocol_sha},
            "averaged": averaged,
            "datasets": datasets,
            "statistics": {
                "method": DETECTION_METHOD if detection else STATISTICS_METHOD,
                **settings,
            },
        }
        (tmp / "board.json").write_text(
            json.dumps(board, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        _write_jsonl(tmp / "results.jsonl", rows)
        for name, _, run in chosen:
            folder = tmp / "predictions" / _prediction_folder(name)
            for entry in protocol.datasets:
                records = run.predictions(entry.name)
                if len(records) != run.metrics["datasets"][entry.name]["n"]:
                    raise BoardError(
                        [f"{name}: run {run.id} has a wrong number of {entry.name} predictions"]
                    )
                _write_jsonl(
                    folder / f"{entry.name}.jsonl",
                    [{"sample_id": r["sample_id"], "prediction": r["prediction"]} for r in records],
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
