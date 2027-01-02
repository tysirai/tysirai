"""Score a prediction file made outside TysirAI on a protocol (#705).

A researcher with predictions from other code (PyTorch, Lightning, an API) scores them on a
protocol without writing nodes, a graph or a card:

    {"dataset": "Figshare", "sample_id": "100360/1.mat", "prediction": [0.1, 0.7, 0.2]}
    {"dataset": "Figshare", "sample_id": "100360/2.mat", "prediction": null}

1. One JSON object per line: `sample_id` and `prediction`, as in `predictions/<name>.jsonl` of a
   run, and `dataset` (the name of the dataset in the protocol), which may be left out when the
   protocol has one dataset. A prediction is one probability per class (single-label protocols)
   or a text (text protocols); `null` is no answer.
2. The labels come from the local copy of each dataset (`tysirai data scan`), never from the
   file. A sample of the dataset that the file does not name is a missing answer, scored as on
   the boards; a repeated id, an id that the dataset does not have, or a dataset with no line
   at all stops the scoring, with their numbers.
3. The result is a run of the run store, so `tysirai compare` reads it. Its record has
   `scored_from_file` (the SHA-256 of the file and its counts) and no model files: no model
   ran, and `leaderboard build` and `tysirai report` never take it.

Single-label classification and text protocols only; trials, detections and masks need a file
format of their own.

Built on: the protocol scorers, the run store.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tysirai.catalog.scanner import Registry
from tysirai.data.loaders import removal, resolve_split
from tysirai.eval.metrics.card import card_for
from tysirai.eval.metrics.multiclass import whole_softmax
from tysirai.eval.protocol import Protocol, _benchmark_problems, load_protocol
from tysirai.eval.scorers import groups_problem, pooled_scores, score_records
from tysirai.runs.store import RUN_SCHEMA, Run, RunStore, canonical_hash, run_id, write_json

__all__ = ["FileScoringError", "read_prediction_file", "score_file"]

FAMILIES = ("multiclass", "text")
"""The protocol families whose predictions a file can give."""


class FileScoringError(ValueError):
    """A prediction file that cannot be scored; `errors` lists every problem."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


def _prediction_problem(prediction: Any, family: str) -> str | None:
    if prediction is None:
        return None
    if family == "text":
        return None if isinstance(prediction, str) else "a text or null"
    numbers = isinstance(prediction, list) and all(
        isinstance(p, int | float) and not isinstance(p, bool) for p in prediction
    )
    return None if numbers else "a list of probabilities or null"


def read_prediction_file(
    path: Path | str, protocol: Protocol, *, text: str | None = None
) -> dict[str, list[dict[str, Any]]]:
    """The lines of `path` (or of `text`, the content already read) by dataset of `protocol`,
    checked for their fields; at most 20 problems are listed."""
    names = [d.name for d in protocol.datasets]
    out: dict[str, list[dict[str, Any]]] = {n: [] for n in names}
    problems: list[str] = []
    content = text if text is not None else Path(path).read_text(encoding="utf-8-sig")
    # at \n only: splitlines() also cuts at U+2028 inside a text (#808)
    for number, line in enumerate(content.replace("\r\n", "\n").split("\n"), start=1):
        if len(problems) >= 20:
            problems.append("stopped after 20 problems")
            break
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            problems.append(f"line {number}: not JSON ({exc.msg})")
            continue
        if not isinstance(row, dict) or "sample_id" not in row or "prediction" not in row:
            problems.append(f"line {number}: an object with sample_id and prediction is needed")
            continue
        sample_id, dataset = row["sample_id"], row.get("dataset")
        if not isinstance(sample_id, str | int) or isinstance(sample_id, bool):
            problems.append(f"line {number}: sample_id must be a text or a number")
            continue
        if dataset is not None and not isinstance(dataset, str):
            problems.append(f"line {number}: dataset must be a text")
            continue
        wrong = _prediction_problem(row["prediction"], protocol.family)
        if wrong is not None:
            problems.append(f"line {number}: prediction must be {wrong}")
            continue
        if dataset is None and len(names) == 1:
            dataset = names[0]
        if dataset is None:
            problems.append(f"line {number}: the protocol has several datasets; give `dataset`")
        elif dataset not in out:
            problems.append(f"line {number}: {protocol.ref} has no dataset {dataset!r}")
        else:
            out[dataset].append(row)
    if problems:
        raise FileScoringError(problems)
    return out


def _records(
    protocol: Protocol, name: str, rows: list[dict[str, Any]], ids: list[str], labels: list[Any]
) -> tuple[list[dict[str, Any]], int]:
    """The records of one dataset in the order of the dataset, and the number of missing
    answers; repeated and unknown ids are refused with their numbers."""
    if not rows:
        raise FileScoringError([f"{name}: the file has no line for this dataset"])
    given = Counter(str(r["sample_id"]) for r in rows)
    known = set(ids)
    repeated = sum(1 for c in given.values() if c > 1)
    unknown = sum(1 for i in given if i not in known)
    if repeated or unknown:
        raise FileScoringError(
            [f"{name}: {repeated} repeated and {unknown} unknown sample ids in the file"]
        )
    by_id = {str(r["sample_id"]): r["prediction"] for r in rows}
    records = [
        {"sample_id": i, "prediction": by_id.get(i), "label": y}
        for i, y in zip(ids, labels, strict=True)
    ]
    if protocol.family == "text":  # a text metric scores a missing answer: an empty text
        records = [{**r, "prediction": r["prediction"] or ""} for r in records]
    return records, sum(1 for i in ids if by_id.get(i) is None)


def score_file(
    path: Path,
    protocol: Protocol | str,
    *,
    name: str | None = None,
    store: RunStore | None = None,
    registry: Registry | None = None,
    catalogs: Sequence[Path] | None = None,
    say: Callable[[str], None] = lambda _: None,
) -> Run:
    """Score the prediction file `path` on `protocol` into a run of `store` (reused when the
    same file was scored on the same data). `name` labels the predictions in the record (for
    example the method of a paper); it is not a model of the catalog."""
    from tysirai import __version__
    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.catalog.source import in_use as catalog_in_use
    from tysirai.catalog.source import revision as catalog_revision
    from tysirai.eval.evaluator import _read_all, warn_plugins
    from tysirai.runs.plugins import plugins
    from tysirai.runs.provenance import code, environment

    if isinstance(protocol, str):
        protocol = load_protocol(protocol, list(catalogs) if catalogs else None)
    if protocol.family not in FAMILIES:
        raise FileScoringError(
            [f"{protocol.ref} is a {protocol.family} protocol; a file is scored on "
             f"single-label classification and text protocols"]
        )  # fmt: skip
    listed = list(catalogs) if catalogs else None
    benchmark = [
        f"{entry.name}: {p}"
        for entry in protocol.datasets
        if entry.benchmark is not None
        for p in _benchmark_problems(entry)
    ]
    if benchmark:
        raise FileScoringError(benchmark)
    raw = Path(path).read_bytes()  # one read: the digest is that of the lines scored
    file_sha = hashlib.sha256(raw).hexdigest()
    by_dataset = read_prediction_file(
        path, protocol, text=raw.decode("utf-8-sig")
    )  # a BOM of Windows tools
    registry = registry if registry is not None else Registry()
    store = store if store is not None else RunStore()
    sources = []
    for entry in protocol.datasets:
        srcs = [
            resolve_split(  # the predictions are given: the media are not read
                entry.dataset,
                s,
                registry=registry,
                catalogs=listed,
                # but the samples without them are not scored
                needs=protocol.layers | (protocol.media if entry.missing else set()),
                missing=entry.missing or "error",
                fields=entry.fields,
            )
            for s in entry.splits
        ]
        sources.append((entry, srcs))
    identity: dict[str, Any] = {
        "model": None,
        "name": name,
        "scored_from_file": file_sha,
        "protocol": {"ref": protocol.ref, "sha256": canonical_hash(protocol.identity())},
        "data": [
            {
                "name": entry.name,
                "dataset": f"{srcs[0].card.name}@{srcs[0].card.version}",
                "card_sha256": canonical_hash(srcs[0].card.model_dump(mode="json")),
                "variant": srcs[0].copy.variant,
                "split": entry.split,
                "files": [[rel, sha] for src in srcs for rel, sha in src.files.items()],
                **removal(srcs),
            }
            for entry, srcs in sources
        ],
        "limit": None,
        "tysirai": __version__,
    }
    rid = run_id(identity)
    outside = plugins(metrics=[(protocol.family, name) for name in protocol.metrics])
    with store.lock(rid):
        existing = store.get(rid)
        if existing is not None:
            say(f"run {rid} exists; reused")
            warn_plugins(rid, existing, say, outside)
            return existing
        started = datetime.now(UTC).isoformat(timespec="seconds")
        work = store.partial(rid)
        scores: dict[str, Any] = {}
        counts: dict[str, dict[str, int]] = {}
        for entry, srcs in sources:
            data = _read_all(srcs, registry)
            problem = groups_problem(protocol, {*srcs[0].card.layers, *entry.fields}, data)
            if problem is not None:
                raise FileScoringError([f"{entry.name}: {problem}"])
            data = data.select_columns(
                list(dict.fromkeys(["sample_id", protocol.target, *protocol.group_layers]))
            )
            ids = [str(i) for i in data["sample_id"]]
            if len(set(ids)) != len(ids):
                raise FileScoringError([f"{entry.name}: sample ids repeat across its splits"])
            labels = list(data[protocol.target])
            if protocol.is_multiclass:
                try:
                    labels = protocol.class_numbers(labels)
                except ValueError as exc:
                    raise FileScoringError([f"{entry.name}: {exc}"]) from None
            records, missing = _records(protocol, entry.name, by_dataset[entry.name], ids, labels)
            if protocol.groups_by:
                layers = {layer: list(data[layer]) for layer in protocol.group_layers}
                for i, record in enumerate(records):
                    record["layers"] = {layer: values[i] for layer, values in layers.items()}
            target = work / "predictions" / f"{entry.name}.jsonl"
            target.write_text(
                "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8", newline="\n"
            )
            scores[entry.name], line = score_records(
                protocol, entry, records, cluster=srcs[0].card.cluster
            )
            if protocol.is_multiclass:  # after the number of classes was checked
                whole_softmax([r["prediction"] for r in records])
            counts[entry.name] = {"samples": len(ids), "missing": missing}
            say(f"{entry.name}: {line}; {missing} samples without a prediction in the file")
        write_json(
            work / "metrics.json",
            {
                "protocol": protocol.ref,
                "datasets": {n: s.as_dict() for n, s in scores.items()},
                "averages": protocol.averages(
                    scores, pooled_scores(protocol, work / "predictions")
                ),
            },
        )
        catalog, revision = protocol.catalog, protocol.catalog_revision
        if catalog is None:
            try:
                catalog = catalog_in_use()
                revision = catalog_revision(catalog)
            except (CatalogUnavailableError, OSError):
                catalog = None
        record = {
            "run": RUN_SCHEMA,
            "identity": identity,
            "model": {"name": name},
            "scored_from_file": {"sha256": file_sha, "datasets": counts},
            "protocol": protocol.ref,
            "catalog": catalog,
            "catalog_revision": revision,
            "settings": {"device": "none", "batch_size": None},
            "metric_cards": {
                m: f"{(card := card_for(protocol.family, m)).name}@{card.version}"
                for m in protocol.metrics
            },
            "terms": {
                entry.name: {
                    "dataset": f"{srcs[0].card.name}@{srcs[0].card.version}",
                    **srcs[0].card.governance.model_dump(mode="json", exclude={"personal_data"}),
                }
                for entry, srcs in sources
            },
            "environment": environment("cpu"),
            "code": code(),
            **({"plugins": outside} if outside else {}),
            "leak_check": None,
            "complexity": None,
            "started": started,
            "finished": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        return store.complete(rid, record)
