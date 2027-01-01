"""A suite: a list of protocols of datasets, and the average of their scores.

A protocol is one test on one dataset. A suite, `suites/<name>-<version>.yaml` of a catalog, names
several, and has no scoring code of its own: it runs each protocol and averages the results.

```yaml
suite: suite/1
name: face/age
version: v1
title: Age estimation on three datasets
members: [org/A/age@v1, org/B/age@v1, org/C/age@v2]
average: mean            # or weighted, by the number of samples
metrics: [mae]           # optional; else those that all members have
```

Built on: `tysirai.eval.evaluator`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from tysirai.catalog.protocols import is_file_name
from tysirai.catalog.source import core_root
from tysirai.catalog.tiers import catalog_dirs
from tysirai.core.schema import load_yaml
from tysirai.eval.metrics.card import card_for
from tysirai.eval.protocol import Protocol, ProtocolError, load_protocol, scores_missing
from tysirai.hosts.names import RefError, check_version
from tysirai.runs.store import Run

__all__ = ["Suite", "SuiteError", "SuiteResult", "evaluate_suite", "load_suite"]

_NAME = re.compile(r"[a-z0-9_]+/[a-z0-9_-]+")


class SuiteError(ValueError):
    """A suite that cannot be read or run."""


class Suite(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    suite: Literal["suite/1"]
    name: str
    version: str
    title: Annotated[str, Field(pattern=r"^[^\r\n]*\S[^\r\n]*$")]
    members: list[str] = Field(min_length=1)
    """Protocols with their version: `org/dataset/age@v1`, or `str/benchmark@v1`."""
    average: Literal["mean", "weighted"]
    metrics: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> Suite:
        if not _NAME.fullmatch(self.name):
            raise ValueError(f"name: expected '<domain>/<name>', got {self.name!r}")
        try:
            check_version(self.version)
        except RefError as exc:
            raise ValueError(f"version: {exc}") from None
        if len(set(self.members)) != len(self.members):
            raise ValueError("members: a protocol is named twice")
        if bare := [m for m in self.members if "@v" not in m]:
            raise ValueError(f"members: {bare}: write the version, for example age@v1")
        return self

    @property
    def ref(self) -> str:
        return f"{self.name}@{self.version}"


@dataclass(frozen=True)
class SuiteResult:
    suite: Suite
    runs: dict[str, Run]
    """Protocol to its run, which is a run like any other."""
    scores: dict[str, dict[str, float | None]]
    """Protocol to metric to value."""
    average: dict[str, float | None]


def load_suite(name: str, catalogs: list[Path] | None = None) -> Suite:
    """The suite `face/age@v1` of a catalog, or of a YAML file."""
    if is_file_name(name):
        paths = [Path(name)]
    else:
        base, _, version = name.partition("@")
        if not _NAME.fullmatch(base) or not re.fullmatch(r"v\d+", version):
            raise SuiteError(f"expected '<domain>/<name>@v1', got {name!r}")
        file = f"suites/{base}-{version}.yaml"
        folders = catalog_dirs(catalogs, core=False)
        paths = [root / file for d in folders for root in (d, d.parent)]
        if not any(p.is_file() for p in paths):
            paths = [core_root() / file]
    path = next((p for p in paths if p.is_file()), None)
    if path is None:
        raise SuiteError(f"suite {name} not found")
    try:
        suite = Suite.model_validate(load_yaml(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, yaml.YAMLError, ValidationError) as exc:
        raise SuiteError(f"{path}: {exc}") from None
    if not is_file_name(name) and suite.ref != name:
        raise SuiteError(f"{path} describes {suite.ref}, not {name}")
    return suite


def _shared(suite: Suite, protocols: dict[str, Protocol]) -> list[str]:
    """The metrics of the average. A name that means two things, such as the accuracy of a mask and
    of a label, is not shared."""
    cards = [
        {m: f"{(c := card_for(p.family, m)).name}@{c.version}" for m in p.metrics}
        for p in protocols.values()
    ]
    same = [m for m in cards[0] if all(c.get(m) == cards[0][m] for c in cards)]
    if lost := [m for m in suite.metrics if m not in same]:
        raise SuiteError(f"{suite.ref}: metrics: not every member has {lost}; they share {same}")
    if not same:
        raise SuiteError(f"{suite.ref}: the members have no metric in common")
    return suite.metrics or same


def _size(protocol: Protocol, metric: str, run: Run) -> int:
    """The samples that the value of the metric is about: all, when a missing answer is in it."""
    every = scores_missing(protocol.family, metric)
    found = run.metrics["datasets"].values()
    return sum(int(d.get("total", d["n"]) if every else d["n"]) for d in found)


def evaluate_suite(model: Any, suite: Suite | str, **options: Any) -> SuiteResult:
    """Evaluate a model on each protocol of a suite, and average. `options` are those of
    `tysirai.evaluate`; a run that exists is used again. Every protocol is read before the first
    run, so a fault in the last one is known at once."""
    from tysirai.eval.evaluator import evaluate

    catalogs = options.get("catalogs")
    if options.get("shard") is not None or options.get("datasets") is not None:
        raise SuiteError("a suite is run whole: use shard and datasets with its protocols")
    if isinstance(suite, str):
        suite = load_suite(suite, catalogs)
    try:
        protocols = {name: load_protocol(name, catalogs) for name in suite.members}
    except ProtocolError as exc:
        raise SuiteError(f"{suite.ref}: {exc}") from None
    metrics = _shared(suite, protocols)
    runs: dict[str, Run] = {}
    for name in suite.members:
        run = evaluate(model, protocols[name], **options)
        assert run is not None  # None is for a shard
        runs[name] = run
    scores: dict[str, dict[str, float | None]] = {}
    for name, run in runs.items():
        averages = run.metrics["averages"]
        if len(averages) != 1:
            raise SuiteError(
                f"{suite.ref}: {name} has the averages {[*averages]}, not one: name the protocols "
                "of its datasets"
            )
        (values,) = averages.values()
        scores[name] = {m: values[m] for m in metrics}
    average: dict[str, float | None] = {}
    for m in metrics:
        per = [
            (scores[name][m], _size(protocols[name], m, run) if suite.average == "weighted" else 1)
            for name, run in runs.items()
        ]
        total = sum(n for _, n in per)
        average[m] = (
            None if total == 0 or any(v is None for v, _ in per)
            else sum(v * n for v, n in per if v is not None) / total
        )  # fmt: skip
    return SuiteResult(suite, runs, scores, average)
