"""Protocols: what a model is evaluated on, and how it is scored.

A protocol is a versioned file (`protocol/1`) of a pack, `packs/<pack>/protocols/<name>-<v>.yaml`,
named `<pack>/<name>@<version>` (`str/benchmark@v1`). It fixes every choice that changes a
number:

- the datasets, each pinned to a card version, with its split, its group, and fixes of its
  labels (`label_map`);
- which media of the dataset feed which model input, which layer is the target, and which
  model output is the prediction;
- the preprocessing (for STR: the model's own processor node, on the images as stored);
- the normalization of predictions and labels, and the metrics;
- the order of the table and the groups that are averaged.

A run records the protocol name and version; a change of any choice is a new version.

Built on: pydantic, pyyaml.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from tysirai.catalog.tiers import CatalogError, find_card
from tysirai.eval.metrics.text import TextScores
from tysirai.hosts.names import LATEST, RefError, check_version, parse_ref

__all__ = [
    "PROTOCOL_SCHEMA",
    "DatasetEntry",
    "Group",
    "Normalization",
    "Protocol",
    "ProtocolError",
    "load_protocol",
]

PROTOCOL_SCHEMA: Literal["protocol/1"] = "protocol/1"
NonEmpty = Annotated[str, Field(min_length=1)]
Line = Annotated[str, Field(pattern=r"^[^\r\n]*\S[^\r\n]*$")]
Metric = Literal["word_accuracy", "one_minus_ned"]
_NAME = re.compile(r"[a-z0-9_]+/[a-z0-9_-]+")
PACKS = Path(__file__).resolve().parents[1] / "packs"


class ProtocolError(ValueError):
    """A protocol is invalid or cannot be found; `errors` lists every problem."""

    def __init__(self, errors: list[str], source: str | None = None) -> None:
        self.errors = errors
        where = f"{source}: " if source else ""
        super().__init__(where + "; ".join(errors))


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Problems(ValueError):
    """Several independent problems, each `field: message`, reported apart."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("; ".join(problems))


class Normalization(_Strict):
    """Applied to predictions and labels before the metrics."""

    lowercase: bool = True
    keep: NonEmpty | None = "a-z0-9"
    """Characters kept, as the inside of a regular expression class; `None` keeps all."""

    @model_validator(mode="after")
    def _compiles(self) -> Normalization:
        if self.keep is not None:
            if "[" in self.keep or "]" in self.keep or self.keep.startswith("^"):
                raise ValueError("keep: one character class, without '[', ']' or a leading '^'")
            try:
                re.compile(f"[^{self.keep}]")
            except re.error as exc:
                raise ValueError(f"keep: not a character class: {exc}") from None
        return self


class Group(_Strict):
    """A group of datasets in the table."""

    title: Line
    average: bool = True
    """`False`: the datasets of the group are reported, but the group has no average."""


class DatasetEntry(_Strict):
    """One evaluated dataset split, in table order."""

    name: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]
    """Column name in the table, for example `IIIT5K`; also the name of its predictions file, so
    letters, digits, `.`, `_` and `-` only, starting with a letter or a digit."""
    dataset: NonEmpty
    """Pinned card, for example `tysirai/IIIT5K-STR@v1`."""
    split: NonEmpty
    group: NonEmpty
    label_map: dict[str, str] = Field(default_factory=dict)
    """Labels replaced before scoring, for example `{"10": "0"}` for SVHN."""

    @model_validator(mode="after")
    def _pinned(self) -> DatasetEntry:
        try:
            ref = parse_ref(self.dataset)
        except RefError as exc:
            raise ValueError(f"dataset: {exc}") from None
        if ref.kind != "logical" or ref.version in (None, LATEST):
            raise ValueError(f"dataset: pin a version, for example {self.dataset}@v1")
        return self


class Protocol(_Strict):
    """A versioned evaluation protocol."""

    protocol: Literal["protocol/1"] = PROTOCOL_SCHEMA
    name: NonEmpty
    """`<pack>/<name>`, for example `str/benchmark`."""
    version: NonEmpty
    title: Line
    task: NonEmpty
    inputs: dict[str, NonEmpty] = Field(min_length=1)
    """Model input to the media of the dataset that feeds it, for example `{"images": "image"}`."""
    target: NonEmpty
    """Layer of the dataset that holds the label."""
    prediction: NonEmpty
    """Output of the model that is scored, for example `text:labels`."""
    preprocessing: Line
    normalization: Normalization = Field(default_factory=Normalization)
    metrics: list[Metric] = Field(min_length=1)
    primary: Metric
    groups: dict[str, Group] = Field(min_length=1)
    datasets: list[DatasetEntry] = Field(min_length=1)
    notes: list[Line] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> Protocol:
        problems = []
        if not _NAME.fullmatch(self.name):
            problems.append(f"name: expected '<pack>/<name>', got {self.name!r}")
        try:
            check_version(self.version)
        except RefError as exc:
            problems.append(f"version: {exc}")
        if self.primary not in self.metrics:
            problems.append(f"primary: {self.primary!r} is not in metrics")
        names = [d.name.casefold() for d in self.datasets]  # also file names: ignore case
        repeated = sorted({d.name for d in self.datasets if names.count(d.name.casefold()) > 1})
        if repeated:
            problems.append(f"datasets: names {repeated} are repeated")
        for i, entry in enumerate(self.datasets):
            if entry.group not in self.groups:
                problems.append(f"datasets.{i}.group: {entry.group!r} is not a group")
        empty = sorted(set(self.groups) - {d.group for d in self.datasets})
        if empty:
            problems.append(f"groups: {empty} have no dataset")
        if problems:
            raise _Problems(problems)
        return self

    @property
    def ref(self) -> str:
        """`<name>@<version>`, as runs record it."""
        return f"{self.name}@{self.version}"

    def check_datasets(self, catalogs: list[Path] | None = None) -> list[str]:
        """Problems of the datasets against their cards: card, split, target and inputs."""
        problems = []
        for entry in self.datasets:
            try:
                card = find_card(entry.dataset, catalogs).card
            except CatalogError as exc:
                problems.append(f"{entry.name}: {exc}")
                continue
            if entry.split not in card.splits:
                problems.append(f"{entry.name}: {card.name} has no split {entry.split!r}")
            if self.target not in card.layers:
                problems.append(f"{entry.name}: {card.name} has no layer {self.target!r}")
            missing = sorted(set(self.inputs.values()) - set(card.samples.media))
            if missing:
                problems.append(f"{entry.name}: {card.name} has no media {missing}")
        return problems

    def score(self, entry: DatasetEntry, predictions: list[str], labels: list[str]) -> TextScores:
        """Scores of one dataset: labels fixed by `label_map`, then normalized, then scored."""
        from tysirai.eval.metrics.text import score_texts

        fixed = [entry.label_map.get(t, t) for t in labels]
        norm = self.normalization
        return score_texts(predictions, fixed, lowercase=norm.lowercase, keep=norm.keep)

    def averages(self, scores: dict[str, TextScores]) -> dict[str, dict[str, float]]:
        """Per averaged group: the unweighted mean of each metric over its datasets, and the
        mean weighted by the number of samples (`<metric>_weighted`). Every dataset of the
        group must be scored."""
        result: dict[str, dict[str, float]] = {}
        for key, group in self.groups.items():
            if not group.average:
                continue
            members = [d.name for d in self.datasets if d.group == key]
            missing = sorted(set(members) - set(scores))
            if missing:
                raise ProtocolError([f"group {key!r}: no scores for {missing}"], self.ref)
            total = sum(scores[m].n for m in members)
            values: dict[str, float] = {}
            for metric in self.metrics:
                per = [getattr(scores[m], metric) for m in members]
                values[metric] = sum(per) / len(per)
                values[f"{metric}_weighted"] = (
                    sum(getattr(scores[m], metric) * scores[m].n for m in members) / total
                )
            result[key] = values
        return result

    @classmethod
    def parse(cls, data: Any, source: str | None = None) -> Protocol:
        """Validate protocol data; every problem is listed with its field path."""
        if not isinstance(data, dict):
            raise ProtocolError(["the protocol must be a mapping"], source)
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            errors: list[str] = []
            for e in exc.errors():
                where = ".".join(str(p) for p in e["loc"])
                found = e.get("ctx", {}).get("error")
                if isinstance(found, _Problems):
                    errors += [f"{where}.{p}" if where else p for p in found.problems]
                else:
                    errors.append(f"{where or '<root>'}: {e['msg']}")
            raise ProtocolError(errors, source) from None

    @classmethod
    def load(cls, path: str | Path) -> Protocol:
        """Read a protocol file."""
        path = Path(path)
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            raise ProtocolError([f"cannot read the protocol: {exc}"], str(path)) from None
        return cls.parse(data, source=str(path))


def protocol_path(name: str) -> Path:
    """The file of `<pack>/<name>@<version>` in the packs."""
    base, sep, version = name.partition("@")
    if not sep or not _NAME.fullmatch(base):
        raise ProtocolError([f"expected '<pack>/<name>@v1', got {name!r}"])
    try:
        check_version(version)
    except RefError as exc:
        raise ProtocolError([str(exc)]) from None
    pack, rest = base.split("/", 1)
    return PACKS / pack / "protocols" / f"{rest}-{version}.yaml"


def load_protocol(name: str) -> Protocol:
    """Load `<pack>/<name>@<version>`, for example `str/benchmark@v1`."""
    path = protocol_path(name)
    if not path.is_file():
        raise ProtocolError([f"protocol {name} not found"])
    protocol = Protocol.load(path)
    if protocol.ref != name:
        raise ProtocolError([f"{path.name} describes {protocol.ref}, not {name}"], str(path))
    return protocol
