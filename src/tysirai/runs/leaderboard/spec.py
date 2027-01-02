"""Board specifications (`board/1`): which models, on which protocol, ranked how.

    board: board/1
    name: str
    title: Scene text recognition
    protocol: str/benchmark@v1
    primary: {metric: word_accuracy, aggregate: mean_over_datasets}
    statistics: {confidence: 0.95, resamples: 1000, seed: 0}   # optional, these defaults
    models:
      - tysirai/CRNN-STR@v1

A board on several protocols lists them in `protocols` instead, each with `average` (whether
its datasets enter the primary value; default true):

    protocols:
      - {ref: age/fg-net@v1}
      - {ref: age/appa-real@v1, average: false}   # shown, not ranked
    primary: {metric: mae, aggregate: mean_over_protocols}

On such a board an entry of `models` can also be a mapping, with one model per protocol: a row
made of several models, such as the five probes of a cross-validation (each scored on the fold
it was not trained on). The row has the name of the model of the first protocol:

    models:
      - brain/figshare@v1: tysirai/BiomedCLIP-Figshare@v1
        brain/figshare-fold2@v1: tysirai/BiomedCLIP-Figshare-fold2@v1

`regimes` says what each row was trained on, for the filter of the board page; a row that no
list names has an unknown regime, and the rank does not depend on it:

    regimes:
      synthetic: [tysirai/CRNN-STR@v1]
      zero-shot: [tysirai/Qwen3-VL-2B-STR@v1]

A board is generated from runs by its specification, never edited.
Every model is pinned to a version; the protocols are pinned to a version too. `primary` names
the metric that ranks the rows and how it is aggregated: `mean_over_datasets` is the
unweighted mean over the datasets of the averaged groups of the averaged protocols;
`mean_over_protocols` is the unweighted mean over the averaged protocols of the mean over the
datasets of their averaged groups (one protocol with five datasets weighs as one with one).
The rows are ranked highest first, or lowest first for an error metric (`direction: lower` on
its metric card).
`statistics` sets the bootstrap of the confidence intervals and rank groups
(`tysirai.eval.stats`).

Built on: pydantic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from tysirai.core.schema import load_yaml
from tysirai.eval.metrics.card import cards_named
from tysirai.hosts.names import COMMIT, RefError, check_version, parse_ref

__all__ = [
    "BOARD_SCHEMA",
    "BoardError",
    "BoardProtocol",
    "BoardSpec",
    "Primary",
    "Statistics",
    "load_board",
]

BOARD_SCHEMA: Literal["board/1"] = "board/1"


class BoardError(ValueError):
    """A board specification is invalid, or a board cannot be built from the runs."""

    def __init__(self, errors: list[str], source: str | None = None) -> None:
        self.errors = errors
        where = f"{source}: " if source else ""
        super().__init__(where + "; ".join(errors))


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Primary(_Strict):
    """The value that ranks the rows: a metric of the protocol and its aggregation."""

    metric: Annotated[str, Field(min_length=1)]
    aggregate: Literal["mean_over_datasets", "mean_over_protocols"] = "mean_over_datasets"

    @field_validator("metric")
    @classmethod
    def _has_a_card(cls, metric: str) -> str:
        # the direction of the ranking comes from the card: without one it would be a guess
        if not cards_named(metric):
            raise ValueError(f"{metric!r} has no metric card, so its direction is not known")
        return metric

    @property
    def lower_is_better(self) -> bool:
        """From the metric card (`direction: lower`)."""
        return any(c.direction == "lower" for c in cards_named(self.metric))


class Statistics(_Strict):
    """Bootstrap of the intervals and rank groups: confidence level, resamples and seed."""

    confidence: Annotated[float, Field(gt=0.5, lt=1)] = 0.95
    resamples: Annotated[int, Field(ge=100, le=100_000)] = 1000
    seed: Annotated[int, Field(ge=0)] = 0

    @model_validator(mode="after")
    def _enough_resamples(self) -> Statistics:
        # the smallest p value is 1 / (resamples + 1): above 1 - confidence no rows can differ
        if (self.resamples + 1) * (1 - self.confidence) < 1 - 1e-9:
            raise ValueError(
                f"{self.resamples} resamples cannot separate rows at confidence "
                f"{self.confidence}: raise `resamples` to 1 / (1 - confidence) or more"
            )
        return self


def _pinned(value: str) -> str:
    if "@" not in value:
        raise ValueError(f"the protocol must be pinned to a version, got {value!r}")
    return value


def _names(models: list[str | dict[str, str]]) -> list[str]:
    """The models of the entries; a model that a row uses on several protocols counts once."""
    return [n for m in models for n in ([m] if isinstance(m, str) else dict.fromkeys(m.values()))]


class BoardProtocol(_Strict):
    """One protocol of a board on several protocols."""

    ref: Annotated[str, Field(min_length=1)]
    """Protocol with its version, for example `age/fg-net@v1`."""
    average: bool = True
    """Whether its datasets enter the primary value; if not, they are only shown."""

    _ref_pinned = field_validator("ref")(_pinned)


class BoardSpec(_Strict):
    """A versioned board specification."""

    board: Literal["board/1"] = BOARD_SCHEMA
    name: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")]
    title: Annotated[str, Field(min_length=1)]
    protocol: Annotated[str, Field(min_length=1)] | None = None
    """Protocol with its version, for example `str/benchmark@v1`."""
    protocols: list[BoardProtocol] | None = Field(default=None, min_length=1)
    """Several protocols, in table order; in place of `protocol`."""
    primary: Primary
    data_variant: Annotated[str, Field(min_length=1)] | None = None
    """If given, only runs that read every dataset from this variant of its card (for example
    `release`, the official images) make rows."""
    statistics: Statistics = Statistics()
    sample_ids: Literal["sha256"] | None = None
    """If `sha256`, the published predictions name each sample by the SHA-256 (hex) of
    `<card name>/<sample id>` (`UTKFace/part1/10_0_0_20170104013211746.jpg`) in place of
    its file name, which can hold labels; anyone with the release computes the same ids."""
    models: list[str | dict[str, str]] = Field(min_length=1)
    """Published models, each pinned to a version (`org/name@v1`), distinct ignoring case; or one
    model per protocol for a row made of several."""
    outside: list[str] | None = Field(default=None, min_length=1)
    """Models of other libraries, each pinned to its full commit (`org/name@<commit>`): one row per
    model, marked as such, whose training data is unknown."""
    regimes: dict[Literal["synthetic", "real", "zero-shot"], list[str]] | None = None
    """What the rows were trained on, by the name of their row: synthetic data, real data (alone
    or with synthetic data), or nothing for the task of the board (`zero-shot`)."""

    @field_validator("protocol")
    @classmethod
    def _protocol_pinned(cls, value: str | None) -> str | None:
        return None if value is None else _pinned(value)

    @model_validator(mode="after")
    def _one_protocol_field(self) -> BoardSpec:
        if (self.protocol is None) == (self.protocols is None):
            raise ValueError("give either protocol or protocols")
        if self.protocols is not None:
            refs = [p.ref for p in self.protocols]
            if len(set(refs)) != len(refs):
                raise ValueError(
                    f"repeated protocols: {sorted({r for r in refs if refs.count(r) > 1})}"
                )
            if not any(p.average for p in self.protocols):
                raise ValueError("no protocol is averaged, so nothing ranks the rows")
        return self

    @property
    def entries(self) -> list[BoardProtocol]:
        """The protocols of the board (one for `protocol`)."""
        if self.protocols is not None:
            return list(self.protocols)
        assert self.protocol is not None
        return [BoardProtocol(ref=self.protocol)]

    @property
    def rows(self) -> list[dict[str, str]]:
        """The model of each protocol, per row, in the order of the protocols."""
        refs = [p.ref for p in self.entries]
        models = [*self.models, *(self.outside or [])]
        return [{r: m if isinstance(m, str) else m[r] for r in refs} for m in models]

    @property
    def model_names(self) -> list[str]:
        """Every model of the board, in table order, those of other libraries last."""
        return [*_names(self.models), *(self.outside or [])]

    @model_validator(mode="after")
    def _one_model_per_protocol(self) -> BoardSpec:
        refs = {p.ref for p in self.entries}
        problems = [
            f"models: a row names a model for {sorted(m)}, the protocols are {sorted(refs)}"
            for m in self.models
            if not isinstance(m, str) and set(m) != refs
        ]
        if problems:
            raise ValueError("; ".join(problems))
        named = [m for models in (self.regimes or {}).values() for m in models]
        if repeated := sorted({m for m in named if named.count(m) > 1}):
            raise ValueError(f"regimes: models with several regimes: {repeated}")
        if unknown := sorted(set(named) - {next(iter(r.values())) for r in self.rows}):
            raise ValueError(f"regimes: no row of the board has the name {unknown}")
        return self

    @field_validator("models")
    @classmethod
    def _models_pinned(cls, value: list[str | dict[str, str]]) -> list[str | dict[str, str]]:
        problems = []
        names = _names(value)
        for name in names:
            try:
                ref = parse_ref(name)
            except RefError as exc:
                problems.append(str(exc))
                continue
            if ref.kind == "logical" and COMMIT.fullmatch(ref.version or ""):
                problems.append(f"{name!r} is a model of another library: name it in `outside`")
                continue
            if ref.kind != "logical" or ref.version is None:
                problems.append(f"{name!r} is not a published model pinned to a version")
                continue
            try:
                check_version(ref.version)
            except RefError:
                problems.append(f"{name!r}: the version must be a tag such as v1")
        lowered = [n.lower() for n in names]  # output paths must differ on any file system
        repeated = sorted({n for n in names if lowered.count(n.lower()) > 1})
        if repeated:
            problems.append(f"repeated models: {repeated}")
        if problems:
            raise ValueError("; ".join(problems))
        return value

    @field_validator("outside")
    @classmethod
    def _outside_pinned(cls, value: list[str] | None) -> list[str] | None:
        problems = []
        for name in value or []:
            try:
                ref = parse_ref(name)
            except RefError as exc:
                problems.append(str(exc))
                continue
            if ref.kind == "file":
                problems.append(
                    f"{name!r} is a folder of this computer, which nobody else can load: it can "
                    "be evaluated, and a board needs a repository"
                )
            elif ref.kind != "logical" or not COMMIT.fullmatch(ref.version or ""):
                problems.append(f"{name!r}: expected org/name@<the full commit, 40 characters>")
        lowered = [n.lower() for n in value or []]
        if len(set(lowered)) < len(lowered):
            problems.append("a model is named twice")
        if problems:
            raise ValueError("; ".join(problems))
        return value

    @classmethod
    def parse(cls, data: Any, source: str | None = None) -> BoardSpec:
        """Validate a specification; every problem is listed with its field path."""
        if not isinstance(data, dict):
            raise BoardError(["the specification must be a mapping"], source)
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            problems = [
                f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}"
                for e in exc.errors()
            ]
            raise BoardError(problems, source) from None


def load_board(path: str | Path) -> BoardSpec:
    """Read and validate a board specification file."""
    path = Path(path)
    try:
        data = load_yaml(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise BoardError([f"cannot be read: {exc}"], path.name) from None
    return BoardSpec.parse(data, path.name)
