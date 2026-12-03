"""Board specifications (`board/1`): which models, on which protocol, ranked how.

    board: board/1
    name: str
    title: Scene text recognition
    protocol: str/benchmark@v1
    primary: {metric: word_accuracy, aggregate: mean_over_datasets}
    models:
      - tysirai/CRNN-STR@v1

A board is generated from runs by its specification, never edited (TYSIR.md, decision 19).
Every model is pinned to a version; the protocol is pinned to a version too. `primary` names
the metric that ranks the rows and how it is aggregated: `mean_over_datasets` is the
unweighted mean over the datasets of the averaged groups of the protocol.

Built on: pydantic.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from tysirai.hosts.names import RefError, check_version, parse_ref

__all__ = ["BOARD_SCHEMA", "BoardError", "BoardSpec", "Primary", "load_board"]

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
    aggregate: Literal["mean_over_datasets"] = "mean_over_datasets"


class BoardSpec(_Strict):
    """A versioned board specification."""

    board: Literal["board/1"] = BOARD_SCHEMA
    name: Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")]
    title: Annotated[str, Field(min_length=1)]
    protocol: Annotated[str, Field(min_length=1)]
    """Protocol with its version, for example `str/benchmark@v1`."""
    primary: Primary
    models: list[str] = Field(min_length=1)
    """Published models, each pinned to a version (`org/name@v1`), distinct ignoring case."""

    @field_validator("protocol")
    @classmethod
    def _protocol_pinned(cls, value: str) -> str:
        if "@" not in value:
            raise ValueError(f"the protocol must be pinned to a version, got {value!r}")
        return value

    @field_validator("models")
    @classmethod
    def _models_pinned(cls, value: list[str]) -> list[str]:
        problems = []
        for name in value:
            try:
                ref = parse_ref(name)
            except RefError as exc:
                problems.append(str(exc))
                continue
            if ref.kind != "logical" or ref.version is None:
                problems.append(f"{name!r} is not a published model pinned to a version")
                continue
            try:
                check_version(ref.version)
            except RefError:
                problems.append(f"{name!r}: the version must be a tag such as v1")
        lowered = [n.lower() for n in value]  # output paths must differ on any file system
        repeated = sorted({n for n in value if lowered.count(n.lower()) > 1})
        if repeated:
            problems.append(f"repeated models: {repeated}")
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
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise BoardError([f"cannot be read: {exc}"], path.name) from None
    return BoardSpec.parse(data, path.name)
