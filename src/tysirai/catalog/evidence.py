"""Evidence of the license terms that were read: `evidence.yaml` (#739).

A card names a license. The evidence says which page or file was read, when, and the SHA-256 of
the copy that was saved. The copy is never published: it can be under copyright or hold personal
data. The file is not part of the card, so it changes neither the hash of a dataset card (which
is in the id of every run) nor the files of a published model:

    <catalog>/datasets/<name>/evidence.yaml    beside the card of a dataset
    <catalog>/models/<name>/evidence.yaml      of a model, whose card is in its own repository

`scripts/license_evidence.py` saves a copy and prints its entry.

Built on: pydantic, PyYAML.
"""

from __future__ import annotations

import datetime as dt
import re
import urllib.parse
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tysirai.core.schema import load_yaml

__all__ = ["EVIDENCE_FILE", "Evidence", "EvidenceFile", "load_evidence"]

EVIDENCE_FILE = "evidence.yaml"
_COMMIT = re.compile(r"/[0-9a-f]{40}/")


class Evidence(BaseModel):
    """One page or file that was read for one license."""

    model_config = ConfigDict(extra="forbid")

    of: Literal["data", "code", "weights", "training_data"]
    """The license it is about: `data` for a dataset, the three others for a model."""
    kind: Literal["license_file", "web_page", "agreement", "email"]
    url: str | None = None
    """Its public address. An agreement or an email can have none."""
    checked: dt.date
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

    @model_validator(mode="after")
    def _check_url(self) -> Evidence:
        if self.url is None:
            if self.kind in ("license_file", "web_page"):
                raise ValueError(f"url: a {self.kind} needs its address")
            return self
        parts = urllib.parse.urlsplit(self.url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("url: expected an http or https address")
        if parts.username or parts.password:
            raise ValueError("url: an address with a user or a password is not published")
        return self

    @property
    def fixed(self) -> bool:
        """A license file at a full commit SHA, whose content cannot change."""
        return self.kind == "license_file" and _COMMIT.search(self.url or "") is not None


class EvidenceFile(BaseModel):
    """The content of `evidence.yaml`."""

    model_config = ConfigDict(extra="forbid")

    evidence: Literal["evidence/1"]
    card: Annotated[str, Field(pattern=r"^[\w.-]+/[\w.-]+@v[1-9][0-9]*$")]
    """The dataset or the model, with its version."""
    licenses: Annotated[list[Evidence], Field(min_length=1)]


def load_evidence(catalog: str | Path) -> dict[Path, EvidenceFile]:
    """Every `evidence.yaml` of a catalog, by its path. Raises `ValueError` with the problems of
    all of them: a file that is not valid, or that is not in the folder of its card."""
    from tysirai.catalog.cards import CARD_FILE, DatasetCard

    found: dict[Path, EvidenceFile] = {}
    problems: list[str] = []
    root = Path(catalog)
    for path in sorted(root.glob(f"*/*/{EVIDENCE_FILE}")):
        where = path.relative_to(root).as_posix()
        try:
            file = EvidenceFile.model_validate(load_yaml(path.read_text(encoding="utf-8")))
            dataset = path.parts[-3] == "datasets"
            if file.card.partition("@")[0].partition("/")[2] != path.parent.name:
                raise ValueError(f"{file.card} is not the card of this folder")
            if dataset:
                card = DatasetCard.load(path.with_name(CARD_FILE))
                if file.card != f"{card.name}@{card.version}":
                    raise ValueError(f"{file.card}: the card is {card.name}@{card.version}")
            if any((e.of == "data") != dataset for e in file.licenses):
                raise ValueError("a dataset has evidence of its data; a model of its code, weights "
                                 "and training_data")  # fmt: skip
        except (OSError, ValueError, yaml.YAMLError) as exc:
            problems.append(f"{where}: {exc}")
        else:
            found[path] = file
    if problems:
        raise ValueError("\n".join(problems))
    return found
