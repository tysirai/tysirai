"""The overlap reports of a test dataset, read by the leak check (#819, decision 105).

`tysirai data overlap` compares the images of two splits. Its report counts in an evaluation when
it is in the folder `overlaps` beside the card of the test dataset, with the test split as `left`,
and a person has looked at its pairs, removed the wrong ones and set `reviewed` to true:

    <catalog>/datasets/<name>/overlaps/<any name>.json

1. A report that is not reviewed is named and changes nothing.
2. A report made for another version of either dataset is refused: it is named and not used.
3. A reviewed report gives the scored samples that are also in the training data. The run records
   their number and the score without them; its score and its id do not change.
4. No pair is not a proof that there is none, so the check stays `unknown`.

Built on: pydantic, the names of the catalog, the benchmarks.
"""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from tysirai.catalog.names import Names, load_names
from tysirai.catalog.source import CatalogUnavailableError

__all__ = ["Compared", "Report", "Without", "read_reports"]


class _Side(BaseModel):
    dataset: str = Field(pattern=r"^[^\s@]+@[^\s@]+$")
    split: str
    n: int


class _Method(BaseModel):
    name: str
    bits: int
    max_distance: int


class _Pair(BaseModel):
    left: str
    right: str


class Report(BaseModel):
    """What the leak check reads of an `overlap/1` report."""

    overlap: Literal["overlap/1"]
    left: _Side
    right: _Side
    method: _Method
    pairs: list[_Pair]
    reviewed: bool = Field(strict=True)

    @property
    def how(self) -> str:
        return f"{self.method.name}, at most {self.method.max_distance} of {self.method.bits} bits"


def read_reports(paths: Iterable[Path]) -> dict[str, tuple[Report, str]]:
    """The reports by file name, with their SHA-256. Raises `ValueError`."""
    found = {}
    for path in paths:
        data = path.read_bytes()
        try:
            found[path.name] = Report.model_validate_json(data), hashlib.sha256(data).hexdigest()
        except ValidationError as exc:
            raise ValueError(f"{path}: not an overlap report: {exc}") from None
    return found


@dataclass
class Compared:
    """The reports of the scored splits of one test dataset, asked for each training split."""

    tested: str
    """`name@version` of the test dataset."""
    splits: list[str]
    reports: dict[str, tuple[Report, str]]
    samples: set[str] = field(default_factory=set)
    """The test samples found in the training splits asked for."""
    used: dict[str, str] = field(default_factory=dict)
    """The reports that were used, and their SHA-256."""

    def __post_init__(self) -> None:
        try:
            self._names = load_names() if self.reports else Names()
        except CatalogUnavailableError:  # an evaluation may run without the core catalog
            self._names = Names()

    def reason(self, dataset: str, split: str | None, ids: Collection[str] | None = None) -> str:
        """What is known of the test samples and `split` of the training dataset
        `dataset` (`name@version`), or its samples `ids` in any split."""
        parts, compared = [], set()
        for name, (report, sha) in self.reports.items():
            left, right = report.left, report.right
            if left.split not in self.splits or (split is not None and right.split != split):
                continue
            if not self._names.same(right.dataset, dataset):
                continue
            if not self._names.same_version(left.dataset, self.tested) or (
                not self._names.same_version(right.dataset, dataset)
            ):
                parts.append(
                    f"report {name} is refused: it compares {left.dataset} with {right.dataset}"
                )
            elif not report.reviewed:
                parts.append(f"report {name} is not reviewed, so it is not used")
            else:
                found = {p.left for p in report.pairs if ids is None or p.right in ids}
                self.samples |= found
                self.used[name] = sha
                compared.add(left.split)
                result = f"{len(found)} samples are in both" if found else "nothing found"
                parts.append(
                    f"split {left.split} compared by content with its split {right.split} "
                    f"({report.how}): {result}"
                )
        if not compared:
            parts.insert(0, "its samples are not compared")
        elif missing := [s for s in self.splits if s not in compared]:
            parts.append(f"split {', '.join(missing)} is not compared")
        return "; ".join(parts)


class Without(Collection[dict[str, Any]]):
    """The records that name none of `samples`, read again at each pass."""

    def __init__(self, records: Iterable[dict[str, Any]], samples: set[str]) -> None:
        self.records, self.samples = records, samples

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for r in self.records:
            if self.samples.isdisjoint(r.get("samples", [r.get("sample_id")])):
                yield r

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def __contains__(self, record: object) -> bool:
        return any(r == record for r in self)
