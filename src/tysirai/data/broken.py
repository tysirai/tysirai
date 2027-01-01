"""The error for a sample whose file cannot be read: it names the dataset, the split and the
sample. The error of a decoder ("image file is truncated") says none of them.

    try:
        batch = data[3:7]
    except Exception as exc:
        raise_named(exc, data, range(3, 7), Place.of(card, "train"))
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any, NoReturn

from tysirai.catalog.cards import DatasetCard
from tysirai.data.images import ImageDepthError

__all__ = [
    "SOMEWHERE",
    "BrokenSampleError",
    "Place",
    "broken",
    "each_row",
    "hides_names",
    "raise_named",
]


class BrokenSampleError(RuntimeError):
    """A sample cannot be read. The error of the reader is attached: as `__cause__`, or for a card
    with hidden file names as `__context__` only, which a traceback does not print."""


def hides_names(card: DatasetCard) -> bool:
    """Whether the card hides the names of its files."""
    return card.files is not None and card.files.names == "hidden"


@dataclass(frozen=True)
class Place:
    """Where samples come from, for the message."""

    where: str
    hidden: bool = False
    """The card hides the names of its files. The id of a sample can be such a name, and so can
    the text of an error: the message has the row and the type of the error in their place."""

    @classmethod
    def of(cls, card: DatasetCard, split: str) -> Place:
        return cls(f"{card.name}@{card.version} {split}", hides_names(card))

    @classmethod
    def any_of(cls, places: Iterable[Place]) -> Place:
        """For the rows of several splits: which of them has the row is not known."""
        places = list(dict.fromkeys(places)) or [SOMEWHERE]
        return cls(" or ".join(p.where for p in places), any(p.hidden for p in places))


SOMEWHERE = Place("the data")
"""For rows that a caller gives without their card."""


def broken(exc: Exception, sample: Any, row: int, place: Place) -> NoReturn:
    """Raise the error for `sample`, in the row `row` of the data, in place of `exc`. An error that
    is not about the file (a missing package, no memory) or that has the name stays as it is."""
    if isinstance(exc, ImportError | MemoryError | ImageDepthError | BrokenSampleError):
        raise exc
    name = f"row {row}" if place.hidden or sample is None else f"sample {sample}"
    why = type(exc).__name__ + ("" if place.hidden or not str(exc) else f": {exc}")
    named = BrokenSampleError(f"{place.where}, {name}: cannot be read ({why})")
    raise named from (None if place.hidden else exc)


def raise_named(exc: Exception, data: Any, rows: Iterable[int], place: Place) -> NoReturn:
    """After a read of `rows` gave `exc`: raise the error for the first one that cannot be read
    alone, or `exc` itself when there is none."""
    rows = list(rows)
    given = ImportError | MemoryError | ImageDepthError | BrokenSampleError
    if isinstance(exc, given) or any(not 0 <= i < len(data) for i in rows):
        raise exc
    for i in rows:
        try:
            data[i]
        except Exception as found:
            known = "sample_id" in data.column_names
            sample = data.select_columns(["sample_id"])[i]["sample_id"] if known else None
            broken(found, sample, i, place)
    raise exc


def each_row(data: Any, place: Place) -> Iterator[Any]:
    """The rows of `data`, one after the other."""
    rows = iter(data)
    for i in range(len(data)):
        try:
            row = next(rows)
        except Exception as exc:
            raise_named(exc, data, [i], place)
        yield row
