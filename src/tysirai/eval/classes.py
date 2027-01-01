"""The classes of a model of another library, matched with those of a protocol (#1162).

Such a model has its own order and its own names of the classes, or no names at all (`timm`). The
classes are matched by name, never by their position without a message:

1. Upper and lower case, `_` and `-` do not count, and neither does a WordNet number in front
   (`n01440764 tench`).
2. A name of the model with commas is a list of synonyms (`tench, Tinca tinca`). The first one goes
   before the others.
3. Classes with one name (ImageNet has two `crane`) are told apart by their number, only when all
   other classes have the same number in both.

The user gives a mapping when the names differ, or `same-order` when the model has none.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final, Literal

__all__ = ["SAME_ORDER", "ClassesError", "Match", "match_classes"]

SAME_ORDER: Final = "same-order"
SHOWN = 10
"""Classes named in a message."""


class ClassesError(ValueError):
    """The classes of the model and of the protocol do not match."""


@dataclass(frozen=True)
class Match:
    """Which score of the model belongs to each class of the protocol."""

    order: tuple[int, ...]
    """Number of the class of the model, for each class of the protocol."""
    matched: Literal["name", "mapping", "same-order"]
    by_number: tuple[str, ...] = ()
    """Classes of the protocol whose name did not decide."""
    left_out: int = 0
    """Classes of the model that the protocol does not have."""


def _plain(name: str) -> str:
    name = re.sub(r"^n\d{8}\s+", "", name.strip())
    return " ".join(re.sub(r"[_-]+", " ", name.casefold()).split())


def _ways(names: Sequence[str]) -> dict[int, list[str]]:
    """The names of each class of the model: as it is written, then its synonyms in order."""
    return {j: [_plain(n), *(_plain(part) for part in n.split(","))] for j, n in enumerate(names)}


def _candidates(wanted: str, ways: Mapping[int, list[str]]) -> set[int]:
    """The classes that can be `wanted`: those of the best kind of match."""
    plain = _plain(wanted)
    return (
        {j for j, (whole, *_) in ways.items() if whole == plain}
        or {j for j, (_, first, *_) in ways.items() if first == plain}
        or {j for j, parts in ways.items() if plain in parts}
    )


def _listed(names: Sequence[str]) -> str:
    more = len(names) - SHOWN
    return ", ".join(map(repr, names[:SHOWN])) + (f" and {more} more" if more > 0 else "")


def _given(
    classes: Sequence[str], names: Sequence[str] | None, size: int, mapping: Mapping[str, str | int]
) -> dict[int, int]:
    """The mapping of the user as numbers."""
    if not mapping:
        raise ClassesError("classes: the mapping is empty")
    if unknown := [str(k) for k in mapping if k not in classes]:
        raise ClassesError(f"classes: the protocol has no class {_listed(unknown)}")
    found: dict[int, int] = {}
    for key, value in mapping.items():
        if isinstance(value, int) and not isinstance(value, bool):
            if not 0 <= value < size:
                raise ClassesError(f"classes: {key!r}: {value} is not in 0 to {size - 1}")
            found[classes.index(key)] = value
            continue
        if names is None:
            raise ClassesError(
                f"classes: {key!r}: the model has no names of its classes; give a number"
            )
        same = [j for j, name in enumerate(names) if name == value]
        same = same or [j for j, name in enumerate(names) if _plain(name) == _plain(str(value))]
        if len(same) != 1:
            why = f"the numbers {same} have this name; give one" if same else "the model has none"
            raise ClassesError(f"classes: {key!r}: {value!r}: {why}")
        found[classes.index(key)] = same[0]
    if len({*found.values()}) < len(found):
        raise ClassesError("classes: two classes of the protocol have the same class of the model")
    return found


def match_classes(
    classes: Sequence[str],
    names: Sequence[str] | None,
    size: int,
    given: Mapping[str, str | int] | str | None = None,
) -> Match:
    """Match the `classes` of a protocol with a model that gives `size` scores, with its `names`
    in their order if it has any. `given` is the mapping of the user, from the class of the
    protocol to the name or the number of that of the model, or `same-order`."""
    if names is not None and len(names) != size:
        raise ClassesError(f"the model has {len(names)} names for {size} classes")
    if isinstance(given, str):
        if given != SAME_ORDER:
            raise ClassesError(f"classes: a mapping or {SAME_ORDER!r}, got {given!r}")
        return _same_order(classes, names, size)
    order = {} if given is None else _given(classes, names, size, given)
    if names is None and len(order) < len(classes):
        raise ClassesError(
            f"the model has {size} classes without names, and the protocol {len(classes)}: "
            f"give classes as a mapping to their numbers, or {SAME_ORDER!r} when they have the "
            "same order"
        )
    free = {j: way for j, way in _ways(names or ()).items() if j not in order.values()}
    open_ = {i: _candidates(c, free) for i, c in enumerate(classes) if i not in order}
    certain = {i: next(iter(found)) for i, found in open_.items() if len(found) == 1}
    times = [*certain.values()]
    certain = {i: j for i, j in certain.items() if times.count(j) == 1}
    order |= certain
    left = [i for i in open_ if i not in certain]
    missing = [classes[i] for i in left if not open_[i]]
    unused = [(names or ())[j] for j in free if j not in certain.values()]
    if missing:
        raise ClassesError(
            f"the model has no class {_listed(missing)}; its classes without a partner: "
            f"{_listed(unused) or 'none'}. Give classes={{{missing[0]!r}: <name or number of the "
            "class of the model>, ...}"
        )
    # Any name of the class at this number counts: `cardigan` also fits `Cardigan, Welsh corgi`.
    by_number = all(i == j for i, j in order.items()) and all(
        _plain(classes[i]) in free.get(i, ()) for i in left
    )
    if left and not by_number:
        raise ClassesError(
            f"several classes fit {_listed([classes[i] for i in left])}; give classes="
            f"{{{classes[left[0]]!r}: {min(open_[left[0]])}, ...}} with their numbers in the model"
        )
    order |= {i: i for i in left}
    if size > len(classes) and given is None:
        raise ClassesError(
            f"the model has {size} classes, and the protocol {len(classes)}. To leave out the "
            f"others, give a mapping, for example classes={{{classes[0]!r}: {order[0]}}}"
        )
    return Match(
        tuple(order[i] for i in range(len(classes))),
        "name" if given is None else "mapping",
        tuple(classes[i] for i in left),
        size - len(classes),
    )


def _same_order(classes: Sequence[str], names: Sequence[str] | None, size: int) -> Match:
    if size != len(classes):
        raise ClassesError(
            f"{SAME_ORDER}: the model has {size} classes, and the protocol {len(classes)}"
        )
    ways = _ways(names or ())
    found = {i: _candidates(c, ways) for i, c in enumerate(classes)}
    if other := [classes[i] for i, fit in found.items() if fit and i not in fit]:
        raise ClassesError(
            f"{SAME_ORDER}: the names of the model show another order, for {_listed(other)}"
        )
    return Match(tuple(range(size)), SAME_ORDER)
