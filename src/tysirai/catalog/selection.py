"""Some samples of a split, chosen by a rule: by the values of layers, and by parts of a share.

A selection is written after the name of the split, so it is recorded and compared like one:
`all?parts=train:0.8,test:0.2&seed=1&part=test&where.age=18..90`. The part of a sample comes from a
hash of the seed and of its id, or of the id of its cluster (patient, subject), so it is the same
on every computer, does not depend on the other samples, and a cluster is never divided. The sizes
of the parts are therefore close to the shares, not equal to them. A sample whose file is identical
to one of an earlier part is then left out (`Selection.divide`).

`each=ages,boxes` makes a sample of each item of these lists, such as the persons of a photo; its id
is that of the photo with `#0`, `#1` and so on.

Built on: hashlib, urllib.parse.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import parse_qsl, urlencode

__all__ = ["Range", "Selection", "split_name", "whole_id"]

Range = tuple[float, float]
_PART = re.compile(r"[A-Za-z][A-Za-z0-9_-]*")


@dataclass(frozen=True)
class Selection:
    where: dict[str, Range | frozenset[str]] = field(default_factory=dict)
    """Layer to its lowest and highest value, or to its values."""
    parts: dict[str, float] = field(default_factory=dict)
    seed: int = 0
    part: str | None = None
    each: tuple[str, ...] = ()
    """Layers with a list per sample: each item becomes a sample."""

    @classmethod
    def read(
        cls, where: Mapping[str, Any], parts: Mapping[str, Any], seed: int, each: Sequence[str] = ()
    ) -> Selection:
        """The selection that a protocol writes, without a part. Raises `ValueError`."""
        rules: dict[str, Range | frozenset[str]] = {}
        for layer, value in where.items():
            values = value if isinstance(value, list) else [value]
            numbers = [v for v in values if isinstance(v, int | float) and not isinstance(v, bool)]
            if len(numbers) == len(values) == 2:
                low, high = float(values[0]), float(values[1])
                if not low <= high:
                    raise ValueError(f"where.{layer}: the lowest value is first, got {value}")
                rules[layer] = (low, high)
            elif len(numbers) == len(values) == 1:
                rules[layer] = (float(values[0]), float(values[0]))
            elif values and all(isinstance(v, str) for v in values):
                rules[layer] = frozenset(values)
            else:
                raise ValueError(
                    f"where.{layer}: write [lowest, highest], or one or more names, got {value}"
                )
        shares = {str(name): float(share) for name, share in parts.items()}
        if wrong := [n for n in shares if not _PART.fullmatch(n)]:
            raise ValueError(f"parts: {wrong}: a name has letters, digits, - and _")
        total = math.fsum(shares.values())
        if shares and (not all(s > 0 for s in shares.values()) or not total <= 1 + 1e-9):
            raise ValueError(f"parts: each share is above 0 and their sum at most 1, got {shares}")
        if wrong := [name for name in each if not name or "," in name]:
            raise ValueError(f"each: {wrong}: name layers")
        return cls(rules, shares, seed, each=tuple(dict.fromkeys(each)))

    def __str__(self) -> str:
        items = [("each", ",".join(self.each))] if self.each else []
        if self.part is not None:
            items += [
                ("parts", ",".join(f"{name}:{share!r}" for name, share in self.parts.items())),
                ("seed", str(self.seed)),
                ("part", self.part),
            ]
        for layer, rule in sorted(self.where.items()):
            if isinstance(rule, tuple):
                items.append(
                    (f"where.{layer}", "..".join(repr(v).removesuffix(".0") for v in rule))
                )
            else:
                items += [(f"where.{layer}", f"={value}") for value in sorted(rule)]
        return urlencode(items, safe=":,.=")

    def takes(self, group: str) -> bool:
        """Whether a sample, or the cluster that it is in, is in the part."""
        return self.part is None or self.part_of(group) == self.part

    def part_of(self, group: str) -> str | None:
        """The part of a sample, or of its cluster; None when the shares do not reach 1."""
        digest = hashlib.sha256(f"{self.seed}\n{group}".encode()).digest()
        at, end = int.from_bytes(digest[:8]) / 2**64, 0.0
        for name, share in self.parts.items():
            end += share
            if at < end:
                return name
        return None

    def divide(
        self, groups: Sequence[str], contents: Sequence[str | None]
    ) -> tuple[list[str | None], dict[str, int]]:
        """The part of each sample, and by part how many are left out because their file, which
        `contents` tells, is identical to one of an earlier part."""
        order = {name: i for i, name in enumerate(self.parts)}
        parts = [self.part_of(group) for group in groups]
        first: dict[str, int] = {}
        for part, content in zip(parts, contents, strict=True):
            if part is not None and content is not None:
                first[content] = min(order[part], first.get(content, order[part]))
        lost: dict[str, int] = {}
        for i, (part, content) in enumerate(zip(parts, contents, strict=True)):
            if part is not None and content is not None and first[content] < order[part]:
                parts[i] = None
                lost[part] = lost.get(part, 0) + 1
        return parts, lost

    def fits(self, row: Mapping[str, Any]) -> bool:
        """Whether the layers of a sample have the values; a sample without one does not fit."""
        for layer, rule in self.where.items():
            value = row[layer]
            if value is None:
                return False
            if isinstance(rule, tuple):
                if isinstance(value, str | bool) or not rule[0] <= value <= rule[1]:
                    return False
            elif str(value) not in rule:
                return False
        return True

    def apart(self, other: Selection | None) -> bool:
        """Whether no sample of one split can be in both selections, by their rules alone."""
        if other is None:
            return False
        cut = (self.parts, self.seed) == (other.parts, other.seed)
        if cut and None not in (self.part, other.part) and self.part != other.part:
            return True
        if self.each or other.each:  # two persons with other values can be in one photo
            return False
        for layer in self.where.keys() & other.where.keys():
            a, b = self.where[layer], other.where[layer]
            if isinstance(a, tuple) and isinstance(b, tuple):
                if a[1] < b[0] or b[1] < a[0]:
                    return True
            elif isinstance(a, frozenset) and isinstance(b, frozenset) and not a & b:
                return True
        return False


def split_name(text: str) -> tuple[str, Selection | None]:
    """The name of the split, and what is chosen of it: the text that `str` of a selection gives."""
    base, _, rule = text.partition("?")
    if not rule:
        return base, None
    where: dict[str, Any] = {}
    given: dict[str, str] = {}
    try:
        for key, value in parse_qsl(rule, strict_parsing=True):
            layer = key.removeprefix("where.")
            if layer == key:
                given[key] = value
            elif value.startswith("="):
                where.setdefault(layer, []).append(value[1:])
            else:
                low, _, high = value.partition("..")
                where[layer] = [float(low), float(high)]
        shares = dict(p.split(":") for p in given.pop("parts", "").split(",") if p)
        seed, part = int(given.pop("seed", "0")), given.pop("part", None)
        each = [name for name in given.pop("each", "").split(",") if name]
        made = Selection.read(where, shares, seed, each)
        if given or (part is not None and part not in made.parts) or (shares and part is None):
            raise ValueError("unknown or missing part")
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"split {text!r}: {exc}") from None
    return base, replace(made, part=part)


def whole_id(sample_id: str) -> str:
    """The id of the sample that has the item `sample_id` in one of its lists (`each`)."""
    return re.sub(r"#[0-9]+$", "", sample_id)
