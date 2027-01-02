"""Port types, semantic tags and units of work.

A port type has a structural part (kind, symbolic shape, dtype), used to check that two
ports can be bound, and a semantic tag (`cls.label`, `age.real`, `text.labels`), used by
the evaluator to select metrics. `B` is always the batch dimension and counts units of work.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

ELLIPSIS = "..."
"""A dimension written `...` matches any number of dimensions."""

UNITS: set[str] = {"sample", "face", "patch", "tile", "frame", "step", "token"}
"""Units of work that the batch dimension `B` can count; `register_unit` adds one."""

_SEMANTIC_TAGS: set[str] = {
    # generic inputs and intermediate values
    "image", "volume", "video", "text", "chat", "face", "features",
    # classification
    "cls.logits", "cls.probs", "cls.label",
    # age estimation
    "age.real", "age.dist", "age.group",
    # text recognition
    "text.labels", "text.logits",
    # segmentation
    "seg.mask", "seg.probs", "seg.uncertainty",
    # detection
    "det.boxes", "det.scores", "det.labels",
    # multi-label classification: one score or one 0/1 label per class, (B, K)
    "multilabel.logits", "multilabel.probs", "multilabel.labels",
    # face analysis
    "face.boxes", "face.landmarks", "face.embedding", "id.label", "id.score",
}  # fmt: skip


class PortTypeError(ValueError):
    """Two ports cannot be bound."""


def register_tag(tag: str) -> str:
    """Add a semantic tag to the registry and return it."""
    if not tag or tag != tag.strip() or " " in tag:
        raise ValueError(f"invalid semantic tag {tag!r}")
    _SEMANTIC_TAGS.add(tag)
    return tag


def register_unit(name: str) -> str:
    """Add a unit of work, for example `object`, and return it."""
    if not name or name != name.strip() or " " in name:
        raise ValueError(f"invalid unit {name!r}")
    UNITS.add(name)
    return name


def is_known_tag(tag: str) -> bool:
    """Return True if the semantic tag is registered."""
    return tag in _SEMANTIC_TAGS


def known_tags() -> frozenset[str]:
    """All registered semantic tags."""
    return frozenset(_SEMANTIC_TAGS)


Dim = str | int


@dataclass(frozen=True)
class Port:
    """Base class of port types."""

    dims: tuple[Dim, ...] = ("B",)
    semantic: str | None = None
    optional: bool = False
    kind: str = field(default="port", init=False)

    def __post_init__(self) -> None:
        if not self.dims or self.dims[0] != "B":
            raise ValueError(f"the first dimension of a port must be 'B', got {self.dims}")
        if self.dims.count(ELLIPSIS) > 1:
            raise ValueError(f"at most one '...' is allowed in {self.dims}")
        if self.semantic is not None and not is_known_tag(self.semantic):
            raise ValueError(
                f"unknown semantic tag {self.semantic!r}; register it with register_tag()"
            )

    def describe(self) -> str:
        """Short text form, for example `Tensor(B, C) float32 [cls.probs]`."""
        text = f"{type(self).__name__}({', '.join(str(d) for d in self.dims)})"
        dtype = getattr(self, "dtype", None)
        if dtype:
            text += f" {dtype}"
        if self.semantic:
            text += f" [{self.semantic}]"
        if self.optional:
            text += " optional"
        if ragged := getattr(self, "ragged", False):
            text += " maybe ragged" if ragged == "maybe" else " ragged"
        return text


@dataclass(frozen=True, init=False)
class Tensor(Port):
    """A tensor port: `Tensor("B", "D", dtype="float32", semantic="features")`.

    `ragged`, for outputs: the items have different sizes, so the value is a list with one tensor
    per item, each with the shape of the port without `B`. `"maybe"`: a list only when the sizes
    differ, else one tensor. An input that takes such a list is named in `Node.ragged`."""

    dtype: str | None = None
    ragged: bool | Literal["maybe"] = False

    def __init__(
        self,
        *dims: Dim,
        dtype: str | None = None,
        semantic: str | None = None,
        optional: bool = False,
        ragged: bool | Literal["maybe"] = False,
    ) -> None:
        if ragged not in (True, False, "maybe"):
            raise ValueError(f"ragged must be True, False or 'maybe', not {ragged!r}")
        object.__setattr__(self, "dims", tuple(dims) if dims else ("B",))
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "ragged", ragged)
        object.__setattr__(self, "semantic", semantic)
        object.__setattr__(self, "optional", optional)
        object.__setattr__(self, "kind", "tensor")
        self.__post_init__()


@dataclass(frozen=True, init=False)
class Text(Port):
    """A batch of strings: `Text("B", semantic="text.labels")`."""

    def __init__(self, *dims: Dim, semantic: str | None = None, optional: bool = False) -> None:
        object.__setattr__(self, "dims", tuple(dims) if dims else ("B",))
        object.__setattr__(self, "semantic", semantic)
        object.__setattr__(self, "optional", optional)
        object.__setattr__(self, "kind", "text")
        self.__post_init__()


@dataclass(frozen=True, init=False)
class Chat(Port):
    """A batch of chat conversations (lists of messages)."""

    def __init__(self, *dims: Dim, semantic: str | None = None, optional: bool = False) -> None:
        object.__setattr__(self, "dims", tuple(dims) if dims else ("B",))
        object.__setattr__(self, "semantic", semantic)
        object.__setattr__(self, "optional", optional)
        object.__setattr__(self, "kind", "chat")
        self.__post_init__()


def check_unit(unit: str | None) -> None:
    """Raise if `unit` is not a known unit of work. `None` means the node inherits it."""
    if unit is not None and unit not in UNITS:
        raise ValueError(
            f"unknown unit {unit!r}; expected one of {sorted(UNITS)}, "
            "or register it with register_unit()"
        )


def _resolve(dim: Dim, sizes: dict[str, int]) -> Dim:
    if isinstance(dim, str) and dim in sizes:
        return sizes[dim]
    return dim


def _split(dims: list[Dim]) -> tuple[list[Dim], list[Dim] | None]:
    """Dimensions before and after `...`; `None` as the second part if there is no `...`."""
    if ELLIPSIS not in dims:
        return dims, None
    i = dims.index(ELLIPSIS)
    return dims[:i], dims[i + 1 :]


def _differ(a: Dim, b: Dim) -> bool:
    return isinstance(a, int) and isinstance(b, int) and a != b


def _match_dims(pdims: list[Dim], cdims: list[Dim]) -> str | None:
    """Why two shapes cannot match, or `None`. `...` stands for zero or more dimensions."""
    phead, ptail = _split(pdims)
    chead, ctail = _split(cdims)
    if ptail is None and ctail is None:
        if len(pdims) != len(cdims):
            return f"rank {len(pdims)} does not match rank {len(cdims)}"
        for i, (p, c) in enumerate(zip(pdims, cdims, strict=True)):
            if _differ(p, c):
                return f"dimension {i} is {p} but {c} is required"
        return None
    if ptail is not None and ctail is not None:
        # Both open: only the leading and trailing dimensions that both fix can be compared.
        for i, (p, c) in enumerate(zip(phead, chead, strict=False)):
            if _differ(p, c):
                return f"dimension {i} is {p} but {c} is required"
        for i, (p, c) in enumerate(zip(reversed(ptail), reversed(ctail), strict=False)):
            if _differ(p, c):
                return f"dimension -{i + 1} is {p} but {c} is required"
        return None
    # One side is open: its fixed head and tail must fit inside the closed side.
    open_head, open_tail, closed, producer_open = (
        (phead, ptail, cdims, True) if ptail is not None else (chead, ctail, pdims, False)
    )
    assert open_tail is not None
    if len(closed) < len(open_head) + len(open_tail):
        return f"rank {len(closed)} is less than the {len(open_head) + len(open_tail)} required"
    pairs = list(zip(open_head, closed[: len(open_head)], strict=True))
    pairs += list(zip(open_tail, closed[len(closed) - len(open_tail) :], strict=True))
    for i, (o, c) in enumerate(pairs):
        p, q = (o, c) if producer_open else (c, o)
        if _differ(p, q):
            index = i if i < len(open_head) else i - len(pairs)
            return f"dimension {index} is {p} but {q} is required"
    return None


def check_compatible(
    producer: Port,
    consumer: Port,
    *,
    producer_name: str,
    consumer_name: str,
    producer_unit: str | None = None,
    consumer_unit: str | None = None,
    producer_sizes: dict[str, int] | None = None,
    consumer_sizes: dict[str, int] | None = None,
) -> None:
    """Raise `PortTypeError` if the output port `producer` cannot feed the input `consumer`.

    Checks, in order: kind, unit of work, rank, dimensions resolved to integers, dtype and
    the semantic tag required by the consumer. Symbolic dimensions that are not resolved on
    both sides match anything. A `...` dimension on either side matches any rank.
    """
    where = f"{producer_name} -> {consumer_name}"
    if producer.kind != consumer.kind:
        raise PortTypeError(f"{where}: kind {producer.kind!r} cannot feed {consumer.kind!r}")
    if producer_unit and consumer_unit and producer_unit != consumer_unit:
        raise PortTypeError(
            f"{where}: unit {producer_unit!r} cannot feed unit {consumer_unit!r}; "
            "use a split or merge node to change the unit of work"
        )

    pdims = [_resolve(d, producer_sizes or {}) for d in producer.dims]
    cdims = [_resolve(d, consumer_sizes or {}) for d in consumer.dims]
    problem = _match_dims(pdims, cdims)
    if problem:
        raise PortTypeError(
            f"{where}: {problem} ({tuple(producer.dims)} cannot feed {tuple(consumer.dims)})"
        )

    pdtype = getattr(producer, "dtype", None)
    cdtype = getattr(consumer, "dtype", None)
    if pdtype and cdtype and pdtype != cdtype:
        raise PortTypeError(f"{where}: dtype {pdtype} cannot feed {cdtype}")

    if consumer.semantic and producer.semantic != consumer.semantic:
        raise PortTypeError(
            f"{where}: semantic tag {producer.semantic!r} does not match "
            f"the required tag {consumer.semantic!r}"
        )
