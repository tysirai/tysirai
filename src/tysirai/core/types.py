"""Port types, semantic tags and units of work.

A port type has a structural part (kind, symbolic shape, dtype), used to check that two
ports can be bound, and a semantic tag (`cls.label`, `age.real`, `text.labels`), used by
the evaluator to select metrics. `B` is always the batch dimension and counts units of work.
"""

from __future__ import annotations

from dataclasses import dataclass, field

ELLIPSIS = "..."
"""A dimension written `...` matches any number of dimensions."""

UNITS: frozenset[str] = frozenset({"sample", "face", "patch", "tile", "frame", "step", "token"})
"""Units of work that the batch dimension `B` can count."""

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
        return text


@dataclass(frozen=True, init=False)
class Tensor(Port):
    """A tensor port: `Tensor("B", "D", dtype="float32", semantic="features")`."""

    dtype: str | None = None

    def __init__(
        self,
        *dims: Dim,
        dtype: str | None = None,
        semantic: str | None = None,
        optional: bool = False,
    ) -> None:
        object.__setattr__(self, "dims", tuple(dims) if dims else ("B",))
        object.__setattr__(self, "dtype", dtype)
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
        raise ValueError(f"unknown unit {unit!r}; expected one of {sorted(UNITS)}")


def _resolve(dim: Dim, sizes: dict[str, int]) -> Dim:
    if isinstance(dim, str) and dim in sizes:
        return sizes[dim]
    return dim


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
    if ELLIPSIS not in pdims and ELLIPSIS not in cdims:
        if len(pdims) != len(cdims):
            raise PortTypeError(
                f"{where}: rank {len(pdims)} {tuple(producer.dims)} does not match "
                f"rank {len(cdims)} {tuple(consumer.dims)}"
            )
        for i, (p, c) in enumerate(zip(pdims, cdims, strict=True)):
            if isinstance(p, int) and isinstance(c, int) and p != c:
                raise PortTypeError(f"{where}: dimension {i} is {p} but {c} is required")

    pdtype = getattr(producer, "dtype", None)
    cdtype = getattr(consumer, "dtype", None)
    if pdtype and cdtype and pdtype != cdtype:
        raise PortTypeError(f"{where}: dtype {pdtype} cannot feed {cdtype}")

    if consumer.semantic and producer.semantic != consumer.semantic:
        raise PortTypeError(
            f"{where}: semantic tag {producer.semantic!r} does not match "
            f"the required tag {consumer.semantic!r}"
        )
