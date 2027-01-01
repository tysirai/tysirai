"""Port types and the binding rule."""

from __future__ import annotations

import pytest

from tysirai.core.types import (
    Chat,
    PortTypeError,
    Tensor,
    Text,
    check_compatible,
    check_unit,
    is_known_tag,
    register_tag,
    register_unit,
)


def ok(p, c, **kw) -> None:
    check_compatible(p, c, producer_name="a:out", consumer_name="b.in", **kw)


def bad(p, c, match: str, **kw) -> None:
    with pytest.raises(PortTypeError, match=match) as exc:
        ok(p, c, **kw)
    assert "a:out" in str(exc.value) and "b.in" in str(exc.value)


def test_first_dim_is_batch() -> None:
    with pytest.raises(ValueError, match="'B'"):
        Tensor("D")


def test_unknown_tag_rejected_until_registered() -> None:
    with pytest.raises(ValueError, match="unknown semantic tag"):
        Tensor("B", semantic="toy.score")
    register_tag("toy.score")
    assert is_known_tag("toy.score")
    assert Tensor("B", semantic="toy.score").semantic == "toy.score"


def test_unknown_unit_rejected_until_registered() -> None:
    with pytest.raises(ValueError, match=r"unknown unit 'toy-object'.*register_unit"):
        check_unit("toy-object")
    assert register_unit("toy-object") == "toy-object"
    check_unit("toy-object")
    for name in ("", " object", "two words"):
        with pytest.raises(ValueError, match="invalid unit"):
            register_unit(name)


def test_kind() -> None:
    ok(Text("B"), Text("B"))
    bad(Text("B"), Tensor("B"), "kind")
    bad(Chat("B"), Text("B"), "kind")


def test_rank_and_ellipsis() -> None:
    ok(Tensor("B", "D"), Tensor("B", "K"))
    bad(Tensor("B", "D"), Tensor("B", "C", "H"), "rank")
    ok(Tensor("B", "C", "H", "W"), Tensor("B", "..."))
    ok(Tensor("B", "..."), Tensor("B", "D"))


def test_resolved_dims() -> None:
    ok(Tensor("B", "D"), Tensor("B", "D"), producer_sizes={"D": 8}, consumer_sizes={"D": 8})
    bad(
        Tensor("B", "D"),
        Tensor("B", "D"),
        "dimension 1",
        producer_sizes={"D": 8},
        consumer_sizes={"D": 16},
    )
    ok(Tensor("B", "D"), Tensor("B", "D"), producer_sizes={"D": 8})  # unresolved side matches


def test_dtype() -> None:
    ok(Tensor("B", dtype="int64"), Tensor("B"))
    bad(Tensor("B", dtype="float32"), Tensor("B", dtype="int64"), "dtype")


def test_semantic_required_by_consumer() -> None:
    ok(Tensor("B", semantic="age.real"), Tensor("B"))
    ok(Tensor("B", semantic="age.real"), Tensor("B", semantic="age.real"))
    bad(Tensor("B", semantic="cls.label"), Tensor("B", semantic="age.real"), "semantic")
    bad(Tensor("B"), Tensor("B", semantic="age.real"), "semantic")


def test_units() -> None:
    ok(Tensor("B"), Tensor("B"), producer_unit="face", consumer_unit="face")
    ok(Tensor("B"), Tensor("B"), producer_unit=None, consumer_unit="face")
    bad(Tensor("B"), Tensor("B"), "unit", producer_unit="sample", consumer_unit="face")
    with pytest.raises(ValueError, match="unknown unit"):
        check_unit("pixel")


def test_describe() -> None:
    text = Tensor("B", "C", dtype="float32", semantic="cls.probs", optional=True).describe()
    assert text == "Tensor(B, C) float32 [cls.probs] optional"


def test_ellipsis_keeps_fixed_dims() -> None:
    bad(Tensor("B", "...", 3), Tensor("B", 4), "dimension")
    bad(Tensor("B", 4), Tensor("B", "...", 3), "dimension")
    ok(Tensor("B", "...", 3), Tensor("B", 3))  # zero-length expansion
    ok(Tensor("B", "...", 3), Tensor("B", "H", "W", 3))  # multi-dimension expansion
    bad(Tensor("B", 2, "...", 3), Tensor("B", 3), "rank")  # needs at least 3 dimensions
    bad(Tensor("B", "...", 3), Tensor("B", "...", 4), "dimension")
    ok(Tensor("B", "...", 3), Tensor("B", "...", "C"))
