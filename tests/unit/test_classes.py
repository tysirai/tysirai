"""The classes of a model of another library against those of a protocol (#1162)."""

from __future__ import annotations

from typing import Any

import pytest

from tysirai.eval.classes import ClassesError, match_classes

PETS = ["cat", "dog", "guinea_pig"]


def match(classes: list[str], names: list[str] | None, given: Any = None, size: int = 0) -> Any:
    return match_classes(classes, names, size or len(names or ()), given)


@pytest.mark.parametrize(
    ("names", "order"),
    [
        (["cat", "dog", "guinea_pig"], (0, 1, 2)),
        (["Dog", "Guinea Pig", "CAT"], (2, 0, 1)),  # another order and way of writing
        (["dog, domestic dog", "cavy, guinea-pig", "cat"], (2, 0, 1)),  # synonyms
        (["n02084071 dog", "n02364520 guinea pig", "n02121808 cat"], (2, 0, 1)),
    ],
)
def test_classes_are_matched_by_name(names: list[str], order: tuple[int, ...]) -> None:
    found = match(PETS, names)
    assert (found.order, found.matched, found.by_number, found.left_out) == (order, "name", (), 0)


def test_the_first_synonym_goes_before_the_others() -> None:
    names = ["ruffed grouse, partridge", "partridge"]
    assert match(["grouse, ruffed", "partridge"], names, {"grouse, ruffed": 0}).order == (0, 1)
    assert match(["ruffed grouse", "partridge"], names).order == (0, 1)


def test_two_classes_with_one_name_are_told_apart_by_their_number() -> None:
    birds = ["n02012849 crane", "heron", "n03126707 crane"]
    found = match(birds, ["crane", "heron, wader", "crane"])
    assert found.order == (0, 1, 2)
    assert found.by_number == ("n02012849 crane", "n03126707 crane")
    with pytest.raises(ClassesError, match="several classes fit 'n02012849 crane'"):
        match(birds, ["heron", "crane", "crane"])  # another order: the number says nothing
    chosen = {"n02012849 crane": 2, "n03126707 crane": 1}
    assert match(birds, ["heron", "crane", "crane"], chosen).order == (2, 0, 1)


def test_a_name_that_is_also_the_first_synonym_of_another_class() -> None:
    classes = ["n02113186 Cardigan", "dog", "n02963159 cardigan"]
    found = match(classes, ["Cardigan, Cardigan Welsh corgi", "dog", "cardigan"])
    assert found.order == (0, 1, 2)
    assert found.by_number == ("n02113186 Cardigan", "n02963159 cardigan")
    with pytest.raises(ClassesError, match="several classes fit"):
        match(classes, ["cardigan", "Cardigan, Cardigan Welsh corgi", "dog"])


def test_one_class_of_the_model_is_not_used_twice() -> None:
    with pytest.raises(ClassesError, match="several classes fit 'crane'"):
        match(["crane", "Crane"], ["heron", "crane"])


def test_a_missing_class_names_both_sides() -> None:
    with pytest.raises(ClassesError, match=r"no class 'cat'; .*'Felis catus'.*classes=") as error:
        match(PETS, ["dog", "guinea pig", "Felis catus"])
    assert "'dog'" not in str(error.value)
    with pytest.raises(ClassesError, match=r"no class 'guinea_pig'; .*: none"):
        match(PETS, ["dog", "cat"])
    many = [f"a{i}" for i in range(12)]
    with pytest.raises(ClassesError, match="'a9' and 2 more"):
        match(many, [f"b{i}" for i in range(12)])


def test_a_mapping_gives_the_classes_that_differ() -> None:
    names = ["dog", "guinea pig", "Felis catus"]
    for value in ("Felis catus", "felis_catus", 2):
        found = match(PETS, names, {"cat": value})
        assert (found.order, found.matched) == ((2, 0, 1), "mapping")
    with pytest.raises(ClassesError, match="no class 'guinea_pig'"):  # also with a mapping
        match(PETS, ["dog", "Felis catus"], {"cat": 1})


@pytest.mark.parametrize(
    ("given", "why"),
    [
        ({}, "the mapping is empty"),
        ({"bird": 0}, "the protocol has no class 'bird'"),
        ({"cat": 3}, "3 is not in 0 to 2"),
        ({"cat": -1}, "-1 is not in 0 to 2"),
        ({"cat": True}, "the model has none"),
        ({"cat": "bird"}, "the model has none"),
        ({"cat": "dog", "dog": 0}, "the same class of the model"),
        ("by-order", "a mapping or 'same-order'"),
    ],
)
def test_a_wrong_mapping_is_refused(given: Any, why: str) -> None:
    with pytest.raises(ClassesError, match=why):
        match(PETS, ["dog", "guinea pig", "cat"], given)


def test_more_classes_than_the_protocol_need_a_mapping() -> None:
    names = ["bird", *PETS]
    with pytest.raises(ClassesError, match=r"has 4 classes, and the protocol 3.*'cat': 1"):
        match(PETS, names)
    found = match(PETS, names, {"cat": 1})
    assert (found.order, found.left_out) == ((1, 2, 3), 1)


def test_a_model_without_names_needs_the_word_of_the_user() -> None:
    with pytest.raises(ClassesError, match=r"3 classes without names.*'same-order'"):
        match(PETS, None, size=3)
    found = match(PETS, None, "same-order", size=3)
    assert (found.order, found.matched) == ((0, 1, 2), "same-order")
    assert match(PETS, None, {"cat": 2, "dog": 0, "guinea_pig": 1}, size=3).order == (2, 0, 1)
    for given, why in (("same-order", "has 4 classes"), ({"cat": "cat"}, "no names")):
        with pytest.raises(ClassesError, match=why):
            match(PETS, None, given, size=4)


def test_same_order_is_refused_when_the_names_show_another_one() -> None:
    assert match(PETS, ["Katze", "dog", "Meerschweinchen"], "same-order").order == (0, 1, 2)
    with pytest.raises(ClassesError, match="another order, for 'cat', 'dog'"):
        match(PETS, ["dog", "cat", "cavy"], "same-order")


def test_names_and_scores_of_the_model_agree() -> None:
    with pytest.raises(ClassesError, match="3 names for 4 classes"):
        match(PETS, PETS, size=4)
