"""One protocol over several datasets (`tysirai.eval.several`)."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, ClassVar

import datasets
import pytest
import torch
from PIL import Image
from test_listed_cards import catalog  # noqa: F401  (a fixture)

import tysirai
from tysirai import service
from tysirai.catalog.protocols import ProtocolFileError
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.data.dataset import Dataset
from tysirai.data.loaders import IdenticalFilesWarning
from tysirai.eval.evaluator import evaluate
from tysirai.eval.protocol import Protocol, ProtocolError, load_all, load_protocol, protocol_names
from tysirai.eval.several import SeveralProtocol, new_protocol, open_protocol

AGE = {"prediction": "age:years", "metrics": ["mae"], "task": "facial-age-estimation"}
RACE = {
    "prediction": "race:probs", "classes": ["White", "Black", "Asian"], "task": "t",
    "metrics": ["accuracy", "balanced_accuracy"],
}  # fmt: skip


def table(numbers: range, races: list[str]) -> datasets.Dataset:
    """Image `i` has the grey value `2 i`, so the same number is the same photo."""
    return datasets.Dataset.from_dict(
        {
            "image": [Image.new("RGB", (8, 6), (2 * i, 2 * i, 2 * i)) for i in numbers],
            "age": [20 + i for i in numbers],
            "race": [races[i % len(races)] for i in numbers],
        }
    )


@pytest.fixture
def two(catalog: Path) -> dict[str, dict[str, Any]]:  # noqa: F811
    """`me/a` has official splits; `me/b` has other names, no Asian, and photos of `me/a`."""
    a = {"train": table(range(20), ["White", "Black", "Asian"]),
         "test": table(range(20, 30), ["White", "Black", "Asian"])}  # fmt: skip
    b = {"train": table(range(25, 45), ["w", "b"]), "test": table(range(15, 25), ["w", "b"])}
    Dataset.from_hf(datasets.DatasetDict(a), name="me/a")
    Dataset.from_hf(datasets.DatasetDict(b), name="me/b")
    data = {"split": "test", "train": "train"}
    names = {"w": "White", "b": "Black"}
    return {
        "A": {"dataset": "me/a@v1", "data": data},
        "B": {"dataset": "me/b@v1", "data": data, "lacks": {"race": ["Asian"]},
              "fields": {"race_name": {"from": "race", "map": names}}},
    }  # fmt: skip


@pytest.fixture
def ages(two: dict[str, Any]) -> dict[str, Any]:
    for block in two.values():
        block.pop("lacks", None)
    return two


@pytest.fixture
def both(two: dict[str, Any]) -> SeveralProtocol:
    """Two labels, with the names of the classes translated in both datasets."""
    same = {c: c for c in RACE["classes"]}
    two["A"]["fields"] = {"race_name": {"from": "race", "map": same}}
    two["B"]["lacks"] = {"race_name": ["Asian"]}
    return new_protocol(
        "face/people@v1", datasets=two, inputs={"images": "image"},
        target={"age": AGE, "race_name": RACE},
    )  # fmt: skip


@register_node("severalprotocol.Grey@1")
class Grey(Node):
    """The age of a photo of `table`, and always the first class."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {
        "years": Tensor("B", semantic="age.real"), "probs": Tensor("B", "K", semantic="cls.probs"),
    }  # fmt: skip
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def forward(self, **inputs: Any) -> dict[str, Any]:
        grey = torch.stack([image.float().mean() for image in inputs["images"]])
        return {"years": 21 + grey / 2, "probs": torch.tensor([[1.0, 0.0, 0.0]] * len(grey))}


def model() -> GraphModel:
    node = {"type": "severalprotocol.Grey@1", "inputs": {"images": "images"}}
    return GraphModel(
        {
            "schema": "graph/1", "inputs": {"images": "image"}, "nodes": {"m": node},
            "outputs": {"age:years": "m:years", "race:probs": "m:probs"},
        }
    )  # fmt: skip


def age(blocks: dict[str, Any], name: str = "face/age@v1", **more: Any) -> SeveralProtocol:
    return new_protocol(
        name, datasets=blocks, inputs={"images": "image"}, target="age", **AGE | more
    )


def test_the_training_set_gives_way_to_every_test_set(ages: dict[str, Any]) -> None:
    p = age(ages)
    assert p.check() == [] and p.sets == ["test", "train"]
    # photos 15 to 19 of A's training are in B's test, 25 to 29 of B's are in A's; 20 to 24 are
    # in both tests
    assert p.overlaps() == {
        "in_other_tests": 10, "left_out": {"A": 5, "B": 5}, "copies_in_train": 0,
    }  # fmt: skip
    with pytest.warns(IdenticalFilesWarning, match=r"'A': 5, 'B': 5"):
        train = p.data("train")
    assert sorted(train["age"]) == [20 + i for i in [*range(15), *range(30, 45)]]
    assert {*train.column_names} == {"sample_id", "image", "age", "dataset"}
    test = p.data("test")
    assert len(test) == 20 and set(test["dataset"]) == {"me/a@v1", "me/b@v1"}
    with pytest.warns(IdenticalFilesWarning):  # also for one of them alone
        assert len(p.data("train", dataset="B")) == 15
    with pytest.raises(ProtocolError, match="no dataset"):
        p.data("train", dataset="C")
    with pytest.raises(ProtocolError, match="has no 'val'"):
        p.data("val")


def test_the_parts_of_a_split_are_made_by_shares(ages: dict[str, Any]) -> None:
    for block in ages.values():
        block["data"] = {"split": "train", "parts": {"train": 0.5, "val": 0.2, "test": 0.3}}
    p = age(ages)
    assert p.check() == [] and p.sets == ["test", "train", "val"]
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IdenticalFilesWarning)
        seen = {part: set(p.data(part)["age"]) for part in p.sets}
    assert not seen["train"] & (seen["test"] | seen["val"]) and not seen["val"] & seen["test"]


def test_one_run_with_a_score_per_dataset(ages: dict[str, Any]) -> None:
    p = age(ages)
    with pytest.raises(ProtocolError, match="not found"):
        load_protocol("face/age@v1")
    assert p.save() == "face/age@v1" == p.save()
    run = evaluate(model(), "face/age@v1", device="cpu")
    assert run is not None and run.record["protocol"] == "face/age@v1"
    assert {k: d["n"] for k, d in run.metrics["datasets"].items()} == {"A": 10, "B": 10}
    assert run.metrics["averages"]["test"]["mae"] == pytest.approx(1.0, abs=1e-3)
    again = evaluate(model(), p, device="cpu")  # type: ignore[arg-type]
    assert again is not None and again.id == run.id
    assert open_protocol("face/age@v1").spec == p.spec
    with pytest.raises(ProtocolError, match="new version"):
        age(ages, clip=[0, 100]).save()
    # the test set of A is the one of a protocol of A alone
    alone = tysirai.open_dataset("me/a@v1").new_protocol(
        "x@v1", split="test", inputs={"images": "image"}, target="age", **AGE
    )
    assert alone.data()["sample_id"] == p.data("test", dataset="A")["sample_id"]


def test_the_groups_of_an_entry_and_of_several_datasets(ages: dict[str, Any]) -> None:
    """`groups_by` in `protocol/3`, in an entry of one dataset, and in `protocol/2` (#1211)."""
    for block in ages.values():
        block["fields"] = {"adult": {"from": "age", "bins": {"young": [0, 44], "old": [45, 99]}}}
    groups = [{"layer": "race"}, {"layer": "adult"}]  # a layer, and a field made from one
    p = age(ages, groups_by=groups, min_group=2)
    assert p.check() == []
    found = evaluate(model(), p, device="cpu").metrics["datasets"]  # type: ignore[arg-type, union-attr]
    assert found["A"]["groups_by"]["race"]["groups"]["White"]["samples"] == 3
    assert {*found["B"]["groups_by"]["race"]["groups"]} == {"w", "b"}
    made = {k: g["samples"] for k, g in found["A"]["groups_by"]["adult"]["groups"].items()}
    assert made == {"young": 5, "old": 5}

    def alone(**more: Any) -> Protocol:
        return (
            tysirai.open_dataset("me/a@v1")
            .new_protocol(
                "x@v1", split="test", inputs={"images": "image"}, target="age", **AGE | more
            )
            .protocol
        )

    entry = alone(groups_by=groups[:1], min_group=2)
    plain = alone()
    assert "groups_by" not in plain.identity() and "min_group" not in plain.identity()
    data = plain.model_dump(mode="json", by_alias=True, exclude_unset=True)
    file = Protocol.parse(data | {"groups_by": groups[:1], "min_group": 2})
    scores = [evaluate(model(), one, device="cpu") for one in (entry, file)]
    by = [s.metrics["datasets"]["test"]["groups_by"] for s in scores if s is not None]
    assert by[0] == by[1] == {"race": found["A"]["groups_by"]["race"]}

    ages["B"]["groups_by"] = [{"layer": "race"}]
    assert "differ in ['groups_by']" in " ".join(age(ages, groups_by=groups).check())


def test_wrong_groups_of_an_entry(ages: dict[str, Any]) -> None:
    for wrong, message in (
        ({"groups_by": [{"layer": "sex"}]}, "no layer 'sex'"),
        ({"min_group": 5}, "min_group: needs groups_by"),
        ({"groups_by": "race"}, "groups_by"),
        ({"groups_by": [{"colour": "red"}]}, "groups_by"),
    ):
        assert message in " ".join(age(ages, **wrong).check()), wrong
    for block in ages.values():
        block["fields"] = {"face": {"from": "image", "model": "lab/face@v1", "output": "faces"}}
    made = " ".join(age(ages, groups_by=[{"layer": "face"}]).check())
    assert "a model makes it" in made


def test_a_local_protocol_does_not_need_the_core_catalog(
    both: SeveralProtocol, monkeypatch: pytest.MonkeyPatch
) -> None:
    both.save()

    def fetched() -> Any:
        raise AssertionError("the core catalog was asked for")

    monkeypatch.setattr("tysirai.eval.protocol.current", fetched)
    assert protocol_names("face/people@v1") == both.names
    assert load_protocol("face/people-age@v1").catalog == "local folder"
    monkeypatch.setenv("TYSIRAI_CATALOG", "tysirai/catalog@v11")  # not on this computer
    assert protocol_names("face/none@v1") == ["face/none@v1"]


def test_several_labels_and_a_class_that_a_dataset_does_not_have(both: SeveralProtocol) -> None:
    assert both.check() == []
    names = ["face/people-age@v1", "face/people-race_name@v1"]
    assert both.names == names and [p.ref for p in both.labels] == names
    columns = {"sample_id", "image", "age", "race_name", "dataset"}
    assert {*both.data("test").column_names} == columns
    with pytest.raises(ProtocolError, match="people-age@v1"):
        _ = both.protocol
    both.save()
    assert protocol_names("face/people@v1") == names
    assert protocol_names("face/none@v1") == ["face/none@v1"]
    with pytest.raises(ProtocolError, match="people-age@v1"):
        load_protocol("face/people@v1")
    plan = load_protocol(names[1])
    assert [e.lacks for e in plan.datasets] == [[], ["Asian"]]
    run = evaluate(model(), names[1], device="cpu")
    assert run is not None
    scores = run.metrics["datasets"]
    assert scores["A"]["balanced_accuracy"] == pytest.approx(1 / 3)
    assert scores["B"]["balanced_accuracy"] == pytest.approx(1 / 2)  # of the two classes it has
    path = Path(str(open_protocol("face/people@v1").path))
    assert [p.ref for p in load_all(path)] == names
    listed = path.parents[2] / "datasets"  # one that lists its protocols, for the search
    (listed / "protocols/face").mkdir(parents=True, exist_ok=True)
    (listed / "protocols/face" / path.name).write_bytes(path.read_bytes())
    assert set(names) <= set(service._catalog_protocols())


def test_a_dataset_without_a_class_is_joined_for_training(two: dict[str, Any]) -> None:
    """The cards name other values, and the protocol says so with `lacks`."""
    b = {"train": table(range(25, 45), ["White", "Black"]),
         "test": table(range(15, 25), ["White", "Black"])}  # fmt: skip
    Dataset.from_hf(datasets.DatasetDict(b), name="me/c")
    for key, name in (("A", "a"), ("B", "c")):  # `from_hf` gives text without `values`
        two[key] |= {"dataset": f"me/{name}@v1"}
        two[key].pop("fields", None)
    p = new_protocol(
        "face/race@v1", datasets=two, inputs={"images": "image"}, target="race", **RACE
    )
    assert p.check() == []
    for source, names in zip(
        p.members.values(), (RACE["classes"], ["White", "Black"]), strict=True
    ):
        source.found.card.layers["race"].values = {n: n for n in names}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IdenticalFilesWarning)
        assert {*p.data("train")["race"]} == {*RACE["classes"]}
        p.members["B"].found.card.layers["race"].values = {"White": "caucasian", "Black": "Black"}
        with pytest.raises(ProtocolError, match="caucasian"):
            p.data("train")
        p.members["B"].found.card.layers["race"].values = None
        p.members["B"].found.card.layers["race"].type = "face.other"
        with pytest.raises(ValueError, match="not the same label"):
            p.data("train")


def test_a_missing_class_is_named(both: SeveralProtocol) -> None:
    blocks = both.spec["datasets"]
    common: dict[str, Any] = {"inputs": {"images": "image"}, "target": {"race_name": RACE}}
    del blocks["B"]["lacks"]
    bad = new_protocol("face/a@v1", datasets=blocks, **common)
    assert "has no ['Asian']" in " ".join(bad.check())
    blocks["B"]["lacks"] = {"race_name": ["Asian", "White"]}
    assert "has ['White']" in " ".join(new_protocol("face/b@v1", datasets=blocks, **common).check())
    blocks["B"]["lacks"] = {"race_name": ["Martian"]}
    with pytest.raises(ProtocolError, match="Martian"):
        new_protocol("face/c@v1", datasets=blocks, **common)


def test_what_the_datasets_do_not_share_is_refused(ages: dict[str, Any]) -> None:
    ages["B"]["clip"] = [0, 90]
    assert "differ in ['clip']" in " ".join(age(ages).check())
    del ages["B"]["clip"]
    with pytest.raises(ProtocolError, match="write the version"):
        age({"A": ages["A"], "B": ages["B"] | {"dataset": "me/b"}})
    with pytest.raises(ProtocolError, match="named twice"):
        age({"A": ages["A"], "B": ages["A"]})
    with pytest.raises(ProtocolError, match="expected"):
        age(ages, name="age")
    tysirai.open_dataset("me/a@v1").make_folds("a/3@v1", folds=3, split="train")
    ages["A"]["data"] = {"benchmark": "a/3@v1", "fold": "each"}
    assert "one fold" in " ".join(age(ages).check())


def test_a_protocol_file_without_the_new_keys_does_not_change() -> None:
    entry = {"name": "A", "dataset": "me/a@v1", "split": "test", "group": "g"}
    plan = Protocol.parse(
        {
            "name": "face/age", "version": "v1", "title": "t", "task": "t", "primary": "mae",
            "inputs": {"images": "image"}, "target": "age", "prediction": "age:years",
            "metrics": ["mae"], "preprocessing": "none", "groups": {"g": {"title": "g"}},
            "datasets": [entry],
        }
    )  # fmt: skip
    assert "lacks" not in plan.identity()["datasets"][0]


def test_only_a_label_with_one_class_per_sample_lacks_classes() -> None:
    entry = {"name": "A", "dataset": "me/a@v1", "split": "test", "group": "g", "lacks": ["Mass"]}
    with pytest.raises(ProtocolError, match="lacks: only for a label with one class per sample"):
        Protocol.parse(
            {
                "protocol": "protocol/2", "name": "cxr/both", "version": "v1", "title": "t",
                "task": "t", "primary": "auroc_mean", "inputs": {"images": "image"},
                "target": "findings", "prediction": "multilabel:probs", "metrics": ["auroc_mean"],
                "multilabel": {"classes": ["Hernia", "Mass"]}, "preprocessing": "none",
                "groups": {"g": {"title": "g"}}, "datasets": [entry],
            }
        )  # fmt: skip


def test_the_official_training_split_of_one_dataset(ages: dict[str, Any]) -> None:
    d = tysirai.open_dataset("me/a@v1")
    make: dict[str, Any] = {"inputs": {"images": "image"}, "target": "age", **AGE}
    p = d.new_protocol("x@v1", data=ages["A"]["data"] | {"where": {"age": [22, 45]}}, **make)
    assert p.sets == ["test", "train"] and (len(p.data()), len(p.folds[0].train)) == (6, 18)
    plain = d.new_protocol("x@v1", split="test", where={"age": [22, 45]}, **make)
    assert p.protocol.identity() == plain.protocol.identity()  # it changes no score
    for data, why in [
        ({"split": "test", "train": "none"}, "no split"),
        ({"split": "test", "train": "test"}, "in train and in split"),
        ({"split": "train", "train": "test"}, "has the name train"),
        ({"split": "test", "train": "train", "parts": {"test": 1.0}}, "without parts"),
    ]:
        with pytest.raises(ProtocolFileError, match=why):
            d.new_protocol("y@v1", data=data, **make)
