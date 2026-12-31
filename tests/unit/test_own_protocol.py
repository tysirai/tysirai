"""The protocol that a person writes in a YAML file: its samples, its parts and its fields."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import pytest
import test_listed_cards as toy
import torch
import yaml
from test_listed_cards import catalog, photos, write  # noqa: F401  (fixtures)
from typer.testing import CliRunner

from tysirai import service
from tysirai.catalog.selection import Selection, split_name
from tysirai.cli.main import app
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.data.loaders import DataNotFoundError, load_dataset, resolve_split
from tysirai.eval.evaluator import EvaluationError, evaluate
from tysirai.eval.protocol import load_protocol

PARTS = {"train": 0.5, "test": 0.5}


def own(folder: Path, **entry: Any) -> str:
    path = folder / "my.yaml"
    write(path, {"protocols": "protocols/1", "dataset": "lab/Toy@v2", "my-age@v1": entry})
    return str(path)


def test_the_text_of_a_selection_gives_it_back() -> None:
    where = {"age": [18, 90], "sex": ["a&b=c", "ü,1"], "score": 0.5, "size": [1234567.25, 1e20]}
    made = Selection.read(where, {"train": 0.7, "test": 0.3}, 3)
    for part in ("train", "test"):
        one = Selection(made.where, made.parts, made.seed, part)
        assert split_name(f"all?{one}") == ("all", one)
    assert split_name("all") == ("all", None)
    for bad in ("all?part=x", "all?parts=a:0.5", "all?size=3", "all?where.age=1", "all?parts=a:2"):
        with pytest.raises(ValueError, match="split"):
            split_name(bad)


def test_the_parts_have_their_shares_and_no_common_sample() -> None:
    made = Selection.read({}, {"train": 0.8, "test": 0.2}, 1)
    train, test = (Selection({}, made.parts, 1, part) for part in made.parts)
    ids = [f"img{n}" for n in range(5000)]
    assert all(train.takes(i) != test.takes(i) for i in ids)
    assert 900 < sum(test.takes(i) for i in ids) < 1100
    assert train.apart(test) and not train.apart(train) and not train.apart(None)
    other = Selection({}, made.parts, 2, "test")
    assert not train.apart(other)  # another seed is another division
    young, old = (Selection.read({"age": a}, {}, 0) for a in ([0, 17], [18, 90]))
    assert young.apart(old) and not old.apart(old)


def test_load_only_the_named_fields(photos: Path, tmp_path: Path) -> None:  # noqa: F811
    file = own(
        tmp_path,
        data={"split": "all", "where": {"age": [21, 25]}, "parts": PARTS, "seed": 1},
        inputs={"images": "image"},
        target="age",
    )
    train, test = (load_dataset(file, part) for part in ("train", "test"))
    assert train.column_names == test.column_names == ["sample_id", "image", "age"]
    assert sorted([*train["age"], *test["age"]]) == [21, 22, 23, 24, 25]
    with pytest.raises(DataNotFoundError, match="it has"):
        load_dataset(file, "val")
    with pytest.raises(ValueError, match="says itself"):
        load_dataset(file, "test", needs=["gender"])

    about = service.protocol_check(file)
    assert about["returns"] == ["sample_id", "image", "age"] and about["data"] is None
    assert {k: v["samples"] for k, v in about["sets"].items()} == {
        "train": len(train), "test": len(test),
    }  # fmt: skip
    assert "metrics" in about["evaluate"]  # what is missing is said, and loading works
    (split,) = about["sets"]["train"]["split"]  # the same samples, for a recipe
    assert load_dataset("lab/Toy@v2", split)["sample_id"] == train["sample_id"]

    word = own(tmp_path, data={"split": "all", "where": {"gender": "b"}}, inputs={"x": "gender"})
    assert set(load_dataset(word, "all")["gender"]) == {"b"}


def test_a_made_field_and_the_file_of_the_dataset(
    photos: Path, tmp_path: Path  # noqa: F811
) -> None:  # fmt: skip
    file = own(tmp_path, data={"split": "all"}, inputs={"images": "face"}, target="age")
    with pytest.raises(DataNotFoundError, match="data prepare"):
        load_dataset(file, "all")
    assert service.data_prepare(file, "face", device="cpu")["made"] == 6
    assert load_dataset(file, "all").column_names == ["sample_id", "face", "age"]
    # a protocol of the dataset, by its name, gives its own fields too
    entries = photos / "Toy/protocols.yaml"
    data = yaml.safe_load(entries.read_text(encoding="utf-8"))
    data["age@v1"] |= {"inputs": {"images": "image"}, "target": "age"}
    write(entries, data)
    assert load_dataset("lab/Toy/age@v2", "fold1").column_names == ["sample_id", "image", "age"]


def test_a_cluster_is_in_one_part(catalog: Path, tmp_path: Path) -> None:  # noqa: F811
    toy.make_card(
        catalog,
        samples={
            "id": "{path}", "media": {"image": "image"},
            "cluster": {"unit": "folder", "pattern": "^(part[0-9])"},
        },
    )  # fmt: skip
    toy.make_protocols(catalog)
    service.data_scan([tmp_path / "data"])
    seen = []
    for seed in range(8):
        for part in PARTS:
            rule = Selection({}, PARTS, seed, part)
            try:
                chosen = resolve_split("lab/Toy@v2", f"all?{rule}").chosen or frozenset()
            except DataNotFoundError:  # both folders are in the other part
                continue
            seen.append(len(chosen))
            assert len(chosen) == 3 * len({i.partition("/")[0] for i in chosen})
    assert 3 in seen


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ({"split": "all", "where": {"height": [1, 2]}}, "no layer"),
        ({"split": "all", "where": {"age": [9, 1]}}, "lowest value is first"),
        ({"split": "all", "where": {"age": [200, 300]}}, "no sample"),
        ({"split": "all", "parts": {"train": 0.8, "test": 0.3}}, "at most 1"),
        ({"split": "all", "parts": PARTS, "part": "val"}, "is not in"),
        ({"split": "train"}, "no split"),
        ({"splits": "all"}, "splits"),
    ],
)
def test_a_fault_is_named(
    photos: Path, tmp_path: Path, data: dict[str, Any], message: str  # noqa: F811
) -> None:  # fmt: skip
    file = own(tmp_path, data=data, inputs={"images": "image"}, target="age")
    with pytest.raises((DataNotFoundError, ValueError), match=message):
        load_dataset(file, "all" if "parts" not in data else "test")


def test_evaluate_extend_and_export(photos: Path, tmp_path: Path) -> None:  # noqa: F811
    entries = photos / "Toy/protocols.yaml"
    data = yaml.safe_load(entries.read_text(encoding="utf-8"))
    data["age@v1"] |= toy.AGE
    write(entries, data)
    file = own(tmp_path, extends="age@v1", data={"split": "all", "parts": PARTS})
    protocol = load_protocol(file)
    (entry,) = protocol.datasets
    assert (protocol.name, entry.name) == ("lab/Toy/my-age", "test")
    assert "part=test" in entry.splits[0]
    run = CliRunner().invoke(app, ["protocol", "check", file])
    assert run.exit_code == 0 and "evaluate      ready" in run.output
    assert "scored by evaluate" in run.output

    out = tmp_path / "my.zip"
    service.protocol_export(file, out, yes=True)
    assert service.protocol_import(out)["folder"]
    assert load_protocol("lab/Toy/my-age@v1").identity() == protocol.identity()

    # an official protocol is never changed by a file
    write(tmp_path / "my.yaml", {
        "protocols": "protocols/1", "dataset": "lab/Toy@v2", "age@v1": {"data": {"split": "all"}},
    })  # fmt: skip
    with pytest.raises(service.ServiceError, match="another name"):
        service.protocol_check(file)
    with pytest.raises(service.ServiceError):
        service.protocol_check(str(tmp_path / "absent.yaml"))


@register_node("ownprotocoltest.Gender@1")
class Gender(Node):
    """The toy images have the grey 40 n + 20, and the odd ones are of `b`; the last is black."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"probs": Tensor("B", 2, semantic="cls.probs")}
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def forward(self, **inputs: Any) -> dict[str, Any]:
        grey = torch.stack([image.float().mean() for image in inputs["images"]])
        odd = ((grey - 20) / 40).round() % 2
        return {"probs": torch.stack([1 - odd, odd], dim=1)}


GENDER = {
    "schema": "graph/1",
    "inputs": {"images": "image"},
    "nodes": {"m": {"type": "ownprotocoltest.Gender@1", "inputs": {"images": "images"}}},
    "outputs": {"gender:probs": "m:probs"},
}


@pytest.mark.parametrize(
    ("media", "missing", "want"),
    [
        ("image", "error", {"n": 6, "accuracy": 1.0}),
        ("face", "error", {"n": 6, "accuracy": 1.0}),  # the full image, where no face is found
        ("face", "drop", {"n": 5, "no_face": 1, "accuracy": 1.0}),
    ],
)
def test_the_classes_of_any_label(
    photos: Path, tmp_path: Path, media: str, missing: str, want: dict[str, Any]  # noqa: F811
) -> None:  # fmt: skip
    entry = {
        "data": {"split": "all", "missing": missing},
        "inputs": {"images": media},
        "target": "gender",
        "task": "facial-gender-classification",
        "prediction": "gender:probs",
        "classes": ["a", "b"],
        "metrics": ["accuracy", "balanced_accuracy"],
    }
    file = own(tmp_path, **entry)
    assert service.protocol_check(file)["evaluate"] is None
    run = evaluate(GraphModel(GENDER), file, device="cpu")
    scores = run.metrics["datasets"]["all"]
    # the black image has the label b, and the node calls it a: grey 0 is place -0.5, or 0
    if missing == "error":
        want = want | {"accuracy": 5 / 6}
    assert {k: scores[k] for k in want} == pytest.approx(want)
    assert {r["label"] for r in run.predictions("all")} == {0, 1}

    typo = own(tmp_path, **entry | {"classes": ["a", "c"]})
    assert "gender has no ['c']; it has ['a', 'b']" in service.protocol_check(typo)["evaluate"]


def test_a_sample_without_a_class_is_named(
    photos: Path, tmp_path: Path  # noqa: F811
) -> None:  # fmt: skip
    card = photos / "Toy/card.yaml"
    data = yaml.safe_load(card.read_text(encoding="utf-8"))
    data["layers"]["gender"]["values"]["2"] = "c"
    write(card, data)
    service.data_scan([tmp_path / "data"])
    entry = {
        "data": {"split": "all", "where": {"age": [20, 24]}}, "inputs": {"images": "image"},
        "target": "gender", "task": "t", "prediction": "gender:probs", "classes": ["a", "c"],
        "metrics": ["accuracy"],
    }  # fmt: skip
    file = own(tmp_path, **entry)
    assert "2 of the 5 samples" in service.protocol_check(file)["evaluate"]
    with pytest.raises(EvaluationError, match=r"where: \{gender: \[a, c\]\}"):
        evaluate(GraphModel(GENDER), file, device="cpu")


def test_several_labels(photos: Path, tmp_path: Path) -> None:  # noqa: F811
    path = tmp_path / "my.yaml"
    both = {"data": {"split": "all"}, "inputs": {"images": "image"}, "target": ["age", "gender"]}
    one = {
        "extends": "labels@v1", "target": "gender", "task": "t", "prediction": "gender:probs",
        "classes": ["a", "b"], "metrics": ["accuracy"],
    }  # fmt: skip
    write(path, {
        "protocols": "protocols/1", "dataset": "lab/Toy@v2", "labels@v1": both, "gender@v1": one,
    })  # fmt: skip
    data = load_dataset(f"{path}#labels@v1", "all")
    assert data.column_names == ["sample_id", "image", "age", "gender"]
    assert "one protocol per label" in service.protocol_check(f"{path}#labels@v1")["evaluate"]
    run = evaluate(GraphModel(GENDER), f"{path}#gender@v1", device="cpu")
    assert run.metrics["datasets"]["all"]["accuracy"] == pytest.approx(5 / 6)
