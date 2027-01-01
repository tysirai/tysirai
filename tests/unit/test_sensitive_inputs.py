"""A sensitive label is an input of a model only with a permission (`allow_sensitive`, #1058)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch
import yaml
from test_listed_cards import catalog, photos, write  # noqa: F401  (fixtures)

from tysirai.catalog.cards import Layer
from tysirai.catalog.derived import register_function, sensitive_inputs
from tysirai.catalog.tiers import find_card
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.data.loaders import load_dataset
from tysirai.eval.evaluator import evaluate
from tysirai.eval.protocol import Protocol, ProtocolError, load_protocol
from tysirai.train.probe import ProbeRecipe, fit_probe
from tysirai.train.recipe import Recipe, TrainSplit, sensitive_media, training_data
from tysirai.train.trainer import TrainingError, check_folder, train, training_record


@register_function("sensitivetest.mark@1")
def mark(image: Any, label: Any) -> Any:
    """The image, white for the label `b`."""
    return image.point(lambda _: 255) if label == "b" else image


@register_node("sensitivetest.Grey@1")
class Grey(Node):
    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {
        "years": Tensor("B", semantic="age.real"),
        "logits": Tensor("B", 2, semantic="cls.logits"),
    }

    def __init__(self) -> None:
        super().__init__()
        self.head = torch.nn.Linear(1, 2)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        grey = inputs["images"].float().mean((1, 2, 3)) / 255
        return {"years": grey, "logits": self.head(grey[:, None])}


GRAPH = {
    "schema": "graph/1",
    "inputs": {"images": "image"},
    "nodes": {"m": {"type": "sensitivetest.Grey@1", "inputs": {"images": "images"}}},
    "outputs": {"age:years": "m:years", "cls:logits": "m:logits"},
}
FIELDS = {
    "group": {"from": "gender", "map": {"a": "a", "b": "b"}},
    "marked": {"from": ["image", "group"], "apply": "sensitivetest.mark@1"},
    "years": {"from": ["image", "age"], "apply": "sensitivetest.mark@1"},
}


def own(folder: Path, media: str, **entry: Any) -> str:
    about = {
        "data": {"split": "all"}, "inputs": {"images": media}, "target": "age",
        "task": "facial-age-estimation", "prediction": "age:years", "metrics": ["mae"],
    }  # fmt: skip
    path = folder / "my.yaml"
    data = {"protocols": "protocols/1", "dataset": "lab/Toy@v2", "fields": FIELDS}
    write(path, {**data, "my@v1": about | entry})
    return str(path)


def of_the_dataset(photos: Path) -> None:  # noqa: F811
    file = photos / "Toy/protocols.yaml"
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    write(file, data | {"fields": data["fields"] | FIELDS})


@pytest.mark.parametrize(
    ("kind", "marked", "sensitive"),
    [
        ("face.gender", False, True), ("face.identity_number", False, True),
        ("person.birth_date", False, True), ("speaker.country", False, True),
        ("person.id", False, True), ("face.ethnicity", False, True), ("face.race", False, True),
        ("age.real", False, False), ("person.in_lfw", False, False), ("face.box", False, False),
        ("det.boxes", False, False), ("cls.name", False, False), ("cow.identity", False, False),
        ("multilabel.labels", True, True),
    ],
)  # fmt: skip
def test_what_is_sensitive(kind: str, marked: bool, sensitive: bool) -> None:
    assert Layer(type=kind, scheme="s", sensitive=marked).is_sensitive is sensitive


def test_a_protocol_names_the_label(photos: Path, tmp_path: Path) -> None:  # noqa: F811
    said = r"sensitive labels \['gender'\] of lab/Toy; .* allow_sensitive: \[gender\]"
    with pytest.raises(ProtocolError, match=said):
        load_protocol(own(tmp_path, "marked"))
    with pytest.raises(ProtocolError, match=said):  # a permission for one label is for no other
        load_protocol(own(tmp_path, "marked", allow_sensitive=["age"]))
    with pytest.raises(ProtocolError, match="in a list"):
        load_protocol(own(tmp_path, "marked", allow_sensitive=True))

    file = own(tmp_path, "marked", allow_sensitive=["gender"])
    protocol = load_protocol(file)
    assert protocol.identity()["sensitive_inputs"] == ["gender"]
    run = evaluate(GraphModel(GRAPH), file, device="cpu")
    assert run.metrics["datasets"]["all"]["n"] == 6
    white = [r["prediction"] for r in run.predictions("all")]
    assert sum(v == pytest.approx(1) for v in white) == 3  # the model did read the label

    # not an input of the model: a target, a group, a condition; and a label that is not sensitive
    for file in (
        own(tmp_path, "image", data={"split": "all", "where": {"gender": "b"}}),
        own(tmp_path, "image", score={"by": ["gender"]}),
        own(tmp_path, "years"),
    ):
        assert "sensitive_inputs" not in load_protocol(file).identity()
    assert "marked" in load_dataset(own(tmp_path, "marked"), "all").column_names  # own code


def test_a_protocol_file_of_a_pack_names_the_label(photos: Path, tmp_path: Path) -> None:  # noqa: F811
    protocol = load_protocol(own(tmp_path, "marked", allow_sensitive=["gender"]))
    assert protocol.check_datasets() == []
    data = protocol.model_dump(mode="json", by_alias=True, exclude_none=True)
    assert Protocol.parse(data).check_datasets() == []
    del data["sensitive_inputs"]
    (problem,) = Protocol.parse(data).check_datasets()
    assert "sensitive labels ['gender'] of lab/Toy" in problem and "sensitive_inputs" in problem


def recipe(folder: Path, **data: Any) -> Recipe:
    (folder / "model.json").write_text(json.dumps(GRAPH), encoding="utf-8")
    split = {"dataset": "lab/Toy@v2", "split": "all"}
    path = folder / "recipe.yaml"
    write(path, {
        "recipe": "recipe/1", "model": str(folder / "model.json"), "steps": 1, "batch_size": 2,
        "data": {"train": [split], "media": "marked", "target": "label"} | data,
        "loss": {"type": "cross_entropy", "logits": "m:logits"},
        "optimizer": {"name": "adam", "lr": 0.01},
    })  # fmt: skip
    return Recipe.load(path)


def test_two_labels_are_allowed_together(photos: Path) -> None:  # noqa: F811
    card = find_card("lab/Toy@v2").card
    layers = {n: Layer(type=f"face.{n}", scheme="s") for n in ("gender", "race")}
    card = card.model_copy(update={"layers": layers})
    names = ["gender", "race"]
    assert sensitive_inputs(card, names, iter(names), {}, {}) == names
    assert sensitive_inputs(card, names, None, {}, {}) == names
    with pytest.raises(ValueError, match=r"\['race'\]"):
        sensitive_inputs(card, names, iter(["gender"]), {}, {})


def test_a_made_field_with_the_name_of_a_medium(photos: Path) -> None:  # noqa: F811
    file = photos / "Toy/protocols.yaml"
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    data["fields"]["image"] = {"from": "gender", "apply": "sensitivetest.mark@1"}
    write(file, data)
    splits = [TrainSplit(dataset="lab/Toy@v2", split="all")]
    with pytest.raises(ValueError, match=r"\['gender'\]"):
        sensitive_media(splits, "image", [])


def test_a_recipe_names_the_label(photos: Path, tmp_path: Path) -> None:  # noqa: F811
    of_the_dataset(photos)
    file = photos / "Toy/protocols.yaml"
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    data["fields"]["label"] = {"from": "gender", "map": {"a": 0, "b": 1}}
    write(file, data)
    out = tmp_path / "run"
    with pytest.raises(TrainingError, match=r"data\.media: .*allow_sensitive: \[gender\]"):
        train(recipe(tmp_path), out, device="cpu")
    with pytest.raises(TrainingError, match=r"data\.media: 'gender' is a label of lab/Toy"):
        train(recipe(tmp_path, media="gender", allow_sensitive=["gender"]), out, device="cpu")
    assert not out.exists()

    train(recipe(tmp_path, allow_sensitive=["gender"]), out, device="cpu")
    record = json.loads((out / "model/training.json").read_text(encoding="utf-8"))
    assert record["sensitive_inputs"] == ["gender"]

    # a run from before this rule: the permission can be added, and its model is still read
    saved = json.loads((out / "recipe.json").read_text(encoding="utf-8"))
    del saved["data"]["allow_sensitive"]
    (out / "recipe.json").write_text(json.dumps(saved), encoding="utf-8")
    check_folder(out, recipe(tmp_path, allow_sensitive=["gender"]), resume=True)
    old = Recipe.model_validate(saved)
    model = GraphModel(GRAPH)
    assert training_record(old, out, model)["sensitive_inputs"] == ["gender"]
    train(recipe(tmp_path, media="image"), tmp_path / "plain", device="cpu")  # as a target
    record = json.loads((tmp_path / "plain/model/training.json").read_text(encoding="utf-8"))
    assert "sensitive_inputs" not in record


def test_a_condition_of_a_generative_model_names_the_label(photos: Path, tmp_path: Path) -> None:  # noqa: F811
    of_the_dataset(photos)
    file = photos / "Toy/protocols.yaml"
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    data["fields"]["label"] = {"from": "gender", "map": {"a": 0, "b": 1}}
    write(file, data)
    saved = json.loads(recipe(tmp_path, media="image").model_dump_json(exclude_none=True))
    del saved["loss"], saved["data"]["target"]
    saved["objective"] = {
        "type": "flow_matching", "input": "x", "time": "t", "output": "m:out",
        "condition": {"y": {"field": "label", "classes": 2}},
    }  # fmt: skip
    out = tmp_path / "run"
    for field in ("label", "gender"):  # made from the label, and the label itself
        saved["objective"]["condition"]["y"]["field"] = field
        said = r"objective\.condition: .*allow_sensitive: \[gender\]"
        with pytest.raises(TrainingError, match=said):
            train(Recipe.model_validate(saved), out, device="cpu")
        assert not out.exists()
    saved["data"]["allow_sensitive"] = ["gender"]
    record = training_record(Recipe.model_validate(saved), out, GraphModel(GRAPH))
    assert record["sensitive_inputs"] == ["gender"]


def test_a_field_that_a_model_makes(photos: Path) -> None:  # noqa: F811
    of_the_dataset(photos)
    file = photos / "Toy/protocols.yaml"
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    data["fields"]["face"]["from"] = "marked"  # the model of `face` reads the marked image
    write(file, data)
    splits = [TrainSplit(dataset="lab/Toy@v2", split="all")]
    with pytest.raises(ValueError, match=r"\['gender'\]"):
        sensitive_media(splits, "face", [])
    assert sensitive_media(splits, "face", ["gender"]) == ["gender"]
    assert sensitive_media(splits, "image", []) == []
    split = {"dataset": "lab/Toy@v2", "split": "all"}
    probe = ProbeRecipe.model_validate({
        "recipe": "probe/1", "model": "lab/None", "features": "m:logits", "classes": 2,
        "data": {"train": [split], "media": "marked"},
    })  # fmt: skip
    with pytest.raises(ValueError, match=r"allow_sensitive: \[gender\]"):
        fit_probe(probe, photos / "probe")
    assert sensitive_media([TrainSplit(dataset="lab/None", split="all")], "x", []) == []
    assert "sensitive_inputs" not in training_data("m", "scratch", [], [], None, [])
