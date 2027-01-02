"""Fields that a protocol file makes from others: bins, map, join and functions."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch
import yaml
from test_listed_cards import AGE, catalog, photos, write  # noqa: F401  (fixtures)
from test_own_protocol import GENDER
from typer.testing import CliRunner

from tysirai import service
from tysirai.catalog.derived import Derived, UntrustedFunctionError, trusting_code
from tysirai.cli.main import app
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.data.loaders import load_dataset
from tysirai.eval.evaluator import EvaluationError, evaluate
from tysirai.eval.protocol import ProtocolError, load_protocol

CODE = """
from PIL import ImageOps

open(__file__ + ".ran", "a").write("x")

def invert(image, times=1):
    for _ in range(times):
        image = ImageOps.invert(image)
    return image

def light(image):
    return image.getpixel((0, 0))[0]

def known(age):
    return age if age < 23 else None

def older(age, gender):
    return f"{gender}{age + 100:g}"
"""
MADE = {
    "group": {"from": "age", "bins": {"young": [0, 21], "older": [22, 24]}},
    "letter": {"from": "gender", "map": {"a": "A", "b": "B"}},
    "both": {"from": ["letter", "group"], "join": True},
    "text": {"from": ["age", "gender"], "apply": "mine.py:older"},
    "negative": {"from": "image", "apply": "mine.py:invert"},
    "kept": {"from": "image", "apply": "mine.py:invert", "settings": {"times": 2}, "when": "once"},
    "light": {"from": "negative", "apply": "mine.py:light"},
    "dark_face": {"from": "face", "apply": "mine.py:invert"},
    "tens": {"from": "age", "apply": "number.round@1", "settings": {"step": 10}},
}


def own(folder: Path, entries: dict[str, Any], fields: dict[str, Any] = MADE) -> str:
    (folder / "mine.py").write_text(CODE, encoding="utf-8")
    head = {"protocols": "protocols/1", "dataset": "lab/Toy@v2", "fields": fields}
    write(folder / "my.yaml", head | entries)
    return str(folder / "my.yaml")


def entry(target: Any, media: str = "image", **data: Any) -> dict[str, Any]:
    return {"data": {"split": "all", **data}, "inputs": {"images": media}, "target": target}


def test_labels_from_labels(photos: Path, tmp_path: Path) -> None:  # noqa: F811
    file = own(tmp_path, {"mine@v1": entry(["group", "both", "tens"])})
    data = load_dataset(file, "all")
    assert data.column_names == ["sample_id", "image", "group", "both", "tens"]
    rows = {r["sample_id"][6:8]: (r["group"], r["both"], r["tens"]) for r in data}
    assert rows["20"] == ("young", "A young", 20) and rows["23"] == ("older", "B older", 20)
    assert rows["25"] == (None, None, 20)  # in no interval
    chosen = own(tmp_path, {"mine@v1": entry("age", where={"group": "older"})})
    assert sorted(load_dataset(chosen, "all")["age"]) == [22, 23, 24]
    assert not (tmp_path / "mine.py.ran").exists()  # nothing here needs the code


def test_a_function_of_a_file(photos: Path, tmp_path: Path) -> None:  # noqa: F811
    file = own(tmp_path, {"mine@v1": entry(["text", "light"], "negative")})
    assert load_protocol_error(file)  # several labels: it is only loaded
    with pytest.raises(UntrustedFunctionError, match="--trust-code"):
        load_dataset(file, "all")
    assert "--trust-code" in service.protocol_check(file)["data"]
    assert not (tmp_path / "mine.py.ran").exists()
    assert service.protocol_check(file, trust_code=True)["data"] is None

    data = load_dataset(file, "all", trust_code=True)
    by_age = {r["text"]: r for r in data}
    assert by_age["b121"]["negative"].getpixel((0, 0)) == (195,) * 3  # 255 - 60
    assert by_age["b121"]["light"] == 195
    assert data.with_format("numpy")[1]["negative"].shape == (6, 8, 3)
    assert pickle.loads(pickle.dumps(data))[0]["light"] == data[0]["light"]  # a worker process
    ready = data.with_transform(lambda b: {"x": [i.size for i in b["negative"]]})
    assert ready[0]["x"] == (8, 6)

    with trusting_code():  # another file is another protocol, and is not trusted by its name
        before = load_protocol(own(tmp_path, {"a@v1": scored("letter", "negative")})).identity()
    (tmp_path / "mine.py").write_text(CODE + "\n# changed\n", encoding="utf-8")
    assert load_protocol(str(tmp_path / "my.yaml")).identity() != before


def load_protocol_error(file: str) -> bool:
    with pytest.raises(ProtocolError, match="one protocol per"):
        load_protocol(file)
    return True


def scored(target: str, media: str = "image", **data: Any) -> dict[str, Any]:
    return entry(target, media, **data) | {
        "task": "t", "prediction": "gender:probs", "classes": ["A", "B"], "metrics": ["accuracy"],
    }  # fmt: skip


def test_a_field_is_kept_once(photos: Path, tmp_path: Path) -> None:  # noqa: F811
    file = own(tmp_path, {"mine@v1": entry("age", "kept")})
    first = load_dataset(file, "all", trust_code=True)
    folder = tmp_path / "cache/fields"
    made = sorted(p for p in folder.rglob("*.arrow"))
    again = load_dataset(file, "all", trust_code=True)
    assert made and sorted(folder.rglob("*.arrow")) == made
    for a, b in zip(first, again, strict=True):
        n = int(a["age"]) - 20
        assert a["kept"].getpixel((0, 0)) == b["kept"].getpixel((0, 0))
        assert a["kept"].getpixel((0, 0)) == ((0, 0, 0) if n == 5 else (40 * n + 20,) * 3)


def test_evaluate_on_made_fields(photos: Path, tmp_path: Path) -> None:  # noqa: F811
    model = GraphModel(GENDER)

    def scores(media: str, **more: Any) -> dict[str, Any]:
        file = own(tmp_path, {"mine@v1": scored("letter", media, **more)})
        run = evaluate(model, file, device="cpu", trust_code=True)
        found: dict[str, Any] = run.metrics["datasets"]["all"]
        return found

    assert scores("image")["accuracy"] == scores("kept")["accuracy"] == pytest.approx(5 / 6)
    # in the negative, 235 - 40 n, the node finds the place 5 - n: every answer is the other one
    assert scores("negative")["accuracy"] == 0
    assert scores("dark_face")["accuracy"] == 0  # the model, then the function
    assert scores("dark_face", missing="drop")["n"] == 5
    file = own(tmp_path, {"mine@v1": scored("letter", "negative")})
    with pytest.raises(ValueError, match="--trust-code"):
        evaluate(GraphModel(GENDER | {"task": "other"}), file, device="cpu", limit=3)


@register_node("derivedtest.Years@1")
class Years(Node):
    """The mean grey of an image as an age."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"years": Tensor("B", semantic="age.real")}
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"years": torch.stack([image.float().mean() for image in inputs["images"]])}


def test_a_made_number_without_a_value(photos: Path, tmp_path: Path) -> None:  # noqa: F811
    fields = {"known": {"from": "age", "apply": "mine.py:known"}}
    graph = GENDER | {
        "nodes": {"m": {"type": "derivedtest.Years@1", "inputs": {"images": "images"}}},
        "outputs": {"age:years": "m:years"},
        "task": "facial-age-estimation",
    }
    about = {k: AGE[k] for k in ("title", "task", "prediction", "metrics", "primary")}
    mine = entry("known") | about
    file = own(tmp_path, {"mine@v1": mine}, fields)
    with pytest.raises(EvaluationError, match=r"samples have no 'known'.*where"):
        evaluate(GraphModel(graph), file, device="cpu", trust_code=True)
    chosen = entry("known", where={"known": [0, 100]}) | about
    file = own(tmp_path, {"mine@v1": chosen}, fields)
    run = evaluate(GraphModel(graph), file, device="cpu", trust_code=True)
    assert run.metrics["datasets"]["all"]["n"] == 3


def test_a_model_on_the_field_of_a_function(
    photos: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    corner = {"model": "lab/Corner@v1", "output": "faces", "found": "found"}
    fields = MADE | {"own": corner | {"from": "negative"}}
    entries = {"mine@v1": scored("letter", "own"), "plain@v1": scored("letter", "face")}
    file = own(tmp_path, entries, fields)
    with trusting_code():
        done = service.data_prepare(f"{file}#mine@v1", "own", device="cpu")
    assert (done["samples"], done["made"], done["from"]) == (6, 6, "negative")
    rows = load_dataset(f"{file}#mine@v1", "all", trust_code=True)
    assert rows.column_names == ["sample_id", "own", "letter"]
    model = GraphModel(GENDER)
    for name, expected in (("mine", 0), ("plain", 5 / 6)):
        run = evaluate(model, f"{file}#{name}@v1", device="cpu", trust_code=True)
        assert run.metrics["datasets"]["all"]["accuracy"] == pytest.approx(expected)
    changed = fields | {"negative": MADE["negative"] | {"settings": {"times": 2}}}
    own(tmp_path, entries, changed)  # another function gives other faces: none is reused
    with trusting_code():
        again = service.data_prepare(f"{file}#mine@v1", "own", device="cpu")
    assert again["made"] == 6 and again["folders"] != done["folders"]
    own(tmp_path, entries, fields | {"own": corner | {"from": "dark_face"}})
    with pytest.raises(ProtocolError, match="field of another one"):
        load_protocol(f"{file}#mine@v1")


def test_several_labels_in_one_command(
    photos: Path, tmp_path: Path  # noqa: F811
) -> None:  # fmt: skip
    how = {"task": "t", "prediction": "gender:probs", "metrics": ["accuracy"]}
    target = {"letter": how | {"classes": ["A", "B"]}, "gender": how | {"classes": ["a", "b"]}}
    file = own(tmp_path, {"mine@v1": entry(target)})
    assert load_dataset(file, "all").column_names == ["sample_id", "image", "letter", "gender"]
    about = service.protocol_check(file)
    assert about["evaluate"] is None and len(about["labels"]) == 2
    GraphModel(GENDER).save_pretrained(tmp_path / "model")
    args = ["evaluate", f"file://{(tmp_path / 'model').as_posix()}", "--protocol", file]
    done = CliRunner().invoke(app, [*args, "--device", "cpu", "--json", "--trust-code"])
    assert done.exit_code == 0, done.output
    runs = json.loads(done.stdout)
    assert [r["protocol"] for r in runs] == ["lab/Toy/mine-letter@v1", "lab/Toy/mine-gender@v1"]
    assert [r["datasets"]["all"]["accuracy"] for r in runs] == [pytest.approx(5 / 6)] * 2
    with pytest.raises(ProtocolError, match="mine-letter@v1"):
        load_protocol(file)


def test_an_export_has_the_field_that_only_the_groups_use(
    photos: Path, tmp_path: Path  # noqa: F811
) -> None:  # fmt: skip
    fields = {"adult": {"from": "age", "bins": {"young": [0, 30], "old": [31, 99]}}}
    groups = {"groups_by": [{"layer": ["adult", "gender"]}]}
    target = {"task": "facial-age-estimation", "prediction": "age:years", "metrics": ["mae"]}
    file = own(tmp_path, {"mine@v1": entry("age") | target | groups}, fields)
    out = tmp_path / "my.zip"
    service.protocol_export(file, out, yes=True)
    identity = load_protocol(file).identity()
    service.protocol_import(out)
    assert load_protocol("lab/Toy/mine@v1").identity() == identity


def test_an_export_names_the_file_with_the_function(
    photos: Path, tmp_path: Path  # noqa: F811
) -> None:  # fmt: skip
    entries = photos / "Toy/protocols.yaml"
    kept = yaml.safe_load(entries.read_text(encoding="utf-8"))
    file = own(tmp_path, {"mine@v1": scored("letter", "negative")})
    out = tmp_path / "my.zip"
    about = service.protocol_export(file, out, yes=True)
    assert "mine.py:invert" in about["requires"][0]
    assert not any(name.endswith(".py") for name in about["files"])
    identity = load_protocol(file).identity()
    folder = Path(service.protocol_import(out)["folder"])
    name = "lab/Toy/mine@v1"
    assert load_protocol(name).identity() == identity
    from tysirai.catalog import derived

    derived._files.clear()
    derived._loaded.clear()
    with pytest.raises(ValueError, match="ask the author"):
        load_dataset(name, "all", trust_code=True)
    (folder / "Toy/mine.py").write_text(CODE, encoding="utf-8")
    assert len(load_dataset(name, "all", trust_code=True)) == 6
    assert yaml.safe_load(entries.read_text(encoding="utf-8")) == kept


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        ({"from": "age"}, "give one of"),
        ({"from": "age", "bins": {"a": [0, 5], "b": [5, 9]}}, "common value"),
        ({"from": "age", "bins": {"a": [5, 0]}}, "lowest"),
        ({"from": ["age", "gender"], "map": {"a": "b"}}, "name one field"),
        ({"from": "gender", "map": {"a": True}}, "in quotes"),
        ({"from": "age", "apply": "os.system"}, "not my_functions.py:name"),
        ({"from": "age", "apply": "image.absent@1"}, "function of TysirAI"),
    ],
)
def test_a_field_with_a_fault(spec: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Derived.model_validate(spec)


def test_a_circle_and_a_missing_file(photos: Path, tmp_path: Path) -> None:  # noqa: F811
    circle = {"x": {"from": "y", "join": True}, "y": {"from": "x", "join": True}}
    with pytest.raises(ProtocolError, match="x from y from x"):
        load_dataset(own(tmp_path, {"a@v1": entry("x")}, circle), "all")
    absent = {"x": {"from": "age", "apply": "absent.py:f"}}
    with pytest.raises(ProtocolError, match="no file"):
        load_dataset(own(tmp_path, {"a@v1": entry("x")}, absent), "all")
