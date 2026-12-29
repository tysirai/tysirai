"""Lidar scans (#885): the card fields, both layouts, labels per point, missing scans, ids from
the columns of the records, and an evaluation and a training on scans of different sizes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch

pytest.importorskip("datasets")

from tysirai.catalog.cards import ArraySpec, CardError, DatasetCard, Layer
from tysirai.catalog.scanner import Registry, scan
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.data.arrays import ArrayError, read_array, read_point_labels
from tysirai.data.loaders import (
    DataNotFoundError,
    load_dataset,
    register_records,
    resolve_split,
    split_ids,
)
from tysirai.eval.evaluator import evaluate
from tysirai.eval.protocol import Protocol
from tysirai.hosts.integrity import sha256_file
from tysirai.runs.store import RunStore

KITTI = {
    "shape": [None, 4],
    "stored": "float32",
    "fields": {"x": "m", "y": "m", "z": "m", "reflectance": None},
}
NUSCENES = {
    "shape": [None, 5],
    "stored": "float32",
    "fields": {"x": "m", "y": "m", "z": "m", "intensity": None, "ring": None},
}
SEEN: list[Any] = []


@register_node("pointtest.Mean@1")
class Mean(Node):
    """The mean of each field over the points of each scan; keeps the batches it reads."""

    inputs = {"x": Tensor("B", "N", 4, dtype="float32")}  # noqa: RUF012
    outputs: dict[str, Port] = {"features": Tensor("B", 4)}  # noqa: RUF012
    ragged: ClassVar[frozenset[str]] = frozenset({"x"})

    def forward(self, **inputs: Any) -> dict[str, Any]:
        SEEN.append([tuple(x.shape) for x in inputs["x"]])
        return {"features": torch.stack([x.mean(dim=0) for x in inputs["x"]])}


def rows(root: Path, rels: list[str]) -> list[dict[str, Any]]:
    """One row per frame; a frame of the drive `gone` has no scan."""
    found = []
    for rel in (r for r in rels if r.endswith(".bin")):
        drive, frame = Path(rel).stem.split("_")
        gone = drive == "gone"
        found.append(
            {
                "drive": drive, "frame": frame, "scan": None if gone else rel,
                "points": rel.replace(".bin", ".label"), "label": int(frame) % 2,
            }
        )  # fmt: skip
    return found


register_records("pointtest.rows", rows)


@pytest.mark.parametrize("layout", [KITTI, NUSCENES])
def test_a_scan_in_each_layout(tmp_path: Path, layout: dict[str, Any]) -> None:
    raw = np.arange(3 * layout["shape"][1], dtype="<f4").reshape(3, -1)
    raw.tofile(tmp_path / "a.pcd.bin")
    np.save(tmp_path / "a.npy", raw)
    spec = ArraySpec(**layout)
    found = read_array(str(tmp_path / "a.pcd.bin"), spec)
    assert found.dtype == torch.float32 and found.tolist() == raw.tolist()
    assert torch.equal(found, read_array(str(tmp_path / "a.npy"), spec))


def test_a_file_of_another_size_is_named(tmp_path: Path) -> None:
    whole = np.zeros((3, 4), dtype="<f4").tobytes()
    for name, data in (("cut.bin", whole[:-1]), ("point.bin", whole[:-4]), ("none.bin", b"")):
        (tmp_path / name).write_bytes(data)
        with pytest.raises(ArrayError, match=rf"^s1: {name} has {len(data)} bytes"):
            read_array(str(tmp_path / name), ArraySpec(**KITTI), "s1")
    (tmp_path / "two.bin").write_bytes(whole)
    with pytest.raises(ArrayError, match="16 bytes"):  # two items of a shape without a null
        read_array(str(tmp_path / "two.bin"), ArraySpec(shape=[1, 4], stored="float32"))
    with pytest.raises(ArrayError, match="only one axis"):
        read_array(str(tmp_path / "two.bin"), ArraySpec(shape=[None, None], stored="float32"))
    with pytest.raises(ArrayError, match=r"gone\.bin cannot be read"):
        read_array(str(tmp_path / "gone.bin"), ArraySpec(**KITTI))


@pytest.mark.parametrize("stored", ["uint8", "uint32"])
def test_labels_per_point(tmp_path: Path, stored: str) -> None:
    np.zeros((3, 4), dtype="<f4").tofile(tmp_path / "a.bin")
    given = np.array([1, 0, np.iinfo(stored).max], dtype=stored)
    given.tofile(tmp_path / "a.label")
    where = str(tmp_path / "a.label"), stored, str(tmp_path / "a.bin")
    points, labels = read_point_labels(*where, ArraySpec(**KITTI))
    assert points.shape == (3, 4) and labels.dtype == torch.int64
    assert labels.tolist() == given.tolist()
    given[:2].tofile(tmp_path / "a.label")
    with pytest.raises(ArrayError, match=r"s1: 2 labels in a\.label for 3 points in a\.bin"):
        read_point_labels(*where, ArraySpec(**KITTI), "s1")


def test_two_labels_in_one_value(tmp_path: Path) -> None:
    """SemanticKITTI: the class in the lower 16 bits, the instance in the upper 16 bits."""
    np.zeros((3, 4), dtype="<f4").tofile(tmp_path / "a.bin")
    classes, instances = [10, 252, 65535], [0, 7, 65535]
    stored = [i << 16 | c for c, i in zip(classes, instances, strict=True)]
    np.array(stored, dtype="<u4").tofile(tmp_path / "a.label")
    where = str(tmp_path / "a.label"), "uint32", str(tmp_path / "a.bin"), ArraySpec(**KITTI)
    assert read_point_labels(*where, bits=(0, 15))[1].tolist() == classes
    assert read_point_labels(*where, bits=(16, 31))[1].tolist() == instances
    assert read_point_labels(*where, bits=(0, 31))[1].tolist() == stored
    assert read_point_labels(*where)[1].tolist() == stored


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ({"stored": "int32"}, "only with stored"),
        ({"stored": None}, "only with stored"),
        ({"bits": [0, 32]}, "not a range in 0 to 31"),
        ({"bits": [5, 4]}, "not a range"),
        ({"bits": [-1, 4]}, "greater than or equal to 0"),
    ],
)
def test_bits_that_do_not_fit_are_refused(change: dict[str, Any], words: str) -> None:
    layer = {"type": "seg.mask", "scheme": "class", "level": "point", "stored": "uint32",
             "bits": [0, 15]}  # fmt: skip
    assert Layer.model_validate(layer).model_dump(mode="json")["bits"] == [0, 15]
    with pytest.raises(ValueError, match=words):
        Layer.model_validate({**layer, **change})
    plain = Layer(type="seg.mask", scheme="class", level="point", stored="uint32")
    assert "bits" not in plain.model_dump()  # the hash of the published cards stays


def test_two_layers_share_a_column_by_their_bits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = {"scheme": "s", "level": "point", "stored": "uint8"}

    def changed(first: Any, second: Any, form: str = "records") -> dict[str, Any]:
        layers = {"label": {"type": "cls.label", "scheme": "odd frames"},
                  "points": {**base, "type": "seg.mask", "bits": first},
                  "things": {**base, "type": "seg.instance", "bits": second}}  # fmt: skip
        columns = {"lidar": "scan", "label": "label", "points": "points", "things": "points"}
        return {**data, "layers": layers, "variants": {
            "v": {**data["variants"]["v"], "columns": columns, "format": form}}}  # fmt: skip

    data = make(tmp_path, monkeypatch)
    for wrong in (
        changed([0, 3], [3, 7]),
        changed([0, 3], None),
        changed([0, 3], [4, 7], "parquet"),
    ):
        with pytest.raises(CardError, match=r"\['points'\] are mapped to more than one field"):
            DatasetCard.parse(wrong)
    card = DatasetCard.parse(changed([0, 1], [2, 7]))
    card.save(tmp_path / "catalog" / "Scans")
    rows = load_dataset("lab/Scans@v1", "test", needs=["lidar", "points", "things"])
    assert DatasetCard.load(tmp_path / "catalog" / "Scans").layers["things"].bits == (2, 7)
    spec, found = card.samples.arrays["lidar"], {}
    for name in ("points", "things"):
        layer = card.layers[name]
        assert layer.stored is not None
        found[name] = read_point_labels(
            rows[0][name], layer.stored, rows[0]["lidar"], spec, bits=layer.bits
        )[1].tolist()
    assert found == {"points": [3, 3], "things": [1, 1]}  # 7 is stored: 0b111


def make(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **changes: Any) -> dict[str, Any]:
    """A `records` copy with two frames of 2 and 3 points in `test`, one without a scan in
    `gaps`, registered; gives the data of its card."""
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    root = tmp_path / "copy"
    root.mkdir()
    for name, n in (("0000_10", 2), ("0000_11", 3), ("gone_12", 1)):
        np.full((n, 4), n, dtype="<f4").tofile(root / f"{name}.bin")
        np.full(n, 7, dtype=np.uint8).tofile(root / f"{name}.label")
    names = sorted(p.name for p in root.iterdir())
    data = {
        "name": "lab/Scans", "version": "v1", "title": "Scans", "tasks": ["toy/scan"],
        "license": {"name": "unknown", "redistribution": "unstated", "commercial": "unstated",
                    "checked": "2026-12-28"},
        "acquire": {"access": "open", "source": "https://example.org"},
        "governance": {"access": "public", "allowed_uses": ["research"]},
        "samples": {"id": "{drive}/{frame}", "media": {"lidar": "point-cloud"},
                    "arrays": {"lidar": KITTI}},
        "layers": {"label": {"type": "cls.label", "scheme": "odd frames"},
                   "points": {"type": "seg.mask", "scheme": "class", "level": "point",
                              "stored": "uint8"}},
        "splits": {"test": {"size": 2}, "gaps": {"size": 3}},
        "variants": {"v": {
            "format": "records", "labels": "pointtest.rows",
            "columns": {"lidar": "scan", "label": "label", "points": "points"},
            "splits": {"test": names[:4], "gaps": names},
            "files": {n: sha256_file(root / n) for n in names},
        }},
        **changes,
    }  # fmt: skip
    card = DatasetCard.parse(data)
    card.save(tmp_path / "catalog" / "Scans")
    (tmp_path / "home").mkdir()
    config = json.dumps({"catalogs": [str(tmp_path / "catalog")]})  # JSON is YAML
    (tmp_path / "home" / "config.yaml").write_text(config, encoding="utf-8")
    registry = Registry()
    registry.update(scan([root], [card], registry), [root])
    registry.save()
    return data


def test_the_records_of_scans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    card = DatasetCard.parse(make(tmp_path, monkeypatch))
    data = load_dataset("lab/Scans@v1", "test", needs=["lidar", "points"])
    assert data["sample_id"][:] == ["0000/10", "0000/11"]  # from the columns of the reader
    spec = card.samples.arrays["lidar"]
    points, labels = read_point_labels(data[1]["points"], "uint8", data[1]["lidar"], spec)
    assert points.shape == (3, 4) and labels.tolist() == [7, 7, 7]
    source = resolve_split("lab/Scans@v1", "test")
    assert split_ids(source.card, source.copy, "test") == data["sample_id"][:]

    whole = load_dataset("lab/Scans@v1", "gaps", needs=["label"])  # the scan is not read
    assert len(whole) == 3 and whole[2]["lidar"] is None
    with pytest.raises(DataNotFoundError, match="1 of the 3 samples of split 'gaps' have no"):
        load_dataset("lab/Scans@v1", "gaps", needs=["lidar"])


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"scan": "../outside.bin"}, "files of 'lidar' of split 'test' are not files of the split"),
        ({"points": "other.label"}, "files of 'points' of split 'test' are not files"),
        ({"frame": "10"}, "two samples of split 'test' have the id 0000/10"),
        ({"drive": None}, r"needs \['drive'\], which row 0"),
    ],
)
def test_wrong_records_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, Any], match: str
) -> None:
    make(tmp_path, monkeypatch)
    from tysirai.data import loaders

    changed = {"pointtest.rows": lambda root, rels: [{**r, **change} for r in rows(root, rels)]}
    monkeypatch.setattr(loaders, "_records_readers", changed)
    with pytest.raises(DataNotFoundError, match=match):
        load_dataset("lab/Scans@v1", "test")


def test_the_card_checks_its_scans(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = make(tmp_path, monkeypatch)
    card = DatasetCard.load(tmp_path / "catalog" / "Scans")
    assert card == DatasetCard.parse(data)  # also the field without a unit
    assert list(card.samples.arrays["lidar"].fields or {}) == ["x", "y", "z", "reflectance"]
    samples = data["samples"]
    for arrays, match in (
        ({}, "samples.arrays has no 'lidar'"),
        ({"lidar": {**KITTI, "shape": [None, 5]}}, "4 names, the last axis has 5"),
        ({"lidar": {**KITTI, "shape": [None, None, 4]}}, r"has the shape \[null, F\]"),
        ({"lidar": {"shape": [None, 4], "stored": "float32"}}, "and F fields"),
        ({"lidar": {**KITTI, "unit": "m"}}, "each of the fields has its own"),
    ):
        with pytest.raises(CardError, match=match):
            DatasetCard.parse({**data, "samples": {**samples, "arrays": arrays}})
    # a card without a copy may leave the layout open
    DatasetCard.parse({**data, "variants": {}, "samples": {**samples, "arrays": {}}})
    layers = {**data["layers"], "points": {**data["layers"]["points"], "level": "sample"}}
    with pytest.raises(CardError, match="only for labels of the level point"):
        DatasetCard.parse({**data, "layers": layers})


def test_old_cards_do_not_name_the_new_fields() -> None:
    """The hash of a card is in the id of every run."""
    assert "fields" not in ArraySpec(shape=[2], stored="uint8").model_dump(mode="json")
    assert "stored" not in Layer(type="cls.label", scheme="x").model_dump(mode="json")


def test_evaluation_and_training_take_scans_of_different_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("accelerate")
    from tysirai.train.recipe import Recipe
    from tysirai.train.trainer import train

    make(tmp_path, monkeypatch)
    graph = {
        "schema": "graph/1", "task": "toy/scan", "inputs": {"x": "tensor"},
        "nodes": {
            "mean": {"type": "pointtest.Mean@1", "inputs": {"x": "x"}},
            "head": {"type": "cls.LinearHead@1", "args": {"in_features": 4, "num_classes": 2},
                     "inputs": {"features": "mean:features"}},
        },
        "outputs": {"cls:logits": "head:logits", "cls:probs": "head:probs"},
    }  # fmt: skip
    protocol = {
        "protocol": "protocol/2", "name": "toy/scan", "version": "v1", "title": "Toy",
        "task": "toy/scan", "inputs": {"x": "lidar"}, "target": "label",
        "prediction": "cls:probs", "preprocessing": "none", "metrics": ["accuracy"],
        "primary": "accuracy", "multiclass": {"classes": ["even", "odd"]},
        "groups": {"all": {"title": "All"}},
        "datasets": [{"name": "D", "dataset": "lab/Scans@v1", "split": "test", "group": "all"}],
    }  # fmt: skip
    options: dict[str, Any] = {"device": "cpu", "store": RunStore(tmp_path / "runs")}
    SEEN.clear()
    result = evaluate(GraphModel(graph), Protocol.parse(protocol), **options)
    assert result.metrics["datasets"]["D"]["n"] == 2
    assert {s for batch in SEEN for s in batch} == {(2, 4), (3, 4)}
    entry = {**protocol["datasets"][0], "split": "gaps"}
    with pytest.raises(DataNotFoundError, match="have no 'lidar'"):
        evaluate(GraphModel(graph), Protocol.parse({**protocol, "datasets": [entry]}), **options)

    (tmp_path / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    recipe = {
        "recipe": "recipe/1", "model": str(tmp_path / "graph.json"),
        "data": {"train": [{"dataset": "lab/Scans@v1", "split": "test"}], "media": "lidar",
                 "target": "label"},
        "loss": {"type": "cross_entropy", "logits": "head:logits"},
        "optimizer": {"name": "sgd", "lr": 0.1}, "schedule": {"name": "constant"},
        "steps": 2, "batch_size": 2,
    }  # fmt: skip
    SEEN.clear()
    train(Recipe.model_validate(recipe), tmp_path / "run", device="cpu")
    assert [(2, 4), (3, 4)] in [sorted(batch) for batch in SEEN]


@register_node("pointtest.Pixels@1")
class Pixels(Node):
    """The mean of each channel of a range image."""

    inputs = {"image": Tensor("B", 2, "H", "W", dtype="float32")}  # noqa: RUF012
    outputs: dict[str, Port] = {"features": Tensor("B", 2)}  # noqa: RUF012

    def forward(self, **inputs: Any) -> dict[str, Any]:
        SEEN.append(inputs["image"])
        return {"features": inputs["image"].mean(dim=(2, 3))}


LIDAR = {"beams": [35, 5, -25], "rows": "nearest", "columns": 8, "azimuth": [180, -180],
         "range": [1, 80]}  # fmt: skip


def test_training_and_evaluation_through_a_range_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("accelerate")
    from tysirai import load
    from tysirai.eval.evaluator import EvaluationError
    from tysirai.train.recipe import Recipe, TrainSplit
    from tysirai.train.trainer import TrainingError, _array_spec, _check_sensors, train

    data = make(tmp_path, monkeypatch)

    def card_with(sensor: dict[str, Any]) -> None:
        arrays = {"lidar": {**KITTI, "sensor": sensor}}
        DatasetCard.parse({**data, "samples": {**data["samples"], "arrays": arrays}}).save(
            tmp_path / "catalog" / "Scans"
        )

    card_with(LIDAR)
    args = {"sensor": LIDAR, "fields": list(KITTI["fields"]), "channels": ["reflectance"]}
    graph = {
        "schema": "graph/1", "task": "toy/scan", "inputs": {"x": "tensor"},
        "nodes": {
            "to": {"type": "lidar.ToRangeImage@1", "args": {**args, "columns": 4},
                   "inputs": {"scans": "x"}},
            "mean": {"type": "pointtest.Pixels@1", "inputs": {"image": "to:image"}},
            "head": {"type": "cls.LinearHead@1", "args": {"in_features": 2, "num_classes": 2},
                     "inputs": {"features": "mean:features"}},
        },
        "outputs": {"cls:logits": "head:logits", "cls:probs": "head:probs"},
    }  # fmt: skip
    (tmp_path / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    recipe = Recipe.model_validate({
        "recipe": "recipe/1", "model": str(tmp_path / "graph.json"),
        "data": {"train": [{"dataset": "lab/Scans@v1", "split": "test"}], "media": "lidar",
                 "target": "label"},
        "loss": {"type": "cross_entropy", "logits": "head:logits"},
        "optimizer": {"name": "sgd", "lr": 0.1}, "schedule": {"name": "constant"},
        "steps": 2, "batch_size": 2,
    })  # fmt: skip
    SEEN.clear()
    model = train(recipe, tmp_path / "run", device="cpu")
    assert SEEN[0].shape == (2, 2, 3, 4) and int((SEEN[0][:, 0] > 0).sum()) == 2
    record = json.loads((model / "training.json").read_text(encoding="utf-8"))
    assert record["arrays"]["lidar"]["sensor"]["beams"] == LIDAR["beams"]

    protocol = Protocol.parse({
        "protocol": "protocol/2", "name": "toy/scan", "version": "v1", "title": "Toy",
        "task": "toy/scan", "inputs": {"x": "lidar"}, "target": "label",
        "prediction": "cls:probs", "preprocessing": "none", "metrics": ["accuracy"],
        "primary": "accuracy", "multiclass": {"classes": ["even", "odd"]},
        "groups": {"all": {"title": "All"}},
        "datasets": [{"name": "D", "dataset": "lab/Scans@v1", "split": "test", "group": "all"}],
    })  # fmt: skip
    options: dict[str, Any] = {"device": "cpu", "store": RunStore(tmp_path / "runs")}
    trained = load(f"file://{model.as_posix()}")
    card_with({**LIDAR, "beams": [35, 5, -20]})
    with pytest.raises(EvaluationError, match="beams of the sensor differ"):
        evaluate(trained, protocol, **options)
    with pytest.raises(EvaluationError, match=r"nodes\.to\.args\.sensor: \['beams'\] differ"):
        evaluate(GraphModel(graph), protocol, **options)  # a model without a record
    other = {**graph["nodes"]["to"]["args"], "sensor": {**LIDAR, "beams": [9, 5, -20]}}
    unused = {**graph["nodes"]["to"], "args": other}  # no output needs it, so it does not run
    card_with(LIDAR)
    idle = GraphModel({**graph, "nodes": {**graph["nodes"], "idle": unused}})
    assert evaluate(idle, protocol, **options).metrics["datasets"]["D"]["n"] == 2
    card_with(LIDAR)
    assert evaluate(GraphModel(graph), protocol, **options).metrics["datasets"]["D"]["n"] == 2
    card_with({**LIDAR, "beams": [35, 5, -20]})
    with pytest.raises(TrainingError, match=r"nodes\.to\.args\.sensor: \['beams'\] differ"):
        train(recipe, tmp_path / "other", device="cpu")
    assert not (tmp_path / "other" / "model").exists()

    # two datasets with different sensors: fine for a model of points, not for this one
    two = DatasetCard.load(tmp_path / "catalog" / "Scans").model_dump(mode="json")
    two["samples"]["arrays"]["lidar"].pop("sensor")
    DatasetCard.parse({**two, "name": "lab/More"}).save(tmp_path / "catalog" / "More")
    more = {"dataset": "lab/More@v1", "split": "test"}
    both = recipe.model_copy(update={"data": recipe.data.model_copy(
        update={"train": [*recipe.data.train, TrainSplit.model_validate(more)]})})  # fmt: skip
    spec = _array_spec(both)
    assert spec is not None and spec.fields == KITTI["fields"]
    card_with(LIDAR)
    with pytest.raises(TrainingError, match="does not describe the sensor of 'lidar' of lab/More"):
        _check_sensors(trained, both, both.data.train)


def test_the_sensor_values_of_a_sample_are_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.data import loaders

    data = make(tmp_path, monkeypatch)

    def card_with(column: str) -> DatasetCard:
        own = {k: v for k, v in LIDAR.items() if k != "beams"} | {"per_sample": {"beams": column}}
        arrays = {"lidar": {**KITTI, "sensor": own}}
        return DatasetCard.parse({**data, "samples": {**data["samples"], "arrays": arrays}})

    card = card_with("angles")
    card.save(tmp_path / "catalog" / "Scans")
    for angles in ([35.0, 5.0], None):
        changed = {
            "pointtest.rows": lambda root, rels, a=angles: [
                {**r, "angles": a if r["frame"] == "11" else [30.0, 0.0]} for r in rows(root, rels)
            ]
        }
        monkeypatch.setattr(loaders, "_records_readers", changed)
        if angles is None:
            load_dataset("lab/Scans@v1", "test", needs=["label"])  # the scans are not read
            with pytest.raises(DataNotFoundError, match=r"1 of the 2 samples .* have no beams"):
                load_dataset("lab/Scans@v1", "test", needs=["lidar"])
        else:
            found = load_dataset("lab/Scans@v1", "test", needs=["lidar"])
            sensor = card.samples.arrays["lidar"].sensor
            assert sensor is not None
            assert sensor.filled({"beams": found[1]["angles"]}).angles() == angles
    with pytest.raises(CardError, match=r"per_sample of 'lidar' uses \['label'\]"):
        card_with("label")
    with pytest.raises(CardError, match=r"uses \['scan'\]"):  # the column of another field
        card_with("scan")
