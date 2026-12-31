"""Numeric arrays (#879): the card field, the reader, and an evaluation on `.npy` and parquet."""

from __future__ import annotations

import json
import shutil
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import tysirai
from tysirai.catalog.cards import ArraySpec, CardError, DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, Text
from tysirai.data.arrays import ArrayError, array_meaning, compare_meanings, read_array, read_rows
from tysirai.data.loaders import DataNotFoundError, SplitSource, read_split, register_labels
from tysirai.eval.evaluator import EvaluationError, evaluate
from tysirai.eval.protocol import Protocol
from tysirai.hosts.integrity import sha256_file
from tysirai.runs.store import RunStore

DEPTH = {"shape": [2, None, None], "stored": "uint16", "scale": 0.001, "unit": "m", "missing": 0}
SEEN: list[torch.Tensor] = []


@register_node("arraytest.Reader@1")
class Reader(Node):
    """Names the depth of the first cell; keeps the batches it reads."""

    inputs = {"x": Tensor("B", 2, "H", "W", dtype="float32")}  # noqa: RUF012
    outputs: dict[str, Port] = {"labels": Text("B", semantic="text")}  # noqa: RUF012

    def forward(self, **inputs: Any) -> dict[str, Any]:
        SEEN.append(inputs["x"].clone())
        return {"labels": [f"{float(x[0, 0, 0]):.3f}" for x in inputs["x"]]}


@register_node("arraytest.Mean@1")
class Mean(Node):
    """The mean of each channel; keeps the batches it reads."""

    inputs = {"x": Tensor("B", 2, "H", "W", dtype="float32")}  # noqa: RUF012
    outputs: dict[str, Port] = {"features": Tensor("B", 2)}  # noqa: RUF012

    def forward(self, **inputs: Any) -> dict[str, Any]:
        SEEN.append(inputs["x"].clone())
        return {"features": inputs["x"].mean(dim=(2, 3))}


register_labels("arraytest.label", lambda root, rels: {r: {"label": int("0.2" in r)} for r in rels})
register_labels("arraytest.name", lambda root, rels: {r: {"text": Path(r).stem} for r in rels})


def test_scale_and_missing(tmp_path: Path) -> None:
    raw = np.array([[[1500, 0]], [[65535, 2]]], dtype=np.uint16)
    np.save(tmp_path / "a.npy", raw)
    spec = ArraySpec(**DEPTH)
    x = read_array(str(tmp_path / "a.npy"), spec)
    assert x.dtype == torch.float32 and x.shape == (2, 1, 2)
    assert x.tolist() == [[[1.5, 0.0]], [[np.float32(65.535), np.float32(0.002)]]]
    assert torch.equal(x, read_array(raw.tolist(), spec))  # a parquet cell gives the same
    kept = ArraySpec(shape=[2], stored="float32", scale=2.0, missing=-9999.9)
    assert read_array([1.0, -9999.9], kept).tolist() == [2.0, np.float32(-9999.9)]
    nan = read_array([1.0, float("nan")], ArraySpec(shape=[2], stored="float32", missing="nan"))
    assert nan[0] == 1.0 and nan[1].isnan()


@pytest.mark.parametrize(
    ("value", "spec", "match"),
    [
        ([[1.0, 2.0]], {"shape": [2], "stored": "float32"}, "shape"),
        ([1.0, float("nan")], {"shape": [2], "stored": "float32"}, "not finite"),
        ([1, 70000], {"shape": [2], "stored": "uint16"}, "cannot hold"),
        ([1.0], {"shape": [1], "stored": "float32", "scale": 1e39}, "too large for float32"),
        ([1, None], {"shape": [2], "stored": "uint16"}, "not a numeric array"),
        ([[1], [1, 2]], {"shape": [2, None], "stored": "uint8"}, "not a numeric array"),
    ],
)
def test_wrong_values_are_refused(value: Any, spec: dict[str, Any], match: str) -> None:
    with pytest.raises(ArrayError, match=match):
        read_array(value, ArraySpec(**spec), "s1")


def test_wrong_files_are_refused(tmp_path: Path) -> None:
    spec = ArraySpec(shape=[2], stored="uint16")
    np.save(tmp_path / "f.npy", np.zeros(2, dtype=np.float32))
    with pytest.raises(ArrayError, match="stored as float32"):
        read_array(str(tmp_path / "f.npy"), spec)
    np.save(tmp_path / "o.npy", np.array([{}, {}], dtype=object), allow_pickle=True)
    with pytest.raises(ArrayError, match="not a readable"):  # a pickle is never run
        read_array(str(tmp_path / "o.npy"), spec)


def make(tmp_path: Path, fmt: str, **samples: Any) -> tuple[DatasetCard, Path]:
    root = tmp_path / fmt
    root.mkdir()
    arrays = {t: np.full((2, 3, 4), int(float(t) * 1000), np.uint16) for t in ("1.500", "0.250")}
    if fmt == "parquet":
        datasets = pytest.importorskip("datasets")
        rows = {"depth": [a.tolist() for a in arrays.values()], "text": list(arrays)}
        datasets.Dataset.from_dict(rows).to_parquet(str(root / "a.parquet"))
        names, columns = ["a.parquet"], {"depth": "depth", "text": "text"}
    else:
        for name, a in arrays.items():
            np.save(root / f"{name}.npy", a)
        names, columns = [f"{t}.npy" for t in arrays], {"depth": "path", "text": "text"}
    media = {"id": "{split}/{row}", "media": {"depth": "array"}, "arrays": {"depth": DEPTH}}
    variant = {
        "format": fmt, "columns": columns, "splits": {"test": names},
        "files": {n: sha256_file(root / n) for n in names},
        **({"labels": "arraytest.name"} if fmt == "image-folder" else {}),
    }  # fmt: skip
    card = {
        "name": "lab/Depth", "version": "v1", "title": "Depth", "tasks": ["str/recognition"],
        "license": {"name": "unknown", "redistribution": "unstated", "commercial": "unstated",
                    "checked": "2026-12-28"},
        "acquire": {"access": "open", "source": "https://example.org"},
        "governance": {"access": "public", "allowed_uses": ["research"]},
        "samples": {**media, **samples},
        "layers": {"text": {"type": "text.labels", "scheme": "word"}},
        "splits": {"test": {"size": 2}}, "variants": {"v": variant},
    }  # fmt: skip
    return DatasetCard.parse(card), root


@pytest.mark.parametrize("fmt", ["image-folder", "parquet"])
def test_evaluate_reads_arrays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fmt: str) -> None:
    pytest.importorskip("rapidfuzz")
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    card, root = make(tmp_path, fmt)
    card.save(tmp_path / "catalog" / "Depth")
    registry = Registry()
    registry.update(scan([root], [card], registry), [root])
    registry.save()
    model = GraphModel(
        {
            "schema": "graph/1", "task": "str/recognition", "inputs": {"x": "tensor"},
            "nodes": {"reader": {"type": "arraytest.Reader@1", "inputs": {"x": "x"}}},
            "outputs": {"text:labels": "reader:labels"},
        }
    )  # fmt: skip
    protocol = Protocol.parse(
        {
            "name": "toy/depth", "version": "v1", "title": "Toy", "task": "str/recognition",
            "inputs": {"x": "depth"}, "target": "text", "prediction": "text:labels",
            "preprocessing": "none", "metrics": ["word_accuracy"], "primary": "word_accuracy",
            "normalization": {"keep": None}, "groups": {"all": {"title": "All"}},
            "datasets": [
                {"name": "D", "dataset": "lab/Depth@v1", "split": "test", "group": "all"}
            ],
        }
    )  # fmt: skip
    SEEN.clear()
    store = RunStore(tmp_path / "runs")
    options = {"device": "cpu", "catalogs": [tmp_path / "catalog"], "store": store}
    result = evaluate(model, protocol, **options)
    assert result.metrics["datasets"]["D"]["word_accuracy"] == 1.0
    assert SEEN[0].dtype == torch.float32 and SEEN[0].shape == (2, 2, 3, 4)
    if fmt == "image-folder":  # a card that states another type than the files have
        wrong = {"depth": {**DEPTH, "stored": "int32"}}
        other = card.model_dump(mode="json")
        other["samples"]["arrays"] = wrong
        DatasetCard.parse(other).save(tmp_path / "catalog" / "Depth")
        with pytest.raises(EvaluationError, match="stored as uint16, the card says int32"):
            evaluate(model, protocol, **options)


def test_the_card_checks_its_arrays(tmp_path: Path) -> None:
    card, _ = make(tmp_path, "image-folder")
    again = DatasetCard.load(card.save(tmp_path / "saved")).samples.arrays["depth"]
    assert again == ArraySpec(**DEPTH)
    data = card.model_dump(mode="json")
    for arrays, match in (
        ({}, "no entry for 'depth'"),
        ({"depth": DEPTH, "other": DEPTH}, "arrays.other"),
        ({"depth": {**DEPTH, "missing": "nan"}}, "cannot hold nan"),
        ({"depth": {**DEPTH, "missing": -1}}, "cannot hold -1"),
        ({"depth": {**DEPTH, "scale": 0}}, "scale"),
        ({"depth": {**DEPTH, "stored": "float16", "missing": 1e5}}, "float16 cannot hold"),
        ({"depth": {**DEPTH, "stored": "float32", "missing": 1e39}}, "float32 cannot hold"),
        ({"depth": {**DEPTH, "stored": "float64", "missing": -1e100}}, "float32 cannot hold"),
    ):
        data["samples"]["arrays"] = arrays
        with pytest.raises(CardError, match=match):
            DatasetCard.parse(data)


def test_the_lowest_float_can_mean_missing() -> None:
    lowest = ArraySpec(shape=[2], stored="float32", missing=-3.4028235e38)  # a common choice
    assert read_array([1.0, -3.4028235e38], lowest)[1] == torch.finfo(torch.float32).min


def test_a_path_in_a_parquet_cell_is_never_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets = pytest.importorskip("datasets")
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    card, root = make(tmp_path, "parquet")
    np.save(tmp_path / "outside.npy", np.zeros((2, 3, 4), np.uint16))
    rows = {"depth": [str(tmp_path / "outside.npy")] * 2, "text": ["a", "b"]}
    datasets.Dataset.from_dict(rows).to_parquet(str(root / "a.parquet"))
    data = card.model_dump(mode="json")
    data["variants"]["v"]["files"]["a.parquet"] = sha256_file(root / "a.parquet")
    card = DatasetCard.parse(data)
    registry = Registry(tmp_path / "registry.json")
    registry.update(scan([root], [card], registry), [root])
    copy = registry.find(card.name, card.version, "test")[0]
    source = SplitSource(card, copy, "test", dict(card.variants["v"].files))
    with pytest.raises(DataNotFoundError, match="must hold the numbers as lists"):
        read_split(source, registry)


def test_cards_without_arrays_do_not_name_the_field() -> None:
    """The hash of a card is in the id of every run."""
    from tysirai.catalog.cards import Samples

    assert "arrays" not in Samples(id="{row}", media={"image": "image"}).model_dump(mode="json")


def test_training_reads_the_arrays_of_the_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A uint16 column with a scale gives the same float32 values in both, missing cells too."""
    pytest.importorskip("accelerate")
    from tysirai.eval.latency import benchmark_latency
    from tysirai.train.features import split_features
    from tysirai.train.recipe import Recipe
    from tysirai.train.trainer import TrainingError, train

    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    card, root = make(tmp_path, "image-folder")
    data = card.model_dump(mode="json")
    np.save(root / "0.250.npy", np.array([[[250, 0]] * 3] * 2, np.uint16).repeat(2, axis=2))
    data["variants"]["v"]["files"]["0.250.npy"] = sha256_file(root / "0.250.npy")
    data["layers"] = {"label": {"type": "cls.label", "scheme": "two depths"}}
    data["variants"]["v"] |= {
        "columns": {"depth": "path", "label": "label"}, "labels": "arraytest.label"
    }  # fmt: skip
    data["splits"] = {"part": {"size": 2}}
    data["variants"]["v"]["splits"] = {"part": ["1.500.npy", "0.250.npy"]}
    card = DatasetCard.parse(data)
    card.save(tmp_path / "catalog" / "Depth")
    (tmp_path / "home").mkdir(exist_ok=True)
    config = json.dumps({"catalogs": [str(tmp_path / "catalog")]})  # JSON is YAML
    (tmp_path / "home" / "config.yaml").write_text(config, encoding="utf-8")
    registry = Registry()
    registry.update(scan([root], [card], registry), [root])
    registry.save()
    graph = {
        "schema": "graph/1", "task": "toy/depth", "inputs": {"x": "tensor"},
        "nodes": {
            "mean": {"type": "arraytest.Mean@1", "inputs": {"x": "x"}},
            "head": {"type": "cls.LinearHead@1", "args": {"in_features": 2, "num_classes": 2},
                     "inputs": {"features": "mean:features"}},
        },
        "outputs": {"cls:logits": "head:logits", "cls:probs": "head:probs"},
    }  # fmt: skip
    (tmp_path / "graph.json").write_text(json.dumps(graph), encoding="utf-8")
    split = {"dataset": "lab/Depth@v1", "split": "part"}
    fields = {
        "recipe": "recipe/1", "model": str(tmp_path / "graph.json"),
        "data": {"train": [split], "val": [split], "media": "depth", "target": "label"},
        "loss": {"type": "cross_entropy", "logits": "head:logits"},
        "optimizer": {"name": "sgd", "lr": 0.1}, "schedule": {"name": "constant"},
        "steps": 2, "batch_size": 2,
    }  # fmt: skip
    SEEN.clear()
    out = train(Recipe.model_validate(fields), tmp_path / "run", device="cpu")
    trained = [t for t in SEEN if len(t) == 2]
    assert trained and all(t.dtype == torch.float32 for t in SEEN)
    files = [read_array(str(root / n), ArraySpec(**DEPTH)) for n in ("1.500.npy", "0.250.npy")]
    assert all(any(torch.equal(x, f) for f in files) for t in trained for x in t)
    assert files[1][0, 0].tolist() == [0.25, 0.25, 0.0, 0.0]  # 0 is missing and stays
    model = tysirai.load(f"file://{out.as_posix()}")
    found = split_features(
        model, "mean:features", "lab/Depth@v1", "part", media="depth", target="label"
    )
    assert found.features[:, 0].tolist() == pytest.approx([1.5, 0.125])
    protocol = Protocol.parse(
        {
            "protocol": "protocol/2", "name": "toy/depth", "version": "v1", "title": "Toy",
            "task": "toy/depth", "inputs": {"x": "depth"}, "target": "label",
            "prediction": "cls:probs", "preprocessing": "none", "metrics": ["accuracy"],
            "primary": "accuracy", "multiclass": {"classes": ["far", "near"]},
            "groups": {"all": {"title": "All"}},
            "datasets": [{"name": "D", **split, "group": "all"}],
        }
    )  # fmt: skip
    SEEN.clear()
    benchmark_latency(model, protocol, n=2, warmup=0, repeats=1, batch_size=1, device="cpu")
    assert all(any(torch.equal(x, f) for f in files) for t in SEEN for x in t)
    from datasets import Dataset

    from tysirai.check import check_evaluation, check_training

    # rows given in code: with a sample_id they hold the stored values of the card, also in
    # torch format; without one they are fed as they are, and the validation still reads the card
    raw = np.stack([np.load(root / n) for n in ("1.500.npy", "0.250.npy")])
    given = {"depth": raw.tolist(), "label": [0, 1]}
    for extra, scale in (
        ({"sample_id": ["a", "b"]}, 0.001),
        ({"depth": raw.astype(float).tolist()}, 1.0),
    ):
        SEEN.clear()
        rows = Dataset.from_dict({**given, **extra}).with_format(
            "torch", columns=["depth"], output_all_columns=True
        )
        train(Recipe.model_validate(fields), tmp_path / f"rows-{scale}", device="cpu", data=rows)
        fed = {round(float(x[0, 0, 0]), 4) for t in SEEN for x in t}
        assert fed == {1.5, 0.25} | {1500 * scale, 250 * scale}
    bad = Dataset.from_dict({"sample_id": ["first", "second"], **given, "depth": [[1], [2]]})
    with pytest.raises(TrainingError, match=r"^(first|second): shape"):
        train(Recipe.model_validate(fields), tmp_path / "bad", device="cpu", data=bad)

    (tmp_path / "recipe.yaml").write_text(json.dumps(fields), encoding="utf-8")
    checks = check_training(tmp_path / "recipe.yaml", tmp_path / "checked", device="cpu")
    said = {c.area: c.status for c in checks}
    assert said["one batch"] == said["targets"] == "ok", checks
    for change, match in (
        ({"resize": [2, 2]}, "data.resize: 'depth' is an array"),
        ({"augment": {"hflip": 0.5}}, "data.augment: 'depth' is an array"),
    ):
        wrong = Recipe.model_validate({**fields, "data": {**fields["data"], **change}})
        with pytest.raises(TrainingError, match=match):
            train(wrong, tmp_path / "refused", device="cpu")
        assert not (tmp_path / "refused").exists()
    # another meaning of the values is refused by an evaluation, its check and a probe (#931)
    record = json.loads((out / "training.json").read_text(encoding="utf-8"))
    assert record["arrays"] == {"depth": {"unit": "m", "missing": 0.0}}
    store = RunStore(tmp_path / "runs")
    for name, spec, match in (
        ("Same", {**DEPTH, "scale": 1.0}, None),
        ("Millimetre", {**DEPTH, "scale": 1.0, "unit": "mm"}, r"lab/Millimetre@v1: .*unit 'm'"),
        ("Missing", {**DEPTH, "missing": 9}, r"lab/Missing@v1: .*\(lab/Depth@v1\): missing value"),
        ("Unsaid", {k: v for k, v in DEPTH.items() if k != "unit"}, None),
    ):
        data["name"], data["samples"]["arrays"] = f"lab/{name}", {"depth": spec}
        other = DatasetCard.parse(data)
        other.save(tmp_path / "catalog" / name)
        place = Path(shutil.copytree(root, tmp_path / name))
        registry.update(scan([place], [other], registry), [place])
        registry.save()
        plan = protocol.model_copy(update={"datasets": [
            protocol.datasets[0].model_copy(update={"dataset": f"lab/{name}@v1"})]})  # fmt: skip
        said_now: list[str] = []
        where = {"media": "depth", "target": "label"}
        if match is None:
            run = evaluate(model, plan, device="cpu", store=store, progress=said_now.append)
            meant = {"unit": spec.get("unit"), "missing": 0.0}
            assert run.record["arrays"] == {
                "D": {"depth": {"test": meant, "model": record["arrays"]["depth"]}}
            }
            warned = [s for s in said_now if "may differ from the training: unit 'm'" in s]
            assert len(warned) == (name == "Unsaid"), said_now
            continue
        with pytest.raises(EvaluationError, match=match):
            evaluate(model, plan, device="cpu", store=store)
        with pytest.raises(EvaluationError, match=match):
            split_features(model, "mean:features", f"lab/{name}@v1", "part", **where)
        with monkeypatch.context() as patched:
            patched.setattr("tysirai.eval.protocol.load_protocol", lambda ref, plan=plan: plan)
            found_now = check_evaluation(f"file://{out}", "toy/depth@v1", device="cpu")
        assert ("arrays", "fail") in {(c.area, c.status) for c in found_now}, found_now
        assert not any(c.area == "one batch" and c.status == "ok" for c in found_now)
    (out / "training.json").unlink()  # a model without the record still runs, with a note
    said_now = []
    evaluate(tysirai.load(f"file://{out}"), protocol, device="cpu", store=RunStore(tmp_path / "r2"),
             progress=said_now.append)  # fmt: skip
    assert any("no record of them" in s for s in said_now)
    data["name"], data["samples"]["arrays"] = "lab/Millimetres", {"depth": {**DEPTH, "scale": 1.0}}
    DatasetCard.parse(data).save(tmp_path / "catalog" / "Millimetres")
    mixed = {**fields["data"], "val": [{**split, "dataset": "lab/Millimetres@v1"}]}
    with pytest.raises(TrainingError, match=r"\['lab/Millimetres@v1'\] and lab/Depth@v1 do not"):
        train(Recipe.model_validate({**fields, "data": mixed}), tmp_path / "refused", device="cpu")


@pytest.mark.parametrize(
    ("trained", "tested", "wrong", "unknown"),
    [
        ({"scale": 0.001, "unit": "m"}, {"stored": "float32", "unit": "m"}, [], []),
        ({"unit": "m"}, {"unit": "mm"}, ["unit 'm' in the training, 'mm' here"], []),
        ({"unit": "m"}, {}, [], ["unit 'm' in the training, None here"]),
        ({"missing": 0}, {"missing": 9}, ["missing value 0.0 in the training, 9.0 here"], []),
        ({"missing": 0}, {}, [], ["missing value 0.0 in the training, None here"]),
        ({"fields": {"x": "m", "i": None}}, {"fields": {"x": "m", "i": None}}, [], []),
        ({"fields": {"x": "m", "i": None}}, {"fields": {"x": "cm", "i": None}},
         ["unit of x 'm' in the training, 'cm' here"], []),
        ({"fields": {"x": "m", "i": None}}, {"fields": {"x": "m", "r": None}}, [],
         ["field 'i' in the training, 'r' here"]),
    ],
)  # fmt: skip
def test_what_two_descriptions_of_an_array_say(
    trained: dict[str, Any], tested: dict[str, Any], wrong: list[str], unknown: list[str]
) -> None:
    base = {"shape": [None, 2], "stored": "uint16"}
    meant = [array_meaning(ArraySpec.model_validate({**base, **d})) for d in (trained, tested)]
    assert compare_meanings(*json.loads(json.dumps(meant))) == (wrong, unknown)


STORED = ("uint8", "uint16", "uint32", "int8", "int16", "int32")


@pytest.mark.parametrize("kind", [*STORED, "float16", "float32", "float64"])
def test_a_parquet_column_gives_the_values_of_its_lists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """`read_rows` against `data[key]`, bit for bit, also through an index table (#933)."""
    datasets = pytest.importorskip("datasets")
    monkeypatch.setattr("tysirai.data.arrays.SMALL", 0)
    draw = np.random.default_rng(0)
    if kind.startswith("float"):
        cells = [draw.normal(size=(2, 3, n)).astype(kind) for n in (4, 4, 1, 5, 2, 4)]
        cells[0][0, 0, :2] = np.nan, -0.0
    else:
        info = np.iinfo(kind)
        cells = [draw.integers(info.min, info.max, (2, 3, n), kind, endpoint=True)
                 for n in (4, 4, 1, 5, 2, 4)]  # fmt: skip
    block = datasets.List(datasets.List(datasets.List(datasets.Value(kind))))
    features = datasets.Features({"x": block, "label": datasets.Value("int64")})
    made = datasets.Dataset.from_dict({"x": cells, "label": list(range(6))}, features=features)
    made.to_parquet(str(tmp_path / "a.parquet"), batch_size=4)  # two row groups
    data = datasets.Dataset.from_parquet(str(tmp_path / "a.parquet"), cache_dir=str(tmp_path))
    spec = ArraySpec(shape=[2, 3, None], stored=kind, scale=0.5, missing="nan"
                     if kind.startswith("float") else None)  # fmt: skip
    odd = data.filter(lambda row: row["label"] % 2 == 1)
    views = [data, data.shuffle(seed=1), data.select([5, 0, 3]), odd, data.select_columns(["x"])]
    for view in views:
        for key in (slice(0, 3), slice(1, None), [2, 0], [1], slice(0, 0)):
            was, now = view[key], read_rows(view, key, "x")
            assert was.keys() == now.keys() and was.get("label") == now.get("label")
            assert len(was["x"]) == len(now["x"])
            for a, b in zip(was["x"], now["x"], strict=True):
                assert isinstance(b, np.ndarray)
                a, b = read_array(a, spec).numpy(), read_array(b, spec).numpy()
                assert a.shape == b.shape and a.tobytes() == b.tobytes()


def test_other_columns_and_formats_stay_as_they_are() -> None:
    datasets = pytest.importorskip("datasets")
    x = np.arange(24, dtype=np.uint16).reshape(2, 3, 4)
    fixed = datasets.Dataset.from_dict(
        {"x": x}, features=datasets.Features({"x": datasets.Array2D((3, 4), "uint16")})
    )
    assert np.array_equal(read_rows(fixed.select([1]), [0], "x")["x"][0], x[1])
    sized = datasets.List(datasets.List(datasets.Value("uint16"), length=4), length=3)
    fixed = datasets.Dataset.from_dict({"x": x}, features=datasets.Features({"x": sized}))
    found = read_rows(fixed, slice(1, 2), "x")["x"]
    assert isinstance(found[0], np.ndarray) and np.array_equal(found[0], x[1])
    assert np.array_equal(read_rows(fixed, 1, "x")["x"], x[1])  # one row: its cell, not a list
    own = fixed.with_transform(lambda rows: {"x": [np.zeros(1)] * len(rows["x"])})
    assert read_rows(own, [0], "x")["x"][0].tolist() == [0]
    paths = datasets.Dataset.from_dict({"x": ["a.npy"]})
    assert read_rows(paths, [0], "x") == {"x": ["a.npy"]}


@pytest.mark.parametrize(
    "cell",
    [None, [None, [1, 2]], [[1, None], [2, 3]], [[1, 2], [3]], [[], []], [], [[1, 2], [3, 70000]]],
)
def test_a_cell_that_is_no_block_of_numbers_is_refused_as_before(cell: Any) -> None:
    datasets = pytest.importorskip("datasets")
    kind = datasets.List(datasets.List(datasets.Value("int64")))
    data = datasets.Dataset.from_dict(
        {"x": [[[1, 2], [3, 4]], cell]}, features=datasets.Features({"x": kind})
    )
    spec = ArraySpec(shape=[2, 2], stored="uint16")
    good, bad = read_rows(data, slice(0, 2), "x")["x"]
    assert read_array(good, spec).tolist() == [[1, 2], [3, 4]]
    with pytest.raises(ArrayError) as was:
        read_array(data[1]["x"], spec, "s1")
    with pytest.raises(ArrayError) as now:
        read_array(bad, spec, "s1")
    assert str(now.value) == str(was.value) and str(now.value).startswith("s1: ")


def test_a_parquet_array_makes_no_object_per_number() -> None:
    datasets = pytest.importorskip("datasets")
    x = np.random.default_rng(0).integers(500, 9000, (4, 200, 200), np.uint16)
    kind = datasets.List(datasets.List(datasets.Value("uint16")))
    data = datasets.Dataset.from_dict({"x": list(x)}, features=datasets.Features({"x": kind}))
    read_rows(data, [0], "x")  # the imports
    tracemalloc.start()
    try:
        found = read_rows(data, slice(0, 4), "x")["x"]
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert np.array_equal(np.stack(found), x)
    assert peak < x.nbytes  # nested lists need 8 bytes per number for the pointers alone


def test_a_training_with_missing_cells_needs_no_code_of_the_user(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`missing: nan` with `array.Prepare@1` (#932), and the warning without it."""
    pytest.importorskip("accelerate")
    from tysirai.train.recipe import Recipe
    from tysirai.train.trainer import TrainingError, train

    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    card, root = make(tmp_path, "image-folder")
    data = card.model_dump(mode="json")
    names = data["variants"]["v"]["splits"]["test"]
    for name in names:
        depth = np.full((2, 3, 4), float(name[:5]), np.float32)
        depth[0, 0, 0] = np.nan
        np.save(root / name, depth)
        data["variants"]["v"]["files"][name] = sha256_file(root / name)
    data["samples"]["arrays"]["depth"] = {
        "shape": [2, None, None], "stored": "float32", "unit": "m", "missing": "nan"
    }  # fmt: skip
    data["layers"] = {"label": {"type": "cls.label", "scheme": "two depths"}}
    data["variants"]["v"] |= {
        "columns": {"depth": "path", "label": "label"}, "labels": "arraytest.label"
    }  # fmt: skip
    DatasetCard.parse(data).save(tmp_path / "catalog" / "Depth")
    (tmp_path / "home").mkdir(exist_ok=True)
    config = json.dumps({"catalogs": [str(tmp_path / "catalog")]})  # JSON is YAML
    (tmp_path / "home" / "config.yaml").write_text(config, encoding="utf-8")
    registry = Registry()
    registry.update(scan([root], [DatasetCard.parse(data)], registry), [root])
    registry.save()

    def trained(name: str, nodes: dict[str, Any], first: str) -> tuple[list[str], Path]:
        graph = {
            "schema": "graph/1", "task": "toy/depth", "inputs": {"x": "tensor"},
            "nodes": {
                **nodes, "flat": {"type": "torch.nn.Flatten", "inputs": {"x": first}},
                "head": {"type": "cls.LinearHead@1", "args": {"in_features": 24, "num_classes": 2},
                         "inputs": {"features": "flat:out"}},
            },
            "outputs": {"cls:logits": "head:logits", "cls:probs": "head:probs"},
        }  # fmt: skip
        (tmp_path / f"{name}.json").write_text(json.dumps(graph), encoding="utf-8")
        recipe = Recipe.model_validate({
            "recipe": "recipe/1", "model": str(tmp_path / f"{name}.json"),
            "data": {"train": [{"dataset": "lab/Depth@v1", "split": "test"}], "media": "depth",
                     "target": "label"},
            "loss": {"type": "cross_entropy", "logits": "head:logits"},
            "optimizer": {"name": "sgd", "lr": 0.1}, "schedule": {"name": "constant"},
            "steps": 2, "batch_size": 2,
        })  # fmt: skip
        train(recipe, tmp_path / name, device="cpu", progress=said.append)
        return said, tmp_path / name

    said: list[str] = []
    args = {"missing": "nan", "mean": [1.0, 1.0], "std": [0.5, 0.5]}
    prepare = {"type": "array.Prepare@1", "args": args, "inputs": {"values": "x"}}
    _, out = trained("with", {"prepare": prepare}, "prepare:values")
    log = [json.loads(x) for x in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(log) == 2 and all(np.isfinite(r["loss"]) for r in log)
    assert not any("missing value" in line for line in said)
    protocol = Protocol.parse({
        "protocol": "protocol/2", "name": "toy/depth", "version": "v1", "title": "Toy",
        "task": "toy/depth", "inputs": {"x": "depth"}, "target": "label",
        "prediction": "cls:probs", "preprocessing": "none", "metrics": ["accuracy"],
        "primary": "accuracy", "multiclass": {"classes": ["far", "near"]},
        "groups": {"all": {"title": "All"}},
        "datasets": [{"name": "D", "dataset": "lab/Depth@v1", "split": "test", "group": "all"}],
    })  # fmt: skip
    # the leak check refuses the trained one on its own split
    model = GraphModel(json.loads((tmp_path / "with.json").read_text(encoding="utf-8")))
    result = evaluate(
        model, protocol, device="cpu", store=RunStore(tmp_path / "runs"), registry=registry
    )
    assert result.metrics["datasets"]["D"]["n"] == 2
    with pytest.raises(TrainingError, match="the loss is nan"):
        trained("without", {}, "x")
    assert any("has no array.Prepare node" in line for line in said)
