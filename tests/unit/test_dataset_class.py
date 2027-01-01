"""`open_dataset`: the dataset, its splits, folds and protocols, own datasets and publishing."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import datasets
import numpy as np
import pytest
import test_listed_cards as listed
import torch
import yaml
from PIL import Image
from test_data_scan import env  # noqa: F401  (a fixture)
from test_listed_cards import catalog, photos, write  # noqa: F401  (fixtures)
from typer.testing import CliRunner

import tysirai
from tysirai.catalog.cards import CardError, DatasetCard, Layer
from tysirai.catalog.folds import FoldRule, divide, one_group
from tysirai.catalog.protocols import ProtocolFileError
from tysirai.catalog.tiers import CatalogError
from tysirai.cli.main import _show_scores, app
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.data import audit
from tysirai.data.dataset import Dataset, Split
from tysirai.data.loaders import RemovedSamplesWarning, iter_rows, read_column
from tysirai.data.share import FolderDatasets, HuggingFaceDatasets
from tysirai.eval.evaluator import evaluate
from tysirai.eval.protocol import load_protocol, protocol_names
from tysirai.eval.suite import Suite, SuiteError, evaluate_suite
from tysirai.hosts.base import HostError, VersionExistsError
from tysirai.runs.combine import CombineError, join_folds
from tysirai.runs.compare import CompareError, _value, compare_runs

ID = "sample_id"


@pytest.fixture
def toy(photos: Path) -> Dataset:  # noqa: F811
    return tysirai.open_dataset("lab/Toy@v2")


def table(n: int = 40) -> datasets.Dataset:
    """Images with a class, a number, a person and a text that is sometimes missing."""
    return datasets.Dataset.from_dict(
        {
            "image": [Image.new("RGB", (8, 6), (i, 2 * i, 3 * i)) for i in range(n)],
            "label": [i % 2 for i in range(n)],
            "age": [20 + i for i in range(n)],
            "person": [f"p{i // 4}" for i in range(n)],
            "note": [None if i % 4 == 0 else "seen" for i in range(n)],
        }
    ).cast_column("label", datasets.ClassLabel(names=["cat", "dog"]))


@pytest.fixture
def mine(catalog: Path) -> Dataset:  # noqa: F811
    return Dataset.from_hf(table(), name="me/pets")


def test_a_removed_sample_is_in_no_split_and_no_new_fold(photos: Path) -> None:  # noqa: F811
    first = next(iter(listed.FILES))
    line = f"{listed.code(first)}\twithdrawn\t1\n"
    write(photos / "Toy/removed.tsv", f"sample\treason\tversion\n{line}")
    data = tysirai.open_dataset("lab/Toy@v2")
    assert data.splits == {"all": 5}
    with pytest.warns(RemovedSamplesWarning):
        assert set(data.split("all").ids) == listed.FILES.keys() - {first}
        name = data.make_folds("age/two@v1", folds=2, split="all")
        ids = [i for fold in data.folds(name) for i in fold.test.ids]
    assert sorted(ids) == sorted(listed.FILES.keys() - {first})


# --- the split ------------------------------------------------------------------------------


def test_only_the_asked_fields(toy: Dataset) -> None:
    assert toy.splits == {"all": 6} and toy.fields[:3] == ["image", "age", "gender"]
    s = toy.split("all", fields=["age"])
    assert s.fields == ["age"] and [*s[0]] == [ID, "age"] and not s.changed
    assert s.ids == s["sample_id"][:] and len(s) == 6
    assert s[0:2] == {ID: s.ids[:2], "age": [s[0]["age"], s[1]["age"]]}
    assert toy.split("all").fields == ["image", "age", "gender"]
    with pytest.raises(ValueError, match="has no"):
        toy.split("all", fields=["weight"])


def test_every_function_gives_a_new_split(toy: Dataset) -> None:
    s = toy.split("all")
    old = s.filter(lambda row: row["age"] > 22)
    assert old.changed and not s.changed and len(s) == 6 and min(old["age"]) == 23
    assert not s.select_fields(["age"]).changed and s.shuffle(1).ids != s.ids
    assert s.shuffle(1).ids == s.shuffle(1).ids and sorted(s.shuffle(1).ids) == sorted(s.ids)
    made = old.map(lambda row: {"adult": row["age"] >= 24, "age": row["age"] + 1})
    assert made["age"][:] == [a + 1 for a in old["age"]]
    assert made["adult"][:] == [a >= 24 for a in old["age"]] and {*made["adult"]} == {True, False}
    assert made[0]["image"].size == old[0]["image"].size  # the images are still theirs
    with pytest.raises(KeyError, match="not opened by filter"):
        s.filter(lambda row: row["image"])
    with pytest.raises(ValueError, match="only labels"):
        s.map(lambda row: {"image": 1})
    groups = s.groups("gender")
    assert {k: len(v) for k, v in groups.items()} == {"a": 3, "b": 3}
    with pytest.raises(ValueError, match="names no cluster"):
        s.groups()


def test_formats_and_batches(toy: Dataset) -> None:
    s = toy.split("all")
    row = s.with_format("torch")[0]
    image = np.array(s[0]["image"])
    assert row["image"].dtype == torch.uint8 and row["image"].shape == (3, *image.shape[:2])
    assert torch.equal(row["image"].permute(1, 2, 0), torch.from_numpy(image.copy()))
    assert row["age"] == s[0]["age"] and isinstance(row["gender"], str)
    assert s.with_format("numpy")[0]["image"].shape == image.shape
    sizes = [len(b["age"]) for b in s.with_format("torch").batches(4)]
    assert sizes == [4, 2]
    batch = next(iter(s.with_format("torch").batches(4)))
    assert batch["image"].shape[0] == 4 and isinstance(batch["gender"], list)
    loaded = torch.utils.data.DataLoader(s.with_format("torch"), batch_size=3)
    assert [len(b["age"]) for b in loaded] == [3, 3]
    assert s.to_hf() is s._data and s.with_format("numpy").to_hf()[0]["image"].shape == image.shape


def test_rows_read_at_once_are_the_rows_one_by_one() -> None:
    n = 10_001  # more than one block
    data = datasets.Dataset.from_dict(
        {
            ID: [f"s{i}" for i in range(n)],
            "number": [None if i % 7 == 0 else i / 3 for i in range(n)],
            "many": [[i, i + 1][: i % 3] for i in range(n)],
            "parts": [{"a": i, "b": "é"} for i in range(n)],
        }
    )
    for table in (data, data.shuffle(seed=1), data.select([]), data.select(range(3, 50, 7))):
        assert list(iter_rows(table)) == list(table)
        assert read_column(table, "many") == list(table["many"])


def test_shards_have_each_sample_once(toy: Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    s = toy.split("all")
    parts = [s.shard(i, of=4) for i in range(4)]
    assert sorted(i for p in parts for i in p.ids) == sorted(s.ids)
    assert [len(s.shard(i, of=4, even="drop")) for i in range(4)] == [1, 1, 1, 1]
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "4")
    assert s.shard().ids == parts[1].ids
    with pytest.raises(ValueError, match="shard 4 of 4"):
        s.shard(4, of=4)


def _boxed(more: dict[str, tuple[Layer, Any]] | None = None, box: Any = None) -> Split:

    image = Image.new("RGB", (10, 8))
    image.putpixel((2, 3), (255, 0, 0))
    data = datasets.Dataset.from_dict(
        {ID: ["a", "b"], "image": [image] * 2, "box": [box or [2.0, 3.0, 1.0, 1.0]] * 2}
        | {name: [value] * 2 for name, (_, value) in (more or {}).items()}
    )

    class Card:
        layers: ClassVar = {"box": Layer(type="det.boxes", scheme="x, y, w, h")} | {
            name: layer for name, (layer, _) in (more or {}).items()
        }

    return Split(data, Card(), "train")  # type: ignore[arg-type]


def test_an_augmentation_moves_images_and_boxes_together() -> None:
    from torchvision.transforms import v2

    s = _boxed()
    row = s.augment(v2.RandomHorizontalFlip(p=1.0))[0]
    assert row["box"] == [7.0, 3.0, 1.0, 1.0] and row["image"].getpixel((7, 3)) == (255, 0, 0)
    turned = s.augment(v2.RandomHorizontalFlip(), seed=1)
    drawn = [[turned.set_epoch(e)[i]["box"] for i in (0, 1)] for e in range(12)]
    again = [[turned.set_epoch(e)[i]["box"] for i in (1, 0)][::-1] for e in range(12)]
    assert drawn == again and len({str(d) for d in drawn}) > 2  # not the order, but the epoch
    before = torch.rand(1, generator=None), torch.get_rng_state()
    _ = turned[0]
    assert torch.equal(before[1], torch.get_rng_state())  # the draws of the user go on
    test = Split(s._data, s.card, "test", test=True)
    with pytest.raises(ValueError, match="not augmented"):
        test.augment(v2.RandomHorizontalFlip())
    with pytest.raises(ValueError, match="uint8"):
        _ = s.augment(v2.ToDtype(torch.float32, scale=True))[0]


@pytest.mark.parametrize(
    ("kind", "level"),
    [
        ("depth.map", "pixel"), ("flow.map", "pixel"), ("det.boxes3d", "instance"),
        ("other.map", "pixel"), ("seg.mask", "sample"), ("face.landmarks5", "sample"),
        ("face.head_yaw", "sample"),
    ],
)  # fmt: skip
def test_an_augmentation_refuses_labels_that_would_not_move(kind: str, level: Any) -> None:
    from torchvision.transforms import v2

    s = _boxed({"place": (Layer(type=kind, scheme="x", level=level), 1.0)})
    with pytest.raises(ValueError, match=r"'place'.*would not move"):
        s.augment(v2.RandomHorizontalFlip())
    assert s.augment(lambda row: row | {"place": 2.0})[0]["place"] == 2.0  # it moves them itself


def test_an_augmentation_that_removes_boxes() -> None:
    from torchvision.transforms import v2

    two = [[2.0, 3.0, 1.0, 1.0], [9.0, 7.0, 1.0, 1.0]]
    crop = v2.Compose([v2.CenterCrop((6, 8)), v2.SanitizeBoundingBoxes(labels_getter=None)])
    blur = Layer(type="face.blur", scheme="0 to 2", level="instance")
    with pytest.raises(ValueError, match=r"SanitizeBoundingBoxes.*'blur'"):
        _boxed({"blur": (blur, [0, 1])}, two).augment(crop)  # before a sample is read
    label = Layer(type="cls.label", scheme="x")
    row = _boxed({"label": (label, 4)}, two).augment(crop)[0]  # nothing else is per box
    assert row["box"] == [[1.0, 2.0, 1.0, 1.0]] and row["label"] == 4
    with pytest.raises(ValueError, match="the only box"):
        _ = _boxed(box=[9.0, 7.0, 1.0, 1.0]).augment(crop)[0]


@pytest.mark.parametrize(
    ("name", "refused"),
    [("test", True), ("object_test", True), ("test_10", True), ("latest", False), ("train", False)],
)
def test_a_test_split_is_known_by_a_word_of_its_name(
    toy: Dataset, monkeypatch: pytest.MonkeyPatch, name: str, refused: bool
) -> None:
    data = toy.split("all")._data
    monkeypatch.setattr("tysirai.data.dataset._load_one", lambda *_: (data, None))
    s = toy.split(name)
    if not refused:
        assert len(s.augment(lambda row: row)) == len(data)
        return
    with pytest.raises(ValueError, match="not augmented"):
        s.augment(lambda row: row)


def test_a_card_of_the_format_2_has_the_protocols_of_its_catalog(
    env: dict[str, Path],  # noqa: F811
) -> None:
    def put(path: str, content: dict[str, Any]) -> None:
        (env["catalog"] / path).parent.mkdir(parents=True, exist_ok=True)
        (env["catalog"] / path).write_text(yaml.safe_dump(content), encoding="utf-8")

    def protocol(name: str, dataset: str) -> dict[str, Any]:
        return {
            "protocol": "protocol/2", "name": f"toy/{name}", "version": "v1", "title": "Words",
            "task": "scene-text-recognition", "inputs": {"images": "image"}, "target": "text",
            "prediction": "text:labels", "preprocessing": "none", "metrics": ["word_accuracy"],
            "primary": "word_accuracy", "groups": {"all": {"title": "All"}},
            "datasets": [{"name": "Toy", "dataset": dataset, "split": "test", "group": "all"}],
        }  # fmt: skip

    put("protocols/toy/words-v1.yaml", protocol("words", "lab/Toy-STR@v1"))
    put("protocols/toy/later-v1.yaml", protocol("later", "lab/Toy-STR@v2"))  # other labels
    parts = {"train": {"official": "test", "size": 3}, "test": {"official": "train", "size": 2}}
    put("benchmarks/toy/swap-v1.yaml", {
        "benchmark": "benchmark/1", "name": "toy/swap", "version": "v1", "title": "Swapped",
        "dataset": "lab/Toy-STR@v1", "defined_by": "nobody", "kind": "official",
        "folds": [{"parts": parts}],
    })  # fmt: skip
    d = tysirai.open_dataset("lab/Toy-STR@v1")
    assert d.protocols == ["toy/words@v1"] and d.benchmarks == {"toy/swap@v1": 1}
    p = d.protocol("toy/words@v1")
    assert (p.inputs, p.target, p.metrics) == ({"images": "image"}, "text", ["word_accuracy"])
    assert p.sets == ["test"] and p.labels == [p] and p.protocol.ref == p.name
    assert len(p.check()) == 1 and "no local copy" in p.check()[0]
    d.scan(env["root"])
    assert p.check() == [] and p.data().fields == ["image", "text"]
    assert p.data()["text"] == p.folds[0].test["text"] == ["CAT", "dog", "Owl"]
    (fold,) = d.folds("toy/swap@v1", fields=["text"])
    assert (fold.train["text"], fold.test["text"]) == (["CAT", "dog", "Owl"], ["a", "b"])
    for test in (p.data(), fold.test):  # whatever the name of the official split is
        with pytest.raises(ValueError, match="not augmented"):
            test.augment(lambda row: row)
    with pytest.raises(ProtocolFileError, match=r"has no protocol .*toy/words@v1"):
        d.protocol("toy/later@v1")
    with pytest.raises(ValueError, match=r"new folds need a card of the format 3.*toy/swap@v1"):
        d.make_folds("toy/mine@v1", split="train")
    with pytest.raises(ValueError, match="has no benchmark"):
        d.folds("toy/other@v1")
    with pytest.raises(ValueError, match="format 3 is exported"):
        p.export(env["home"])


# --- folds ----------------------------------------------------------------------------------


@pytest.mark.parametrize("stratify", [False, True])
def test_a_group_is_in_one_fold(stratify: bool) -> None:
    people = [f"p{i // 5}" for i in range(200)]
    classes = [int(i // 5 % 4 == 0) for i in range(200)] if stratify else None
    rule = FoldRule(kind="kfold", split="all", folds=5, repeats=2, group="person", val=0.25)
    folds = divide(rule, one_group(people), people, classes)
    assert len(folds) == 10
    for first in (0, 5):
        tests = [i for f in folds[first : first + 5] for i in f.test]
        assert sorted(tests) == list(range(200))  # each sample is tested once in a round
    for fold in folds:
        parts = {i: "test" for i in fold.test} | {i: "val" for i in fold.val}
        for start in range(0, 200, 5):
            assert len({parts.get(i, "train") for i in range(start, start + 5)}) == 1
        if classes:
            assert 0.15 < sum(classes[i] for i in fold.test) / len(fold.test) < 0.35


def test_very_many_groups_and_a_rare_class(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("tysirai.catalog.folds.LARGE", 50)
    people = [f"p{i // 2}" for i in range(400)]
    classes = [0 if i == 0 else 1 + i // 2 % 2 for i in range(400)]
    rule = FoldRule(kind="kfold", split="all", folds=4, val=0.1)
    folds = divide(rule, one_group(people), people, classes)
    assert sorted(i for f in folds for i in f.test) == list(range(400))
    assert all(len(f.test) == 100 and 25 <= len(f.val) <= 35 for f in folds)
    assert all(i ^ 1 in f.test for f in folds for i in f.test)


def test_identical_files_stay_together_and_rules_are_checked() -> None:
    assert one_group(["a", "b", "a", None], ["x", "x", "y", None]) == [0, 0, 0, 3]
    rule = FoldRule(kind="leave_one_out", split="all", group="person")
    folds = divide(rule, one_group(["a", "b", "a"]), ["a", "b", "a"], None)
    assert [f.test for f in folds] == [[0, 2], [1]]
    with pytest.raises(ValueError, match="identical files"):
        divide(rule, one_group(["x", "x", "y"]), ["a", "b", "b"], None)
    for wrong in ({"kind": "holdout"}, {"kind": "kfold"}, {"kind": "leave_one_out"}):
        with pytest.raises(ValueError):
            FoldRule(split="all", **wrong)  # type: ignore[arg-type]


def test_saved_folds_are_used_by_a_protocol(mine: Dataset) -> None:
    name = mine.make_folds("pets/4fold@v1", folds=4, group="person", stratify="label", val=0.2)
    folds = mine.folds(name)
    ids = {**{s: mine.split(s).ids for s in mine.splits}}
    assert sorted(i for f in folds for i in f.test.ids) == sorted(ids["train"])
    for fold in folds:
        parts = [fold.train, fold.val, fold.test]
        assert sorted(i for p in parts for i in p.ids) == sorted(ids["train"])
        people = [{*p["person"]} for p in parts]
        assert not people[0] & people[1] and not (people[0] | people[1]) & people[2]
    assert mine.split(name, fold=2, part="train", fields=["age"]).fields == ["age"]
    assert mine.benchmarks == {name: 4}
    with pytest.raises(ValueError, match="exists"):
        mine.make_folds(name, folds=2)

    p = mine.new_protocol(
        "age@v1",
        benchmark=name,
        inputs={"images": "image"},
        target="age",
        metrics=["mae"],
        prediction="age:years",
    )
    assert p.sets[:3] == ["fold0", "fold1", "fold2"] and len(p.folds) == 4
    assert p.folds[1].train.fields == ["image", "age"]
    assert p.folds[1].test.ids == folds[1].test.ids
    with pytest.raises(ValueError, match="not augmented"):
        p.folds[1].test.augment(lambda row: row)


@register_node("datasetclass.Grey@1")
class Grey(Node):
    """The mean of an image, which is 2 i in `table`, plus an error of `off`."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"years": Tensor("B", semantic="age.real")}
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def __init__(self, off: float = 0.0) -> None:
        super().__init__()
        self.off = off

    def forward(self, **inputs: Any) -> dict[str, Any]:
        grey = torch.stack([image.float().mean() for image in inputs["images"]])
        return {"years": 20 + grey / 2 + self.off}


def model(off: float = 0.0) -> GraphModel:
    return GraphModel(
        {
            "schema": "graph/1",
            "inputs": {"images": "image"},
            "nodes": {
                "m": {
                    "type": "datasetclass.Grey@1",
                    "inputs": {"images": "images"},
                    "args": {"off": off},
                }
            },
            "outputs": {"age:years": "m:years"},
        }
    )


@pytest.mark.parametrize("pooled", [False, True])
def test_a_cross_validation_of_one_model_and_of_one_per_fold(mine: Dataset, pooled: bool) -> None:
    mine.make_folds("pets/3fold@v1", folds=3)
    more = {"score": {"folds": "pooled"}} if pooled else {}
    p = mine.new_protocol(
        "age@v1", benchmark="pets/3fold@v1", inputs={"images": "image"}, target="age",
        metrics=["mae"], prediction="age:years", **more,
    )  # fmt: skip
    assert p.check() == [] and p.save() == "me/pets/age@v1" == p.save()
    assert mine.protocols == ["age@v1"]
    whole = evaluate(model(1.0), p, device="cpu").metrics["averages"]  # type: ignore[union-attr]
    runs = [
        evaluate(model(float(k)), "me/pets/age@v1", device="cpu", datasets=[f"fold{k}"])
        for k in range(3)
    ]
    assert all(run is not None for run in runs)
    with pytest.raises(CombineError, match="incomplete"):
        join_folds(runs[:2])  # type: ignore[arg-type]
    joined = join_folds(runs)  # type: ignore[arg-type]
    (scores,), (one,) = joined.metrics["averages"].values(), whole.values()
    sizes = [d["n"] for d in joined.metrics["datasets"].values()]
    pool = sum(k * n for k, n in enumerate(sizes)) / sum(sizes)
    assert scores["mae"] == pytest.approx(pool if pooled else 1.0, abs=1e-3)
    assert one["mae"] == pytest.approx(1.0, abs=1e-3)
    if not pooled:
        assert scores["mae_std"] == pytest.approx(1.0, abs=1e-3)
    folds = [*joined.metrics["datasets"]]
    assert _value(joined, load_protocol("me/pets/age@v1"), folds, "mae") == scores["mae"]
    single = evaluate(model(1.0), "me/pets/age@v1", device="cpu")
    if pooled:  # the statistics are of the mean of the folds, which is another number
        with pytest.raises(CompareError, match="pools its folds"):
            compare_runs([joined, single])  # type: ignore[list-item]
    else:
        (pair,) = compare_runs([joined, single], resamples=100)["pairs"]  # type: ignore[list-item]
        assert pair["difference"] == pytest.approx(0.0, abs=1e-3)
    assert join_folds(runs).reused and len(joined.record["folds"]) == 3  # type: ignore[arg-type]
    shown = CliRunner().invoke(app, ["runs", "folds", *(r.id for r in runs if r), "--json"])
    assert json.loads(shown.stdout)["id"] == joined.id
    listed_runs = CliRunner().invoke(app, ["runs", "list", "--json"])
    assert listed_runs.exit_code == 0 and joined.id in listed_runs.stdout


def test_a_model_of_another_fold_has_seen_the_test_samples(mine: Dataset) -> None:
    from types import SimpleNamespace

    from tysirai.catalog.names import Names
    from tysirai.eval.evaluator import EvaluationError, _check_training_data, resolve_sources

    mine.make_folds("pets/3fold@v1", folds=3)
    p = mine.new_protocol(
        "age@v1", benchmark="pets/3fold@v1", inputs={"images": "image"}, target="age",
        prediction="age:years", metrics=["mae"],
    )  # fmt: skip
    entry, srcs = resolve_sources(p.protocol, mine.registry, None)[0]

    def trained(split: str) -> Any:
        record = {"data": [{"dataset": "me/pets@v1", "split": split, "ids": None}]}
        return SimpleNamespace(card=None, checkpoint={"training": record})

    ids = p.data("fold0").ids
    _check_training_data(trained("pets/3fold@v1#0-train"), entry, srcs, ids, Names())
    for split in ("pets/3fold@v1#1-train", "train"):
        with pytest.raises(EvaluationError, match="training data of the model"):
            _check_training_data(trained(split), entry, srcs, ids, Names())


# --- protocols of a person ------------------------------------------------------------------


def test_a_protocol_on_the_dataset_of_somebody_else(toy: Dataset) -> None:
    before = (toy.found.folder / "protocols.yaml").read_bytes()
    make: dict[str, Any] = {
        "split": "all", "where": {"age": [22, 90]}, "inputs": {"images": "image"},
        "target": "age", "metrics": ["mae"], "prediction": "age:years",
    }  # fmt: skip
    p = toy.new_protocol("old@v1", **make)
    assert len(p.data()) == 4 and p.data().fields == ["image", "age"]
    assert p.save() == "lab/Toy/old@v1"
    assert (toy.found.folder / "protocols.yaml").read_bytes() == before
    assert load_protocol("lab/Toy/old@v1").metrics == ["mae"]
    assert toy.new_protocol("old@v1", **make).save() == "lab/Toy/old@v1"
    with pytest.raises(ProtocolFileError, match="new version"):
        toy.new_protocol("old@v1", **make | {"where": {"age": [23, 90]}})
    more = toy.new_protocol("older@v1", extends="old@v1", where={"age": [24, 90]})
    assert len(more.data()) == 2 and more.target == "age"
    wrong = toy.new_protocol("bad@v1", **make | {"metrics": ["wer"]}).check()
    assert wrong and "metrics" in " ".join(wrong)


# --- own datasets ---------------------------------------------------------------------------


def test_from_hf(mine: Dataset, tmp_path: Path) -> None:
    assert mine.ref == "me/pets@v1" and mine.splits == {"train": 40}
    layers = mine.card.layers
    assert layers["label"].values == {"cat": "cat", "dog": "dog"}
    assert layers["age"].range == (20, 59) and layers["note"].coverage == 0.75
    s = mine.split("train")
    assert s[3]["label"] == "dog" and s[3]["image"].getpixel((0, 0)) == (3, 6, 9)
    assert s.count_missing()["note"] == 10 and s.ids[0] == "train/0"
    assert mine.card.license.name == "unknown"
    again = tysirai.open_dataset("me/pets@v1").split("train", fields=["label"])
    assert again.fields == ["label"]
    with pytest.raises(ValueError, match="exists"):
        Dataset.from_hf(table(), name="me/pets")
    Dataset.from_hf(table(8), name="me/pets", version="v2")
    assert len(tysirai.open_dataset("me/pets@v2").split("train")) == 8
    assert len(tysirai.open_dataset("me/pets@v1").split("train")) == 40


def test_init_from_files(catalog: Path, tmp_path: Path) -> None:  # noqa: F811
    for split, count in (("train", 4), ("test", 2)):
        for label in ("cat", "dog"):
            for i in range(count):
                path = tmp_path / "photos" / split / label / f"{label}{i}.png"
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (4, 4), (i, 0, 0)).save(path)
    run = CliRunner()
    made = run.invoke(
        app, ["data", "init", str(tmp_path / "photos"), "--name", "me/photos", "--json"]
    )
    assert made.exit_code == 0, made.output
    about = json.loads(made.stdout)
    assert about["splits"] == {"train": 8, "test": 4} and about["inputs"] == {"image": "image"}
    d = tysirai.open_dataset("me/photos@v1")
    assert {*d.split("test")["label"]} == {"cat", "dog"}
    stored = next((tmp_path / "home/data/me/photos/v1").rglob("*.parquet")).read_bytes()
    assert str(tmp_path.name).encode() not in stored  # no path of this computer

    write(tmp_path / "reviews.csv", "text,stars\nvery good,5\nbad,1\nnot so good,2\n")
    texts = ["data", "init", str(tmp_path / "reviews.csv"), "--name", "me/reviews"]
    assert run.invoke(app, texts).exit_code == 0
    d = tysirai.open_dataset("me/reviews@v1")
    assert d.card.samples.media == {"text": "text"}
    assert d.split("train")[1] == {ID: "train/1", "text": "bad", "stars": 1}

    write(tmp_path / "points.csv", "x,y,kind\n1.5,2,a\n2.5,3,b\n1,2,a\n3,4,b\n")
    numbers = ["data", "init", str(tmp_path / "points.csv"), "--name", "me/points"]
    asked = run.invoke(app, numbers)
    assert asked.exit_code != 0 and "name the columns" in asked.output
    assert run.invoke(app, [*numbers, "--inputs", "x,y"]).exit_code == 0
    assert tysirai.open_dataset("me/points@v1").split("train", fields=["x"])[0]["x"] == 1.5
    folds = ["data", "folds", "me/points@v1", "--name", "own/half@v1", "--folds", "2", "--json"]
    done = run.invoke(app, folds)
    assert json.loads(done.stdout)["folds"] == [{"test": 2, "train": 2}] * 2


def test_a_split_goes_to_the_workers(mine: Dataset) -> None:
    copy = pickle.loads(pickle.dumps(mine.split("train").with_format("torch")))
    assert len(copy) == 40 and copy[1]["image"].shape == (3, 6, 8)


def test_a_worker_gets_no_list_of_files(toy: Dataset) -> None:
    s = toy.split("all")
    _ = s.card.listed.files  # read, so it would be copied

    def size(files: int) -> int:
        names = {f"{i}.jpg": "0" * 64 for i in range(files)}
        card = s.card.with_copy("files", names, {"all": [*names]})
        return len(pickle.dumps(Split(s._data, card, "all", home=s._home)))

    assert size(10_000) == size(1)
    copy = pickle.loads(pickle.dumps(s)).select(range(3))
    assert copy._card.listed is None and copy[0]["sample_id"] == s[0]["sample_id"]
    assert copy._card.listed is None  # reading a sample does not ask for the card
    again = pickle.loads(pickle.dumps(copy))
    assert again.card.listed.files.names == s.card.listed.files.names
    path = toy.found.folder / "card.yaml"
    path.write_text(path.read_text("utf-8").replace("title: Toy", "title: Other"), "utf-8")
    with pytest.raises(CardError, match="changed after the split was opened"):
        _ = copy.card


def test_a_worker_sees_a_change_of_the_inline_lists(
    toy: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    s, names = toy.split("all"), {"a.jpg": "0" * 64, "b.jpg": "1" * 64}
    card = s.card.with_copy("files", names, {"all": ["a.jpg", "b.jpg"]})
    moved = s.card.with_copy("files", names, {"all": ["b.jpg", "a.jpg"]})
    hashed = s.card.with_copy("files", names | {"b.jpg": "2" * 64}, {"all": ["a.jpg", "b.jpg"]})
    for found in (card, moved, hashed):
        copy = pickle.loads(pickle.dumps(Split(s._data, card, "all", home=s._home)))
        monkeypatch.setattr(DatasetCard, "load", lambda _, found=found: found)
        if found is card:
            assert copy.card is card
            continue
        with pytest.raises(CardError, match="changed after the split was opened"):
            _ = copy.card


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_an_augmentation_on_the_gpu_gives_a_tensor_of_the_cpu() -> None:
    from torchvision.transforms import v2

    image = Image.fromarray(np.arange(48, dtype=np.uint8).reshape(4, 4, 3))
    data = datasets.Dataset.from_dict({ID: ["a"], "image": [image]})
    s = Split(data, SimpleNamespace(layers={}), "train")  # type: ignore[arg-type]
    row = s.augment(v2.Lambda(lambda x: x.cuda())).with_format("torch")[0]
    assert row["image"].device.type == "cpu"
    assert np.array_equal(row["image"].permute(1, 2, 0).numpy(), np.array(image))


@pytest.mark.parametrize("mode", ["RGB", "L"])
def test_an_augmented_tensor_has_the_values_of_the_image(mode: str) -> None:
    from torchvision.transforms import v2

    noise = np.random.default_rng(0).integers(0, 256, (40, 50, 3), np.uint8)
    image = Image.fromarray(noise).convert(mode)
    data = datasets.Dataset.from_dict({ID: ["a", "b"], "image": [image] * 2})
    plain = Split(data, SimpleNamespace(layers={}), "train")  # type: ignore[arg-type]
    crop = v2.Compose([v2.RandomResizedCrop(24), v2.RandomHorizontalFlip()])
    for s in (plain.augment(crop), plain.augment(crop).augment(v2.CenterCrop(20), seed=1)):
        for epoch in range(4):
            one = s.set_epoch(epoch)
            for row, tensors in zip(one, one.with_format("torch"), strict=True):
                expected = np.array(row["image"]).reshape(*row["image"].size[::-1], -1)
                assert type(tensors["image"]) is torch.Tensor
                assert np.array_equal(tensors["image"].permute(1, 2, 0).numpy(), expected)
    small = plain.augment(v2.CenterCrop(8)).with_format("torch")[0]["image"]
    assert small.untyped_storage().nbytes() == small.numel()  # not a view of the whole image


# --- publish and download -------------------------------------------------------------------


def test_publish_to_a_folder_and_get_it_on_another_computer(
    mine: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mine.make_folds("pets/2fold@v1", folds=2)
    mine.new_protocol(
        "age@v1", benchmark="pets/2fold@v1", inputs={"images": "image"}, target="age",
        metrics=["mae"], prediction="age:years",
    ).save()  # fmt: skip
    shared = tmp_path / "shared"
    with pytest.raises(ValueError, match="license"):
        mine.publish(to=shared, data=True, private=False)
    folder = Path(mine.publish(to=shared, data=True))
    head = yaml.safe_load((folder / "README.md").read_text("utf-8").split("---")[1])
    data = datasets.load_dataset(str(folder), split="train", cache_dir=str(tmp_path / "cache"))
    assert len(data) == 40 and head["configs"][0]["data_files"][0]["split"] == "train"
    with pytest.raises(VersionExistsError):
        mine.publish(to=shared)
    want, ids = mine.split("train")[5], mine.folds("pets/2fold@v1")[0].test.ids

    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home2"))
    with pytest.raises(CatalogError, match="download=True"):
        tysirai.open_dataset("me/pets@v1")
    d = tysirai.open_dataset("me/pets@v1", download=True, source=shared)
    assert d.split("train")[5]["age"] == want["age"] and d.protocols == ["age@v1"]
    assert d.folds("pets/2fold@v1")[0].test.ids == ids
    assert tysirai.open_dataset("me/pets@v1").protocol("age@v1").check() == []
    assert not [*(tmp_path / "home2").rglob("*.py")]


def test_a_published_card_of_a_stranger(mine: Dataset, tmp_path: Path) -> None:
    from tysirai.data.share import fetch_card

    folder = Path(mine.publish(to=tmp_path / "shared"))
    (folder / "tysirai/run.py").write_text("print()")
    with pytest.raises(HostError, match="only"):
        fetch_card("me/pets@v1", host=FolderDatasets(tmp_path / "shared"))
    (folder / "tysirai/run.py").unlink()
    (tmp_path / "shared/you").mkdir()
    (tmp_path / "shared/me/pets").rename(tmp_path / "shared/you/pets")
    with pytest.raises(HostError, match="has the card of me/pets"):
        fetch_card("you/pets@v1", host=FolderDatasets(tmp_path / "shared"))


def test_an_old_card_stays_until_the_new_one_is_in_place(
    mine: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.data import share
    from tysirai.hosts.pinned import no_downloads

    mine.publish(to=tmp_path / "shared")
    host = FolderDatasets(tmp_path / "shared")
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home2"))
    old = share.fetch_card("me/pets@v1", host=host).catalog
    real = share.replace

    def refused(source: Path, target: Path) -> None:
        if Path(source).name == "catalog":  # a virus scanner has a file of the new card open
            raise PermissionError("in use")
        real(source, target)

    monkeypatch.setattr(share, "replace", refused)
    with pytest.raises(PermissionError, match="in use"):
        share.fetch_card("me/pets@v1", host=host)
    assert (old / "pets" / "card.yaml").is_file()
    assert [p.name for p in old.parent.iterdir()] == [old.name]  # and no draft
    monkeypatch.setattr(share, "replace", real)
    assert share.fetch_card("me/pets@v1", host=host).catalog == old
    with no_downloads(), pytest.raises(HostError, match="this check downloads nothing"):
        share.fetch_card("me/pets@v1", host=host)


def test_a_data_file_with_other_content_is_not_kept(
    mine: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = Path(mine.publish(to=tmp_path / "shared", data=True))
    assert mine.card.listed is not None
    rel = min(mine.card.listed.names.values())
    good = (folder / rel).read_bytes()
    (folder / rel).unlink()  # it can be a link to the file of the user
    (folder / rel).write_bytes(bytes(len(good)))  # the same size
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home2"))
    to = tmp_path / "copy"
    with pytest.raises(HostError, match="is not the file of the card"):
        tysirai.open_dataset("me/pets@v1", download=True, source=tmp_path / "shared", to=to)
    assert not (to / rel).exists()
    (folder / rel).write_bytes(good)  # the next call gets it
    d = tysirai.open_dataset("me/pets@v1", download=True, source=tmp_path / "shared", to=to)
    assert len(d.split("train")) and (to / rel).read_bytes() == good


class FakeHub:
    """The part of `HfApi` that is used, with one repository."""

    def __init__(self, exists: bool = False, private: bool = True) -> None:
        self.exists, self.private, self.tags, self.done = exists, private, ["v1"], []
        self.sha = self.oid = "c" * 40

    def repo_exists(self, repo: str, repo_type: str) -> bool:
        return self.exists

    def dataset_info(self, repo: str, revision: str | None = None) -> Any:
        return self

    def list_repo_refs(self, repo: str, repo_type: str) -> Any:
        return type("Refs", (), {"tags": [type("T", (), {"name": t}) for t in self.tags]})

    def create_repo(self, repo: str, repo_type: str, private: bool) -> None:
        self.done.append(("create", repo_type, private))

    def upload_folder(self, folder_path: str, **about: Any) -> Any:
        files = [p.relative_to(folder_path).as_posix() for p in Path(folder_path).rglob("*.*")]
        self.done.append(("upload", sorted(files)))
        return self

    def create_tag(self, repo: str, repo_type: str, tag: str, revision: str) -> None:
        self.done.append(("tag", tag, revision))


def test_publish_to_hugging_face(mine: Dataset, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = FakeHub()
    monkeypatch.setattr("huggingface_hub.HfApi", lambda: hub)
    assert mine.publish().endswith("/datasets/me/pets/tree/v1")
    assert hub.done[0] == ("create", "dataset", True) and hub.done[2] == ("tag", "v1", "c" * 40)
    assert hub.done[1][1] == [
        "README.md", "tysirai/card.yaml", "tysirai/files.yaml", "tysirai/manifests/release.tsv.gz",
    ]  # fmt: skip
    hub.exists = True
    with pytest.raises(VersionExistsError):
        mine.publish()
    hub.private = False
    with pytest.raises(HostError, match="is public"):
        mine.publish()
    assert HuggingFaceDatasets(hub).commit("me/pets", None) == "c" * 40


@pytest.mark.parametrize("more", [{"val": 0.2}, {"repeats": 2}])
def test_the_audit_takes_the_training_part_of_a_fold(
    mine: Dataset, monkeypatch: pytest.MonkeyPatch, more: dict[str, Any]
) -> None:
    """The validation part and the parts of another repeat hold test samples of other folds."""
    name = mine.make_folds("pets/4fold@v1", folds=4, **more)

    def found() -> list[dict[str, Any]]:
        findings: list[dict[str, Any]] = audit.audit("me/pets")["findings"]
        return [f for f in findings if f["check"] == "identical_across_folds"]

    monkeypatch.setattr(audit, "contents", lambda source, data: [*data["sample_id"]])
    assert not found()
    fold = mine.folds(name)[0]
    copy, of = fold.test.ids[0], fold.train.ids[0]

    def same(source: Any, data: Any) -> list[str | None]:
        ids = data["sample_id"]
        return ["x" if i in (copy, of) else i for i in ids]

    monkeypatch.setattr(audit, "contents", same)
    (one,) = found()
    assert one["where"] == name and copy in one["examples"]


# --- suites ---------------------------------------------------------------------------------


def test_a_suite_averages_its_protocols(mine: Dataset, tmp_path: Path) -> None:
    entry: dict[str, Any] = {
        "inputs": {"images": "image"},
        "target": "age",
        "metrics": ["mae"],
        "prediction": "age:years",
    }
    mine.new_protocol("young@v1", split="train", where={"age": [20, 29]}, **entry).save()
    mine.new_protocol("old@v1", split="train", where={"age": [30, 59]}, **entry).save()
    suite = {
        "suite": "suite/1", "name": "pets/age", "version": "v1", "title": "Two ages",
        "members": ["me/pets/young@v1", "me/pets/old@v1"], "average": "weighted",
    }  # fmt: skip
    write(tmp_path / "home/own/me/suites/pets/age-v1.yaml", suite)
    made = evaluate_suite(model(2.0), "pets/age@v1", device="cpu")
    assert made.average["mae"] == pytest.approx(2.0, abs=1e-3)
    assert [run.metrics["datasets"]["train"]["n"] for run in made.runs.values()] == [10, 30]
    write(tmp_path / "bad.yaml", suite | {"metrics": ["wer"]})
    with pytest.raises(SuiteError, match="wer"):
        evaluate_suite(model(), str(tmp_path / "bad.yaml"), device="cpu")
    with pytest.raises(SuiteError, match="not found"):
        evaluate_suite(model(), "pets/none@v1")


def test_a_weighted_suite_counts_the_samples_without_an_answer(
    mine: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wrong answer and a missing one are both in the accuracy, and only an answer in the MAE."""
    entry: dict[str, Any] = {
        "inputs": {"images": "image"}, "target": "age", "metrics": ["mae", "cs@5"],
        "prediction": "age:years",
    }  # fmt: skip
    mine.new_protocol("one@v1", split="train", **entry).save()
    mine.new_protocol("two@v1", split="train", **entry).save()
    scores = iter([(50, 100, 0.4, 2.0), (100, 100, 0.9, 5.0)])

    def scored(*args: Any, **options: Any) -> Any:
        n, total, share, mae = next(scores)
        values = {"mae": mae, "cs@5": share}
        return SimpleNamespace(
            metrics={"averages": {"test": values}, "datasets": {"t": {"n": n, "total": total}}}
        )

    monkeypatch.setattr("tysirai.eval.evaluator.evaluate", scored)
    suite = Suite(
        suite="suite/1", name="pets/age", version="v1", title="Two", average="weighted",
        members=["me/pets/one@v1", "me/pets/two@v1"],
    )  # fmt: skip
    average = evaluate_suite(None, suite).average
    assert average == {"mae": pytest.approx(4.0), "cs@5": pytest.approx(0.65)}


def test_the_deviation_over_the_folds_is_printed_in_the_unit_of_its_metric(
    capsys: pytest.CaptureFixture[str],
) -> None:
    values = {"accuracy": 0.85, "accuracy_std": 0.012, "mae": 4.5, "mae_std": 0.25}
    _show_scores({"metrics": {"averages": {"test": values}}, "id": "r", "reused": 0, "path": "p"})
    out = capsys.readouterr().out
    assert all(value in out for value in ("85.00", "1.20", "4.500", "0.250"))


def test_a_protocol_with_several_labels(toy: Dataset, mine: Dataset, tmp_path: Path) -> None:
    age = {"task": "t", "prediction": "age:years", "metrics": ["mae"]}
    gender = {
        "task": "t",
        "prediction": "gender:probs",
        "classes": ["a", "b"],
        "metrics": ["accuracy"],
    }
    make: dict[str, Any] = {
        "split": "all", "inputs": {"images": "image"}, "target": {"age": age, "gender": gender},
    }  # fmt: skip
    p = toy.new_protocol("people@v1", **make)
    assert p.check() == [] and p.data().fields == ["image", "age", "gender"]
    assert [(one.name, one.target) for one in p.labels] == [
        ("lab/Toy/people-age@v1", "age"), ("lab/Toy/people-gender@v1", "gender"),
    ]  # fmt: skip
    assert p.save() == "lab/Toy/people@v1" == toy.new_protocol("people@v1", **make).save()
    assert toy.protocol("people@v1").data().fields == ["image", "age", "gender"]
    assert toy.protocol("people-gender@v1").check() == []
    assert load_protocol("lab/Toy/people-age@v1").metrics == ["mae"]
    assert protocol_names("lab/Toy/people@v1") == [
        "lab/Toy/people-age@v1",
        "lab/Toy/people-gender@v1",
    ]
    assert p.export(tmp_path / "people.zip").is_file()
    with pytest.raises(ProtocolFileError, match="new version"):
        toy.new_protocol("people@v1", **make | {"target": {"age": age}})
    bad = make | {"target": {"age": age | {"metrics": ["wer"]}, "gender": gender}}
    assert "metrics" in " ".join(toy.new_protocol("bad@v1", **bad).check())

    # beside the card of an own dataset, where a label takes no name that is used
    make["split"] = "train"
    one = make | {"target": "age"} | age
    assert mine.new_protocol("x-age@v1", **one).save() == "me/pets/x-age@v1"
    with pytest.raises(ProtocolFileError, match="used twice"):
        mine.new_protocol("x@v1", **make | {"target": {"age": age}})
    assert mine.new_protocol("y@v1", **make | {"target": {"age": age}}).save() == "me/pets/y@v1"
    assert mine.protocol("y-age@v1").check() == []
