"""Changed test images (#952): the functions of `corruptions/basic@v1`, and the scores of a model
on the images as they are and on the changed ones."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, register_tag
from tysirai.data.loaders import register_labels
from tysirai.eval import corruptions
from tysirai.eval.corruptions import (
    Corruption,
    corrupt,
    corruption_set,
    register_corruptions,
    summary,
    table,
)
from tysirai.eval.evaluator import EvaluationError, evaluate
from tysirai.eval.from_file import FileScoringError, score_file
from tysirai.eval.metrics.multiclass import MulticlassScores
from tysirai.eval.metrics.regression import NumberScores
from tysirai.eval.prefix import read_batch
from tysirai.eval.protocol import Protocol, ProtocolError
from tysirai.hosts.integrity import sha256_file
from tysirai.runs.combine import CombineError, combine_runs, join_folds
from tysirai.runs.renamed import protocol_hashes
from tysirai.runs.store import RunStore, canonical_hash

Image = pytest.importorskip("PIL.Image")
pytest.importorskip("datasets")
pytest.importorskip("torchvision")

BASIC = "corruptions/basic@v1"
NAMES = ("noise", "blur", "jpeg", "contrast", "brightness")


def picture(height: int = 32, width: int = 48) -> Any:
    """A bright square on a colour gradient: the same pixels on every computer."""
    y, x = np.mgrid[:height, :width]
    values = np.stack([x * 4, y * 6, (x + y) * 2], axis=-1)
    values[8:20, 10:30] = (230, 200, 40)
    return Image.fromarray(values.astype(np.uint8))


def changed(name: str, level: int, sample: str = "a", image: Any = None) -> np.ndarray:
    image = picture() if image is None else image
    return np.asarray(corrupt(image, Corruption(BASIC, name, level), sample)).astype(int)


# the red values of row 12, columns 4 to 15, at level 3
STORED = {
    "noise": [0, 0, 0, 60, 113, 0, 255, 199, 227, 255, 189, 233],
    "blur": [16, 20, 24, 28, 32, 52, 214, 230, 230, 230, 230, 230],
    "jpeg": [11, 21, 32, 41, 58, 45, 202, 223, 192, 240, 210, 212],
    "contrast": [97, 98, 99, 100, 101, 101, 140, 140, 140, 140, 140, 140],
    "brightness": [6, 7, 8, 10, 11, 13, 80, 80, 80, 80, 80, 80],
}


@pytest.mark.parametrize("name", NAMES)
def test_the_output_is_the_stored_one(name: str) -> None:
    """A change here changes the scores of every run: it needs a new version of the set. The
    last bit may differ between computers."""
    found = changed(name, 3)[12, 4:16, 0]
    assert np.abs(found - np.array(STORED[name])).max() <= 1, found.tolist()


@pytest.mark.parametrize("name", NAMES)
def test_a_change_keeps_the_size_and_grows_with_the_level(name: str) -> None:
    before = np.asarray(picture()).astype(int)
    errors = [np.abs(changed(name, level) - before).mean() for level in range(1, 6)]
    assert changed(name, 5).shape == before.shape
    assert errors[0] > 0 and errors == sorted(errors) and len(set(errors)) == 5


def test_the_noise_belongs_to_the_sample_the_change_and_the_level() -> None:
    assert (changed("noise", 1) == changed("noise", 1)).all()
    assert (changed("noise", 1, "a") != changed("noise", 1, "b")).any()
    flat = Image.new("RGB", (64, 64), (128, 128, 128))
    first, second = (changed("noise", level, image=flat) - 128 for level in (1, 2))
    assert first.std() == pytest.approx(0.08 * 255, rel=0.05)
    assert abs(np.corrcoef(first[..., 0].ravel(), second[..., 0].ravel())[0, 1]) < 0.1
    assert (first[..., 0] == first[..., 1]).all()  # a gray image stays gray


def test_the_blur_follows_the_size_of_the_image() -> None:
    """The same photo at twice the size gets the same blur, not half of it."""
    small = Image.new("L", (100, 100))
    small.paste(255, (50, 0, 100, 100))
    small = small.convert("RGB")
    large = small.resize((200, 200), Image.Resampling.NEAREST)
    a = changed("blur", 5, image=small)[50, :, 0]
    b = changed("blur", 5, image=large)[100, :, 0].reshape(-1, 2).mean(axis=1)
    assert np.abs(a - b).max() <= 6
    assert 20 < a[48] < 235


def test_a_set_is_known_by_its_name_and_keeps_the_size() -> None:
    assert tuple(corruption_set(BASIC)) == NAMES
    with pytest.raises(LookupError, match=r"corruptions/none@v1.*corruptions/basic@v1"):
        corruption_set("corruptions/none@v1")
    with pytest.raises(ValueError, match="already registered"):
        register_corruptions(BASIC, {"noise": lambda x, level, rng: x})
    with pytest.raises(ValueError, match="name"):
        register_corruptions("basic", {})
    crop = {"crop": lambda x, level, rng: x[1:]}
    register_corruptions("corruptionstest/crop@v1", crop)
    with pytest.raises(ValueError, match="same size"):
        corrupt(picture(), Corruption("corruptionstest/crop@v1", "crop", 1), "a")


@register_node("corruptionstest.Light@1")
class Light(Node):
    """The probability of `light` is the mean of the image, or 1 minus it: every pixel counts."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"probs": Tensor("B", 2, semantic="cls.probs")}

    def __init__(self, flip: bool = False) -> None:
        super().__init__()
        self.flip = flip

    def forward(self, **inputs: Any) -> dict[str, Any]:
        light = inputs["images"].double().mean(dim=(1, 2, 3)) / 255
        probs = [light, 1 - light] if self.flip else [1 - light, light]
        return {"probs": torch.stack(probs, dim=1)}


# file, gray value, class (dark 0, light 1)
IMAGES = [
    ("a.png", 220, 1),
    ("b.png", 30, 0),
    ("c.png", 200, 1),
    ("d.png", 60, 0),
    ("e.png", 90, 0),
]


def read_light(root: Path, files: list[str]) -> dict[str, dict[str, Any]]:
    classes = {name: label for name, _, label in IMAGES}
    return {rel: {"light": classes[rel]} for rel in files}


register_labels("corruptionstest.labels", read_light)

PROTOCOL: dict[str, Any] = {
    "protocol": "protocol/2",
    "name": "toy/light",
    "version": "v1",
    "title": "Toy light",
    "task": "toy/light",
    "inputs": {"images": "image"},
    "target": "light",
    "prediction": "cls:probs",
    "preprocessing": "none",
    "metrics": ["accuracy", "brier"],
    "primary": "accuracy",
    "multiclass": {"classes": ["dark", "light"]},
    "groups": {"all": {"title": "All"}},
    "datasets": [{"name": "test", "dataset": "lab/Light@v1", "split": "test", "group": "all"}],
}
CHANGED = PROTOCOL | {"corruptions": {"set": BASIC, "levels": [1, 5]}}


def model(flip: bool = False) -> GraphModel:
    node = {"type": "corruptionstest.Light@1", "args": {"flip": flip}}
    return GraphModel(
        {
            "schema": "graph/1",
            "task": "toy/light",
            "inputs": {"images": "image"},
            "nodes": {"m": {**node, "inputs": {"images": "images"}}},
            "outputs": {"cls:probs": "m:probs"},
        }
    )


@pytest.fixture
def run_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """`evaluate` on the toy dataset, in a run store of the given name."""
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "data" / "Light"
    copy.mkdir(parents=True)
    for name, value, _ in IMAGES:
        Image.new("RGB", (16, 12), (value,) * 3).save(copy / name)
    rels = [name for name, *_ in IMAGES]
    card = DatasetCard.parse(
        {
            "name": "lab/Light",
            "version": "v1",
            "title": "Light",
            "tasks": ["toy/light"],
            "license": {
                "name": "unknown",
                "redistribution": "unstated",
                "commercial": "unstated",
                "checked": "2026-12-31",
            },
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{path}", "media": {"image": "image"}},
            "layers": {"light": {"type": "cls.label", "scheme": "dark or light"}},
            "splits": {"test": {"size": len(rels)}},
            "variants": {
                "folder": {
                    "format": "image-folder",
                    "labels": "corruptionstest.labels",
                    "columns": {"image": "path", "light": "light"},
                    "splits": {"test": rels},
                    "files": {rel: sha256_file(copy / rel) for rel in rels},
                }
            },
        }
    )
    catalog = tmp_path / "catalog"
    card.save(catalog / "Light")
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    core = tmp_path / "core"
    core.mkdir()
    (core / "catalog.yaml").write_text("schema: catalog/1\n", encoding="utf-8")
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + core.as_posix())

    def run(protocol: dict[str, Any], store: str = "runs", flip: bool = False, **options: Any):  # type: ignore[no-untyped-def]
        return evaluate(
            model(flip), Protocol.parse(protocol), device="cpu", catalogs=[catalog],
            store=RunStore(tmp_path / store), **options,
        )  # fmt: skip

    run.catalogs = [catalog]  # type: ignore[attr-defined]
    return run


def files(run: Any) -> dict[str, list[dict[str, Any]]]:
    return {
        f.stem: [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines()]
        for f in sorted((run.path / "predictions").iterdir())
    }


def test_a_run_scores_the_images_as_they_are_and_each_change(run_on: Any) -> None:
    run = run_on(CHANGED)
    plain = run_on(PROTOCOL)
    assert plain.id != run.id and "corruptions" not in plain.metrics
    assert run.metrics["datasets"] == plain.metrics["datasets"]  # the usual scores stay
    assert run.metrics["averages"] == plain.metrics["averages"]
    assert run.metrics["datasets"]["test"]["accuracy"] == 1.0

    found = run.metrics["corruptions"]
    assert found["set"] == BASIC and found["levels"] == [1, 5]
    test = found["datasets"]["test"]
    assert set(test["scores"]) == set(NAMES)
    assert test["scores"]["brightness"]["1"]["accuracy"] == 1.0  # 220 becomes 154: still light
    assert test["scores"]["brightness"]["5"]["accuracy"] == 0.6  # the light images look dark
    assert test["scores"]["blur"]["5"]["accuracy"] == 1.0
    each = [s for levels in test["scores"].values() for s in levels.values()]
    assert len(each) == 10
    clean = run.metrics["datasets"]["test"]
    for metric, sign in (("accuracy", 1), ("brier", -1)):  # a loss above 0 is always worse
        mean = sum(s[metric] for s in each) / 10
        assert test["mean"][metric] == pytest.approx(mean)
        assert test["loss"][metric] == pytest.approx(sign * (clean[metric] - mean))
    assert test["loss"]["brier"] > 0
    assert set(files(run)) == {"test", *(f"test@{n}-{k}" for n in NAMES for k in (1, 5))}
    assert run.record["corruptions"] == BASIC


def test_the_groups_are_those_of_the_images_as_they_are(run_on: Any) -> None:
    by = {"groups_by": [{"layer": "light", "values": {"0": "dark", "1": "light"}}], "min_group": 1}
    lines: list[str] = []
    run = run_on(CHANGED | by, progress=lines.append)
    said = [x for x in lines if "by light" in x]
    assert len(said) == 1 and said[0].startswith("test: accuracy 1.0000")
    usual, grouped = run_on(CHANGED).metrics, run.metrics
    groups = grouped["datasets"]["test"].pop("groups_by")["light"]
    assert {k: v["samples"] for k, v in groups["groups"].items()} == {"dark": 3, "light": 2}
    assert grouped["datasets"] == usual["datasets"]
    assert grouped["corruptions"] == usual["corruptions"]  # the metrics alone


def test_the_changed_images_are_the_same_in_every_run(run_on: Any) -> None:
    """The prediction is the mean of the pixels, so equal predictions are equal images."""
    whole = files(run_on(CHANGED, "one"))
    assert files(run_on(CHANGED, "two", batch_size=2)) == whole
    assert run_on(CHANGED, "three", shard=(2, 2)) is None
    sharded = run_on(CHANGED, "three", shard=(1, 2))
    assert files(sharded) == whole
    assert sharded.metrics == run_on(CHANGED, "one").metrics
    other = files(run_on(CHANGED, "one", flip=True))  # another model sees the same images
    for name, rows in whole.items():
        assert [r["prediction"] for r in rows] == [r["prediction"][::-1] for r in other[name]]
    first = files(run_on(CHANGED, "one", limit=2))
    assert first == {name: rows[:2] for name, rows in whole.items()}


def test_an_interrupted_run_keeps_the_finished_changes(
    run_on: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.eval import corruptions

    whole = files(run_on(CHANGED, "whole"))
    real = corruptions.corrupt
    made: list[str] = []
    broken = True

    def stops(image: Any, change: Corruption, sample: str) -> Any:
        if change.name == "jpeg" and broken:
            raise RuntimeError("stopped")
        made.append(str(change))
        return real(image, change, sample)

    monkeypatch.setattr("tysirai.eval.prefix.corrupt", stops)
    with pytest.raises(RuntimeError, match="stopped"):
        run_on(CHANGED)
    assert {"noise-1", "noise-5", "blur-1", "blur-5"} == set(made)
    made.clear()
    broken = False
    assert files(run_on(CHANGED)) == whole
    # `noise-1` once: the check of the first image before the passes
    assert sorted(set(made)) == sorted(
        ["noise-1", *(f"{n}-{k}" for n in ("jpeg", "contrast", "brightness") for k in (1, 5))]
    )
    assert made.count("noise-1") == 1


@register_node("corruptionstest.Same@1")
class Same(Node):
    """A prefix that gives its input, as one tensor."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {
        "faces": Tensor("B", 3, "H", "W", dtype="uint8", semantic="face")
    }
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"faces": torch.stack(list(inputs["images"]))}


def test_the_cache_of_the_prefix_is_not_used_for_changed_images(
    run_on: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It holds the outputs for the images as they are."""
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    folder = tmp_path / "core" / "protocols" / "toy"
    folder.mkdir(parents=True)
    graph = {
        "schema": "graph/1",
        "task": "toy/light",
        "inputs": {"images": "image"},
        "nodes": {"same": {"type": "corruptionstest.Same@1", "inputs": {"images": "images"}}},
        "outputs": {"faces": "same:faces"},
    }
    (folder / "same.json").write_text(json.dumps(graph), encoding="utf-8")
    prefix = {"prefix": {"graph": "same.json", "output": "faces"}}
    run_on(PROTOCOL | prefix, "one")  # fills the cache
    found = run_on(CHANGED | prefix, "two")
    assert found.record["prefix_cache"]
    assert found.metrics["corruptions"] == run_on(CHANGED).metrics["corruptions"]


def given(accuracy: float, brier: float | None) -> MulticlassScores:
    return MulticlassScores(5, 5, "accuracy", 0, {"accuracy": accuracy, "brier": brier})


def test_an_undefined_metric_has_no_mean() -> None:
    changes = [Corruption(BASIC, "noise", 1), Corruption(BASIC, "noise", 5)]
    scores = (given(0.5, None), given(0.7, 0.2))
    changed = [("test", c, s) for c, s in zip(changes, scores, strict=True)]
    found = summary(Protocol.parse(CHANGED), {"test": given(1.0, 0.1)}, changed)
    test = found["datasets"]["test"]
    assert test["mean"] == {"accuracy": pytest.approx(0.6), "brier": None}
    assert test["loss"] == {"accuracy": pytest.approx(0.4), "brier": None}


FOUND = register_tag("corruptionstest.found")


@register_node("corruptionstest.Find@1")
class Find(Node):
    """A prefix that finds its object in images that are not too dark."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {
        "faces": Tensor("B", 3, "H", "W", dtype="uint8", semantic="face"),
        "found": Tensor("B", dtype="bool", semantic=FOUND),
    }
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def forward(self, **inputs: Any) -> dict[str, Any]:
        images = torch.stack(list(inputs["images"]))
        return {"faces": images, "found": images.double().mean(dim=(1, 2, 3)) > 20}


def finds_less(tmp_path: Path) -> dict[str, Any]:
    """A protocol whose prefix leaves out the samples where it finds nothing."""
    folder = tmp_path / "core" / "protocols" / "toy"
    folder.mkdir(parents=True)
    graph = {
        "schema": "graph/1",
        "task": "toy/light",
        "inputs": {"images": "image"},
        "nodes": {"find": {"type": "corruptionstest.Find@1", "inputs": {"images": "images"}}},
        "outputs": {"faces": "find:faces", "found": "find:found"},
    }
    (folder / "find.json").write_text(json.dumps(graph), encoding="utf-8")
    prefix = {"graph": "find.json", "output": "faces", "found": "found", "not_found": "drop"}
    return CHANGED | {"prefix": prefix}


def test_a_score_on_fewer_samples_has_no_mean(run_on: Any, tmp_path: Path) -> None:
    """The prefix finds less in the changed images: their scores are of other samples."""
    run = run_on(finds_less(tmp_path))
    assert run.metrics["datasets"]["test"]["n"] == 5
    test = run.metrics["corruptions"]["datasets"]["test"]
    # the gray values 30, 60 and 90 become 4, 9 and 14 at level 5; 220 and 200 stay above 20
    assert test["n"] == 5
    assert {n: levels["5"]["n"] for n, levels in test["scores"].items()} == {
        "noise": 5, "blur": 5, "jpeg": 5, "contrast": 5, "brightness": 2,
    }  # fmt: skip
    assert test["scores"]["brightness"]["5"]["accuracy"] == 0  # the score of the level stays
    assert test["mean"] == test["loss"] == {"accuracy": None, "brier": None}
    lines = table(run.metrics)
    assert next(x for x in lines if "brightness" in x).split() == [
        "brightness", "1.0000", "0.0000", "(2)",
    ]  # fmt: skip
    assert lines[-1] == "  (n): scored samples, where not 5; no mean over different samples"


def test_a_stored_run_has_the_same_rule(
    run_on: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai import service

    config = f"catalogs: [{run_on.catalogs[0].as_posix()}]\n"
    (tmp_path / "home" / "config.yaml").write_text(config, encoding="utf-8")
    spec = finds_less(tmp_path)
    monkeypatch.setattr("tysirai.runs.store.RunStore", lambda: RunStore(tmp_path / "runs"))
    monkeypatch.setattr("tysirai.eval.protocol.load_protocol", lambda *_: Protocol.parse(spec))
    test = service.runs_score(run_on(spec).id, ["brier"])["corruptions"]["datasets"]["test"]
    assert (test["n"], test["scores"]["brightness"]["5"]["n"]) == (5, 2)
    assert test["mean"] == test["loss"] == {"brier": None}


def test_a_sample_without_an_answer_is_scored() -> None:
    """It counts as wrong, so the score covers the same samples; a numeric metric leaves it out."""
    change = Corruption(BASIC, "noise", 1)
    answers = MulticlassScores(3, 5, "accuracy", 2, {"accuracy": 0.6, "brier": 0.5})
    test = summary(Protocol.parse(CHANGED), {"test": given(1.0, 0.1)}, [("test", change, answers)])
    found = test["datasets"]["test"]
    assert found["scores"]["noise"]["1"]["n"] == 5
    assert found["loss"]["accuracy"] == pytest.approx(0.4)
    number = {k: v for k, v in CHANGED.items() if k != "multiclass"}
    number |= {"metrics": ["mae"], "primary": "mae"}
    scores = {"test": NumberScores(5, 5, 0, 0, {"mae": 1.0})}
    fewer = [("test", change, NumberScores(3, 5, 0, 2, {"mae": 0.5}))]
    found = summary(Protocol.parse(number), scores, fewer)["datasets"]["test"]
    assert found["scores"]["noise"]["1"] == {"n": 3, "mae": 0.5} and found["mean"]["mae"] is None


def test_the_option_makes_a_run_of_its_own(run_on: Any) -> None:
    run = run_on(PROTOCOL, corruptions=BASIC)
    assert run.metrics["corruptions"]["levels"] == [1, 3, 5]
    assert run.id not in (run_on(PROTOCOL).id, run_on(CHANGED).id)
    # a protocol that names the set keeps its levels
    assert run_on(CHANGED, corruptions=BASIC).id == run_on(CHANGED).id


def test_a_protocol_without_the_field_keeps_its_hash() -> None:
    plain, given = Protocol.parse(PROTOCOL), Protocol.parse(CHANGED)
    assert "corruptions" not in plain.identity()
    assert given.identity()["corruptions"] == {"set": BASIC, "levels": [1, 5]}
    assert canonical_hash(plain.corrupted(BASIC).identity()) != canonical_hash(plain.identity())


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"corruptions": {"set": BASIC, "levels": [3, 1]}}, "increase"),
        ({"corruptions": {"set": BASIC, "levels": [0]}}, "greater than or equal to 1"),
        ({"corruptions": {"set": "basic"}}, "corruptions.set"),
    ],
)
def test_a_wrong_field_is_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(ProtocolError, match=message):
        Protocol.parse(PROTOCOL | change)


def test_an_unknown_set_is_refused_before_any_prediction(run_on: Any, tmp_path: Path) -> None:
    with pytest.raises(EvaluationError, match="corruptions/none@v1"):
        run_on(PROTOCOL, corruptions="corruptions/none@v1")
    assert not (tmp_path / "runs").exists() or not list((tmp_path / "runs").rglob("*.jsonl*"))


def test_an_unknown_set_is_a_problem_of_the_protocol(run_on: Any) -> None:
    (catalog,) = run_on.catalogs
    spec = Protocol.parse(PROTOCOL).corrupted("corruptions/none@v1")
    (problem,) = spec.check_datasets([catalog])
    assert problem.startswith("corruptions: no corruptions 'corruptions/none@v1'")
    assert Protocol.parse(CHANGED).check_datasets([catalog]) == []


def test_media_that_are_not_images_are_a_problem_of_the_protocol(run_on: Any) -> None:
    (catalog,) = run_on.catalogs
    path = catalog / "Light" / "card.yaml"
    path.write_text(
        path.read_text(encoding="utf-8").replace("image: image", "image: video"), encoding="utf-8"
    )
    assert Protocol.parse(PROTOCOL).check_datasets([catalog]) == []
    assert Protocol.parse(CHANGED).check_datasets([catalog]) == [
        "test: corruptions: image of lab/Light is 'video', and only images are changed"
    ]


def test_a_set_has_a_change_and_cannot_be_changed_later() -> None:
    with pytest.raises(ValueError, match="no change"):
        register_corruptions("corruptionstest/empty@v1", {})
    with pytest.raises(TypeError):
        corruption_set(BASIC)["noise"] = corruption_set(BASIC)["blur"]  # type: ignore[index]


def test_other_metrics_of_a_stored_run_have_the_changed_images_too(
    run_on: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai import service

    config = f"catalogs: [{run_on.catalogs[0].as_posix()}]\n"
    (tmp_path / "home" / "config.yaml").write_text(config, encoding="utf-8")
    monkeypatch.setattr("tysirai.runs.store.RunStore", lambda: RunStore(tmp_path / "runs"))
    monkeypatch.setattr("tysirai.eval.protocol.load_protocol", lambda *_: Protocol.parse(PROTOCOL))
    whole = run_on(PROTOCOL, corruptions=BASIC)
    again = service.runs_score(whole.id, ["brier"])
    kept = whole.metrics["corruptions"]
    found = again["corruptions"]
    assert (found["set"], found["levels"]) == (BASIC, [1, 3, 5])
    for change, levels in kept["datasets"]["test"]["scores"].items():
        for level, scores in levels.items():
            assert found["datasets"]["test"]["scores"][change][level] == {
                "n": 5,
                "brier": scores["brier"],
            }
    assert found["datasets"]["test"]["loss"]["brier"] == kept["datasets"]["test"]["loss"]["brier"]
    assert "corruptions" not in service.runs_score(run_on(PROTOCOL).id, ["brier"])


def test_the_table_shows_every_change(run_on: Any) -> None:
    lines = table(run_on(CHANGED).metrics)
    text = "\n".join(lines)
    assert "test: accuracy 1.0000 on the images as they are" in text
    rows = {line.split()[0]: line.split()[1:] for line in lines if line.split()[0] in NAMES}
    assert set(rows) == set(NAMES)
    assert rows["brightness"] == ["1.0000", "0.6000"]


def test_a_board_of_the_protocol_never_takes_the_run(run_on: Any) -> None:
    accepted = protocol_hashes(Protocol.parse(PROTOCOL))
    of = [run.record["identity"]["protocol"]["sha256"] for run in (
        run_on(PROTOCOL), run_on(PROTOCOL, corruptions=BASIC)
    )]  # fmt: skip
    assert of[0] in accepted and of[1] not in accepted


def test_such_runs_are_not_combined(run_on: Any) -> None:
    runs = [run_on(CHANGED, limit=2), run_on(CHANGED, limit=2, flip=True)]
    with pytest.raises(CombineError, match="changed images"):
        combine_runs(runs)
    with pytest.raises(CombineError, match="changed images"):
        join_folds([run_on(PROTOCOL), runs[0]])


def test_an_edited_package_of_a_set_gives_a_warning(
    run_on: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its functions are code of the run, as a node or a metric of a package is."""
    file = tmp_path / "site" / "acme_fog" / "__init__.py"
    file.parent.mkdir(parents=True)
    file.write_text(
        "from functools import partial\n"
        "from tysirai.eval.corruptions import register_corruptions\n"
        "def fog(pixels, level, rng, more=0):\n"
        "    return pixels // 2 + 20 * level + more\n"
        "register_corruptions('fogtest/fog@v1', {'fog': partial(fog, more=1)})\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(file.parent.parent))
    importlib.import_module("acme_fog")
    try:
        said: list[str] = []
        fog = {"corruptions": "fogtest/fog@v1", "progress": said.append}
        made = run_on(PROTOCOL, **fog)
        (entry,) = [e for e in made.record["plugins"] if "corruptions" in e]
        assert entry["corruptions"] == ["fogtest/fog@v1"] and len(entry["sha256"]) == 64
        assert "acme" not in (made.path / "run.json").read_text(encoding="utf-8")
        assert run_on(PROTOCOL, **fog).id == made.id
        assert not any("other sources" in line for line in said)
        file.write_text(file.read_text(encoding="utf-8") + "# edited\n", encoding="utf-8")
        assert run_on(PROTOCOL, **fog).id == made.id
        (warned,) = [line for line in said if "other sources" in line]
        assert "fogtest/fog@v1" in warned
        basic = run_on(PROTOCOL, corruptions=BASIC)  # a set of TysirAI is no plugin
        assert not any("corruptions" in e for e in basic.record["plugins"])
    finally:
        corruptions._sets.pop("fogtest/fog@v1")
        corruptions._moves.pop("fogtest/fog@v1")
        sys.modules.pop("acme_fog")


def test_a_prediction_file_has_no_changed_images(tmp_path: Path) -> None:
    (tmp_path / "p.jsonl").write_text("{}\n", encoding="utf-8")
    with pytest.raises(FileScoringError, match="scores changed images too"):
        score_file(tmp_path / "p.jsonl", Protocol.parse(CHANGED), store=RunStore(tmp_path / "r"))


def test_the_changed_images_get_no_interval(run_on: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """2,000 resamples of an AUROC take minutes, and nothing shows the interval of a change."""
    from tysirai.eval.metrics import multiclass

    calls: list[int] = []
    real = multiclass._metric

    def counted(*args: Any) -> float:
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(multiclass, "_metric", counted)
    spec = {"metrics": ["f1_macro"], "primary": "f1_macro"}
    run_on(CHANGED | spec)
    assert len(calls) == 1 + 2000 + 10  # the draws of the usual score only


def test_other_families_refuse_the_changes() -> None:
    questions = {k: v for k, v in PROTOCOL.items() if k != "multiclass"} | {
        "inputs": {"images": "image", "questions": "question"},
        "metrics": ["exact_match"],
        "primary": "exact_match",
        "vqa": {},
    }
    with pytest.raises(ProtocolError, match="not for a vqa protocol"):
        Protocol.parse(questions | {"corruptions": {"set": BASIC}})
    with pytest.raises(ProtocolError, match="not for a vqa protocol"):
        Protocol.parse(questions).corrupted(BASIC)
    with pytest.raises(ProtocolError, match="'noise' is not a set"):
        Protocol.parse(PROTOCOL).corrupted("noise")


def _tilt(x: np.ndarray, level: int, rng: np.random.RandomState) -> np.ndarray:
    return np.roll(x, level, axis=1)


@pytest.mark.parametrize("metric", ["coco_ap", "dice", "accuracy"])
def test_a_set_that_may_move_the_content_is_not_for_boxes_and_masks(
    run_on: Any, metric: str
) -> None:
    (catalog,) = run_on.catalogs
    register_corruptions("corruptionstest/tilt@v1", {"tilt": _tilt})
    register_corruptions("corruptionstest/fog@v1", {"fog": _tilt}, moves=False)
    places = {k: v for k, v in PROTOCOL.items() if k != "multiclass"}
    places |= {"metrics": [metric], "primary": metric}
    if metric == "coco_ap":
        places["detection"] = {"scores": "out:scores", "valid": "out:valid"}
    plain = Protocol.parse(PROTOCOL if metric == "accuracy" else places)
    before = plain.check_datasets([catalog])
    for name in (BASIC, "corruptionstest/fog@v1"):
        assert plain.corrupted(name).check_datasets([catalog]) == before
    found = plain.corrupted("corruptionstest/tilt@v1").check_datasets([catalog])
    if metric == "accuracy":  # the class of an image does not depend on a place
        assert found == before
    else:
        (problem,) = [p for p in found if p not in before]
        assert problem.startswith("corruptions: corruptionstest/tilt@v1 may move the content")
        assert plain.family in problem and "moves=False" in problem


def test_a_registered_set_cannot_be_declared_otherwise_later() -> None:
    change = {"fog": _tilt}
    register_corruptions("corruptionstest/mist@v1", change)
    register_corruptions("corruptionstest/mist@v1", change)  # the same again is fine
    with pytest.raises(ValueError, match="already registered"):
        register_corruptions("corruptionstest/mist@v1", change, moves=False)


def test_only_images_are_changed() -> None:
    import datasets

    rows = datasets.Dataset.from_dict({"sample_id": ["a"], "clip": ["not an image"]})
    with pytest.raises(EvaluationError, match="clip is not an image"):
        read_batch(rows, 0, 1, 1, "clip", change=Corruption(BASIC, "noise", 1))


@pytest.mark.parametrize("given", [{"backend": "onnx"}, {"task": "toy/light"}])
def test_a_model_is_not_loaded_for_a_set_that_does_not_exist(
    run_on: Any, monkeypatch: pytest.MonkeyPatch, given: dict[str, str]
) -> None:
    from tysirai import api, service
    from tysirai.eval import protocol

    monkeypatch.setattr(protocol, "load_protocol", lambda *_, **__: Protocol.parse(PROTOCOL))
    monkeypatch.setattr(api, "load", lambda *_, **__: pytest.fail("the model is loaded"))
    with pytest.raises(service.ServiceError, match="corruptions/none@v1"):
        service.evaluate("lab/M@v1", "toy/light@v1", corruptions="corruptions/none@v1", **given)


def test_the_command_passes_the_set_and_prints_the_table(
    run_on: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from tysirai import service
    from tysirai.cli.main import app

    run = run_on(PROTOCOL, corruptions=BASIC)
    asked: list[Any] = []

    def evaluated(*_: Any, corruptions: str | None = None, **__: Any) -> dict[str, Any]:
        asked.append(corruptions)
        return {
            "complete": True, "id": run.id, "reused": False, "path": "run", "metrics": run.metrics,
        }  # fmt: skip

    monkeypatch.setattr(service, "evaluate", evaluated)
    given = ["evaluate", "lab/M@v1", "--protocol", "toy/light@v1", "--corruptions", BASIC]
    found = CliRunner().invoke(app, given)
    assert found.exit_code == 0, found.output
    assert asked == [BASIC]
    for line in table(run.metrics):
        assert line in found.output
