"""Benchmarks: the file, its parts, and the leakage check of the evaluator."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest
import yaml

from tysirai.catalog.benchmarks import Benchmark, BenchmarkError, load_benchmark
from tysirai.models.cards import TrainingData


def test_load_and_file_ids(tmp_path: Path, write_benchmark: Any) -> None:
    write_benchmark(tmp_path, ["a/0", "a/1"])
    benchmark = load_benchmark("toy/split@v1", tmp_path)
    assert benchmark.ref == "toy/split@v1"
    assert benchmark.file_ids(benchmark.part("train")) == ["a/0", "a/1"]
    assert benchmark.part("test").official == "b"
    with pytest.raises(BenchmarkError, match="no part 'val'"):
        benchmark.part("val")
    with pytest.raises(BenchmarkError, match="1 folds"):
        benchmark.part("train", fold=1)
    (tmp_path / "benchmarks/toy/splits/train.txt").write_text("a/0\n", encoding="utf-8")
    with pytest.raises(BenchmarkError, match="sha256"):
        benchmark.file_ids(benchmark.part("train"))
    with pytest.raises(BenchmarkError, match="not found"):
        load_benchmark("toy/other@v1", tmp_path)


def test_rules_of_the_file(tmp_path: Path, write_benchmark: Any) -> None:
    with pytest.raises(BenchmarkError, match="every part must be official"):
        Benchmark.load(write_benchmark(tmp_path, ["a/0"], kind="official"))
    with pytest.raises(BenchmarkError, match="pin a version"):
        Benchmark.load(write_benchmark(tmp_path, ["a/0"], dataset="lab/Toy-STR"))
    path = write_benchmark(tmp_path, ["a/0"])
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    doc["folds"][0]["parts"]["test"]["sha256"] = "0" * 64
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    with pytest.raises(BenchmarkError, match="official part has none"):
        Benchmark.load(path)
    with pytest.raises(ValueError, match="benchmark and part together"):
        TrainingData(dataset="lab/Toy-STR", benchmark="toy/split@v1")


def test_a_validation_split_on_a_test_part_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_benchmark: Any
) -> None:
    from tysirai.catalog import benchmarks
    from tysirai.train.recipe import TrainSplit, val_on_test

    write_benchmark(tmp_path, ["a/0"])
    monkeypatch.setattr(benchmarks, "core_root", lambda: tmp_path)
    assert benchmarks.test_parts("lab/Toy-STR@v1", "b") == ["toy/split@v1"]
    assert benchmarks.test_parts("lab/Toy-STR", "b") == ["toy/split@v1"]  # any version
    assert benchmarks.test_parts("lab/Toy-STR@latest", "b") == ["toy/split@v1"]
    assert benchmarks.test_parts("lab/Toy-STR@v2", "b") == []
    assert benchmarks.test_parts("lab/Toy-STR@v1", "a") == []
    by_codes = tmp_path / "benchmarks" / "toy" / "codes-v1.yaml"
    by_codes.write_text("benchmark: benchmark/2\n", encoding="utf-8")  # another format
    assert benchmarks.test_parts("lab/Toy-STR@v1", "b") == ["toy/split@v1"]
    val = [TrainSplit(dataset="lab/Toy-STR@v1", split="b")]
    assert "is the test part of toy/split@v1" in (val_on_test(val, allowed=False) or "")
    assert val_on_test(val, allowed=True) is None
    named = [TrainSplit(dataset="lab/Other@v1", split="test_fold1")]  # no benchmark file (#758)
    assert "is named as a test split" in (val_on_test(named, allowed=False) or "")
    assert val_on_test(named, allowed=True) is None
    (tmp_path / "benchmarks" / "toy" / "broken-v1.yaml").write_text("name: [", encoding="utf-8")
    with pytest.raises(BenchmarkError):  # a broken benchmark does not let the check pass
        benchmarks.test_parts("lab/Toy-STR@v1", "b")


def test_the_trainer_and_the_probe_refuse_a_validation_on_a_test_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_benchmark: Any
) -> None:
    from tysirai.catalog import benchmarks
    from tysirai.train.probe import ProbeRecipe, fit_probe
    from tysirai.train.recipe import Recipe
    from tysirai.train.trainer import TrainingError, train

    write_benchmark(tmp_path, ["a/0"])
    monkeypatch.setattr(benchmarks, "core_root", lambda: tmp_path)
    split = {"dataset": "lab/Toy-STR@v1", "split": "b"}
    recipe = {
        "recipe": "recipe/1", "model": "lab/Some@v1",
        "data": {"train": [{"dataset": "lab/Toy-STR@v1", "split": "a"}], "val": [split]},
        "loss": {"type": "l1", "logits": "head:out"}, "optimizer": {"name": "adam", "lr": 0.1},
        "steps": 1, "batch_size": 1,
    }  # fmt: skip
    if importlib.util.find_spec("accelerate") is not None:  # the trainer needs the train extra
        with pytest.raises(TrainingError, match="is the test part of toy/split@v1"):
            train(Recipe.model_validate(recipe), tmp_path / "out")
    probe = ProbeRecipe.model_validate(
        {
            "recipe": "probe/1",
            "model": "lab/Some@v1",
            "features": "enc:out",
            "data": {"train": [{"dataset": "lab/Toy-STR@v1", "split": "a"}], "val": [split]},
            "classes": 2,
        }
    )
    with pytest.raises(ValueError, match=r"set data\.val_on_test: true"):
        fit_probe(probe, tmp_path / "probe")


@pytest.mark.parametrize(
    ("dataset", "split", "protocol"),
    [
        ("tysirai/Union14M-L-STR@v1", "benchmark_curve", "str/benchmark@v1"),
        ("tysirai/COCO-Text-V2-STR", "valid", "str/benchmark@v1"),  # any version
        ("tysirai/ImageNet-1K@latest", "valid", "cls/imagenet-1k@v1"),
        ("tysirai/WIDER-FACE@v1", "val", "face/wider@v1"),
        ("tysirai/BDNeuro-Brain-Tumor@v1", "all", "brain/bdneuro@v1"),
        ("tysirai/FG-NET@v1", "all", "age/fg-net@v1"),
        ("tysirai/AgeDB@v1", "folder4", "age/agedb@v2"),
        ("tysirai/UTKFace@v1", "folder4", "age/utkface@v2"),
        ("tysirai/UTKFace-Age@v1", "folder4", "age/utkface@v2"),  # the name before #891
    ],
)
def test_a_validation_split_that_a_protocol_scores_is_refused(
    dataset: str, split: str, protocol: str
) -> None:
    """The splits of #876, with the protocols of the core catalog."""
    from tysirai.train.recipe import TrainSplit, val_on_test

    val = [TrainSplit(dataset=dataset, split=split)]
    refused = val_on_test(val, allowed=False) or ""
    assert "is scored by" in refused and protocol in refused
    assert val_on_test(val, allowed=True) is None


def test_a_split_that_no_protocol_scores_is_accepted() -> None:
    from tysirai.eval.protocol import scored_by

    assert scored_by("tysirai/IIIT5K-STR@v1", "train") == []  # calibrates in docs/guides/export.md
    assert scored_by("tysirai/IIIT5K-STR@v9", "test") == []
    assert scored_by("tysirai/IIIT5K-STR@v1", "test") == ["str/benchmark@v1"]
