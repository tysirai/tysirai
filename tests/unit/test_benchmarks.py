"""Benchmarks (`TYSIR.md` 5.4.4): the file, its parts, and the leakage check of the evaluator."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml

from tysirai.catalog.benchmarks import Benchmark, BenchmarkError, load_benchmark
from tysirai.models.cards import TrainingData


def write_benchmark(root: Path, ids: list[str], **extra: Any) -> Path:
    """`toy/split@v1` of `lab/Toy-STR@v1`: `train` is a file of `ids`, `test` the split `b`."""
    folder = root / "benchmarks" / "toy"
    (folder / "splits").mkdir(parents=True, exist_ok=True)
    data = "".join(f"{i}\n" for i in ids).encode()
    (folder / "splits" / "train.txt").write_bytes(data)
    doc = {
        "benchmark": "benchmark/1",
        "name": "toy/split",
        "version": "v1",
        "title": "Toy split",
        "dataset": "lab/Toy-STR@v1",
        "defined_by": "[CITATION NEEDED]",
        "kind": "file",
        "folds": [
            {
                "parts": {
                    "train": {
                        "file": "splits/train.txt",
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "size": len(ids),
                    },
                    "test": {"official": "b", "size": 3},
                }
            }
        ],
        **extra,
    }
    path = folder / "split-v1.yaml"
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return path


def test_load_and_file_ids(tmp_path: Path) -> None:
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


def test_rules_of_the_file(tmp_path: Path) -> None:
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
