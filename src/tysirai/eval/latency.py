"""Latency and peak memory of a model, in the setting of the STR study (DTR `scripts/latency.py`).

    result = benchmark_latency("tysirai/CRNN-STR@v1", device="cuda")
    result["ms_per_crop_median"], result["peak_memory_gb"]

Batch size 1: the first `warmup` images of one dataset of a protocol (default IIIT5K of
`str/benchmark@v1`) are run once and not timed, then the next `n` images are timed `repeats`
times. Each image is timed around the call the evaluator makes (`evaluator._predict`), so the
time includes the conversion to a tensor, the copy to the device and the model's own
preprocessing and decoding, but not the reading of the dataset. Peak memory is the most memory
allocated by torch on the GPU during the timed passes (weights included); `None` on the CPU.
Energy is the difference of the energy counter of the device (`devices.energy_j`, extra
`monitor`) over the timed passes, per image and as a mean power; `None` without a counter.

Built on: torch, the evaluator and the local data registry; xpustat for the energy.
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any

import torch

from tysirai.catalog.scanner import Registry
from tysirai.core.model import GraphModel
from tysirai.data.loaders import resolve_split
from tysirai.devices import (
    as_device,
    default_device,
    device_name,
    energy_j,
    peak_memory_gb,
    reset_peak_memory,
    synchronize,
)
from tysirai.eval.evaluator import EvaluationError, _predict, _read_all
from tysirai.eval.protocol import Protocol, load_protocol

__all__ = ["benchmark_latency"]


def _reading(device: torch.device) -> tuple[float | None, float]:
    """The energy counter of `device` and the time of its reading: the middle of the query,
    so that the energy and the duration between two readings cover the same interval."""
    start = time.perf_counter()
    joules = energy_j(device)
    return joules, (start + time.perf_counter()) / 2


def benchmark_latency(
    model: GraphModel | str,
    protocol: Protocol | str = "str/benchmark@v1",
    dataset: str = "IIIT5K",
    *,
    n: int = 200,
    warmup: int = 10,
    repeats: int = 2,
    device: str | None = None,
    registry: Registry | None = None,
    catalogs: list[Path] | None = None,
    trust_code: bool = False,
) -> dict[str, Any]:
    """Time a text model on one dataset of a protocol, one image at a time; return a record."""
    if n < 2 or warmup < 0 or repeats < 1:
        raise ValueError("n must be at least 2, warmup at least 0 and repeats at least 1")
    name = model if isinstance(model, str) else model.loaded_from
    if isinstance(model, str):
        from tysirai.api import load

        model = load(model, trust_code=trust_code)
    if isinstance(protocol, str):
        protocol = load_protocol(protocol)
    if not protocol.text or len(protocol.inputs) != 1:
        raise EvaluationError("latency is measured on text protocols with one input")
    (input_name,) = protocol.inputs
    entry = next((e for e in protocol.datasets if e.name == dataset), None)
    if entry is None:
        raise EvaluationError(f"{protocol.ref} has no dataset {dataset!r}")
    registry = registry if registry is not None else Registry()
    srcs = [
        resolve_split(entry.dataset, s, registry=registry, catalogs=catalogs) for s in entry.splits
    ]
    data = _read_all(srcs, registry)
    if len(data) < warmup + n:
        raise EvaluationError(f"{dataset} has {len(data)} samples; {warmup + n} are needed")
    images = data.select(range(warmup + n))[protocol.inputs[input_name]]
    labels = data.select(range(warmup, warmup + n))[protocol.target]
    device = device or default_device()
    torch_device = as_device(device)  # registers torch_npu for an npu string
    model = model.to(torch_device).eval()

    def timed(image: Any) -> tuple[float, str]:
        synchronize(torch_device)
        start = time.perf_counter()
        (text,) = _predict(model, protocol, [image], torch_device)
        synchronize(torch_device)
        return (time.perf_counter() - start) * 1000, text

    with torch.inference_mode():
        for image in images[:warmup]:
            timed(image)
        reset_peak_memory(torch_device)
        before = _reading(torch_device)
        passes = [[timed(image) for image in images[warmup:]] for _ in range(repeats)]
        after = _reading(torch_device)
    times = [ms for one in passes for ms, _ in one]
    joules = seconds = None
    if before[0] is not None and after[0] is not None:
        joules, seconds = after[0] - before[0], after[1] - before[1]
    score = protocol.score(entry, [text for _, text in passes[0]], list(labels))
    return {
        "model": name,
        "protocol": protocol.ref,
        "dataset": dataset,
        "n": n,
        "warmup": warmup,
        "repeats": repeats,
        "batch_size": 1,
        "ms_per_crop_mean": statistics.fmean(times),
        "ms_per_crop_median": statistics.median(times),
        "ms_per_crop_p90": statistics.quantiles(times, n=10)[-1],
        "peak_memory_gb": peak_memory_gb(torch_device),
        "joules_per_crop": None if joules is None else joules / len(times),
        "mean_power_w": None if joules is None or not seconds else joules / seconds,
        "word_accuracy": score.word_accuracy,  # of the first pass: a check that the model works
        "device": device_name(torch_device),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
    }
