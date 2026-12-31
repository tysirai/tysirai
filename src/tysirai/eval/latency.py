"""Latency, throughput and peak memory of a model, in the setting of the STR study (DTR
`scripts/latency.py`), on text and on image classification protocols.

    result = benchmark_latency("tysirai/CRNN-STR@v1", device="cuda")
    result["ms_per_crop_median"], result["peak_memory_gb"]
    result = benchmark_latency("tysirai/MedSigLIP-448-Figshare@v1", "brain/figshare@v1",
                               batch_size=32, device="cuda")
    result["ms_per_image_median"], result["images_per_second"]

The first `warmup` images of one dataset of a protocol (default: its first dataset, IIIT5K of
`str/benchmark@v1`) are run once and not timed, then the next `n` images are timed `repeats`
times, `batch_size` images per call (default 1). Each call is timed around the prediction the
evaluator makes (`evaluator._predict` for text, `evaluator._predict_scores` for single-label
and multi-label protocols), so the time includes the conversion to a tensor, the copy to the
device and the model's own preprocessing and decoding, but not the reading of the dataset. The
time per image is the time of a call divided by its images; the throughput is the images timed
over the time of the timed calls. The fields of the text protocols name a crop
(`ms_per_crop_*`, `joules_per_crop`), those of classification an image. Peak memory is the
most memory allocated by torch on the GPU during the timed passes (weights included); `None`
on the CPU. Energy is the difference of the energy counter of the device (`devices.energy_j`, extra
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
from tysirai.data.arrays import read_array, read_rows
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
from tysirai.eval.evaluator import (
    EvaluationError,
    _predict,
    _predict_scores,
    _public_name,
    _read_all,
    load_model,
)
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
    dataset: str | None = None,
    *,
    n: int = 200,
    warmup: int = 10,
    repeats: int = 2,
    batch_size: int = 1,
    device: str | None = None,
    registry: Registry | None = None,
    catalogs: list[Path] | None = None,
    trust_code: bool = False,
) -> dict[str, Any]:
    """Time a model on one dataset of a text or image classification protocol; return a
    record."""
    if n < 2 or warmup < 0 or repeats < 1 or batch_size < 1:
        raise ValueError(
            "n must be at least 2, warmup at least 0, repeats and batch_size at least 1"
        )
    if -(-n // batch_size) * repeats < 2:
        raise ValueError("n, batch_size and repeats give fewer than 2 timed calls")
    name = model if isinstance(model, str) else model.loaded_from
    if isinstance(model, str):
        model = load_model(model, trust_code=trust_code)
    if model.export is not None:
        if device not in (None, "cpu"):
            raise EvaluationError(f"an exported file runs on the CPU, not on {device}")
        device, name = "cpu", _public_name(model)
    if isinstance(protocol, str):
        protocol = load_protocol(protocol, catalogs)
    scores = protocol.multiclass is not None or protocol.multilabel is not None
    if (
        len(protocol.inputs) != 1
        or protocol.prefix is not None
        or not (scores or protocol.family == "text")
    ):
        raise EvaluationError(
            "latency is measured on text and image classification protocols with one input "
            "and no prefix"
        )
    (input_name,) = protocol.inputs
    dataset = dataset if dataset is not None else protocol.datasets[0].name
    entry = next((e for e in protocol.datasets if e.name == dataset), None)
    if entry is None:
        raise EvaluationError(f"{protocol.ref} has no dataset {dataset!r}")
    registry = registry if registry is not None else Registry()
    srcs = [
        resolve_split(
            entry.dataset,
            s,
            registry=registry,
            catalogs=catalogs,
            needs=protocol.media,
            missing=entry.missing or "error",
            fields=entry.fields,
        )
        for s in entry.splits
    ]
    data = _read_all(srcs, registry)
    if len(data) < warmup + n:
        raise EvaluationError(f"{dataset} has {len(data)} samples; {warmup + n} are needed")
    media = protocol.inputs[input_name]
    chosen = data.select(range(warmup + n))
    array = srcs[0].card.samples.arrays.get(media)
    values = (
        chosen[media]
        if array is None
        else read_rows(chosen.select_columns([media]), slice(None), media)[media]
    )
    images = list(zip(chosen["sample_id"], values, strict=True))
    device = device or default_device()
    torch_device = as_device(device)  # registers torch_npu for an npu string
    model = model.to(torch_device).eval()

    def predict(named: list[Any]) -> list[Any]:
        batch = [  # an array is read in the time, as an image is decoded in it
            value if array is None else read_array(value, array, str(name)) for name, value in named
        ]
        if scores:
            return _predict_scores(model, protocol, batch, torch_device)[0]
        return _predict(model, protocol, batch, torch_device)

    def timed(batch: list[Any]) -> tuple[float, list[Any]]:
        synchronize(torch_device)
        start = time.perf_counter()
        out = predict(batch)
        synchronize(torch_device)
        return (time.perf_counter() - start) * 1000, out

    def chunks(items: list[Any]) -> list[list[Any]]:
        return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]

    with torch.inference_mode():
        for batch in chunks(images[:warmup]):
            timed(batch)
        reset_peak_memory(torch_device)
        before = _reading(torch_device)
        timed_set = chunks(images[warmup:])
        passes = [[timed(batch) for batch in timed_set] for _ in range(repeats)]
        after = _reading(torch_device)
    sizes = [len(batch) for batch in timed_set] * repeats
    calls = [ms for one in passes for ms, _ in one]
    # ms per image, once per image of the call, so a short last batch weighs by its size
    times = [ms / size for ms, size in zip(calls, sizes, strict=True) for _ in range(size)]
    joules = seconds = None
    if before[0] is not None and after[0] is not None:
        joules, seconds = after[0] - before[0], after[1] - before[1]
    first = [x for _, out in passes[0] for x in out]  # of the first pass: a check of the model
    unit = "image" if scores else "crop"
    record: dict[str, Any] = {
        "model": name,
        "protocol": protocol.ref,
        "dataset": dataset,
        "n": n,
        "warmup": warmup,
        "repeats": repeats,
        "batch_size": batch_size,
        f"ms_per_{unit}_mean": statistics.fmean(times),
        f"ms_per_{unit}_median": statistics.median(times),
        f"ms_per_{unit}_p90": statistics.quantiles(times, n=10)[-1],
        "images_per_second": sum(sizes) / (sum(calls) / 1000),
        "peak_memory_gb": peak_memory_gb(torch_device),
        f"joules_per_{unit}": None if joules is None else joules / sum(sizes),
        "mean_power_w": None if joules is None or not seconds else joules / seconds,
    }
    if scores:
        record["failures"] = sum(row is None for row in first)  # scores that are not finite
    else:
        labels = data.select(range(warmup, warmup + n))[protocol.target]
        record["word_accuracy"] = protocol.score(entry, first, list(labels)).word_accuracy
    return record | {
        "device": device_name(torch_device),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
    }
