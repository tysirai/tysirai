"""One evaluation loop for all models: a model, a protocol, the local data, one run.

    run = tysirai.evaluate("tysirai/CRNN-STR@v1", protocol="str/benchmark@v1", device="cuda")
    run.metrics["averages"]["classic"]["word_accuracy"]

For each dataset of the protocol, the split is found in the local data registry, its files are
checked against the card, and the model is run on batches of samples. The predictions are
written per dataset (`predictions/<name>.jsonl`: `sample_id`, `prediction`, `label`; `found`
with a prefix, `label_std` with `target_std`, `layers` with `by_layers` or `groups_by`: the
values of those layers of the sample), then scored by the protocol.

A protocol with a prefix graph (age: face detection and alignment) runs it on the images of
each batch; its output feeds the model, and its `found` output marks the samples that are
scored. The prefix graph is part of the run identity. Numeric predictions are one number per
sample (a tensor, or a list); NaN or `None` is an answer without a number. A detection
protocol records per image the boxes the model keeps (`x, y, w, h, score`) and scores the set
with average precision.

A verification protocol reads the trials file of each dataset (checked against its SHA-256),
feeds every clip that a trial names to the model, one clip at a time or as a list when the
model takes clips of different lengths, and scores each trial with the cosine similarity of the
two embeddings. Its predictions file has one row per trial (`left`, `right`, `label`, the
`prediction` score, and `samples`, the two sample ids); `limit` keeps the first trials.

A generation protocol draws sets of samples from the model and compares each with the split
(`tysirai.eval.generated`); its predictions file has one row per set.

The run is identified by a hash of the model, the protocol, the data, the limit and the
framework version (`tysirai.runs.store`): when the store already has that
run, it is returned without evaluating again. An interrupted run resumes at the first dataset
whose predictions are not complete.

A run can be made in shards (`shard=(I, N)`, for example on the GPUs of one machine): shard I
predicts the samples at positions I-1, I-1+N, I-1+2N, ... of each dataset (the protocol order,
whatever the batch size) into `.partial/<id>/shards/I-of-N/`, under its own lock, and makes no
metrics. The shard that finishes last puts the predictions back in protocol order and completes
the run as a run made in one piece: same id, same predictions, same metrics. Until then a shard
returns `None`.

Images are decoded as RGB, converted to `uint8` tensors `(C, H, W)` and batched by shape (the
processor node of an STR model resizes each image on its own, so grouping does not change the
outputs). When every node that reads the images accepts a list of images of different sizes
(`Node.ragged`, a VLM prompt), the batch is passed as such a list, in dataset order.

Built on: torch, torchvision (`pil_to_tensor`), datasets, the protocol and the run store.
"""

from __future__ import annotations

import functools
import hashlib
import json
import math
import shutil
import threading
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from dataclasses import replace as replace_fields
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from typing import Any, cast, overload

import numpy as np
import torch

from tysirai.catalog.cards import ArraySpec
from tysirai.catalog.derived import trusting_code
from tysirai.catalog.names import Names, known_names
from tysirai.catalog.scanner import Registry, ScanError, verify_files
from tysirai.catalog.selection import split_name, whole_id
from tysirai.catalog.source import CatalogUnavailableError
from tysirai.catalog.source import in_use as catalog_in_use
from tysirai.catalog.source import revision as catalog_revision
from tysirai.core.compose import ORACLE
from tysirai.core.graph import Graph
from tysirai.core.model import (
    META_NAME,
    ORIGIN,
    SEP,
    ComponentRecord,
    GraphModel,
    IntegrityError,
    read_components,
)
from tysirai.core.taxonomy import taxonomy_record
from tysirai.data.arrays import array_meaning, compare_meanings
from tysirai.data.broken import SOMEWHERE, Place, broken
from tysirai.data.loaders import SplitSource, read_split, removal, resolve_split, split_ids
from tysirai.devices import as_device, default_device
from tysirai.eval.classes import Given, Match, match_model, source_of
from tysirai.eval.complexity import METHOD, complexity
from tysirai.eval.corruptions import Corruption, corruption_set, summary
from tysirai.eval.generated import draw_sets, encoder_of, score_generated
from tysirai.eval.metrics.card import card_for
from tysirai.eval.metrics.multiclass import whole_softmax
from tysirai.eval.overlap_reports import Compared, Without, read_reports
from tysirai.eval.prefix import (
    EvaluationError,
    PrefixGraph,
    Progress,
    full_image,
    load_model,
    load_prefix,
    model_identity,
    prefix_cache,
    read_batch,
    run_prefix,
    to_tensor,
)
from tysirai.eval.prefix_cache import PrefixCache
from tysirai.eval.protocol import Protocol, load_protocol
from tysirai.eval.scorers import (
    RecordFile,
    count_records,
    groups_problem,
    pooled_scores,
    score_records,
)
from tysirai.files import replace
from tysirai.nodes import oracle
from tysirai.runs.plugins import changed, plugins
from tysirai.runs.provenance import autocast, code, code_key, environment, precision, run_codes
from tysirai.runs.store import RUN_SCHEMA, Run, RunStore, canonical_hash, run_id, write_json

__all__ = ["EvaluationError", "evaluate", "model_identity"]


_Source = tuple[Any, list[SplitSource]]
"""A dataset of a protocol, and the local copy of each of its splits."""
_Pass = tuple[str, Any, list[SplitSource], Corruption | None]
"""The name of the predictions file, the dataset, its copies, and the change of the images."""


def _public_name(model: GraphModel) -> str | None:
    """The name the model was loaded from, unless it is a local path. An exported file is named
    apart, so that no board takes its run for one of the model."""
    name = model.loaded_from
    if name is None or name.startswith("file://"):
        return None
    return f"{name} ({model.export['format']} export)" if model.export else name


def _media(graph: Graph, name: str, values: list[Any]) -> list[torch.Tensor]:
    """The media of a batch for the input `name` of `graph`: of a clip, the frames it keeps."""
    frames = graph.frames_kept(name)
    return [to_tensor(value, frames) for value in values]


CUT = "text:cut"
"""The output of a graph that marks the answers cut by their token limit (`vlm.External@2`)."""


def _note_cut(result: Mapping[str, Any], indices: list[int], cut: set[int] | None) -> None:
    """Add to `cut` the samples of `indices` whose answer the model marks as cut."""
    if cut is None or CUT not in result:
        return
    flags = [bool(f) for f in result[CUT]]
    if len(flags) != len(indices):
        raise EvaluationError(f"{CUT!r} is not one value per sample")
    cut.update(i for i, flag in zip(indices, flags, strict=True) if flag)


MASS, FIRST = "answer:mass", "answer:first"
"""The outputs of a graph that scores answers without generation (`vlm.YesNoScore@2`,
`vlm.ChoiceScore@2`): how much probability the counted answers hold together, and the most
likely first token."""


def _note_mass(
    result: Mapping[str, Any], indices: list[int], asked: dict[int, dict[str, Any]] | None
) -> None:
    """Add to `asked` the mass and the first token of each sample of `indices`: one value, or
    one per question. A mass that is not finite is not noted (one of several: None)."""
    if asked is None or MASS not in result:
        return
    mass = result[MASS].detach().cpu().double().tolist()
    first = result.get(FIRST)
    if len(mass) != len(indices) or (first is not None and len(first) != len(indices)):
        raise EvaluationError(f"{MASS!r} or {FIRST!r} is not given for each sample")
    for j, i in enumerate(indices):
        seen = {"mass": mass[j], **({} if first is None else {"first": first[j]})}
        if isinstance(mass[j], list):
            finite = [math.isfinite(m) for m in mass[j]]
            seen = {
                k: [x if ok else None for x, ok in zip(v, finite, strict=True)]
                for k, v in seen.items()
            }
        elif not math.isfinite(mass[j]):
            continue
        asked[i] = seen


def _answer_mass(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Over all questions of a dataset: the median mass, the share of questions with a mass
    below 0.5, and the five most frequent first tokens with their share."""
    masses: list[float] = []
    first: Counter[str] = Counter()
    for r in records:
        for key, add in (("mass", masses.extend), ("first", first.update)):
            if key in r:
                values = r[key] if isinstance(r[key], list) else [r[key]]
                add([v for v in values if v is not None])
    n = len(masses)
    return {
        "median": median(masses) if n else None,
        "below_half": sum(m < 0.5 for m in masses) / n if n else None,
        "first": {token: count / first.total() for token, count in first.most_common(5)},
    }


def _predict(
    model: GraphModel,
    protocol: Protocol,
    images: list[Any],
    device: torch.device,
    cut: set[int] | None = None,
) -> list[str]:
    """Predictions for a list of images, run in groups of images of the same shape."""
    (input_name,) = protocol.inputs  # one model input in protocol/1 scoring
    tensors = _media(model.graph, input_name, images)
    out: list[str | None] = [None] * len(tensors)
    groups: dict[tuple[int, ...], list[int]] = {}
    for i, t in enumerate(tensors):
        groups.setdefault(tuple(t.shape), []).append(i)
    if model.graph.accepts_ragged(input_name):
        groups = {(): list(range(len(tensors)))}  # one batch, in order: a list of images
    for indices in groups.values():
        items = [tensors[i] for i in indices]
        ragged = not indices or len({tuple(t.shape) for t in items}) > 1
        batch = [t.to(device) for t in items] if ragged else torch.stack(items).to(device)
        oracle.select(model, indices, device)
        result = model(**{input_name: batch})
        if protocol.prediction not in result:
            raise EvaluationError(f"the model has no output {protocol.prediction!r}")
        texts = list(result[protocol.prediction])
        if len(texts) != len(indices) or not all(isinstance(x, str) for x in texts):
            raise EvaluationError(f"{protocol.prediction!r} is not one string per image")
        _note_cut(result, indices, cut)
        for i, text in zip(indices, texts, strict=True):
            out[i] = text
    return [x for x in out if x is not None]


def _predict_answers(
    model: GraphModel,
    protocol: Protocol,
    card: Any,
    rows: dict[str, list[Any]],
    device: Any,
    cut: set[int] | None = None,
) -> list[str]:
    """One answer per question of a VQA batch: each model input gets its media, the images as
    a list of tensors (sizes differ), the `text` media as a list of strings."""
    kinds = card.media
    inputs: dict[str, Any] = {}
    for name, media in protocol.inputs.items():
        if kinds.get(media) == "text":
            inputs[name] = [str(x) for x in rows[media]]
        elif kinds.get(media) == "image":
            inputs[name] = [to_tensor(img).to(device) for img in rows[media]]
        else:
            raise EvaluationError(
                f"VQA feeds image and text media; {media!r} is {kinds.get(media)!r}"
            )
    oracle.select(model, list(range(len(rows["sample_id"]))), device)
    result = model(**inputs)
    if protocol.prediction not in result:
        raise EvaluationError(f"the model has no output {protocol.prediction!r}")
    found = result[protocol.prediction]
    texts = [] if isinstance(found, str) else list(found)  # one string is not a batch
    if len(texts) != len(rows["sample_id"]) or not all(isinstance(x, str) for x in texts):
        raise EvaluationError(f"{protocol.prediction!r} is not one string per question")
    _note_cut(result, list(range(len(texts))), cut)
    return texts


def _numbers(values: Any, n: int, name: str) -> list[float | None]:
    """A model output as one number (or `None`) per sample."""
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().double().reshape(-1).tolist()  # mps has no float64
    out = list(values)
    if len(out) != n or not all(v is None or isinstance(v, int | float) for v in out):
        raise EvaluationError(f"{name!r} is not one number per image")
    # NaN and infinity are failures: counted, not scored, and never written as JSON numbers
    return [None if v is None or not math.isfinite(v) else float(v) for v in out]


def _model_batches(
    model: GraphModel,
    prefix: GraphModel | None,
    protocol: Protocol,
    images: list[Any],
    device: torch.device,
    sample_ids: list[str] | None,
    cache: PrefixCache | None,
) -> tuple[list[tuple[list[int], Any]], list[bool] | None]:
    """The images as inputs of the model, after the prefix, each with the places of its images,
    and the images where the prefix found its object. With a `cache`, the prefix runs only on
    the samples it does not hold."""
    (input_name,) = protocol.inputs
    first = prefix if prefix is not None and protocol.prefix is not None else model
    tensors = [t.to(device) for t in _media(first.graph, input_name, images)]
    if prefix is not None and protocol.prefix is not None:
        crops, found = _run_prefix(prefix, protocol, tensors, sample_ids, cache)
        crops = (
            crops.to(device) if isinstance(crops, torch.Tensor) else [t.to(device) for t in crops]
        )
        return [(list(range(len(tensors))), crops)], found
    if model.graph.accepts_ragged(input_name):
        return [(list(range(len(tensors))), tensors)], None
    # a dense model gets one stacked batch per image shape
    by_shape: dict[tuple[int, ...], list[int]] = {}
    for i, t in enumerate(tensors):
        by_shape.setdefault(tuple(t.shape), []).append(i)
    return [(idx, torch.stack([tensors[i] for i in idx])) for idx in by_shape.values()], None


def _predict_numbers(
    model: GraphModel,
    prefix: GraphModel | None,
    protocol: Protocol,
    images: list[Any],
    device: torch.device,
    sample_ids: list[str] | None = None,
    cache: PrefixCache | None = None,
    cut: set[int] | None = None,
) -> tuple[list[float | None], list[bool] | None, torch.Tensor | None]:
    """Numeric predictions for a list of images, after the prefix: the values, the samples
    where the prefix found its object, and the model input (for the complexity). With a
    `cache`, the prefix runs only on the samples it does not hold."""
    (input_name,) = protocol.inputs
    groups, found = _model_batches(model, prefix, protocol, images, device, sample_ids, cache)
    values: list[float | None] = [None] * len(images)
    sample = None
    for indices, batch in groups:
        oracle.select(model, indices, device)
        result = model(**{input_name: batch})
        if protocol.prediction not in result:
            raise EvaluationError(f"the model has no output {protocol.prediction!r}")
        for i, v in zip(
            indices,
            _numbers(result[protocol.prediction], len(indices), protocol.prediction),
            strict=True,
        ):
            values[i] = v
        _note_cut(result, indices, cut)
        if sample is None and isinstance(batch, torch.Tensor):
            sample = batch
    return values, found, sample


def _predict_scores(
    model: GraphModel,
    protocol: Protocol,
    images: list[Any],
    device: torch.device,
    prefix: GraphModel | None = None,
    sample_ids: list[str] | None = None,
    cache: PrefixCache | None = None,
    asked: dict[int, dict[str, Any]] | None = None,
    match: Match | None = None,
) -> tuple[list[list[float] | None], list[bool] | None, torch.Tensor | None]:
    """Multi-label or single-label predictions for a list of images, after the prefix: one score
    per class of the protocol (or `None` when one is not finite), the samples where the prefix
    found its object, and a model input (for the complexity)."""
    section = protocol.multilabel or protocol.multiclass
    assert section is not None
    (input_name,) = protocol.inputs
    k = len(section.classes) if match is None else match.size
    groups, found = _model_batches(model, prefix, protocol, images, device, sample_ids, cache)
    out: list[list[float] | None] = [None] * len(images)
    sample = None
    for indices, batch in groups:
        oracle.select(model, indices, device)
        result = model(**{input_name: batch})
        if protocol.prediction not in result:
            raise EvaluationError(f"the model has no output {protocol.prediction!r}")
        scores = result[protocol.prediction]
        if not isinstance(scores, torch.Tensor) or tuple(scores.shape) != (len(indices), k):
            shape = tuple(scores.shape) if isinstance(scores, torch.Tensor) else type(scores)
            raise EvaluationError(
                f"{protocol.prediction!r} is {shape}, not one score per class ({len(indices)}, {k})"
            )
        scores = scores.detach().cpu().double()
        if protocol.multiclass is not None:
            whole_softmax(scores.tolist())
        if match is not None:  # in the order of the protocol
            scores = scores[:, list(match.order)]
        for i, row in zip(indices, scores.tolist(), strict=True):
            out[i] = row if all(math.isfinite(v) for v in row) else None  # a failure, not scored
        _note_mass(result, indices, asked)
        if sample is None and isinstance(batch, torch.Tensor):
            sample = batch
    return out, found, sample


def _run_prefix(
    prefix: GraphModel,
    protocol: Protocol,
    tensors: list[torch.Tensor],
    sample_ids: list[str] | None,
    cache: PrefixCache | None,
) -> tuple[Any, list[bool] | None]:
    """The prefix output that feeds the model, and the found flags, read from the cache for
    the samples it holds and computed (then stored) for the others. With `not_found: image`, a
    sample that is not found has its full image; the cache keeps what the prefix gave."""
    assert protocol.prefix is not None
    (input_name,) = protocol.inputs
    crops, found = run_prefix(prefix, protocol.prefix, input_name, tensors, sample_ids, cache)
    full = getattr(protocol.prefix, "not_found", "drop") == "image"
    if full and found is not None and not all(found):
        crops = [
            crop if ok else full_image(image, crop)
            for crop, ok, image in zip(crops, found, tensors, strict=True)
        ]
        crops = torch.stack([c.cpu() for c in crops])
    if then := getattr(protocol.prefix, "then", None):
        crops = _changed(crops, [spec.make() for spec in then])
    return crops, found


def _changed(crops: Any, functions: list[Callable[..., Any]]) -> Any:
    """Each image after the functions of a protocol file, which get and give a PIL image."""
    from torchvision.transforms.functional import to_pil_image

    out = []
    for crop in crops:
        if crop.dtype != torch.uint8 or crop.ndim != 3 or crop.shape[0] != 3:
            raise EvaluationError("a function of a protocol takes the RGB image of a model")
        value = to_pil_image(crop.cpu())
        for function in functions:
            value = function(value)
        if value is None:
            raise EvaluationError("a function of a protocol gave no image")
        out.append(to_tensor(value))
    return torch.stack(out) if len({t.shape for t in out}) == 1 else out


def _predict_detections(
    model: GraphModel, protocol: Protocol, images: list[Any], device: torch.device
) -> list[list[list[float]]]:
    """Per image, the kept detections as rows `x, y, w, h, score` (the `valid` slots); none
    when one of them is not finite."""
    (input_name,) = protocol.inputs
    assert protocol.detection is not None
    tensors = [t.to(device) for t in _media(model.graph, input_name, images)]
    out: list[list[list[float]]] = [[] for _ in tensors]
    names = (protocol.prediction, protocol.detection.scores, protocol.detection.valid)
    for indices, batch in _by_shape(model, input_name, tensors):
        oracle.select(model, indices, device)
        result = model(**{input_name: batch})
        missing = [n for n in names if n not in result]
        if missing:
            raise EvaluationError(f"the model has no outputs {missing}")
        boxes, scores, valid = (result[n].detach().cpu() for n in names)
        if boxes.dim() != 3 or boxes.shape[-1] != 4 or boxes.shape[0] != len(indices):
            raise EvaluationError(f"{protocol.prediction!r} is not (B, N, 4) boxes")
        if scores.shape != boxes.shape[:2] or valid.shape != boxes.shape[:2]:
            raise EvaluationError("the scores and the valid mask are not (B, N)")
        rows = torch.cat([boxes.float(), scores.float()[..., None]], dim=-1)
        for b, i in enumerate(indices):
            kept = rows[b][valid[b].bool()]
            # a failure, not scored: its faces count as missed
            out[i] = kept.tolist() if bool(torch.isfinite(kept).all()) else []
    return out


def _by_shape(
    model: GraphModel, input_name: str, tensors: list[torch.Tensor]
) -> list[tuple[list[int], Any]]:
    """Batches of images of different sizes: one list when the model takes a list (ragged),
    else one stacked batch per size, with the indices of its images."""
    if model.graph.accepts_ragged(input_name):
        return [(list(range(len(tensors))), tensors)]
    by_shape: dict[tuple[int, ...], list[int]] = {}
    for i, t in enumerate(tensors):
        by_shape.setdefault(tuple(t.shape), []).append(i)
    return [(idx, torch.stack([tensors[i] for i in idx])) for idx in by_shape.values()]


def _read_mask(path: str) -> np.ndarray:
    """A label mask file as a boolean array: pixels above 127 are foreground. A mask with other
    values above 0 only (0 and 1, for example) would be read as empty, so it is refused."""
    from PIL import Image

    with Image.open(path) as image:
        values = np.asarray(image.convert("L"))
    if 0 < values.max() <= 127:
        found = ", ".join(str(v) for v in np.unique(values)[:5])
        raise EvaluationError(
            f"{path}: no pixel of the mask is above 127 (its values: {found}), so it would be "
            "read as empty: save the foreground as 255"
        )
    return values > 127


def _score_masks(
    model: GraphModel,
    protocol: Protocol,
    images: list[Any],
    labels: list[str],
    device: torch.device,
) -> list[dict[str, Any]]:
    """Per image, the pixel counts and HD95 of the predicted mask against its label mask. The
    model gives one mask per image at the size of the image, `(B, H, W)` or `(B, 1, H, W)`;
    values above 0.5 are foreground."""
    from tysirai.eval.metrics.segmentation import image_counts

    (input_name,) = protocol.inputs
    tensors = [t.to(device) for t in _media(model.graph, input_name, images)]
    out: list[dict[str, Any]] = [{} for _ in tensors]
    for indices, batch in _by_shape(model, input_name, tensors):
        oracle.select(model, indices, device)
        result = model(**{input_name: batch})
        if protocol.prediction not in result:
            raise EvaluationError(f"the model has no output {protocol.prediction!r}")
        masks = result[protocol.prediction]
        if len(masks) != len(indices):
            raise EvaluationError(
                f"{protocol.prediction!r} gives {len(masks)} masks for {len(indices)} images"
            )
        for b, i in enumerate(indices):
            mask = masks[b].detach().float().cpu()
            mask = mask[0] if mask.dim() == 3 and mask.shape[0] == 1 else mask
            if mask.dim() != 2 or tuple(mask.shape) != tuple(tensors[i].shape[-2:]):
                raise EvaluationError(
                    f"{protocol.prediction!r} gives a mask of {tuple(mask.shape)} for an image "
                    f"of {tuple(tensors[i].shape[-2:])}; give one mask at the size of the image"
                )
            label = _read_mask(labels[i])
            out[i] = image_counts(mask.numpy() > 0.5, label)
    return out


@dataclass(frozen=True)
class _Batch:
    """One batch of a dataset, as the record makers of `_RECORDS` read it."""

    model: GraphModel
    prefix: GraphModel | None
    protocol: Protocol
    device: torch.device
    rows: dict[str, list[Any]]
    media: list[Any]
    card: Any
    """The card of the dataset."""
    cache: PrefixCache | None
    cut: set[int] = field(default_factory=set)
    """The samples whose answer was cut by its token limit, filled by the predictions."""
    asked: dict[int, dict[str, Any]] = field(default_factory=dict)
    """Per sample, the mass and the first token of its answers, filled by the predictions."""
    match: Match | None = None
    """The classes of a model of another library."""


_Made = tuple[list[dict[str, Any]], torch.Tensor | None]
"""The prediction records of a batch, and a model input (for the complexity) or `None`."""


def _records_segmentation(b: _Batch) -> _Made:
    target = b.rows[b.protocol.target]
    found = _score_masks(b.model, b.protocol, b.media, target, b.device)
    return [{"sample_id": sid, **found[i]} for i, sid in enumerate(b.rows["sample_id"])], None


def _records_detection(b: _Batch) -> _Made:
    found = _predict_detections(b.model, b.protocol, b.media, b.device)
    records = []
    for i, sid in enumerate(b.rows["sample_id"]):
        record = {"sample_id": sid, "prediction": found[i]}
        record["label"] = b.rows[b.protocol.target][i]
        record["subsets"] = {s: b.rows[s][i] for s in b.protocol.subsets}
        records.append(record)
    return records, None


def _records_scores(b: _Batch) -> _Made:
    ids, protocol = list(b.rows["sample_id"]), b.protocol
    scores, found, batch = _predict_scores(
        b.model, protocol, b.media, b.device, b.prefix, ids, b.cache, b.asked, b.match
    )
    labels = b.rows[protocol.target]
    if protocol.is_multiclass:  # a class number as given: the scorer refuses fractions
        labels = protocol.class_numbers(labels)
    records = []
    for i, (sid, p, y) in enumerate(zip(ids, scores, labels, strict=True)):
        record = {"sample_id": sid, "prediction": p}
        record["label"] = y if protocol.is_multiclass else list(y)
        if found is not None:
            record["found"] = found[i]
            if protocol.prefix_found and not found[i]:
                record["prediction"] = None  # not a prediction for this sample
                b.asked.pop(i, None)
        records.append(record)
    return records, batch


def _records_vqa(b: _Batch) -> _Made:
    texts = _predict_answers(b.model, b.protocol, b.card, b.rows, b.device, b.cut)
    kind = None if b.protocol.vqa is None else b.protocol.vqa.kind
    records = []
    for i, sid in enumerate(b.rows["sample_id"]):
        record = {"sample_id": sid, "prediction": texts[i]}
        record["label"] = b.rows[b.protocol.target][i]
        if kind is not None:
            record["kind"] = b.rows[kind][i]
        records.append(record)
    return records, None


def _records_text(b: _Batch) -> _Made:
    texts = _predict(b.model, b.protocol, b.media, b.device, b.cut)
    labels = b.rows[b.protocol.target]
    return [
        {"sample_id": sid, "prediction": text, "label": label}
        for sid, text, label in zip(b.rows["sample_id"], texts, labels, strict=True)
    ], None


def _records_numbers(b: _Batch) -> _Made:
    protocol = b.protocol
    values, found, batch = _predict_numbers(
        b.model, b.prefix, protocol, b.media, b.device, list(b.rows["sample_id"]), b.cache, b.cut
    )
    records = []
    for i, sid in enumerate(b.rows["sample_id"]):
        record = {"sample_id": sid, "prediction": values[i]}
        record["label"] = b.rows[protocol.target][i]
        if protocol.target_std is not None:
            record["label_std"] = b.rows[protocol.target_std][i]
        if protocol.binary is not None and protocol.binary.by is not None:
            record["by"] = b.rows[protocol.binary.by][i]
        if protocol.by_layers:
            record["layers"] = {layer: b.rows[layer][i] for layer in protocol.by_layers}
        if found is not None:
            record["found"] = found[i]
        records.append(record)
    return records, batch


_RECORDS: dict[str, Callable[[_Batch], _Made]] = {
    "segmentation": _records_segmentation,
    "detection": _records_detection,
    "multilabel": _records_scores,
    "multiclass": _records_scores,
    "vqa": _records_vqa,
    "text": _records_text,
    "number": _records_numbers,
    "binary": _records_numbers,
}
"""Per family of metrics (`Protocol.family`): the prediction records of a batch, made from the
outputs of the model. A family of `_DATASET_RECORDS` is not here: its records are not made
batch by batch."""

_ANSWERS = frozenset({"vqa", "text", "number", "binary"})
"""The families whose records mark a cut answer (`"cut": true`)."""

_SCORED = frozenset({"multilabel", "multiclass"})
"""The families whose records hold the mass and the first token of a scored answer."""


def _check_masks(entry: Any, srcs: list[SplitSource], masks: list[Any], registry: Registry) -> None:
    """Each label mask of a run must be a file of the copy of its own split, with the SHA-256
    its card gives it, as the image files are; the run identity holds these hashes through the
    card. The rows are the splits one after the other, each of the size its card states."""
    start = 0
    for src in srcs:
        root = Path(src.copy.root).resolve()
        size = src.size
        rels = []
        for mask in masks[start : start + size]:
            path = Path(str(mask)).resolve()
            if not path.is_relative_to(root):
                raise EvaluationError(f"{entry.name}: the label mask {mask} is not in its copy")
            rels.append(path.relative_to(root).as_posix())
        start += size
        try:
            verify_files(src.copy, src.card, rels, registry)
        except ScanError as exc:
            raise EvaluationError(f"{entry.name}: {exc}") from exc


TRAINING_RECORD = "training.json"
"""The file that `tysirai train` writes into the model folder: the splits that trained the model
and those that chose it (`tysirai.train.recipe.training_data`)."""


def _training_record(model: GraphModel) -> dict[str, Any] | None:
    """The record written beside a model read from a folder, or that of a published model: `init`
    and `data`, the training splits by `dataset`, `split` and `ids` (the hash of an ids file,
    or None for the whole split). None when there is no record."""
    if (point := getattr(model, "checkpoint", None)) is not None:
        return dict(point["training"]) if point["training"] else None
    name = getattr(model, "loaded_from", None)
    if not name:
        return None
    if not name.startswith("file://"):
        if model.training_record is None:  # asked once per model
            model.training_record = _published_record(model) or {}
        return model.training_record or None
    path = Path(name.removeprefix("file://")) / TRAINING_RECORD
    if not path.is_file():
        return None
    from tysirai.hosts.exporters.huggingface import read_training_file

    # a copy of a repository has the record of its latest version
    of = (model.card.name, model.card.version) if model.card is not None else None
    return read_training_file(path, of)


def _published_record(model: GraphModel) -> dict[str, Any] | None:
    """The record that the host of a published model keeps beside its versions
    (`read_training_note`). None for a model that is not from a configured host."""
    from tysirai.hosts.base import HostError, unread_note
    from tysirai.hosts.exporters.huggingface import read_training_note
    from tysirai.hosts.names import parse_ref
    from tysirai.hosts.resolver import open_hosts

    source = model.provenance or {}
    if "host" not in source or model.outside is not None:
        return None
    ref = parse_ref(source["name"])
    if ref.kind == "hf":
        from tysirai.api import resolve_ref

        try:
            store: Any = resolve_ref(ref)[0]
        except (HostError, OSError) as exc:
            return unread_note(exc)
    else:
        store = next((s for s in open_hosts() if s.name == source["host"]), None)
    return read_training_note(store, ref.repo, str(ref.version))


@dataclass(frozen=True)
class _Part:
    """A model or one component of a stack, for the checks of the training data."""

    label: str
    """Before each message on it: `component det: `, empty for the model itself."""
    origin: Any
    """The model, or the `origin` of the component."""
    keys: Sequence[str] | None = None
    """Its nodes in the graph of a stack, without those of its own components; else None."""
    changed: bool = False
    """The record of a saved stack says that its weights were changed."""
    name: str = ""
    """`det`, or `det.inner` for a component inside a component."""
    covered: bool = False
    """The card of the stack that it is in names the training data of the whole."""
    recorded: bool = False
    """That stack has the record of a training, which also says how its weights changed."""


def _parts(model: GraphModel) -> Iterator[_Part]:
    """The model, then the components it was built from, also those inside a component."""

    def walk(part: _Part, start: str) -> Iterator[_Part]:
        inner = {
            n: f"{start}{n}{SEP}"
            for n, ref in (getattr(part.origin, "components", None) or {}).items()
            if not ref.startswith(ORACLE)
        }
        nodes = part.keys or ()
        own = [k for k in nodes if not k.startswith(tuple(inner.values()))]
        yield replace_fields(part, keys=own)
        card = getattr(part.origin, "card", None)
        covered = part.covered or (
            card is not None and isinstance(card.lineage.training_data, list)
        )
        recorded = part.recorded or _trained_on(part.origin) is not None
        for n, begin in inner.items():
            keys = [k for k in nodes if k.startswith(begin)]
            if not keys:  # no output needs it, so nothing of it is in the score
                continue
            record = part.origin.component_records.setdefault(n, ComponentRecord())
            if record.origin is None:
                given = part.origin.component_provenance.get(n)
                record.origin = _read_origin(given, source_of(model, keys) is not None)
            name = f"{part.name}.{n}" if part.name else n
            label = f"component {name}: "
            inside = _Part(label, record.origin, keys, record.changed, name, covered, recorded)
            yield from walk(inside, begin)

    if getattr(model, "components", None):
        yield from walk(_Part("", model, list(model.executor.keys)), "")
    else:
        yield _Part("", model)


def _read_origin(provenance: dict[str, Any] | None, outside: bool) -> SimpleNamespace:
    """The `origin` of a component of a saved stack. Its card, its training record and, when it is
    a stack too, the record of its own components are read from its host. `outside`: it is a
    model of another library, which has none of them."""
    from tysirai.api import fetch_build, read_card, resolve_ref
    from tysirai.hosts.base import FileReader, HostError, unread_note
    from tysirai.hosts.exporters.huggingface import read_training
    from tysirai.hosts.names import parse_ref
    from tysirai.models.cards import build_prefix, folder_card

    found = SimpleNamespace(**dict.fromkeys(ORIGIN))
    found.provenance, found.outside = provenance, {} if outside else None
    if provenance is None:
        found.loaded_from = "local"
        found.training_record = {
            "unread": "it was a local model when the stack was saved; its training data is not kept"
        }
        return found
    found.loaded_from = str(provenance.get("name"))
    if outside:
        return found
    try:
        ref = parse_ref(found.loaded_from)
        if ref.kind == "file":
            raise ValueError("a published component has no local address")
        store, resolved = resolve_ref(ref)
        folder = None if isinstance(store, FileReader) else fetch_build(store, resolved)

        def read(rel: str) -> bytes | None:
            if isinstance(store, FileReader):
                return store.read_file(resolved, rel) if rel in resolved.files else None
            path = cast(Path, folder) / rel
            return path.read_bytes() if path.is_file() else None

        found.card = (
            read_card(store, resolved) if isinstance(store, FileReader)
            else folder_card(cast(Path, folder))
        )  # fmt: skip

        if (record := read(TRAINING_RECORD)) is not None:  # as `tysirai.load` reads it
            of = (resolved.repo, resolved.version)
            found.training_record = read_training(record, of, own=True)
        if (meta := read(build_prefix(found.card) + META_NAME)) is not None:
            saved = json.loads(meta)
            inner = read_components(saved.get("components", {}) if isinstance(saved, dict) else 0)
            found.components, found.component_provenance, found.component_records = inner
    except (HostError, OSError, ValueError, IntegrityError) as exc:
        found.training_record = unread_note(exc)
    return found


def _trained_on(model: GraphModel) -> list[dict[str, Any]] | None:
    """The training splits of the record of `model`, or None without a record."""
    record = _training_record(model)
    return None if record is None or "unread" in record else list(record["data"])


def _trained_meaning(model: GraphModel, media: str) -> dict[str, Any] | None:
    """What the values of an array meant in the training of `model`, None without a record."""
    known = (_training_record(model) or {}).get("arrays")
    if not known:
        return None
    found: dict[str, Any] = known.get(media) or next(iter(known.values()))  # another name of it
    return found


def check_arrays(
    model: GraphModel, dataset: str, media: str, spec: ArraySpec, say: Callable[[str], None]
) -> None:
    """Refuse an array whose unit or missing value is not the one of the training of `model`, as
    its record says (#931). What one of the two does not say is told by `say`."""
    trained_on = _trained_meaning(model, media)
    if trained_on is None:
        say(
            f"{dataset}: the unit and the missing value of {media!r} are not compared with the "
            "training: the model has no record of them"
        )
        return
    wrong, unknown = compare_meanings(trained_on, array_meaning(spec))
    if wrong:
        trained = ", ".join(dict.fromkeys(d["dataset"] for d in _trained_on(model) or []))
        raise EvaluationError(
            f"{dataset}: {media!r} is not what the model was trained on ({trained}): "
            f"{'; '.join(wrong)}"
        )
    if unknown:
        say(f"{dataset}: warning: {media!r} may differ from the training: {'; '.join(unknown)}")


def _check_arrays(
    model: GraphModel,
    protocol: Protocol,
    sources: list[tuple[Any, list[SplitSource]]],
    say: Callable[[str], None],
) -> None:
    """`check_arrays` for each array that the protocol gives to the model, and the sensor of its
    lidar nodes against the card, also for a model without a record (#1006)."""
    from tysirai.nodes.lidar import check_sensors

    # a node that no output needs does not run
    run = {n: node for n, node in model.document.nodes.items() if n in model.executor.order}
    document = model.document.model_copy(update={"nodes": run})
    for entry, srcs in sources:
        scans = []
        for media in protocol.inputs.values():
            if (spec := srcs[0].card.samples.arrays.get(media)) is not None:
                check_arrays(model, entry.dataset, media, spec, say)
                if spec.sensor is not None or {"x", "y", "z"} <= set(spec.fields or {}):
                    scans.append((media, spec))
        if len(scans) == 1:  # with several lidars, it is not known which node reads which one
            media, spec = scans[0]
            try:
                check_sensors(document, spec, f"{media!r} of {entry.dataset}")
            except ValueError as exc:
                raise EvaluationError(str(exc)) from exc


def _same_data(item: dict[str, Any], tested: Any, names: Names) -> bool:
    """The training split `item` is of the tested card, under any of its names (#891), in a
    version with the same samples when it names one."""
    ref = f"{tested.name}@{tested.version}"
    return (names.same_version if "@" in item["dataset"] else names.same)(item["dataset"], ref)


def _check_training_data(
    model: GraphModel, entry: Any, srcs: list[SplitSource], ids: list[str], names: Names
) -> None:
    """Refuse a run whose scored samples `ids` are in the training data of the model, or of a
    component of it."""
    for part in _parts(model):
        try:
            _check_part(part.origin, entry, srcs, ids, names)
        except EvaluationError as exc:
            if not part.label:
                raise
            raise EvaluationError(f"{part.label}{exc}") from exc


def _check_part(
    model: GraphModel, entry: Any, srcs: list[SplitSource], ids: list[str], names: Names
) -> None:
    """Refuse a run whose scored samples `ids` are in the training data of the model, as its
    card names it by benchmark and part. Sample ids are unique within
    a card, so an official part is the set of the ids of its split."""
    from tysirai.catalog.benchmarks import BenchmarkError, find_benchmark, split_of

    tested = f"{srcs[0].card.name}@{srcs[0].card.version}"
    card = getattr(model, "card", None)
    for local in _trained_on(model) or []:
        # a whole split of the tested card: every scored sample of that split was trained on
        base, chosen = split_name(local["split"])
        whole = local["ids"] is None and any(
            s.split == base and not (chosen is not None and chosen.apart(s.selection)) for s in srcs
        )
        # with a list of files, the samples of a selection are compared below
        listed = srcs[0].found is not None and (chosen or srcs[0].selection)
        if whole and not listed and _same_data(local, srcs[0].card, names):
            raise EvaluationError(
                f"{entry.name}: split {local['split']} is the training data of the model "
                "(the splits recorded by its training)"
            )
        apart = chosen is not None and all(chosen.apart(s.selection) for s in srcs)
        if local["ids"] is None and not apart and _same_data(local, srcs[0].card, names):
            _refuse_leak(
                entry.name, ids, srcs[0].ids_of(local["dataset"], local["split"]) or set(),
                f"split {local['split']} of {local['dataset']}, recorded by its training",
            )  # fmt: skip
    used = [] if card is None else card.lineage.training_data
    for item in used if isinstance(used, list) else []:
        if item.benchmark is None or item.part is None:
            continue
        if not names.same(item.dataset, tested):
            continue  # another dataset: its benchmark is not needed
        try:
            benchmark = find_benchmark(item.benchmark, item.dataset)
        except BenchmarkError as exc:
            raise EvaluationError(
                f"{entry.name}: the model was trained on {item.benchmark}, part {item.part}, "
                f"which this catalog does not have; run `tysirai catalog refresh` ({exc})"
            ) from exc
        if not names.same_version(tested, benchmark.dataset):
            continue
        split, listed_ids = split_of(benchmark, item.part, item.fold or 0)
        card_, variant = srcs[0].card, srcs[0].copy.variant
        if split is None:
            trained = set(listed_ids or ())
        elif srcs[0].found is not None:
            trained = srcs[0].ids_of(benchmark.dataset, split) or set()
        elif split in card_.variants[variant].splits:
            trained = set(split_ids(card_, srcs[0].copy, split))
        else:  # the variant read has no file of that split, so no scored sample is in it
            continue
        _refuse_leak(entry.name, ids, trained, f"{item.benchmark}, part {item.part}")


def _refuse_leak(name: str, ids: list[str], trained: set[str], what: str) -> None:
    if leaked := [i for i in ids if i in trained or whole_id(i) in trained]:  # an item of one
        raise EvaluationError(
            f"{name}: {len(leaked)} test samples are in the training data of the "
            f"model ({what}), for example {leaked[0]}"
        )


def _compared(srcs: list[SplitSource]) -> Compared:
    """The overlap reports beside the card of the test dataset (#819)."""
    card = srcs[0].card
    try:
        reports = read_reports(getattr(card, "overlap_reports", []))
    except ValueError as exc:
        raise EvaluationError(str(exc)) from exc
    splits = [s.split for s in srcs] if reports else []
    return Compared(f"{card.name}@{card.version}", splits, reports)


def _overlap(
    protocol: Protocol,
    entry: Any,
    records: Any,
    compared: Compared,
    say: Callable[[str], None],
    cluster: Any = None,
) -> dict[str, Any]:
    """`overlap` of the leak check: the scored samples that a reviewed report finds in the
    training data, and the score without them. The score of the run does not change. `cluster` is
    the one of the dataset card."""
    if not compared.used:
        return {}
    scored = {i for r in records for i in r.get("samples", [r.get("sample_id")])}
    found = scored & compared.samples
    made: dict[str, Any] = {"reports": compared.used, "samples": len(found), "of": len(scored)}
    if found:
        kept = Without(records, found)
        made["without"] = None
        line = "no other sample is left to score"
        if len(kept):
            scores, line = score_records(protocol, entry, kept, cluster=cluster)
            made["without"] = scores.as_dict()
        say(
            f"{entry.name}: {len(found)} of {len(scored)} test samples are in the training data; "
            f"without them: {line}"
        )
    return {"overlap": made}


def _leak_check(
    model: GraphModel, srcs: list[SplitSource], names: Names, compared: Compared | None = None
) -> dict[str, Any]:
    """Whether `_check_training_data` could compare the test samples with every training dataset
    of the card (#472): `checked`, or `unknown` with the reasons, or `selected` when a scored split
    chose the epoch or a value of the recipe (#758). The cases do not depend on the samples read,
    so they are found once per dataset. `compared` gives what the overlap reports know of another
    dataset, and keeps the samples they found.

    The components of a stack are checked too. What is not known of them is no reason when the
    card of the stack names its training data."""
    compared = compared or _compared(srcs)
    chosen, reasons = [], []
    parts = list(_parts(model))
    changed = model.changed_components() if len(parts) > 1 else set()
    for part in parts:
        selected, unknown = _part_reasons(model, part, srcs, names, compared)
        if not part.recorded and (part.changed or part.name in changed):
            unknown.append("its weights were changed in the stack; that training is not recorded")
        chosen += [f"{part.label}{reason}" for reason in selected]
        if not part.covered:
            reasons += [f"{part.label}{reason}" for reason in unknown]
    if chosen:
        return {"status": "selected", "reasons": chosen + reasons}
    return {"status": "unknown", "reasons": reasons} if reasons else {"status": "checked"}


def _part_reasons(
    stack: GraphModel, part: _Part, srcs: list[SplitSource], names: Names, compared: Compared
) -> tuple[list[str], list[str]]:
    """Why the score of `part` is no test score, and what of its training data is not known."""
    from tysirai.catalog.benchmarks import BenchmarkError, find_benchmark, split_of

    model = part.origin
    card = getattr(model, "card", None)
    used = None if card is None else card.lineage.training_data
    tested = srcs[0].card
    ref = f"{tested.name}@{tested.version}"

    def other(dataset: str) -> str:
        source = " with a source in common" if names.related(dataset, ref) else ""
        return f"trained on {dataset}, another dataset{source}"

    def shares(split: dict[str, Any]) -> bool | None:
        """Whether a split of the tested card has samples that are scored; None: not known."""
        base, chosen = split_name(split["split"])
        if chosen is not None and all(chosen.apart(src.selection) for src in srcs):
            return False
        if srcs[0].found is None:  # ids are unique in a card, so another split shares no sample
            return any(src.split == base for src in srcs)
        known = srcs[0].ids_of(split["dataset"], split["split"])
        rule = tested.samples.id
        if known is None:
            return None
        ids = ((src, rule.format(path=src.sample_of(rel))) for src in srcs for rel in src.files)
        return any(i in known and src.has(i) for src, i in ids)

    reasons = []
    local, record = _trained_on(model), _training_record(model) or {}
    chosen = [
        f"the model was selected on split {s['split']}, which is scored here"
        for s in record.get("selected_on", [])
        if _same_data(s, tested, names) and shares(s)
    ]
    if "unread" in record:
        reasons.append(record["unread"])
    listed = used if isinstance(used, list) else []  # the card names the data of the start too
    if local is not None and not listed and record.get("init", "scratch") != "scratch":
        reasons.append("the training started from other weights, whose data is not recorded")
    for split in local or []:
        if not names.same(split["dataset"], ref) and any(
            names.same(item.dataset, split["dataset"]) for item in listed
        ):
            continue  # the reason is given below, for the entry of the card
        if "@" not in split["dataset"]:  # the version that was read is not in the record
            same = names.same(split["dataset"], ref)
            what = f"trained on {split['dataset']}" if same else other(split["dataset"])
            reasons.append(f"{what}, without a version")
        elif not names.same(split["dataset"], ref):
            known = "its samples are not compared"
            if split["ids"] is None:  # the ids of a part of a split are not in the record
                known = compared.reason(split["dataset"], split["split"])
            reasons.append(f"{other(split['dataset'])}: {known}")
        elif not _same_data(split, tested, names):
            reasons.append(f"trained on {split['dataset']}; the test is on {ref}")
        elif (common := shares(split)) is None:
            reasons.append(f"{ref} does not know split {split['split']} of {split['dataset']}")
        elif split["ids"] is not None and common:
            reasons.append(
                f"trained on a part of split {split['split']} chosen by an ids file: its "
                "samples are not compared"
            )
    if (
        local is None
        and not isinstance(used, list)
        and (source := source_of(stack, part.keys)) is not None
    ):
        name = _public_name(model) or source.get("repository") or "the model"
        reasons.append(f"{name} is a model of another library; its training data is not recorded")
    elif card is None and local is None:
        # a stack says nothing of itself when all its weights are in its components
        own = not getattr(model, "components", None) or any(
            node.state_dict() or getattr(node, "fetches", False)  # from a repository, by itself
            for node in map(stack.executor.node, part.keys or ())
        )
        if own and "unread" not in record:
            reasons.append("the model has no card")
    elif card is not None and not isinstance(used, list):
        reasons.append("the card says its training data is undisclosed")
    for item in used if isinstance(used, list) else []:
        if not names.same(item.dataset, ref):
            known = _known_of_part(item, compared, names)
            reasons.append(f"{other(item.dataset)}: {known}")
        elif item.benchmark is None or item.part is None:
            reasons.append(f"trained on {item.dataset} without a benchmark part")
        else:
            try:
                benchmark = find_benchmark(item.benchmark, item.dataset)
                split_, _ = split_of(benchmark, item.part, item.fold or 0)
            except BenchmarkError:  # _check_training_data refuses the run
                continue
            # shortcut: no comparison across versions by sample ids; add it when a card needs it
            if "@" in item.dataset and not names.same_version(item.dataset, benchmark.dataset):
                reasons.append(
                    f"trained on {item.dataset}; {item.benchmark} is on {benchmark.dataset}"
                )
            elif not names.same_version(ref, benchmark.dataset):
                reasons.append(f"part {item.part} of {item.benchmark} is on {benchmark.dataset}")
            else:
                splits = tested.variants[srcs[0].copy.variant].splits
                if split_ is not None and srcs[0].found is not None:
                    if srcs[0].ids_of(benchmark.dataset, split_) is None:
                        reasons.append(f"{ref} does not know split {split_} of {item.benchmark}")
                elif split_ is not None and split_ not in splits:
                    reasons.append(
                        f"variant {srcs[0].copy.variant} has no file of split {split_} "
                        f"(part {item.part} of {item.benchmark})"
                    )
    return chosen, reasons


def _known_of_part(item: Any, compared: Compared, names: Names) -> str:
    """What the overlap reports know of a benchmark part of another dataset."""
    from tysirai.catalog.benchmarks import BenchmarkError, find_benchmark, split_of
    from tysirai.catalog.protocols import sample_ids
    from tysirai.catalog.tiers import CatalogError, find_card

    unknown = "its samples are not compared"
    if not compared.reports or item.benchmark is None or item.part is None:
        return unknown
    try:
        benchmark = find_benchmark(item.benchmark, item.dataset)
        split, listed = split_of(benchmark, item.part, item.fold or 0)
        ids = None if listed is None else set(listed)
        if split is not None and "#" in split:  # a fold: a report names a whole split
            ids, split = sample_ids(find_card(benchmark.dataset), split), None
            if ids is None:
                return unknown
    except (BenchmarkError, CatalogError):  # those of another dataset may be missing here
        return unknown
    if "@" in item.dataset and not names.same_version(item.dataset, benchmark.dataset):
        return unknown
    return compared.reason(benchmark.dataset, split, ids)


def _read_trials(protocol: Protocol, entry: Any) -> list[dict[str, str]]:
    """The trials of a dataset, after checking the SHA-256 of the file against the protocol."""
    import csv
    import io

    path = protocol.trials_path(entry)
    if not path.is_file():
        raise EvaluationError(f"{entry.name}: the trials file {path} is missing")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != entry.trials.sha256:
        raise EvaluationError(
            f"{entry.name}: {path.name} does not have the SHA-256 of the protocol"
        )
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    if not rows or not {"left", "right", "label"} <= set(rows[0]):
        raise EvaluationError(f"{entry.name}: {path.name} has no rows `left,right,label`")
    bad = next((i for i, row in enumerate(rows) if row["label"] not in ("0", "1")), None)
    if bad is not None:
        raise EvaluationError(
            f"{entry.name}: {path.name}, trial {bad}: label {rows[bad]['label']!r} is not 0 or 1"
        )
    return rows


def _embedded(value: Any, media: str) -> Any:
    """A clip only as bytes in the split (checked by its SHA-256): never a path, which could
    name a file outside the copy or change without changing the run id."""
    if isinstance(value, dict) and (value.get("bytes") or "array" in value):
        return value
    if isinstance(value, bytes | bytearray):
        return value
    raise EvaluationError(f"the clip column {media!r} has no audio bytes in the split")


def _role_head(model: GraphModel) -> Any:
    """The node that scores the trials of a model with the outputs `left` and `right` (the
    representation of a clip as the left and as the right clip of a trial), else `None`."""
    outputs = model.document.outputs
    if not {"left", "right"} <= set(outputs):
        return None
    head = model.executor.node(outputs["left"].partition(":")[0])
    if not callable(getattr(head, "score", None)):
        raise EvaluationError("the node that gives `left` has no `score(left, right)` method")
    return head


def _embed_clips(
    model: GraphModel,
    protocol: Protocol,
    clips: list[tuple[int, str]],
    data: Any,
    device: torch.device,
    batch_size: int,
    outputs: tuple[str, ...] | None = None,
    place: Place = SOMEWHERE,
) -> tuple[dict[tuple[int, str], Any], torch.Tensor | None]:
    """The embedding of each clip `(row, media)`, `None` when it is not finite, and the first
    clip as a model input (for the complexity). With `outputs`, the tuple of those outputs
    for each clip instead. Clips of different lengths are passed as a list when the model
    takes one, else one at a time."""
    from tysirai.data.audio import decode_audio

    (input_name,) = protocol.inputs
    names = outputs or (protocol.prediction,)
    ragged = model.graph.accepts_ragged(input_name)
    out: dict[tuple[int, str], Any] = {}
    first = None

    def wave(row: int, media: str) -> torch.Tensor:
        value = _embedded(data[row][media], media)
        try:
            return decode_audio(value)
        except Exception as exc:
            broken(exc, data.select_columns(["sample_id"])[row]["sample_id"], row, place)

    step = batch_size if ragged else 1
    for start in range(0, len(clips), step):
        part = clips[start : start + step]
        waves = [wave(row, media).to(device) for row, media in part]
        if first is None:
            first = waves[0][None]
        batch: Any = waves if ragged else waves[0][None]
        result = model(**{input_name: batch})
        values = []
        for name in names:
            if name not in result:
                raise EvaluationError(f"the model has no output {name!r}")
            if len(result[name]) != len(part):
                raise EvaluationError(f"{name!r} is not one embedding per clip")
            values.append([e.detach().float().reshape(-1).cpu() for e in result[name]])
        for key, *es in zip(part, *values, strict=True):
            finite = all(bool(torch.isfinite(e).all()) for e in es)
            out[key] = None if not finite else (tuple(es) if outputs else es[0])
    return out, first


def _score_trials(
    model: GraphModel,
    protocol: Protocol,
    entry: Any,
    data: Any,
    limit: int | None,
    device: torch.device,
    batch_size: int,
    check: Callable[[list[str]], None],
    kept: list[dict[str, Any]],
    srcs: Sequence[Any] = (),
    **_: Any,
) -> tuple[list[dict[str, Any]], torch.Tensor | None]:
    """The records of the trials of one dataset (see the module docstring); `check` takes the
    sample ids of the clips before any is decoded. `kept`, the records of an earlier attempt,
    is returned as it is when it holds every trial."""
    assert protocol.verification is not None
    spec = protocol.verification
    trials = _read_trials(protocol, entry)[:limit]
    if kept and len(kept) == len(trials):
        return kept, None
    keys = list(data[spec.key])
    rows = {k: i for i, k in enumerate(keys)}
    if len(rows) != len(keys):
        raise EvaluationError(f"{entry.name}: the layer {spec.key!r} repeats a value")

    def clip(name: str) -> tuple[int, str]:
        key, _, role = name.rpartition("/")
        if key not in rows or role not in spec.clips:
            raise EvaluationError(f"{entry.name}: the trial clip {name!r} is not in the dataset")
        return rows[key], spec.clips[role]

    names = sorted({t[side] for t in trials for side in ("left", "right")})
    wanted = {name: clip(name) for name in names}
    ids = data["sample_id"]  # the whole column, read once
    check([ids[row] for row, _ in sorted(set(wanted.values()))])
    head = _role_head(model)
    with torch.inference_mode():
        embedded, first = _embed_clips(
            model, protocol, sorted(set(wanted.values())), data, device, batch_size,
            ("left", "right") if head is not None else None,
            Place.any_of(Place.of(s.card, s.split) for s in srcs),
        )  # fmt: skip
        values: dict[int, float | None] = {}
        scored = [
            t for t in trials
            if embedded[wanted[t["left"]]] is not None and embedded[wanted[t["right"]]] is not None
        ]  # fmt: skip
        if head is not None and scored:  # the head scores the trials row by row
            a = torch.stack([embedded[wanted[t["left"]]][0] for t in scored]).to(device)
            b = torch.stack([embedded[wanted[t["right"]]][1] for t in scored]).to(device)
            found = head.score(a, b).float().cpu().tolist()
            values = {
                id(t): v if math.isfinite(v) else None for t, v in zip(scored, found, strict=True)
            }
    groups = data[protocol.target]
    records = []
    for t in trials:
        a, b = embedded[wanted[t["left"]]], embedded[wanted[t["right"]]]
        score = (
            None
            if a is None or b is None
            else values[id(t)]
            if head is not None
            else float(torch.nn.functional.cosine_similarity(a, b, dim=0))
        )
        left, right = wanted[t["left"]][0], wanted[t["right"]][0]
        records.append({
            "left": t["left"], "right": t["right"], "label": int(t["label"]),
            "prediction": score, "group": groups[left], "samples": [ids[left], ids[right]],
        })  # fmt: skip
    return records, first


_DatasetMaker = Callable[..., _Made]
"""Model, protocol, dataset entry, data, limit, device, batch size, check, kept records; by name,
the sources `srcs` and what a generation protocol adds (`score_generated`)."""
_DATASET_RECORDS: dict[str, _DatasetMaker] = {
    "verification": _score_trials, "generation": score_generated
}  # fmt: skip
"""Per family of metrics whose records are made from a whole dataset, not batch by batch (a
trial pairs two samples of the dataset, a generated set is compared with all of them): the
records of one dataset. Such a run is not split in shards."""


def _scored_ids(records: list[dict[str, Any]]) -> list[str]:
    """The sample ids of the records of a run: each trial names two samples."""
    return [i for r in records for i in r.get("samples", [r.get("sample_id")])]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    # at \n only: splitlines() also cuts at U+2028 inside a text (#808)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


@overload
def evaluate(
    model: GraphModel | str,
    protocol: Protocol | str,
    *,
    device: str | None = ...,
    batch_size: int = ...,
    limit: int | None = ...,
    store: RunStore | None = ...,
    registry: Registry | None = ...,
    catalogs: list[Path] | None = ...,
    trust_code: bool = ...,
    progress: Callable[[str], None] | None = ...,
    datasets: Sequence[str] | None = ...,
    overrides: Mapping[str, Any] | None = ...,
    shard: None = ...,
    samples: str | Path | None = ...,
    corruptions: str | None = ...,
    classes: Given | None = ...,
) -> Run: ...


@overload
def evaluate(
    model: GraphModel | str,
    protocol: Protocol | str,
    *,
    device: str | None = ...,
    batch_size: int = ...,
    limit: int | None = ...,
    store: RunStore | None = ...,
    registry: Registry | None = ...,
    catalogs: list[Path] | None = ...,
    trust_code: bool = ...,
    progress: Callable[[str], None] | None = ...,
    datasets: Sequence[str] | None = ...,
    overrides: Mapping[str, Any] | None = ...,
    shard: tuple[int, int] | None,
    samples: str | Path | None = ...,
    corruptions: str | None = ...,
    classes: Given | None = ...,
) -> Run | None: ...


def evaluate(
    model: GraphModel | str,
    protocol: Protocol | str,
    *,
    device: str | None = None,
    batch_size: int = 64,
    limit: int | None = None,
    store: RunStore | None = None,
    registry: Registry | None = None,
    catalogs: list[Path] | None = None,
    trust_code: bool = False,
    progress: Callable[[str], None] | None = None,
    datasets: Sequence[str] | None = None,
    overrides: Mapping[str, Any] | None = None,
    shard: tuple[int, int] | None = None,
    samples: str | Path | None = None,
    corruptions: str | None = None,
    classes: Given | None = None,
) -> Run | None:
    """Evaluate a model (a name or a `GraphModel`) on a protocol; return the run.

    `limit` evaluates only the first `limit` samples of each dataset (it is part of the run
    identity). `device` defaults to `cuda` when available, else `cpu`. `datasets` evaluates
    only these datasets of the protocol (`Protocol.subset`; recorded in the run identity).
    `overrides` changes node arguments of a model given by name, as
    `{"processing.keep_ratio": True}`; the changed graph is part of the run identity.
    `shard=(I, N)` makes shard I of N (1 <= I <= N) of the run; it returns `None` until the
    last shard completes the run (see the module docstring). The shard is not part of the run
    identity. `samples` is the folder of the samples of a generation protocol, kept after the
    run: those of `tysirai sample` with the settings of the protocol are scored, and the missing
    ones are drawn. `corruptions` also scores the model on changed images, with a set such as
    `corruptions/basic@v1` (`tysirai.eval.corruptions`); it is part of the run identity.

    The classes of a model of another library are matched with those of the protocol by name.
    `classes` gives those that differ, from the class of the protocol to the name or the number of
    that of the model (`{"cat": "Felis catus", "dog": 1}`), or is `same-order` for a model without
    names (`tysirai.eval.classes`).
    """
    with trusting_code(trust_code):  # the functions of a protocol file
        return _evaluate(
            model,
            protocol,
            device=device,
            batch_size=batch_size,
            limit=limit,
            store=store,
            registry=registry,
            catalogs=catalogs,
            trust_code=trust_code,
            progress=progress,
            datasets=datasets,
            overrides=overrides,
            shard=shard,
            samples=samples,
            corruptions=corruptions,
            classes=classes,
        )


def _evaluate(
    model: GraphModel | str,
    protocol: Protocol | str,
    *,
    device: str | None = None,
    batch_size: int = 64,
    limit: int | None = None,
    store: RunStore | None = None,
    registry: Registry | None = None,
    catalogs: list[Path] | None = None,
    trust_code: bool = False,
    progress: Callable[[str], None] | None = None,
    datasets: Sequence[str] | None = None,
    overrides: Mapping[str, Any] | None = None,
    shard: tuple[int, int] | None = None,
    samples: str | Path | None = None,
    corruptions: str | None = None,
    classes: Given | None = None,
) -> Run | None:
    say = progress or (lambda message: None)
    if isinstance(protocol, str):
        protocol = load_protocol(protocol, catalogs)
    elif not isinstance(protocol, Protocol):  # `Dataset.protocol`
        protocol = protocol.protocol
    if datasets is not None:
        protocol = protocol.subset(datasets)
    if corruptions is not None:
        protocol = protocol.corrupted(corruptions)
    refuse_problems(protocol, catalogs)  # before a model or a sample is read (#471)
    if isinstance(model, str):
        model = load_model(model, trust_code=trust_code, overrides=overrides)
    elif overrides:
        raise ValueError("overrides apply to a model given by name; build the changed graph")
    _check_oracles(model)  # before a stored run is reused
    match = match_model(model, protocol, classes, say)
    section = _model_section(model, match, classes)
    if len(protocol.inputs) != 1 and not protocol.is_vqa:
        raise EvaluationError("the evaluation feeds exactly one model input (two for VQA)")
    if batch_size < 1 or (limit is not None and limit < 1):
        raise ValueError("batch_size and limit must be positive")
    if shard is not None:
        index, count = shard
        if not 1 <= index <= count:
            raise ValueError(f"shard {index}/{count}: expected 1 <= I <= N")
        if protocol.generation is not None:
            raise EvaluationError(
                "a generation protocol is not sharded: draw the samples with "
                "`tysirai sample --shard`, then evaluate with --samples"
            )
        if protocol.is_verification or oracle.oracles(model):
            # shortcut: trials and oracle stacks run in one piece; shard them when one is slow
            raise EvaluationError("a verification protocol or an oracle stack is not sharded")
    if samples is not None and protocol.generation is None:
        raise ValueError("samples: only for a protocol with a `generation` section")
    if model.export is not None:
        if device not in (None, "cpu"):
            raise EvaluationError(f"an exported file runs on the CPU, not on {device}")
        device = "cpu"
    device = device or default_device()
    as_device(device)  # registers torch_npu before the model is moved to an npu string
    registry = registry if registry is not None else Registry()
    store = store if store is not None else RunStore()
    sources = resolve_sources(protocol, registry, catalogs)
    _check_arrays(model, protocol, sources, say)  # also before a stored run is given again
    for entry, srcs in sources:
        if left_out := sum(src.left_out for src in srcs):
            what = ", ".join(sorted(protocol.media))
            say(f"{entry.name}: {left_out} samples have no {what} and are left out")
    names = known_names()  # read once, so that every check of this run knows the same names
    for _, srcs in sources:
        card = srcs[0].card
        names = names.with_versions(card.name, card.version, card.same_samples)
    identity, before = run_identity(model, protocol, sources, limit, trust_code, match)
    model_id = identity["model"]
    rid = run_id(identity)
    # read now, near the import of the code, and not after the long part (#734)
    graphs = [model.graph, *([before.model.graph] if before is not None else [])]
    outside = plugins(
        graphs,
        [(protocol.family, name) for name in protocol.metrics],
        corruptions=[protocol.corruptions.set] if protocol.corruptions else [],
    )
    existing = store.get(rid)
    if existing is not None:
        for entry, srcs in sources:  # the samples the stored run scored
            scored = _scored_ids(existing.predictions(entry.name))
            _check_training_data(model, entry, srcs, scored, names)
        store.add_model(existing, section)
        say(f"run {rid} exists; reused")
        _reused(rid, existing, say, device, batch_size, outside)
        return existing
    if protocol.family not in _DATASET_RECORDS:  # those check the samples of their trials
        for entry, srcs in sources:  # before any file: a refused shard would block the run id
            ids = _read_all(srcs, registry)["sample_id"][:limit]
            _check_training_data(model, entry, srcs, list(ids), names)
    if shard is not None:
        index, count = shard
        with store.lock(rid):  # the count is chosen once, before any shard predicts
            done = store.get(rid) is not None
            if not done:
                _claim_count(store.partial(rid) / "shards", count)
        if not done:
            with store.lock(f"{rid}.shard-{index}-of-{count}"):  # shards run side by side
                _make_run(
                    rid, identity, model, protocol, sources, registry, store, device,
                    batch_size, limit, model_id, say, before, outside, names, match, section, shard,
                )  # fmt: skip
        with store.lock(rid):
            existing = store.get(rid)
            if existing is not None:  # completed by another shard, or made in one piece
                store.add_model(existing, section)
                _reused(rid, existing, say, device, batch_size, outside)
                return existing
            if not _combine_shards(store.partial(rid), protocol, sources, limit, count):
                say(f"shard {index}/{count} done; the run is complete when all {count} are")
                return None
            say(f"all {count} shards are in; completing run {rid}")
            return _make_run(
                rid, identity, model, protocol, sources, registry, store, device, batch_size,
                limit, model_id, say, before, outside, names, match, section,
            )  # fmt: skip
    with store.lock(rid):  # one writer per run id; a second one waits, then reuses the run
        existing = store.get(rid)
        if existing is not None:
            for entry, srcs in sources:
                scored = _scored_ids(existing.predictions(entry.name))
                _check_training_data(model, entry, srcs, scored, names)
            store.add_model(existing, section)
            say(f"run {rid} was made meanwhile; reused")
            _reused(rid, existing, say, device, batch_size, outside)
            return existing
        shards = store.partial(rid) / "shards"
        if shards.is_dir():  # their files would end in the run; the shards complete it
            raise EvaluationError(
                f"run {rid} has shards in progress; finish them with --shard I/N, or remove "
                f"{shards}"
            )
        if not oracle.oracles(model):
            return _make_run(
                rid, identity, model, protocol, sources, registry, store, device, batch_size,
                limit, model_id, say, before, outside, names, match, section,
                samples=None if samples is None else Path(samples),
            )  # fmt: skip
        if not _ORACLE_RUN.acquire(blocking=False):  # the oracles of a model hold one batch
            raise EvaluationError("another oracle evaluation runs in this process; wait for it")
        try:
            return _make_run(
                rid, identity, model, protocol, sources, registry, store, device, batch_size,
                limit, model_id, say, before, outside, names, match, section,
            )  # fmt: skip
        finally:
            oracle.feed(model, None)  # no ground truth is left in the model, even on a failure
            _ORACLE_RUN.release()


def refuse_problems(protocol: Protocol, catalogs: list[Path] | None = None) -> None:
    """Raise `EvaluationError` if the protocol does not match the cards of its datasets."""
    if problems := protocol.check_datasets(catalogs):
        raise EvaluationError(
            f"protocol {protocol.name} does not match its datasets: " + "; ".join(problems)
        )


def resolve_sources(
    protocol: Protocol, registry: Registry, catalogs: list[Path] | None
) -> list[tuple[Any, list[SplitSource]]]:
    """The local copy of each split of the protocol, by dataset entry."""
    sources: list[tuple[Any, list[SplitSource]]] = []
    for entry in protocol.datasets:
        srcs = [
            resolve_split(
                entry.dataset,
                split,
                registry=registry,
                catalogs=catalogs,
                needs=protocol.media | protocol.layers,
                missing=entry.missing or "error",
                fields=entry.fields,
            )
            for split in entry.splits
        ]
        variants = sorted({src.copy.variant for src in srcs})
        if len(variants) > 1:  # the run records one variant per dataset (boards select by it)
            raise EvaluationError(
                f"{entry.name}: its splits come from different variants of the card: {variants}"
            )
        sources.append((entry, srcs))
    return sources


def _changes(protocol: Protocol) -> list[Corruption]:
    """The changes of the test images that the protocol scores, in the order of the passes."""
    given = protocol.corruptions
    if given is None:
        return []
    return [
        Corruption(given.set, name, k) for name in corruption_set(given.set) for k in given.levels
    ]


def _passes(protocol: Protocol, sources: list[_Source]) -> list[_Pass]:
    """The passes over the test data: each dataset as it is, then with each change. The first
    field names the predictions file: `IIIT5K`, `IIIT5K@noise-3` (no dataset name has an `@`)."""
    return [
        (entry.name if change is None else f"{entry.name}@{change}", entry, srcs, change)
        for entry, srcs in sources
        for change in (None, *_changes(protocol))
    ]


def run_identity(
    model: GraphModel,
    protocol: Protocol,
    sources: list[tuple[Any, list[SplitSource]]],
    limit: int | None,
    trust_code: bool,
    match: Match | None = None,
) -> tuple[dict[str, Any], PrefixGraph | None]:
    """What the id of the run is the hash of, and the prefix of the protocol, if any."""
    from tysirai import __version__

    before = None
    if protocol.prefix is not None:
        before = load_prefix(protocol.prefix, protocol.prefix_path(), trust_code)
    identity: dict[str, Any] = {
        "model": model_identity(model),
        "protocol": {
            "ref": protocol.ref,
            "sha256": canonical_hash(protocol.identity()),
            **({"prefix": before.sha256} if before is not None else {}),
        },
        "data": [
            {
                "name": entry.name,
                "dataset": f"{srcs[0].card.name}@{srcs[0].card.version}",
                "card_sha256": canonical_hash(srcs[0].card.model_dump(mode="json")),
                "variant": srcs[0].copy.variant,  # results on a derived copy carry its name
                "split": entry.split,
                "files": [  # in reading order
                    [rel, sha] for src in srcs for rel, sha in src.files.items()
                ],
                **removal(srcs),
            }
            for entry, srcs in sources
        ],
        "limit": limit,
        "tysirai": __version__,
    }
    if match is not None:  # the scores of the model are read in this order
        identity["classes"] = canonical_hash(list(match.order))
    if protocol.generation is not None:
        if model.generation is None:
            from tysirai.sampling import not_generative

            raise EvaluationError(not_generative(model))
        identity["generation"] = canonical_hash(model.generation)  # not in the graph or weights
    return identity, before


_ORACLE_RUN = threading.Lock()


def _model_section(
    model: GraphModel, match: Match | None = None, classes: Given | None = None
) -> dict[str, Any]:
    """The `model` section of a run record: the name, provenance and overrides of the model, and
    the source and the classes of a model of another library."""
    # the engine of an export is in the settings: another version of it is not another model
    exported = {k: v for k, v in (model.export or {}).items() if k != "engine"}
    return {
        "name": _public_name(model),
        "provenance": model.provenance,
        **({"overrides": model.overrides} if model.overrides else {}),
        **({"export": exported} if exported else {}),
        **({"checkpoint": {k: v for k, v in model.checkpoint.items() if k != "training"}}
           if model.checkpoint else {}),
        **({"source": source} if (source := source_of(model)) else {}),
        **({"classes": match.record(classes)} if match else {}),
    }  # fmt: skip


def _check_oracles(model: GraphModel) -> None:
    """Every oracle node replaces a component that a slot of this call chose: a graph, or a
    component inside it, cannot ask for the ground truth itself."""
    chosen = model.oracle_nodes
    found = {n for n in model.executor.keys if isinstance(model.executor.node(n), oracle.Oracle)}
    if found - chosen:
        raise EvaluationError(
            f"the oracle nodes {sorted(found - chosen)} were not chosen by a slot of this call: "
            "fill a slot with oracle:<output>=<field> (tysirai.build or compose) to run one"
        )


def _reused(
    rid: str,
    existing: Run,
    say: Callable[[str], None],
    device: str,
    batch_size: int,
    outside: list[Any],
) -> None:
    """Say what differs between a reused run and this call: its code (#469), the sources of its
    plugins (#734) and its settings (#475), which are not in the identity."""
    _warn_code(rid, existing, say)
    warn_plugins(rid, existing, say, outside)
    asked = {"device": device, "batch_size": batch_size}
    made = [s.get("settings") or {} for s in existing.record.get("shards") or []]
    for stored in made or [existing.record.get("settings") or {}]:  # each shard, if in shards
        if any(stored.get(k) != v for k, v in asked.items()):
            say(
                f"note: run {rid} was made with device {stored.get('device')} and batch size "
                f"{stored.get('batch_size')}; this call asked for {device} and {batch_size}"
            )
            return
        now = autocast(device)
        if stored.get("autocast", now) != now:  # older runs do not record it
            say(
                f"note: run {rid} was made with autocast {stored['autocast']}; this call runs "
                f"with autocast {now}"
            )
            return


def _warn_code(rid: str, existing: Run, say: Callable[[str], None]) -> None:
    """The identity has no code, so a changed node gives the stored scores (#469): say so when
    the stored run or the code now is from a changed checkout, or from another commit."""
    now = code()
    for before in run_codes(existing.record):  # each shard may have run other code (#475)
        other = now.get("commit") and before.get("commit") != now.get("commit")
        if now.get("dirty") or before.get("dirty") or other:
            made = f"commit {before.get('commit')}{' with changes' if before.get('dirty') else ''}"
            said = f"{now.get('commit')}{' with changes' if now.get('dirty') else ''}"
            say(
                f"warning: run {rid} was made by {made}; the code now is {said}; remove the run "
                "from the store to evaluate the new code"
            )
            return


def warn_plugins(rid: str, existing: Run, say: Callable[[str], None], outside: list[Any]) -> None:
    """Say which nodes, metrics or corruptions of packages changed since the stored run."""
    if names := changed(existing.record, outside):
        say(
            f"warning: run {rid} was made with other sources of the package of "
            f"{', '.join(names)}; remove the run from the store to evaluate the new code"
        )


def _make_run(*args: Any, **kwargs: Any) -> Run | None:
    """`_evaluate_into` with the port check of the executor on (#760): a tensor of the wrong
    rank or dtype stops the run with the node and the port named."""
    model: GraphModel = args[2]
    before = model.executor.check_ports
    model.executor.check_ports = True
    try:
        return _evaluate_into(*args, **kwargs)
    finally:
        model.executor.check_ports = before


def _evaluate_into(
    rid: str,
    identity: dict[str, Any],
    model: GraphModel,
    protocol: Protocol,
    sources: list[tuple[Any, list[SplitSource]]],
    registry: Registry,
    store: RunStore,
    device: str,
    batch_size: int,
    limit: int | None,
    model_id: dict[str, str],
    say: Callable[[str], None],
    prefix_graph: PrefixGraph | None,
    outside: list[Any],
    names: Names,
    match: Match | None,
    section: dict[str, Any],
    shard: tuple[int, int] | None = None,
    samples: Path | None = None,
) -> Run | None:
    """Evaluate into the work folder of the run, then complete it (called under the lock). A
    shard writes the predictions of its samples only, and returns `None`."""
    started = datetime.now(UTC).isoformat(timespec="seconds")
    # the catalog that gave the protocol; else the one in use (before the long part), if any
    catalog, revision = protocol.catalog, protocol.catalog_revision
    if catalog is None:
        try:
            catalog = catalog_in_use()
            revision = catalog_revision(catalog)
        except (CatalogUnavailableError, OSError):  # provenance only: the run reads no core catalog
            catalog = None
    place = taxonomy_record(model.graph)  # an unknown term fails before the long part
    # the metric cards behind the numbers; read before any prediction, so that two installed
    # cards for one name stop the run here and not after the scoring
    metric_cards = {
        name: f"{(card := card_for(protocol.family, name)).name}@{card.version}"
        for name in protocol.metrics
    }
    used = {"plugins": outside} if outside else {}  # not hashed, as the code
    settings = {"device": device, "batch_size": batch_size, **precision(model, device)}
    if model.export:
        settings["engine"] = model.export["engine"]
    work = store.partial(rid)
    made_by = {"code": code(), **used}
    if shard is not None:  # each shard may run elsewhere: its own settings go in the run (#475)
        own = work / "shards" / f"{shard[0]}-of-{shard[1]}"
        own.mkdir(parents=True, exist_ok=True)
        # shortcut: a shard resumed with other settings records those of its first attempt (the
        # ones of its saved predictions); record each attempt if mixed shards become common
        file = own / "settings.json"
        before = json.loads(file.read_text(encoding="utf-8")) if file.is_file() else None
        if not _keep_saved(own, before, made_by, say):
            write_json(
                file,
                {
                    "shard": shard[0], "settings": settings,
                    "environment": environment(device), **made_by,
                },
            )  # fmt: skip
    else:  # a whole run may resume on another device: each attempt goes in the record (#475)
        file = work / "attempts.jsonl"
        if (work / "shards.json").is_file():  # combined shards: the record names their code
            shards = json.loads((work / "shards.json").read_text(encoding="utf-8"))
            if any(code_key(s) != code_key(made_by) for s in shards):
                say(f"warning: run {rid} has shards made by other code than this call")
        else:
            lines = file.read_text(encoding="utf-8").splitlines() if file.is_file() else []
            before = json.loads(lines[-1]) if lines else None
            if before is not None and code_key(before) != code_key(made_by):  # as the predictions
                shutil.rmtree(work / "samples", ignore_errors=True)
            if not _keep_saved(work / "predictions", before, made_by, say):
                file.unlink(missing_ok=True)  # nothing of the earlier attempts is in the run
        attempt = {"started": started, "settings": settings,
                   "environment": environment(device), **made_by}  # fmt: skip
        with file.open("a", encoding="utf-8") as out:
            out.write(json.dumps(attempt) + "\n")
    model = model.to(device).eval()
    torch_device = torch.device(device)
    prefix = None if prefix_graph is None else prefix_graph.model.to(device).eval()
    if prefix is not None:
        prefix.executor.check_ports = True
    input_name, media_name = next(iter(protocol.inputs.items()))  # VQA: `_predict_answers`
    scores: dict[str, Any] = {}
    marks_cut = CUT in model.graph.document.outputs and protocol.family in _ANSWERS
    cut: dict[str, int] = {}  # per dataset, the answers cut by their token limit
    marks_mass = MASS in model.graph.document.outputs and protocol.family in _SCORED
    answer_mass: dict[str, Any] = {}  # per dataset, what the counted answers hold
    sample_input: dict[str, Any] | None = None
    caches: dict[str, str] = {}
    if protocol.groups_by:  # refused before any entry is scored
        for entry, srcs in sources:
            problem = groups_problem(
                protocol, {*srcs[0].card.layers, *entry.fields}, _read_all(srcs, registry)
            )
            if problem is not None:
                raise EvaluationError(f"{entry.name}: {problem}")
    if oracle.oracles(model):  # refused before any entry is scored
        if protocol.family in _DATASET_RECORDS:
            raise EvaluationError(f"oracles are not supported in {protocol.family} protocols")
        for entry, srcs in sources:
            missing = sorted(oracle.fields(model) - set(_read_all(srcs, registry).column_names))
            if missing:
                raise EvaluationError(f"{entry.name}: the oracles read {missing}, which it has not")
    arrays = {  # what the values of the test data mean, and those of the training (#931)
        entry.name: {
            media: {"test": array_meaning(about), "model": _trained_meaning(model, media)}
            for media in protocol.inputs.values()
            if (about := srcs[0].card.samples.arrays.get(media)) is not None
        }
        for entry, srcs in sources
    }
    arrays = {name: found for name, found in arrays.items() if found}
    leak_checks = {}
    extra: dict[str, Any] = {"say": say}
    made_with: dict[str, Any] = {}  # of a generation protocol: the samples and the encoder
    drawn_in = samples or work / "samples"
    if (spec := protocol.generation) is not None:
        for entry, srcs in sources:  # refused before the samples are drawn
            ids = [str(i) for i in _read_all(srcs, registry)["sample_id"][:limit]]
            _check_training_data(model, entry, srcs, ids, names)
        extra["encoder"] = encoder_of(spec)
        extra["drawn"] = draw_sets(
            model, spec, drawn_in, limit=limit, batch_size=batch_size, device=device, say=say
        )
        made_with["samples"] = json.loads((drawn_in / "sample.json").read_text(encoding="utf-8"))
        made_with["samples"].pop("model")  # the public name is in `model`; this may be a path
        if extra["encoder"] is not None and spec.features is not None:
            made_with["features"] = {
                **spec.features.model_dump(), **model_identity(extra["encoder"])
            }  # fmt: skip
    if protocol.corruptions is not None:  # what a function of the protocol gives may be no image
        for _, srcs in sources:
            array = srcs[0].card.samples.arrays.get(media_name)
            where = Place.any_of(Place.of(s.card, s.split) for s in srcs)
            data, one_change = _read_all(srcs, registry), _changes(protocol)[0]
            read_batch(data, 0, 1, 1, media_name, array, where, one_change)
    changed: list[tuple[str, Corruption, Any]] = []  # the scores of the changed images
    for name, entry, srcs, change in _passes(protocol, sources):
        if change is None:
            compared = _compared(srcs)
            leak_checks[entry.name] = _leak_check(model, srcs, names, compared)
        if change is None and (status := leak_checks[entry.name]["status"]) != "checked":
            reasons = "; ".join(leak_checks[entry.name]["reasons"])
            what = (
                "not a test score"
                if status == "selected"
                else "test samples not compared with the training data"
            )
            say(f"{entry.name}: {what}: {reasons}")
        target = work / "predictions" / f"{name}.jsonl"
        data = _read_all(srcs, registry)
        array = srcs[0].card.samples.arrays.get(media_name)
        where = Place.any_of(Place.of(s.card, s.split) for s in srcs)
        if protocol.family in _DATASET_RECORDS:
            kept = _read_jsonl(target) if target.is_file() else []
            records, first = _DATASET_RECORDS[protocol.family](
                model, protocol, entry, data, limit, torch_device, batch_size,
                functools.partial(_check_training_data, model, entry, srcs, names=names), kept,
                srcs=srcs, **extra,
            )  # fmt: skip
            if records is kept:
                say(f"{entry.name}: {len(records)} records kept from an earlier attempt")
            else:
                if sample_input is None and first is not None:
                    sample_input = {input_name: first}
                _write_jsonl(target, records)
            _check_training_data(model, entry, srcs, _scored_ids(records), names)
            cluster = srcs[0].card.cluster
            scores[entry.name], line = score_records(protocol, entry, records, cluster=cluster)
            say(f"{entry.name}: {line}")
            leak_checks[entry.name] |= _overlap(protocol, entry, records, compared, say, cluster)
            continue
        n = len(data) if limit is None else min(limit, len(data))
        if protocol.family == "number" and None in (labels := data[protocol.target][:n]):
            raise EvaluationError(
                f"{entry.name}: {labels.count(None)} samples have no {protocol.target!r}. To leave "
                f"them out, write data: {{where: {{{protocol.target}: [LOWEST, HIGHEST]}}}} in the "
                "protocol"
            )
        cache = None
        ids = data["sample_id"][:n]
        by = None if protocol.binary is None else protocol.binary.by
        if by is not None and (by not in srcs[0].card.layers or by not in data.column_names):
            raise EvaluationError(f"{entry.name}: the dataset has no layer {by!r} (binary.by)")
        if protocol.is_multiclass:  # before the first batch: every label is a class
            try:
                protocol.class_numbers(list(data[protocol.target][:n]))
            except ValueError as exc:
                raise EvaluationError(f"{entry.name}: {exc}") from None
        if protocol.is_segmentation and change is None:
            _check_masks(entry, srcs, list(data[protocol.target][:n]), registry)
        if change is not None:
            pass  # the prefix cache holds the outputs for the images as they are
        elif prefix_graph is not None and protocol.prefix is not None and len(set(ids)) < len(ids):
            say(f"{entry.name}: sample ids repeat across its splits; the prefix cache is not used")
        elif prefix_graph is not None and protocol.prefix is not None:
            cache = prefix_cache(prefix_graph, protocol.prefix, media_name, srcs, torch_device.type)
            caches[entry.name] = cache.key
            if len(cache):
                say(f"{entry.name}: prefix cache {cache.key[:12]} holds {len(cache)} samples")
        if shard is not None:  # its samples only: a view of the data, in protocol order
            index, count = shard
            target = work / "shards" / f"{index}-of-{count}" / f"{name}.jsonl"
            target.parent.mkdir(parents=True, exist_ok=True)
            data = data.select(range(index - 1, n, count))
            n = len(data)
        if target.is_file() and count_records(target) == n:
            say(f"{name}: {n} predictions kept from an earlier attempt")
            # stopped after the dataset file was written: the part file is not part of the run
            target.with_name(f"{target.name}.part").unlink(missing_ok=True)
        else:
            # every batch is appended to `part`, so an interrupted attempt resumes from it
            # only the batch being made is in memory: the records are scored from the file
            part = target.with_name(f"{target.name}.part")
            done = _resume_part(part, data["sample_id"][:n], name, say)
            progress = Progress(name, n, done, say)
            starts = range(done, n, batch_size)
            read = functools.partial(
                read_batch, data, n=n, batch_size=batch_size, media_name=media_name,
                array=array, place=where, change=change,
            )  # fmt: skip
            # the next batch is read and decoded in a thread while the model runs on this one
            with ThreadPoolExecutor(max_workers=1) as reader:
                ahead = reader.submit(read, starts[0]) if starts else None
                for start in starts:
                    assert ahead is not None
                    rows, media = ahead.result()
                    nxt = start + batch_size
                    ahead = reader.submit(read, nxt) if nxt < n else None
                    oracle.feed(model, rows)  # the fields the oracles give, if any
                    with torch.inference_mode():
                        b = _Batch(
                            model,
                            prefix,
                            protocol,
                            torch_device,
                            rows,
                            media,
                            srcs[0].card,
                            cache,
                            match=match,
                        )
                        made, batch = _RECORDS[protocol.family](b)
                    for i in b.cut:
                        made[i]["cut"] = True
                    for i, seen in b.asked.items():
                        made[i] |= seen
                    for i, record in enumerate(made if protocol.groups_by else []):
                        named = {layer: rows[layer][i] for layer in protocol.group_layers}
                        record["layers"] = record.get("layers", {}) | named
                    _append_part(part, made)  # saved at once, also when the next batch fails
                    done += len(made)
                    progress.update(done)
                    if sample_input is None and start == 0 and batch is not None and len(batch):
                        sample_input = {input_name: batch[:1].clone()}
            # the part file holds every record now: it becomes the file of the dataset
            if part.is_file():
                replace(part, target)
            else:
                _write_jsonl(target, [])
            progress.update(done, final=True)
        if shard is not None:
            say(f"{name}: {n} predictions of shard {shard[0]}/{shard[1]}")
            continue
        if change is not None:
            made_scores, line = score_records(protocol, entry, RecordFile(target), interval=False)
            changed.append((entry.name, change, made_scores))
            say(f"{name}: {line}")
            continue
        if sample_input is None and n and not protocol.is_vqa:  # kept from an earlier attempt
            _, (value,) = read_batch(data, 0, 1, 1, media_name, array, where)
            first = to_tensor(value).to(torch_device)
            if prefix is None or protocol.prefix is None:
                sample_input = {input_name: first.unsqueeze(0)}
            else:  # the model input of a prefixed protocol is the prefix output, never the media
                with torch.inference_mode():
                    crops, _ = _run_prefix(prefix, protocol, [first], None, None)
                if isinstance(crops, torch.Tensor) and len(crops):
                    sample_input = {input_name: crops[:1].to(torch_device).clone()}
        cluster = srcs[0].card.cluster
        scores[entry.name], line = score_records(
            protocol, entry, RecordFile(target), cluster=cluster
        )
        say(f"{entry.name}: {line}")
        if protocol.prefix is not None and protocol.prefix.not_found == "image":
            full = sum(not r["found"] for r in RecordFile(target))
            say(f"{entry.name}: {full} samples scored on the full image, nothing was found in them")
        leak_checks[entry.name] |= _overlap(
            protocol, entry, RecordFile(target), compared, say, cluster
        )
        if marks_cut:  # from the records: also those of an earlier attempt or of the shards
            cut[entry.name] = sum(r.get("cut", False) for r in RecordFile(target))
            if cut[entry.name]:
                say(f"{entry.name}: {cut[entry.name]} of {n} answers were cut by their token limit")
        if marks_mass:  # from the records, as the cut answers
            held = answer_mass[entry.name] = _answer_mass(RecordFile(target))
            if held["median"] is not None and held["median"] < 0.5:
                say(
                    f"{entry.name}: warning: the counted answers hold a median of "
                    f"{held['median']:.2g} of the probability of the first token; the most "
                    f"likely first tokens are {held['first']}"
                )
    if shard is not None:
        return None
    if made_with and samples is None:
        extra.clear()  # Windows keeps a mapped file: the parts are let go before their folder
        shutil.rmtree(drawn_in)
    metrics = {
        "protocol": protocol.ref,
        "datasets": {name: s.as_dict() for name, s in scores.items()},
        "averages": protocol.averages(scores, pooled_scores(protocol, work / "predictions")),
        **({"cut": cut} if marks_cut else {}),  # only counted: the scores do not change
        **({"answer_mass": answer_mass} if marks_mass else {}),  # the same
        **({"corruptions": summary(protocol, scores, changed)} if protocol.corruptions else {}),
    }
    write_json(work / "metrics.json", metrics)
    # an oracle stack has the cost of the stack without the component, and the counts read the
    # PyTorch network, which an export does not run: not measured
    measured = (
        None
        if oracle.oracles(model) or model.export
        else _complexity(store, model_id, model, sample_input, protocol.ref)
    )
    shards_file = work / "shards.json"  # the settings of the shards that made the run
    shards = json.loads(shards_file.read_text(encoding="utf-8")) if shards_file.is_file() else None
    shards_file.unlink(missing_ok=True)  # in the record, not a file of the run
    attempts = _attempts(work, rid, say)
    record = {
        "run": RUN_SCHEMA,
        "identity": identity,
        "model": section,
        "taxonomy": place.model_dump(mode="json", exclude_none=True),
        "protocol": protocol.ref,
        **({"corruptions": protocol.corruptions.set} if protocol.corruptions else {}),
        "catalog": catalog,  # not hashed: the card hashes of the identity fix the data
        "catalog_revision": revision,
        "settings": settings,
        "metric_cards": metric_cards,  # not hashed: the ids of the published runs stay
        **({"shards": shards} if shards else {}),  # the call above only completed the run
        **({"attempts": attempts} if len(attempts) > 1 else {}),  # a resumed whole run
        # the terms of the data follow the results (#477); not hashed
        "terms": {
            entry.name: {
                "dataset": f"{srcs[0].card.name}@{srcs[0].card.version}",
                **srcs[0].card.governance.model_dump(mode="json", exclude={"personal_data"}),
            }
            for entry, srcs in sources
        },
        **({"prefix_cache": caches} if caches else {}),  # not hashed: it gives the same outputs
        "environment": environment(device),
        "code": code(),  # not hashed: the ids of the published runs stay (#469)
        **used,
        **made_with,
        **({"arrays": arrays} if arrays else {}),
        "leak_check": leak_checks,  # the board shows unknown rather than no overlap (#472)
        "complexity": measured,
        # the fields given as ground truth: such a run never ranks on a leaderboard
        **({"oracles": sorted(oracle.fields(model))} if oracle.oracles(model) else {}),
        "started": started,
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    return store.complete(rid, record)


def _combine_shards(
    work: Path, protocol: Protocol, sources: list[_Source], limit: int | None, count: int
) -> bool:
    """Put the predictions of the `count` shards of the run back in protocol order, into the
    predictions of the work folder, then remove the shards; `False` while one is missing. Shards
    of another count in the same folder are refused."""
    root = work / "shards"
    sizes = {}
    for name, _, srcs, _ in _passes(protocol, sources):
        size = sum(src.size for src in srcs)  # checked when read
        sizes[name] = size if limit is None else min(limit, size)
    full = [work / "predictions" / f"{name}.jsonl" for name in sizes]
    if all(f.is_file() for f in full) and all(
        count_records(f) == n for f, n in zip(full, sizes.values(), strict=True)
    ):
        shutil.rmtree(root, ignore_errors=True)  # combined by an earlier attempt
        return True
    if not root.is_dir():
        return False
    combined: dict[str, list[Path]] = {}
    for name, n in sizes.items():
        files = []
        for index in range(1, min(count, n) + 1):  # a shard past the n-th has no sample here
            file = root / f"{index}-of-{count}" / f"{name}.jsonl"
            if (count_records(file) if file.is_file() else 0) != len(range(index - 1, n, count)):
                return False
            files.append(file)
        combined[name] = files
    made = sorted(root.glob("*-of-*/settings.json"), key=lambda f: int(f.parent.name.split("-")[0]))
    # first: the shortcut above, after an interrupted combine, finds it written
    write_json(work / "shards.json", [json.loads(f.read_text(encoding="utf-8")) for f in made])
    for name, files in combined.items():
        _interleave(files, sizes[name], work / "predictions" / f"{name}.jsonl")
    shutil.rmtree(root)  # the run holds the files of a run made in one piece, no more
    return True


def _interleave(files: list[Path], n: int, target: Path) -> None:
    """Write the `n` records of the shard `files` in protocol order (sample `p` is in shard
    `p % len(files)`) line by line, then move the file in place (#621)."""
    tmp = target.with_suffix(".tmp")
    with ExitStack() as stack, tmp.open("w", encoding="utf-8", newline="\n") as out:
        lines = [
            (line for line in stack.enter_context(f.open(encoding="utf-8")) if line.strip())
            for f in files
        ]
        for p in range(n):
            out.write(next(lines[p % len(files)]).rstrip("\n") + "\n")
    replace(tmp, target)


def _claim_count(root: Path, count: int) -> None:
    """Record the shard count of a run, or refuse another one (called under the run lock)."""
    file = root / "count"
    if file.is_file():
        given = int(file.read_text(encoding="utf-8"))
        if given != count:
            raise EvaluationError(
                f"the run has shards of another count ({given}): run them with --shard I/{given}, "
                f"or remove {root}"
            )
        return
    root.mkdir(parents=True, exist_ok=True)
    file.write_text(str(count), encoding="utf-8")


def _append_part(part: Path, records: list[dict[str, Any]]) -> None:
    """Append the records of a batch to `part`."""
    if records:
        with part.open("a", encoding="utf-8", newline="\n") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))


def _keep_saved(
    folder: Path,
    before: dict[str, Any] | None,
    now: dict[str, Any],
    say: Callable[[str], None],
) -> bool:
    """Whether `folder` holds predictions to resume from. Those of an attempt (`before`) made by
    other code, or by code that was not recorded, are removed: a run has one code (#838)."""
    saved = list(folder.glob("*.jsonl*"))
    if saved and (before is None or code_key(before) != code_key(now)):
        say("the code changed since the interrupted attempt: its predictions are made again")
        for file in saved:
            file.unlink()
        return False
    return bool(saved)


def _attempts(work: Path, rid: str, say: Callable[[str], None]) -> list[dict[str, Any]]:
    """The attempts of a whole run, read from (and removed from) its work folder; a warning when
    they used different settings, since a batch-dependent model then gives mixed predictions."""
    file = work / "attempts.jsonl"
    if not file.is_file():
        return []
    attempts = [json.loads(line) for line in file.read_text(encoding="utf-8").split("\n") if line]
    file.unlink()
    used = {json.dumps(a["settings"], sort_keys=True) for a in attempts}
    if len(used) > 1:
        say(f"warning: run {rid} was made in {len(attempts)} attempts with different settings: "
            + "; ".join(sorted(used)))  # fmt: skip
    return attempts


def _resume_part(part: Path, ids: Sequence[Any], name: str, say: Callable[[str], None]) -> int:
    """The number of records of an interrupted attempt, if they are the first samples of the set
    in order; else 0 (the file is then removed). Only lines that end with a newline are complete:
    a line cut by the interruption (maybe inside a UTF-8 character) is cut off. The file is read
    line by line: no list of its records is kept (#621)."""
    if not part.is_file():
        return 0
    count, end, same = 0, 0, True
    with part.open("rb") as f:
        for raw in f:
            if not raw.endswith(b"\n"):
                break  # the line cut by the interruption
            try:
                record = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                same = False  # not written by `_append_part`
                break
            if count >= len(ids) or record.get("sample_id") != ids[count]:
                same = False
                break
            count, end = count + 1, end + len(raw)
    if not same:
        say(f"{name}: the saved predictions are of other samples; starting again")
        part.unlink()
        return 0
    if end < part.stat().st_size:
        with part.open("r+b") as f:
            f.truncate(end)
    if count:
        say(f"{name}: {count} predictions kept from an interrupted attempt")
    return count


def _write_jsonl(target: Path, records: list[dict[str, Any]]) -> None:
    """Write the records, then move the file in place: an interrupted write leaves no file."""
    tmp = target.with_suffix(".tmp")
    tmp.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
        newline="\n",
    )
    replace(tmp, target)


def _read_all(srcs: list[SplitSource], registry: Registry) -> Any:
    """The splits of one entry, read one after the other as one set. Each split must have the
    size its card states."""
    parts = [read_split(src, registry) for src in srcs]
    for src, part in zip(srcs, parts, strict=True):
        size = src.size
        if len(part) != size:
            raise EvaluationError(
                f"{src.card.name} split {src.split!r} has {len(part)} samples; "
                f"its card states {size}"
            )
    if len(parts) == 1:
        return parts[0]
    import datasets

    return datasets.concatenate_datasets(parts)


def _complexity(
    store: RunStore,
    identity: dict[str, str],
    model: GraphModel,
    inputs: dict[str, Any] | None,
    protocol: str,
) -> dict[str, Any] | None:
    """Complexity of a model, measured once and kept in the store (`.complexity/<hash>.json`).

    It is kept per model and input shape (FLOPs depend on the shape): the first measurement for
    a shape is reused by later runs of the model with that shape; its protocol is recorded.
    """
    if inputs is None:
        return None
    shape = list(next(iter(inputs.values())).shape)
    # FLOPs depend on the shape, and a value of an older way to count is measured again
    key = canonical_hash({"model": identity, "input_shape": shape, "method": METHOD})
    path = store.root / ".complexity" / f"{key[:16]}.json"
    if path.is_file():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached.get("flops"):  # a 0 kept by an earlier version is measured again
            return cached
    path.parent.mkdir(parents=True, exist_ok=True)
    value = complexity(model, inputs)
    value["input_shape"] = shape
    value["measured_with"] = protocol
    if value.get("flops"):  # a count of 0 is a failed count (old torch), not kept for later runs
        write_json(path, value)
    return value
