"""Prediction explorer: the samples of a run with their labels, predictions and per-sample
metric values, in a FiftyOne dataset opened in the FiftyOne app (`tysirai runs show`).

`samples` joins the prediction records of a run with the media of the user's local copy of
each dataset (found by `tysirai data scan`) and scores each sample again as the protocol does.
`build` makes the FiftyOne dataset of them. Nothing is downloaded or uploaded: an image stored
inside a parquet file is written once under `<home>/explore/media/`, on the machine of the data;
an image stored as a file is used where it is.

Built on: fiftyone (extra `ui`).
"""

from __future__ import annotations

import io
import itertools
import math
import os
import re
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tysirai.eval.protocol import Protocol, load_protocol
from tysirai.hosts.config import home
from tysirai.runs.renamed import protocol_hashes
from tysirai.runs.store import Run

GROUP_METRICS = frozenset({"class_accuracy", "one_off"})


class ExploreError(RuntimeError):
    """A run that the explorer cannot show."""


@dataclass
class Sample:
    """One sample of a run, in plain values; `build` maps them to FiftyOne labels."""

    dataset: str
    sample_id: str
    filepath: str
    label: Any
    prediction: Any
    values: dict[str, Any] = field(default_factory=dict)
    """Per-sample metric values and other fields, for example `correct`, `abs_error`, `kind`."""
    size: tuple[int, int] | None = None
    """Width and height of the image, for the boxes of a detection run."""


def kind(protocol: Protocol) -> str:
    """How the labels and predictions of the protocol are shown."""
    if protocol.verification is not None:
        raise ExploreError(f"{protocol.name}: verification runs (pairs) are not shown yet")
    for name in ("detection", "multilabel", "multiclass", "binary", "vqa"):
        if getattr(protocol, name) is not None:
            return name
    if protocol.classes and set(protocol.metrics) <= GROUP_METRICS:
        return "groups"  # an age as the label, a class number as the prediction
    if protocol.family in ("number", "text"):  # the family comes from the metric cards
        return protocol.family
    raise ExploreError(f"{protocol.name}: {protocol.task} runs are not shown yet")


def samples(
    run: Run,
    *,
    registry: Any = None,
    catalogs: list[Path] | None = None,
    media: Path | None = None,
    protocol: Protocol | None = None,
) -> tuple[Protocol, list[Sample]]:
    """The protocol of the run (loaded from its ref when not given) and its samples, in the
    order of the prediction files."""
    import datasets

    from tysirai.data.loaders import allowing_withdrawn, read_split, resolve_split

    identity = run.record["identity"]
    protocol = protocol if protocol is not None else load_protocol(identity["protocol"]["ref"])
    if identity["protocol"]["sha256"] not in protocol_hashes(protocol):
        warnings.warn(
            f"run {run.id}: the protocol {protocol.name}@{protocol.version} changed since the "
            "run; the per-sample values follow the current one",
            stacklevel=2,
        )
    how = kind(protocol)
    media = media if media is not None else home() / "explore" / "media"
    entries = {e.name: e for e in protocol.datasets}
    out: list[Sample] = []
    for data in identity["data"]:
        entry = entries.get(data["name"])
        if entry is None:
            raise ExploreError(f"run {run.id}: {data['name']} is not a dataset of the protocol")
        sha = str(data.get("card_sha256", ""))
        if not re.fullmatch(r"[0-9a-f]{64}", sha):  # it names a folder of the media cache
            raise ExploreError(f"run {run.id}: {data['name']} has no valid card_sha256")
        splits = [data["split"]] if isinstance(data["split"], str) else list(data["split"])
        with allowing_withdrawn():  # the samples of a run already made: shown, with a warning
            srcs = [
                resolve_split(
                    data["dataset"],
                    split,
                    registry=registry,
                    catalogs=catalogs,
                    needs=protocol.media | protocol.layers,
                    missing=entry.missing or "error",
                    fields=entry.fields,
                )
                for split in splits
            ]
        files = [[rel, s] for src in srcs for rel, s in src.files.items()]
        variant = data.get("variant", srcs[0].copy.variant)  # older runs record no variant
        if srcs[0].copy.variant != variant or files != data["files"]:
            raise ExploreError(
                f"{entry.name}: the local copy of {data['dataset']} is not the one of the run "
                f"(variant {data.get('variant')!r} and its files)"
            )
        card = srcs[0].card
        image = next((f for f, k in card.media.items() if k == "image"), None)
        if image is None:
            raise ExploreError(f"{card.name}: the explorer shows image datasets only")
        parts = [read_split(src, registry) for src in srcs]
        table = parts[0] if len(parts) == 1 else datasets.concatenate_datasets(parts)
        table = table.cast_column(image, datasets.Image(decode=False))
        rows = {sid: i for i, sid in enumerate(table["sample_id"])}
        if len(rows) != len(table):
            raise ExploreError(f"{entry.name}: sample ids repeat in its splits")
        records = run.predictions(entry.name)
        missing = [r["sample_id"] for r in records if r["sample_id"] not in rows]
        if missing:
            raise ExploreError(
                f"{entry.name}: {len(missing)} samples of the run are not in the local copy, "
                f"for example {missing[0]}"
            )
        folder = media / sha[:16] / srcs[0].copy.variant / "+".join(splits)
        question = next((f for f in protocol.inputs.values() if f != image), None)
        images = table[image]  # each column read once: rows one by one are slow
        questions = table[question] if how == "vqa" and question else None
        for r in records:
            i = rows[r["sample_id"]]
            path, size = _media(images[i], folder / str(i), how == "detection")
            values = {} if questions is None else {"question": questions[i]}
            out.append(
                Sample(entry.name, r["sample_id"], path, r["label"], r["prediction"], values, size)
            )
        _score(protocol, entry, records, out[len(out) - len(records) :], how)
    return protocol, out


def _upright(img: Any) -> tuple[int, int]:
    """Width and height after the EXIF rotation, as the model and a browser see the image."""
    width, height = img.size
    turned = img.getexif().get(0x0112, 1) in (5, 6, 7, 8)  # the tag `Orientation`
    return (height, width) if turned else (width, height)


def _media(value: dict[str, Any], stem: Path, sized: bool) -> tuple[str, tuple[int, int] | None]:
    """The file of an image (written from its bytes once) and, when asked, its size."""
    from PIL import Image

    data, path = value.get("bytes"), value.get("path")
    if data is None:
        if not path or not Path(path).is_file():
            raise ExploreError(f"an image has neither bytes nor a file: {path!r}")
        if not sized:
            return str(path), None
        with Image.open(path) as img:
            return str(path), _upright(img)
    with Image.open(io.BytesIO(data)) as img:
        size, fmt = _upright(img), (img.format or "png").lower()
    target = stem.with_suffix(".jpg" if fmt == "jpeg" else f".{fmt}")
    if not target.is_file():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
        tmp.write_bytes(data)
        tmp.replace(target)  # another process may write the same bytes: the same file
    return str(target), size if sized else None


def _score(
    protocol: Protocol, entry: Any, records: list[dict[str, Any]], out: list[Sample], how: str
) -> None:
    """Per-sample values, scored again from the records as the protocol scores them."""
    import numpy as np

    preds = [r["prediction"] for r in records]
    labels = [r["label"] for r in records]
    if how == "text":
        scores = protocol.score(entry, preds, labels)
        for s, ok, ned in zip(out, scores.correct, scores.ned, strict=True):
            s.label = entry.label_map.get(s.label, s.label)  # the label as scored
            s.values.update(correct=bool(ok), ned=float(ned))
    elif how == "vqa":
        kinds = (
            None
            if protocol.vqa is None or protocol.vqa.kind is None
            else [r["kind"] for r in records]
        )
        vqa = protocol.score_vqa(preds, labels, kinds)
        for i, s in enumerate(out):
            # `_closed` and `_open` repeat the value on one kind and are NaN on the other
            s.values.update(
                {
                    m: float(v[i])
                    for m, v in vqa.samples.items()
                    if not m.endswith(("_closed", "_open"))
                }
            )
            if kinds is not None:
                s.values["kind"] = kinds[i]
    elif how == "number":
        for s, r in zip(out, records, strict=True):
            p = r["prediction"]
            found = r.get("found", True) is not False
            s.values["found"] = found
            if not found or p is None or not math.isfinite(p):
                s.values["abs_error"] = None
                continue
            if protocol.clip is not None:
                p = min(max(p, protocol.clip[0]), protocol.clip[1])
            s.values["abs_error"] = abs(float(p) - float(r["label"]))
    elif how == "groups":
        from tysirai.eval.metrics.regression import class_of

        for s, r in zip(out, records, strict=True):
            found = r.get("found", True) is not False
            s.values["found"] = found
            if not found or s.prediction is None:
                s.values.update(correct=None, one_off=None)
                continue
            truth = int(class_of(np.asarray([float(s.label)]), protocol.classes)[0])
            s.values.update(
                correct=int(s.prediction) == truth, one_off=abs(int(s.prediction) - truth) <= 1
            )
    elif how in ("multiclass", "binary"):
        for s in out:
            p = s.prediction
            top = int(np.argmax(p)) if isinstance(p, list) else p
            s.values["correct"] = None if top is None else int(top) == int(s.label)


def build(
    protocol: Protocol,
    items: list[Sample],
    name: str,
    info: dict[str, Any],
    other: list[Sample] | None = None,
) -> Any:
    """The FiftyOne dataset `name` of the samples (overwritten); with `other`, the samples of a
    second run of the same protocol, as `prediction_b` and `<value>_b`, and `agree`."""
    import fiftyone as fo

    how = kind(protocol)
    by_id = {(s.dataset, s.sample_id): s for s in other or []}
    if other is not None and set(by_id) != {(s.dataset, s.sample_id) for s in items}:
        raise ExploreError("the two runs do not have the same samples")
    # built under another name, not persistent, so an interrupted build leaves nothing
    dataset = fo.Dataset(f"{name}-building-{uuid.uuid4().hex[:8]}")
    dataset.info = info
    try:
        _fill(dataset, protocol, how, items, by_id)
    except BaseException:
        dataset.delete()
        raise
    if fo.dataset_exists(name):
        fo.delete_dataset(name)
    dataset.name = name
    dataset.persistent = True
    return dataset


def _fill(
    dataset: Any, protocol: Protocol, how: str, items: list[Sample], by_id: dict[Any, Sample]
) -> None:
    import fiftyone as fo

    out = []
    for s in items:
        sample = fo.Sample(filepath=s.filepath, tags=[s.dataset], sample_id=s.sample_id)
        sample["dataset"] = s.dataset
        sample["ground_truth"] = _label(protocol, how, s.label, s.size, truth=True)
        sample["prediction"] = _label(protocol, how, s.prediction, s.size)
        for k, v in s.values.items():
            sample[k] = v
        b = by_id.get((s.dataset, s.sample_id))
        if b is not None:
            sample["prediction_b"] = _label(protocol, how, b.prediction, b.size)
            for k, v in b.values.items():
                if k not in ("question", "kind"):
                    sample[f"{k}_b"] = v
            sample["agree"] = _agree(protocol, how, s, b)
        out.append(sample)
    dataset.add_samples(out)


def _label(
    protocol: Protocol, how: str, value: Any, size: tuple[int, int] | None, truth: bool = False
) -> Any:
    """The FiftyOne label of a label or a prediction."""
    import fiftyone as fo
    import numpy as np

    if value is None:
        return None
    if how in ("text", "vqa"):
        return str(value)
    if how == "number":
        return fo.Regression(value=float(value))
    if how == "groups":
        from tysirai.eval.metrics.regression import class_of

        edges = protocol.classes
        names = [f"{lo}-{hi - 1}" for lo, hi in itertools.pairwise(edges)]
        names.append(f"{edges[-1]}+")
        group = int(class_of(np.asarray([float(value)]), edges)[0]) if truth else int(value)
        return fo.Classification(label=names[group])
    if how == "binary":
        return fo.Classification(label=str(int(value)))
    if how == "multiclass":
        assert protocol.multiclass is not None
        classes = protocol.multiclass.classes
        if truth:
            return fo.Classification(label=classes[int(value)])
        top = max(range(len(value)), key=lambda i: value[i])
        return fo.Classification(label=classes[top], confidence=float(value[top]))
    if how == "multilabel":
        assert protocol.multilabel is not None
        classes = protocol.multilabel.classes
        if truth:  # the positive findings; -1 or null are not scored
            found = [c for c, v in zip(classes, value, strict=True) if v == 1]
            return fo.Classifications(classifications=[fo.Classification(label=c) for c in found])
        return fo.Classifications(
            classifications=[
                fo.Classification(label=c, confidence=float(v))
                for c, v in zip(classes, value, strict=True)
            ]
        )
    assert how == "detection" and size is not None
    w, h = size
    boxes = [list(b) for b in value] if value and isinstance(value[0], list) else []
    if not boxes and value:  # a flat list of x, y, w, h (labels) or x, y, w, h, score
        step = 4 if truth else 5
        boxes = [list(value[i : i + step]) for i in range(0, len(value), step)]
    return fo.Detections(
        detections=[
            fo.Detection(
                label="face",
                bounding_box=[b[0] / w, b[1] / h, b[2] / w, b[3] / h],
                **({} if truth or len(b) < 5 else {"confidence": float(b[4])}),
            )
            for b in boxes
        ]
    )


def _agree(protocol: Protocol, how: str, a: Sample, b: Sample) -> bool | None:
    """Where the two runs agree: the same correctness, or the same per-sample value of the
    primary metric (VQA), when the protocol scores each sample; else the same prediction."""
    for key in ("correct", protocol.primary):
        if key in a.values:
            x, y = a.values[key], b.values.get(key)
            return None if x is None or y is None else x == y  # a missing value agrees with none
    if how in ("number", "multilabel", "detection"):
        return None  # no right or wrong per sample: compare the values (`abs_error_b`, scores)
    return bool(a.prediction == b.prediction)


def dataset_name(*ids: str) -> str:
    """The FiftyOne dataset of one run, or of a run compared with another."""
    if not all(re.fullmatch(r"[0-9a-f]{16}", i) for i in ids):
        raise ValueError(f"not run ids: {ids}")
    return "tysirai-" + "-vs-".join(ids)
