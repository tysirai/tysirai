"""One evaluation loop for all models: a model, a protocol, the local data, one run.

    run = tysirai.evaluate("tysirai/CRNN-STR@v1", protocol="str/benchmark@v1", device="cuda")
    run.metrics["averages"]["classic"]["word_accuracy"]

For each dataset of the protocol, the split is found in the local data registry, its files are
checked against the card, and the model is run on batches of samples. The predictions are
written per dataset (`predictions/<name>.jsonl`: `sample_id`, `prediction`, `label`), then
scored by the protocol. The run is identified by a hash of the model, the protocol, the data,
the limit and the framework version (`tysirai.runs.store`): when the store already has that
run, it is returned without evaluating again. An interrupted run resumes at the first dataset
whose predictions are not complete.

Images are decoded as RGB, converted to `uint8` tensors `(C, H, W)` and batched by shape (the
processor node of an STR model resizes each image on its own, so grouping does not change the
outputs). When every node that reads the images accepts a list of images of different sizes
(`Node.ragged`, a VLM prompt), the batch is passed as such a list, in dataset order.

Built on: torch, torchvision (`pil_to_tensor`), datasets, the protocol and the run store.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from tysirai.catalog.scanner import Registry
from tysirai.core.model import GraphModel
from tysirai.core.taxonomy import taxonomy_record
from tysirai.data.loaders import SplitSource, read_split, resolve_split
from tysirai.eval.complexity import complexity
from tysirai.eval.protocol import Protocol, load_protocol
from tysirai.runs.provenance import environment
from tysirai.runs.store import RUN_SCHEMA, Run, RunStore, canonical_hash, run_id, write_json

__all__ = ["EvaluationError", "evaluate", "model_identity"]


class EvaluationError(RuntimeError):
    """The model and the protocol do not fit, or a model output is not what the protocol scores."""


def weights_hash(model: torch.nn.Module) -> str:
    """SHA-256 of the state dict: names, dtypes, shapes and bytes, in name order."""
    h = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        t = tensor.detach().to("cpu").contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}\n".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def model_identity(model: GraphModel) -> dict[str, str]:
    """What identifies a model in a run: its graph and the bytes of its weights."""
    document = json.loads(model.document.to_json())
    return {"graph": canonical_hash(document), "weights": weights_hash(model)}


def _public_name(model: GraphModel) -> str | None:
    """The name the model was loaded from, unless it is a local path."""
    name = model.loaded_from
    return None if name is None or name.startswith("file://") else name


def _to_tensor(image: Any) -> torch.Tensor:
    from torchvision.transforms.functional import pil_to_tensor

    return pil_to_tensor(image.convert("RGB"))


def _predict(
    model: GraphModel, protocol: Protocol, images: list[Any], device: torch.device
) -> list[str]:
    """Predictions for a list of images, run in groups of images of the same shape."""
    tensors = [_to_tensor(img) for img in images]
    out: list[str | None] = [None] * len(tensors)
    groups: dict[tuple[int, ...], list[int]] = {}
    for i, t in enumerate(tensors):
        groups.setdefault(tuple(t.shape), []).append(i)
    (input_name,) = protocol.inputs  # one model input in protocol/1 scoring
    if model.graph.accepts_ragged(input_name):
        groups = {(): list(range(len(tensors)))}  # one batch, in order: a list of images
    for indices in groups.values():
        items = [tensors[i] for i in indices]
        ragged = not indices or len({tuple(t.shape) for t in items}) > 1
        batch = [t.to(device) for t in items] if ragged else torch.stack(items).to(device)
        result = model(**{input_name: batch})
        if protocol.prediction not in result:
            raise EvaluationError(f"the model has no output {protocol.prediction!r}")
        texts = list(result[protocol.prediction])
        if len(texts) != len(indices) or not all(isinstance(x, str) for x in texts):
            raise EvaluationError(f"{protocol.prediction!r} is not one string per image")
        for i, text in zip(indices, texts, strict=True):
            out[i] = text
    return [x for x in out if x is not None]


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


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
) -> Run:
    """Evaluate a model (a name or a `GraphModel`) on a protocol; return the run.

    `limit` evaluates only the first `limit` samples of each dataset (it is part of the run
    identity). `device` defaults to `cuda` when available, else `cpu`.
    """
    say = progress or (lambda message: None)
    if isinstance(model, str):
        from tysirai.api import load

        model = load(model, trust_code=trust_code)
    if isinstance(protocol, str):
        protocol = load_protocol(protocol)
    if len(protocol.inputs) != 1:
        raise EvaluationError("protocol/1 evaluation feeds exactly one model input")
    if batch_size < 1 or (limit is not None and limit < 1):
        raise ValueError("batch_size and limit must be positive")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    registry = registry if registry is not None else Registry()
    store = store if store is not None else RunStore()
    sources: list[tuple[Any, SplitSource]] = []
    for entry in protocol.datasets:
        src = resolve_split(entry.dataset, entry.split, registry=registry, catalogs=catalogs)
        sources.append((entry, src))
    from tysirai import __version__

    model_id = model_identity(model)
    identity: dict[str, Any] = {
        "model": model_id,
        "protocol": {
            "ref": protocol.ref,
            "sha256": canonical_hash(protocol.model_dump(mode="json")),
        },
        "data": [
            {
                "name": entry.name,
                "dataset": f"{src.card.name}@{src.card.version}",
                "card_sha256": canonical_hash(src.card.model_dump(mode="json")),
                "split": entry.split,
                "files": [[rel, sha] for rel, sha in src.files.items()],  # in reading order
            }
            for entry, src in sources
        ],
        "limit": limit,
        "tysirai": __version__,
    }
    rid = run_id(identity)
    existing = store.get(rid)
    if existing is not None:
        say(f"run {rid} exists; reused")
        return existing
    with store.lock(rid):  # one writer per run id; a second one waits, then reuses the run
        existing = store.get(rid)
        if existing is not None:
            say(f"run {rid} was made meanwhile; reused")
            return existing
        return _make_run(
            rid, identity, model, protocol, sources, registry, store, device, batch_size,
            limit, model_id, say,
        )  # fmt: skip


def _make_run(
    rid: str,
    identity: dict[str, Any],
    model: GraphModel,
    protocol: Protocol,
    sources: list[tuple[Any, SplitSource]],
    registry: Registry,
    store: RunStore,
    device: str,
    batch_size: int,
    limit: int | None,
    model_id: dict[str, str],
    say: Callable[[str], None],
) -> Run:
    """Evaluate into the work folder of the run, then complete it (called under the lock)."""
    started = datetime.now(UTC).isoformat(timespec="seconds")
    place = taxonomy_record(model.graph)  # an unknown term fails before the long part
    work = store.partial(rid)
    model = model.to(device).eval()
    torch_device = torch.device(device)
    scores = {}
    sample_input: dict[str, Any] | None = None
    for entry, src in sources:
        target = work / "predictions" / f"{entry.name}.jsonl"
        data = read_split(src, registry)
        n = len(data) if limit is None else min(limit, len(data))
        if target.is_file() and len(_read_jsonl(target)) == n:
            records = _read_jsonl(target)
            say(f"{entry.name}: {n} predictions kept from an earlier attempt")
        else:
            records = []
            for start in range(0, n, batch_size):
                rows = data[start : min(start + batch_size, n)]
                media = rows[protocol.inputs[next(iter(protocol.inputs))]]
                with torch.inference_mode():
                    texts = _predict(model, protocol, media, torch_device)
                records += [
                    {"sample_id": sid, "prediction": text, "label": label}
                    for sid, text, label in zip(
                        rows["sample_id"], texts, rows[protocol.target], strict=True
                    )
                ]
            tmp = target.with_suffix(".tmp")
            tmp.write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                encoding="utf-8",
                newline="\n",
            )
            tmp.replace(target)
        if sample_input is None and n:
            first = data[0][protocol.inputs[next(iter(protocol.inputs))]]
            sample_input = {
                next(iter(protocol.inputs)): _to_tensor(first).unsqueeze(0).to(torch_device)
            }
        result = protocol.score(
            entry, [r["prediction"] for r in records], [r["label"] for r in records]
        )
        scores[entry.name] = result
        say(f"{entry.name}: word accuracy {100 * result.word_accuracy:.2f} ({result.n} samples)")
    metrics = {
        "protocol": protocol.ref,
        "datasets": {
            name: {"n": s.n, "word_accuracy": s.word_accuracy, "one_minus_ned": s.one_minus_ned}
            for name, s in scores.items()
        },
        "averages": protocol.averages(scores),
    }
    write_json(work / "metrics.json", metrics)
    measured = _complexity(store, model_id, model, sample_input, protocol.ref)
    record = {
        "run": RUN_SCHEMA,
        "identity": identity,
        "model": {"name": _public_name(model), "provenance": model.provenance},
        "taxonomy": place.model_dump(mode="json", exclude_none=True),
        "protocol": protocol.ref,
        "settings": {"device": device, "batch_size": batch_size},
        "environment": environment(device),
        "complexity": measured,
        "started": started,
        "finished": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    return store.complete(rid, record)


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
    key = canonical_hash({"model": identity, "input_shape": shape})  # FLOPs depend on the shape
    path = store.root / ".complexity" / f"{key[:16]}.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    path.parent.mkdir(parents=True, exist_ok=True)
    value = complexity(model, inputs)
    value["input_shape"] = shape
    value["measured_with"] = protocol
    write_json(path, value)
    return value
