"""Feature cache for frozen sub-graphs: the output of one node of a model on every image of a
dataset split, computed once and kept as a NumPy file.

The key of a cached split is the SHA-256 of the model identity (graph and weights,
`tysirai.eval.evaluator.model_identity`), the output read (`node:port`), the card and the files
of the split, and the media and target read. A change of any of them gives a new file; nothing
is ever overwritten in place. With the prefix of a protocol (face detection and alignment), the
model reads the output of the prefix, as in an evaluation; the prefix is then part of the key, and
the features of a sample where it finds nothing are NaN. The file holds `ids` (the sample ids) and
`features` `(N, D)` float32. The split is read on every call, so the copy check runs and the ids
and targets come from the reader as it is now; the cached features are used only when their ids
match.

Files: `TYSIRAI_CACHE/features/<key>.npz`.

Built on: numpy, torch.
"""

from __future__ import annotations

import os
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

__all__ = ["SplitFeatures", "feature_key", "split_features"]


@dataclass
class SplitFeatures:
    """The features of one split, in the reading order of the split."""

    ids: list[str]
    features: np.ndarray
    targets: np.ndarray
    key: str
    cached: bool
    """True when read from the cache, False when computed by this call."""
    source: str = ""
    """The resolved dataset, `name@version` of its card."""


def feature_key(identity: dict[str, str], output: str, data: dict[str, Any]) -> str:
    from tysirai.runs.store import canonical_hash

    return canonical_hash({"model": identity, "output": output, "data": data})


def split_features(
    model: Any,
    output: str,
    dataset: str,
    split: str,
    *,
    media: str = "image",
    target: str = "label",
    batch_size: int = 64,
    device: str | torch.device = "cpu",
    catalogs: list[Path] | None = None,
    prefix: str | None = None,
) -> SplitFeatures:
    """The `output` (`node:port`, a `(B, D)` tensor) of `model` on every sample of a split,
    from the cache when the same model, output and files were seen before. `prefix` is a protocol
    whose prefix graph runs before the model."""
    from torchvision.transforms.functional import pil_to_tensor

    from tysirai.catalog.scanner import Registry
    from tysirai.core.executor import Executor
    from tysirai.data.arrays import read_array
    from tysirai.data.images import rgb
    from tysirai.data.loaders import read_split, resolve_split
    from tysirai.eval.evaluator import _by_shape, _run_prefix, model_identity
    from tysirai.hosts.config import cache_dir
    from tysirai.runs.store import canonical_hash

    node, _, port = output.partition(":")
    if node not in model.graph.nodes or port not in model.graph.nodes[node].outputs:
        raise ValueError(f"the graph has no output {output!r}")
    (input_name,) = model.document.inputs  # one image input
    registry = Registry()
    source = resolve_split(
        dataset, split, registry=registry, catalogs=catalogs, needs=[media, target]
    )
    data_id: dict[str, Any] = {
        "card": canonical_hash(source.card.model_dump(mode="json")),
        "variant": source.copy.variant,
        "split": split,
        "files": sorted(source.files.items()),
        "media": media,
        "target": target,
    }
    rows = read_split(source, registry)  # checks the copy, even when the features are cached
    for column in (media, target):
        if column not in rows.column_names:
            raise ValueError(f"{dataset} {split} has no column {column!r}")
    ids = [str(i) for i in rows["sample_id"]]
    targets = np.asarray(rows[target])
    runner = Executor(model.graph, extra_outputs=[output])
    unloaded = [name for name in runner.keys if name not in model.executor.keys]
    if unloaded:  # their state (parameters or buffers) would be built afresh, not loaded
        raise ValueError(
            f"{output!r} needs nodes the model does not run, {unloaded}: "
            "read an output of the public graph"
        )
    for name in runner.keys:  # by graph node name, as the module keys can differ
        runner.node(name).load_state_dict(model.executor.node(name).state_dict())
    identity = {  # the node types as resolved now: an unversioned type can change
        **model_identity(model),
        "types": canonical_hash({n: b.node_type.name for n, b in model.graph.nodes.items()}),
    }
    protocol, before = (None, None) if prefix is None else _prefix(prefix)
    if protocol is not None and before is not None and protocol.prefix is not None:
        data_id["prefix"] = {
            **model_identity(before),
            "types": canonical_hash({n: b.node_type.name for n, b in before.graph.nodes.items()}),
            "output": protocol.prefix.output,
            "found": protocol.prefix.found,
        }
        before.to(device).eval()
    key = feature_key(identity, output, data_id)
    source_name = f"{source.card.name}@{source.card.version}"
    path = cache_dir() / "features" / f"{key}.npz"
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as saved:
                cached_ids, features = [str(i) for i in saved["ids"]], saved["features"]
        except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile):
            cached_ids = []  # unreadable: computed again, and replaced by a whole file
        if cached_ids == ids:
            return SplitFeatures(ids, features, targets, key, True, source_name)
    runner.to(device).eval()
    array = source.card.samples.arrays.get(media)
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            tensors = [
                pil_to_tensor(rgb(v, str(i))) if array is None else read_array(v, array, str(i))
                for v, i in zip(batch[media], batch["sample_id"], strict=True)
            ]
            flags = None
            if before is not None and protocol is not None:
                images, flags = _run_prefix(
                    before, protocol, [t.to(device) for t in tensors], None, None
                )
                tensors = list(images)
            order, parts = [], []
            # one stacked run per image size, as the evaluator does, unless the graph is ragged
            for idx, images in _by_shape(model, input_name, tensors):
                if isinstance(images, torch.Tensor):
                    images = images.to(device)
                else:
                    images = [image.to(device) for image in images]
                out = runner.run({input_name: images})["values"][output]
                if not isinstance(out, torch.Tensor) or out.ndim != 2:
                    raise ValueError(f"{output!r} is not a (B, D) tensor of features")
                order += idx
                parts.append(out.detach().float().cpu().numpy())
            block = np.concatenate(parts)[np.argsort(order)]
            if flags is not None:
                block[~np.asarray(flags)] = np.nan
            chunks.append(block)
    found = SplitFeatures(
        ids, np.concatenate(chunks).astype(np.float32), targets, key, False, source_name
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(suffix=".npz", prefix=f".{key}.", dir=path.parent)
    try:  # one staging file per call, written whole, then renamed
        with os.fdopen(handle, "wb") as stream:
            np.savez(stream, ids=np.array(ids), features=found.features)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return found


def _prefix(name: str) -> tuple[Any, Any]:
    """The protocol `name` and its prefix graph; only registered node types are built."""
    from tysirai.core.model import GraphModel, UntrustedCodeError, untrusted_types
    from tysirai.core.schema.graph import load_document
    from tysirai.eval.protocol import load_protocol

    protocol = load_protocol(name)
    path = protocol.prefix_path()
    if path is None:
        raise ValueError(f"the protocol {name} has no prefix")
    document = load_document(path)
    if risky := untrusted_types(document):
        raise UntrustedCodeError(f"the prefix graph {path.name} names code: {risky}")
    return protocol, GraphModel(document)
