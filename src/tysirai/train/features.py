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
import warnings
import zipfile
from collections.abc import Iterable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tysirai.catalog.cards import Cluster, ClusterList
from tysirai.files import replace

__all__ = ["SplitFeatures", "encoded", "feature_key", "source_identity", "split_features"]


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
    meaning: dict[str, Any] | None = None
    """What the values of an array mean (`tysirai.data.arrays.array_meaning`)."""
    cluster: Cluster | ClusterList | None = None
    """The unit of the card whose samples are not independent, for example the patient."""


def feature_key(identity: dict[str, str], output: str, data: dict[str, Any]) -> str:
    from tysirai.runs.store import canonical_hash

    return canonical_hash({"model": identity, "output": output, "data": data})


def _runner(model: Any, output: str) -> tuple[Any, dict[str, str]]:
    """An executor that gives `output` with the weights of `model`, and what identifies both."""
    from tysirai.core.executor import Executor
    from tysirai.core.node import copy_node
    from tysirai.eval.evaluator import model_identity
    from tysirai.runs.store import canonical_hash

    node, _, port = output.partition(":")
    if node not in model.graph.nodes or port not in model.graph.nodes[node].outputs:
        raise ValueError(f"the graph has no output {output!r}")
    runner = Executor(model.graph, extra_outputs=[output])
    unloaded = [name for name in runner.keys if name not in model.executor.keys]
    if unloaded:  # their state (parameters or buffers) would be built afresh, not loaded
        raise ValueError(
            f"{output!r} needs nodes the model does not run, {unloaded}: "
            "read an output of the public graph"
        )
    for name in runner.keys:  # by graph node name, as the module keys can differ
        copy_node(model.executor.node(name), runner.node(name))
    return runner, {  # the node types as resolved now: an unversioned type can change
        **model_identity(model),
        "types": canonical_hash({n: b.node_type.name for n, b in model.graph.nodes.items()}),
    }


def _run(
    runner: Any, model: Any, input_name: str, output: str, tensors: list[Any], device: Any
) -> np.ndarray:
    """The features of a batch, in its order: one stacked run per image size, as the evaluator
    does, unless the graph is ragged."""
    from tysirai.eval.evaluator import _by_shape

    order, parts = [], []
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
    block: np.ndarray = np.concatenate(parts)[np.argsort(order)]
    return block


def _cached(path: Path, ids: list[str]) -> np.ndarray | None:
    """The features kept in `path`, when they are those of `ids`."""
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as saved:
                if [str(i) for i in saved["ids"]] == ids:
                    features: np.ndarray = saved["features"]
                    return features
        except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile):
            pass  # unreadable: computed again, and replaced by a whole file
    return None


def _keep(path: Path, ids: list[str], features: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, tmp = tempfile.mkstemp(suffix=".npz", prefix=f".{path.stem}.", dir=path.parent)
    try:  # one staging file per call, written whole, then renamed
        with os.fdopen(handle, "wb") as stream:
            np.savez(stream, ids=np.array(ids), features=features)
        replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def source_identity(srcs: list[Any]) -> dict[str, Any]:
    """What identifies the splits `srcs`, read as one set, in the key of a cache."""
    from tysirai.runs.store import canonical_hash

    return {
        "card": canonical_hash(srcs[0].card.model_dump(mode="json")),
        "variant": [s.copy.variant for s in srcs],
        "split": [s.split for s in srcs],
        "files": [[rel, sha] for s in srcs for rel, sha in s.files.items()],  # in reading order
    }


def encoded(
    model: Any,
    output: str,
    batches: Iterable[list[torch.Tensor]],
    device: str | torch.device,
    *,
    ids: list[str] | None = None,
    data_id: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, bool]:
    """The `output` of `model` for `batches`, and whether it came from the cache, which is used
    when `ids` and `data_id` name the samples; `batches` is then not read."""
    from tysirai.hosts.config import cache_dir

    (input_name,) = model.document.inputs
    runner, identity = _runner(model, output)
    path = None
    if ids is not None and data_id is not None:
        path = cache_dir() / "features" / f"{feature_key(identity, output, data_id)}.npz"
        if (kept := _cached(path, ids)) is not None:
            return torch.from_numpy(kept), True
    runner.to(device).eval()
    with torch.inference_mode():
        found = np.concatenate(
            [_run(runner, model, input_name, output, batch, device) for batch in batches]
        ).astype(np.float32)
    if path is not None and ids is not None:
        _keep(path, ids, found)
    return torch.from_numpy(found), False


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
    from tysirai.data.arrays import read_array, read_rows
    from tysirai.data.broken import Place, raise_named
    from tysirai.data.images import rgb
    from tysirai.data.loaders import read_split, resolve_split
    from tysirai.eval.evaluator import _run_prefix, check_arrays, model_identity
    from tysirai.hosts.config import cache_dir
    from tysirai.nodes.lidar import check_sensors, model_meaning
    from tysirai.runs.store import canonical_hash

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
    source_name = f"{source.card.name}@{source.card.version}"
    array = source.card.samples.arrays.get(media)
    meaning = None
    if array is not None:
        check_arrays(model, source_name, media, array, partial(warnings.warn, stacklevel=2))
        check_sensors(model.document, array, f"{media!r} of {source_name}")
        meaning = model_meaning(model.document, array)
    rows = read_split(source, registry)  # checks the copy, even when the features are cached
    for column in (media, target):
        if column not in rows.column_names:
            raise ValueError(f"{dataset} {split} has no column {column!r}")
    ids = [str(i) for i in rows["sample_id"]]
    targets = np.asarray(rows[target])
    runner, identity = _runner(model, output)
    protocol, before = (None, None) if prefix is None else _prefix(prefix)
    if protocol is not None and before is not None and protocol.prefix is not None:
        data_id["prefix"] = {
            **model_identity(before),
            "types": canonical_hash({n: b.node_type.name for n, b in before.graph.nodes.items()}),
            "output": protocol.prefix.output,
            "found": protocol.prefix.found,
            **({"not_found": "image"} if protocol.prefix.not_found == "image" else {}),
            **(
                {"then": [s.content() for s in protocol.prefix.then]}
                if protocol.prefix.then
                else {}
            ),
        }
        before.to(device).eval()
    key = feature_key(identity, output, data_id)
    path = cache_dir() / "features" / f"{key}.npz"
    if (features := _cached(path, ids)) is not None:
        cluster = source.card.cluster
        return SplitFeatures(ids, features, targets, key, True, source_name, meaning, cluster)
    runner.to(device).eval()
    chunks = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            at = slice(start, start + batch_size)
            try:
                batch = rows[at] if array is None else read_rows(rows, at, media)
            except Exception as exc:
                raise_named(exc, rows, range(len(rows))[at], Place.of(source.card, source.split))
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
            block = _run(runner, model, input_name, output, tensors, device)
            if flags is not None and protocol is not None and protocol.prefix_found:
                block[~np.asarray(flags)] = np.nan
            chunks.append(block)
    found = SplitFeatures(
        ids,
        np.concatenate(chunks).astype(np.float32),
        targets,
        key,
        False,
        source_name,
        meaning,
        source.card.cluster,
    )
    _keep(path, ids, found.features)
    return found


def _prefix(name: str) -> tuple[Any, Any]:
    """The protocol `name` and its prefix; only registered node types are built."""
    from tysirai.eval.evaluator import load_prefix
    from tysirai.eval.protocol import load_protocol

    protocol = load_protocol(name)
    if protocol.prefix is None:
        raise ValueError(f"the protocol {name} has no prefix")
    return protocol, load_prefix(protocol.prefix, protocol.prefix_path()).model
