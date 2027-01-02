"""Export the network of a published model to ONNX or TensorFlow Lite, checked against its
fidelity set.

The network is the part of the graph that runs as tensors from end to end:

1. It starts at the input of the first node with weights (`start`). The nodes before it (the
   input processor: resizing, normalization) stay in Python, since they read images of any
   size.
2. It ends at the tensors that the outputs are made from (`ends`): from each public output,
   the export steps back over the nodes whose output is not a tensor (a CTC or attention
   decoder that gives text). Tensors that the nodes after the network read are added.
3. The nodes after it (the decoders) stay in Python.

The export runs the graph on the inputs of the fidelity set, with the network replaced by the
exported file (ONNX Runtime), and compares every expected output, as `tysirai models check`
does: labels and text must be equal, floating-point outputs must agree within the tolerance
of the card or of the export, whichever is larger. A failed check writes nothing.

TensorFlow Lite is converted from the checked ONNX file by onnx2tf, which runs in its own
environment (it pins its dependencies): the `onnx2tf` on the PATH, else `uvx` with the version
of `ONNX2TF`. The TensorFlow Lite file is checked in the same way, one sample at a time.

A `precision` of `fp16` or `int8` converts the checked ONNX file with the tools of ONNX
Runtime; `int8` measures the range of each tensor on samples of a dataset (`calibrate`), never
on a test split. Such a file does not give the same outputs, so the check records what differs
on the fidelity set and refuses only a file that fails to run or gives values that are not
finite: its cost is measured with `tysirai evaluate`.

The folder gets the ONNX file (and the TensorFlow Lite file) and `tysirai-export.json`: the
model and its provenance, the input and outputs with the graph values they stand for, the
nodes left in Python, the check and the versions of the tools.

A network that a node keeps outside the graph, as its weights are in another repository, goes
into the file too; one that cannot (a detector in OpenCV) stops the export, unless the part to
export is given.

The format `layers` writes `layers.json` instead, the list of every operation of the network
(`tysirai.models.layers`), checked in the same way: the network is built again from the file.

`load_export` reads such a folder back for `tysirai evaluate`: the published model, with its
network replaced by the file.

Built on: torch.onnx (the dynamo exporter, with onnxscript), onnx, onnxruntime (its
quantization and float16 tools too); onnx2tf and ai-edge-litert for TensorFlow Lite.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import itertools
import json
import math
import os
import random
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from functools import partial
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

    from tysirai.core.executor import Executor
    from tysirai.core.graph import Graph
    from tysirai.core.model import GraphModel
    from tysirai.hosts.base import Store
    from tysirai.models.cards import ModelCard
    from tysirai.models.fidelity import FidelityReport
    from tysirai.models.layers import Change
    from tysirai.nodes.hub import HubEncoder
    from tysirai.nodes.library import _Library

__all__ = [
    "FORMATS", "MANIFEST", "PRECISIONS", "Cut", "ExportError", "ExportResult", "export",
    "find_cut", "load_export",
]  # fmt: skip

FORMATS = ("onnx", "tflite", "layers")
PRECISIONS = ("float32", "fp16", "int8")
MANIFEST = "tysirai-export.json"
BLOCKS = "blocks.safetensors"
ONNX2TF = "onnx2tf==2.6.9"
"""The converter `uvx` runs when no `onnx2tf` is on the PATH (it pins its own dependencies,
so it runs in its own environment, never in this one)."""
MAX_ONNX = 1536 << 20  # `_LARGE_MODEL_THRESHOLD` of torch.onnx
ATOL = RTOL = 1e-4
"""Tolerance of the export on floating-point outputs, when the card allows less."""


class ExportError(ValueError):
    """A model that cannot be exported, or whose export fails its check."""


@dataclass
class Cut:
    """The network of a graph: its input, its outputs and its nodes."""

    start: str
    """The value the network reads: a producer key `node:port` or a graph input."""
    ends: list[str]
    """The values the network gives, as producer keys."""
    nodes: list[str]
    """The nodes of the network, in the order of the executor."""
    before: list[str] = field(default_factory=list)
    """Nodes left in Python that run before the network."""
    after: list[str] = field(default_factory=list)
    """Nodes left in Python that run after it."""


@dataclass
class ExportResult:
    folder: Path
    file: Path
    manifest: dict[str, Any]


def find_cut(
    graph: Graph, executor: Executor, start: str | None = None, ends: Sequence[str] = ()
) -> Cut:
    """The network of `graph` (see the module documentation); `start` and `ends` replace the
    values found."""
    order = executor.order
    if start is None:
        weighted = [n for n in order if any(True for _ in executor.node(n).parameters())]
        if not weighted:
            raise ExportError(
                "no node has torch weights: the model runs outside torch (an ONNX, external "
                "or engine node), so there is no network to export"
            )
        bound = graph.nodes[weighted[0]].inputs
        if len(bound) != 1:
            raise ExportError(f"{weighted[0]} reads {len(bound)} values: give the start")
        start = next(iter(bound.values()))
    _check_key(graph, start, "start")
    wanted = list(ends) or _last_tensors(graph, graph.document.outputs.values())
    for key in wanted:
        _check_key(graph, key, "end")
    nodes = _between(graph, start, wanted)
    inside = set(nodes)
    for name in order:  # values of the network that Python reads afterwards are outputs too
        if name in inside:
            continue
        for ref in graph.nodes[name].inputs.values():
            if ref.split(":", 1)[0] in inside and ref not in wanted:
                wanted.append(ref)
    for ref in graph.document.outputs.values():
        if ref.split(":", 1)[0] in inside and ref not in wanted:
            wanted.append(ref)
    for key in wanted:
        if graph.output_port(key).kind != "tensor":
            raise ExportError(f"{key} is not a tensor and cannot be an output of the network")
    nodes = _between(graph, start, wanted)
    unbuilt = [n for n in nodes if n not in executor.keys]
    if unbuilt:
        raise ExportError(f"{unbuilt} feed no output of the graph, so they are not built")
    ahead = _ancestors(graph, start)
    rest = [n for n in order if n not in set(nodes)]
    return Cut(
        start,
        list(dict.fromkeys(wanted)),
        nodes,
        before=[n for n in rest if n in ahead],
        after=[n for n in rest if n not in ahead],
    )


def _check_key(graph: Graph, key: str, what: str) -> None:
    if ":" not in key:
        if key not in graph.document.inputs:
            raise ExportError(f"{what} {key!r}: no graph input of that name")
        return
    node, _, port = key.partition(":")
    if node not in graph.nodes or port not in graph.nodes[node].outputs:
        raise ExportError(f"{what} {key!r}: no node output of that name")


def _last_tensors(graph: Graph, refs: Iterable[str]) -> list[str]:
    """From the public outputs, step back over the nodes that give something else than tensors (a
    decoder gives text, and maybe its scores); one that reads several values gives an end for
    each."""
    read = [r for n in graph.nodes.values() for r in n.inputs.values()]
    used = {r for r in (*read, *graph.document.outputs.values()) if ":" in r}
    python = {r.split(":", 1)[0] for r in used if graph.output_port(r).kind != "tensor"}
    found: list[str] = []
    for ref in refs:
        if (node := ref.split(":", 1)[0]) in python and ":" in ref:
            found += _last_tensors(graph, graph.nodes[node].inputs.values())
        else:
            found.append(ref)
    return list(dict.fromkeys(found))


def _between(graph: Graph, start: str, ends: Sequence[str]) -> list[str]:
    """The nodes that compute `ends` from `start`; a graph input other than `start` is an error."""
    seen: set[str] = set()
    stack = list(ends)
    while stack:
        ref = stack.pop()
        if ref == start:
            continue
        if ":" not in ref:
            raise ExportError(f"the network also reads the graph input {ref!r}: give the start")
        node = ref.split(":", 1)[0]
        if node not in seen:
            seen.add(node)
            stack.extend(graph.nodes[node].inputs.values())
    return [n for n in graph.order if n in seen]


def _ancestors(graph: Graph, ref: str) -> set[str]:
    seen: set[str] = set()
    stack = [ref]
    while stack:
        ref = stack.pop()
        if ":" in ref and (node := ref.split(":", 1)[0]) not in seen:
            seen.add(node)
            stack.extend(graph.nodes[node].inputs.values())
    return seen


class _Network(nn.Module):
    """The nodes of a cut as one module: one tensor in, a tuple of tensors out."""

    def __init__(self, executor: Executor, cut: Cut) -> None:
        super().__init__()
        self.executor, self.cut = executor, cut

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        values: dict[str, Any] = {self.cut.start: x}
        for name in self.cut.nodes:
            self.executor.step(name, values)
        return tuple(values[key] for key in self.cut.ends)


def export(
    name: str,
    out: str | Path | None = None,
    *,
    to: str = "onnx",
    start: str | None = None,
    ends: Sequence[str] = (),
    atol: float = ATOL,
    rtol: float = RTOL,
    precision: str = "float32",
    calibrate: str | None = None,
    samples: int = 500,
    seed: int = 0,
    blocks: bool = False,
    trust_code: bool = False,
    hosts: Sequence[Store] | None = None,
    say: Callable[[str], None] | None = None,
) -> ExportResult:
    """Export the network of model `name` into `out` (default `<name>-<version>-<format>`, then
    the precision when it is not float32) and check it on the fidelity set of the model.

    `int8` needs `calibrate`, a split as `dataset@version:split`, of which `samples` are drawn
    with `seed`. `blocks`, for `layers`, also writes the outputs after each block for the first
    sample of the fidelity set (`BLOCKS`)."""
    from tysirai.api import _fetch, load, rebuilt_folder
    from tysirai.models.fidelity import load_set

    if to not in FORMATS:
        raise ExportError(f"format {to!r}: expected one of {list(FORMATS)}")
    if precision not in PRECISIONS:
        raise ExportError(f"precision {precision!r}: expected one of {list(PRECISIONS)}")
    if precision != "float32" and to != "onnx":
        raise ExportError(f"{precision} is made for ONNX only, not for {to}")
    if blocks and to != "layers":
        raise ExportError(f"the outputs after each block go with layers, not with {to}")
    if (precision == "int8") != (calibrate is not None):
        raise ExportError("int8 needs a calibration split (dataset@version:split), others none")
    if samples < 1:
        raise ExportError("the calibration needs at least 1 sample")
    say = say or (lambda message: None)
    # resolved once: the model and its fidelity set come from the same version
    folder, resolved, pinned = _fetch(name, hosts, "torch", stacklevel=3)
    model = load(pinned, hosts=hosts, trust_code=trust_code, backend="torch")
    card = model.card
    if card is None or card.fidelity is None:
        raise ExportError(f"{name}: no card with a fidelity set, so the export cannot be checked")
    title = f"{card.name}@{card.version}"
    default = f"{card.name.split('/')[-1]}-{card.version}-{to}"
    if precision != "float32":
        default += f"-{precision}"
    target = Path(out if out is not None else default)
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ExportError(f"{target} is not an empty folder")
    model.eval()
    # the networks that a node keeps outside the graph are part of the exported one
    attached = _hub_nodes(model) if to == "layers" else _outside_nodes(model)
    for node in attached.values():
        node.add_module("network", node.load())
    cut = find_cut(model.graph, model.executor, start, ends)
    left_out = _left_out(model, cut)
    if left_out and start is None and not ends:
        raise ExportError(
            f"the nodes {left_out} keep a network of their own that {to} cannot hold, so the file "
            "would be a part of the model: give the start or the ends of the part to export"
        )
    _want(model, cut)
    calibration, rows = None, None
    if calibrate is not None:  # before the slow part: a refused split stops the export here
        calibration, rows = _calibration(model, cut, calibrate, samples, seed)
    say(f"network of {title}: {cut.start} -> {', '.join(cut.ends)} ({len(cut.nodes)} nodes)")
    if left_out:
        say(f"not in the file: the networks of {left_out}")
    from tysirai.models.cards import _inside, build_prefix

    if not _inside(folder, card.fidelity.set):  # the card is not checked by load
        raise ExportError(f"fidelity.set: {card.fidelity.set!r} is not a folder of the model")
    inputs, expected = load_set(folder / card.fidelity.set)
    values = _values(model, inputs)
    x = values[cut.start]
    if not isinstance(x, torch.Tensor) or x.ndim == 0 or x.shape[0] < 2:
        raise ExportError(f"{cut.start}: expected a batch of at least 2 tensors to trace")
    if to == "layers":
        return _layers(
            model,
            cut,
            folder / build_prefix(card),
            target,
            inputs,
            expected,
            x,
            blocks=blocks,
            atol=atol,
            rtol=rtol,
            rebuilt=folder if resolved is None else rebuilt_folder(resolved, build_prefix(card)),
        )
    network = _Network(model.executor, cut).eval()
    held = sum(t.numel() * t.element_size() for t in network.state_dict().values())
    if held >= MAX_ONNX:
        raise ExportError(
            f"the network has {held / 1e9:.1f} GB of weights: above {MAX_ONNX / 1e9:.1f} GB "
            "PyTorch writes them to a second file, which this export does not keep"
        )
    tools = _versions()
    with tempfile.TemporaryDirectory() as tmp:
        onnx_file = Path(tmp) / "model.onnx"
        names = _onnx_export(network, x.clone(), cut, onnx_file)
        files = [onnx_file]
        say("checking the ONNX file on the fidelity set")
        report, diffs, differ = _passed(
            model, cut, inputs, expected, onnx_runner(onnx_file, names), card, atol, rtol
        )
        first = {k: v[:1] for k, v in inputs.items()}
        alone = {k: v[:1] for k, v in expected.items()}
        _passed(model, cut, first, alone, onnx_runner(onnx_file, names), card, atol, rtol)
        if to == "tflite":
            say("converting the ONNX file to TensorFlow Lite (onnx2tf)")
            tflite_file, tools["onnx2tf"] = _onnx2tf(onnx_file, Path(tmp) / "tflite")
            files.append(tflite_file)
            say("checking the TensorFlow Lite file on the fidelity set")
            runner = tflite_runner(tflite_file, names, x.shape)
            report, diffs, differ = _passed(model, cut, inputs, expected, runner, card, atol, rtol)
        if precision != "float32":
            small = Path(tmp) / f"model-{precision}.onnx"
            if rows is None:
                say("converting the ONNX file to fp16")
                _fp16(onnx_file, small)
            else:
                say(f"calibrating int8 on {len(rows)} samples of {calibrate}")
                _int8(onnx_file, small, names[0], _pixels(model, cut, rows))
            files.append(small)
            say(f"running the {precision} file on the fidelity set")
            report, diffs, differ = _runs(
                model, cut, inputs, expected, onnx_runner(small, names), card, atol, rtol
            )
        target.mkdir(parents=True, exist_ok=True)
        for one in files:
            shutil.move(str(one), target / one.name)
    file = target / files[-1].name
    manifest = {
        "export": "export/1",
        "model": title,
        "provenance": model.provenance,
        "format": to,
        "precision": precision,
        "file": file.name,
        "sha256": _sha256(file),
        "bytes": file.stat().st_size,
        **(
            {"onnx": {"file": "model.onnx", "sha256": _sha256(target / "model.onnx")}}
            if len(files) > 1
            else {}
        ),
        **({"calibration": calibration} if calibration else {}),
        "input": _port(names[0], cut.start, x),
        "outputs": [_port(n, key, values[key]) for n, key in zip(names[1:], cut.ends, strict=True)],
        "network": cut.nodes,
        "python": {"before": cut.before, "after": cut.after},
        **({"left_out": left_out} if left_out else {}),
        **({"weights_of": copied} if (copied := _copied(attached, cut, card)) else {}),
        "check": {**_checked(report, card, x, atol, rtol, diffs), "differ": differ},
        "tools": tools,
    }
    (target / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return ExportResult(target, file, manifest)


def _layers(
    model: GraphModel,
    cut: Cut,
    folder: Path,
    target: Path,
    inputs: dict[str, Any],
    expected: dict[str, Any],
    x: torch.Tensor,
    *,
    blocks: bool,
    atol: float,
    rtol: float,
    rebuilt: Path,
) -> ExportResult:
    """Write `layers.json` of the network into `target`, after the network built from it and
    from the weights file gave the outputs of the model."""
    from safetensors.torch import save_file

    from tysirai.models import layers
    from tysirai.runs.store import canonical_hash

    card = model.card
    assert card is not None and card.fidelity is not None  # checked by `export`
    net = _Network(model.executor, cut).eval()
    try:
        weights = _weights(model, cut, net, folder, rebuilt)
        found = layers.describe(net, x.clone(), weights.saved, model.executor, weights.changes)
        document: dict[str, Any] = {
            "layers": layers.SCHEMA,
            "model": f"{card.name}@{card.version}",
            "graph": canonical_hash(json.loads(model.document.to_json())),
            "made_with": {
                "torch": metadata.version("torch"),
                "tysirai": _tysirai_version(),
                **found.packages,
            },
            "weights": weights.files,
            "inputs": [{**one, "value": cut.start} for one in found.inputs],
            "outputs": [
                {**one, "value": key} for one, key in zip(found.outputs, cut.ends, strict=True)
            ],
            "python": {"before": cut.before, "after": cut.after},
            "constants": found.constants,
            "operations": found.operations,
            "left_out": found.left_out,
        }
        # what a reader of the file gets, not what is in memory
        read = json.loads(json.dumps(document, allow_nan=False))
    except layers.LayersError as exc:
        raise ExportError(str(exc)) from exc

    def network(batch: np.ndarray) -> list[np.ndarray]:
        given = {**weights.tensors, "constants": found.tensors}
        return [out.numpy() for out in layers.run(read, given, torch.from_numpy(batch))]

    report, diffs, _ = _passed(model, cut, inputs, expected, network, card, atol, rtol)
    if found.batch:
        first = {k: v[:1] for k, v in inputs.items()}
        alone = {k: v[:1] for k, v in expected.items()}
        _passed(model, cut, first, alone, network, card, atol, rtol)
    document["check"] = _checked(report, card, x, atol, rtol, diffs)
    target.mkdir(parents=True, exist_ok=True)
    if found.tensors:
        save_file(found.tensors, target / layers.CONSTANTS)
        document["weights"]["constants"] = {
            "file": layers.CONSTANTS, "sha256": _sha256(target / layers.CONSTANTS)
        }  # fmt: skip
    if blocks:
        save_file(_block_outputs(model, cut, x[:1]), target / BLOCKS)
    file = target / layers.FILE
    file.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    return ExportResult(target, file, document)


def _hub_nodes(model: GraphModel) -> dict[str, HubEncoder]:
    """The nodes whose weights are a file of another repository."""
    from tysirai.nodes.hub import HubEncoder

    nodes = {name: model.executor.node(name) for name in model.executor.order}
    return {name: node for name, node in nodes.items() if isinstance(node, HubEncoder)}


def _outside_nodes(model: GraphModel) -> dict[str, HubEncoder | _Library]:
    """`_hub_nodes`, and the nodes of a model of another library whose weights stay there."""
    from tysirai.nodes.library import _Library

    nodes = {name: model.executor.node(name) for name in model.executor.order}
    library = {n: x for n, x in nodes.items() if isinstance(x, _Library) and x.net is None}
    return {**_hub_nodes(model), **library}


def _left_out(model: GraphModel, cut: Cut) -> list[str]:
    """The nodes outside `cut` that run a network of their own, such as a detector in OpenCV."""
    found = []
    for name in (*cut.before, *cut.after):
        size = getattr(model.executor.node(name), "external_size", None)
        if size is not None and size()["weights_bytes"]:
            found.append(name)
    return found


def _copied(
    attached: Mapping[str, HubEncoder | _Library], cut: Cut, card: ModelCard
) -> list[dict[str, Any]]:
    """Where the weights in the file come from that are not of the repository of the model."""
    licenses = {(e.repository, e.revision): e.license for e in card.external}
    found = []
    for name in (n for n in cut.nodes if n in attached):
        node: Any = attached[name]
        source = getattr(node, "source", None) or {
            "repository": node.model_id,
            "commit": node.revision,
            "files": {node.file: node.sha256},
        }
        where = {key: source[key] for key in ("repository", "commit", "files")}
        where["license"] = licenses.get((where["repository"], where["commit"]))
        found.append({"node": name, **where})
    return found


@dataclass
class _Weights:
    """The weights files that `layers.json` names."""

    files: dict[str, Any] = field(default_factory=dict)
    """What the file says of each, by its short name."""
    tensors: dict[str, dict[str, torch.Tensor]] = field(default_factory=dict)
    saved: dict[str, str] = field(default_factory=dict)
    """The place of a tensor of the network, as `file:name`."""
    changes: dict[str, Change] = field(default_factory=dict)
    """The tensors that are computed from one of a file."""

    def add(
        self, name: str, file: str, sha256: str, tensors: dict[str, torch.Tensor], key: str | None
    ) -> None:
        self.files[name] = {"file": file, "sha256": sha256, **({"key": key} if key else {})}
        self.tensors[name] = tensors

    def match(
        self,
        names: list[str],
        held: dict[str, tuple[str, torch.Tensor]],
        made: dict[str, tuple[str, Callable[[torch.Tensor], torch.Tensor]]] | None = None,
    ) -> None:
        """Find each tensor of `held` (its place in the network, its name and its values) in the
        files `names`. It is found by its values, so its name is right whatever is renamed at
        loading. `made` has the tensors that are computed at loading (`HubEncoder.changes`)."""
        from tysirai.models.layers import Change, LayersError

        pool = {f"{n}:{key}": t for n in names for key, t in self.tensors[n].items()}
        by_shape: dict[Any, list[str]] = {}
        for ref, tensor in pool.items():
            by_shape.setdefault(tensor.shape, []).append(ref)
        used: set[str] = set()
        for target, (name, value) in held.items():
            if name in (made or {}):
                source, make = (made or {})[name]
                ref = f"{names[0]}:{source}"
                self.changes[target] = Change(ref, pool[ref].float(), make)
            else:
                # the same values can stand under several names: the closest name first
                alike = sorted(by_shape.get(value.shape, ()), key=lambda r: -_common_end(r, name))
                found = next((r for r in alike if _equal(pool[r], value)), None)
                if found is not None:
                    self.saved[target] = ref = found
                elif value.numel() < 2 or bool((value == value.flatten()[0]).all()):
                    continue  # its first value, which no file has: a constant
                elif (part := _part(pool, value)) is not None:
                    ref, make = part
                    self.changes[target] = Change(ref, pool[ref].float(), make)
                else:
                    raise LayersError(
                        f"{name} is changed at loading, and how is not described (a node says it "
                        "with `changes`)"
                    )
            used.add(ref)
        for name in names:
            kinds = {pool[r].dtype for r in used if r.startswith(f"{name}:")}
            if any(k.is_floating_point and k != torch.float32 for k in kinds):
                self.files[name]["read_as"] = "float32"


def _part(
    pool: dict[str, torch.Tensor], value: torch.Tensor
) -> tuple[str, Callable[[torch.Tensor], torch.Tensor]] | None:
    """The tensor that `value` is an equal part of, such as the query of a joint `qkv`."""
    for ref, whole in pool.items():
        if whole.dim() != value.dim():
            continue
        other = [d for d in range(whole.dim()) if whole.shape[d] != value.shape[d]]
        if len(other) != 1 or whole.shape[other[0]] % max(1, value.shape[other[0]]):
            continue
        d, size = other[0], value.shape[other[0]]
        for start in range(0, whole.shape[d] if size else 0, size or 1):
            if _equal(whole.narrow(d, start, size), value):
                return ref, partial(torch.narrow, dim=d, start=start, length=size)
    return None


def _weights(model: GraphModel, cut: Cut, net: nn.Module, folder: Path, rebuilt: Path) -> _Weights:
    """The files with the weights of `net`: `model.safetensors` of `folder`, the original files
    of a rebuild model (its own file is in `rebuilt`), and those that a node reads itself."""
    from safetensors.torch import load_file

    from tysirai.api import _HUB_FILE, _hub_originals
    from tysirai.core.model import WEIGHTS_NAME
    from tysirai.models.layers import HUB, ORIGINAL
    from tysirai.models.remap import WeightMap
    from tysirai.models.safety import load_checkpoint
    from tysirai.nodes.hub import MAX_BIN

    out = _Weights()
    nodes = {n: node for n, node in _hub_nodes(model).items() if n in cut.nodes}
    inside = tuple(f"executor.nodes.{model.executor.keys[n]}.network." for n in nodes)
    spec = None if model.card is None else model.card.build(model.backend).rebuild
    originals = None if (folder / WEIGHTS_NAME).is_file() else _hub_originals(spec)
    if originals is None or spec is None or spec.sources is None or spec.map is None:
        file = (folder if (folder / WEIGHTS_NAME).is_file() else rebuilt) / WEIGHTS_NAME
        out.add("main", WEIGHTS_NAME, _sha256(file), load_file(file), None)
        out.saved = {k: f"main:{n}" for k, n in _saved(net, out.tensors["main"]).items()}
    else:
        key = WeightMap.load(folder / spec.map).key
        paths = iter(originals)
        for source in spec.sources:
            path = folder / source.file if source.file else next(paths)
            tensors = load_checkpoint(path, key=key, module=bool(source.module), max_bytes=MAX_BIN)
            if source.file:
                number = sum(not n.startswith(ORIGINAL) for n in out.files) + 1
                short = "main" if number == 1 else f"main-{number}"
                out.add(short, source.file, source.sha256, tensors, key)
                continue
            found = _HUB_FILE.fullmatch(str(source.url))
            assert found is not None  # checked by _hub_originals
            number = sum(n.startswith(ORIGINAL) for n in out.files) + 1
            out.add(
                f"{ORIGINAL}{number}",
                f"hf:{found[1]}@{found[2]}/{found[3]}",
                source.sha256,
                tensors,
                key,
            )
        ours = tuple(f"executor.nodes.{model.executor.keys[n]}." for n in cut.nodes)
        out.match(
            list(out.files),
            {
                k: (k, t)
                for k, t in net.state_dict().items()
                if k.startswith(ours) and not k.startswith(inside)
            },
        )
    for (name, node), prefix in zip(nodes.items(), inside, strict=True):
        original, short = node.original(), f"{HUB}{name}"
        place = f"hf:{node.model_id}@{node.revision}/{node.file}"
        out.add(short, place, node.sha256, original, getattr(node, "key", None))
        held = node.load().state_dict()
        out.match([short], {prefix + k: (k, t) for k, t in held.items()}, node.changes(original))
    return out


def _common_end(a: str, b: str) -> int:
    """How many parts of two names are equal, from the end."""
    pairs = zip(reversed(a.split(".")), reversed(b.split(".")), strict=False)
    return sum(1 for _ in itertools.takewhile(lambda p: p[0] == p[1], pairs))


def _equal(saved: torch.Tensor, held: torch.Tensor) -> bool:
    first, second = saved.flatten()[:8].to(held.dtype), held.flatten()[:8].cpu()
    return torch.equal(first, second) and torch.equal(saved.to(held.dtype), held.cpu())


def _saved(net: nn.Module, main: dict[str, torch.Tensor]) -> dict[str, str]:
    """The name in the weights file of each parameter and buffer of `net`: tensors that share
    their memory are saved under one of their names."""
    held = net.state_dict(keep_vars=True)
    names = {key: key.removeprefix("executor.") for key in held}
    shared = {
        (held[k].data_ptr(), held[k].shape, held[k].stride()): n
        for k, n in names.items()
        if n in main
    }
    out = {}
    for key, name in names.items():
        t = held[key]
        found = name if name in main else shared.get((t.data_ptr(), t.shape, t.stride()))
        if found is not None:
            out[key] = found
    return out


def _block_outputs(model: GraphModel, cut: Cut, x: torch.Tensor) -> dict[str, torch.Tensor]:
    """The input of the network, and the output of each block and node for it: `node.path` for a
    block, with `@1` for its second call, and `node:port` for a node."""
    from tysirai.models.layers import blocks

    out: dict[str, torch.Tensor] = {"input": x}

    def keep(name: str) -> Callable[..., None]:
        def hook(module: nn.Module, args: Any, given: Any) -> None:
            first = given[0] if isinstance(given, (tuple, list)) else given
            if isinstance(first, torch.Tensor):
                calls = sum(k.partition("@")[0] == name for k in out)
                out[f"{name}@{calls}" if calls else name] = first.detach().clone()

        return hook

    hooks = [m.register_forward_hook(keep(n)) for n, m in blocks(model.executor, cut.nodes)]
    values: dict[str, Any] = {cut.start: x}
    try:
        with torch.no_grad():
            for name in cut.nodes:
                model.executor.step(name, values)
    finally:
        for one in hooks:
            one.remove()
    out |= {k: v for k, v in values.items() if k != cut.start and isinstance(v, torch.Tensor)}
    return {k: v.detach().cpu().clone().contiguous() for k, v in out.items()}


def _checked(
    report: FidelityReport,
    card: Any,
    x: torch.Tensor,
    atol: float,
    rtol: float,
    diffs: dict[str, float],
) -> dict[str, Any]:
    return {
        "equal": report.ok,
        "set": card.fidelity.set,
        "samples": int(x.shape[0]),
        "atol": atol,
        "rtol": rtol,
        "max_abs_diff": diffs,
        "outputs": report.to_dict()["results"],
    }


def load_export(folder: Path, *, trust_code: bool = False) -> GraphModel:
    """The published model of an export folder, with its network replaced by the exported file:
    the nodes before and after it run as in the original (`GraphModel.export` tells the two
    apart). The file and the files of the model must be those of the manifest."""
    from tysirai.api import load

    try:
        manifest = json.loads((folder / MANIFEST).read_text(encoding="utf-8"))
        kind, name, digest = manifest["format"], manifest["file"], manifest["sha256"]
        source = manifest["provenance"]
        start, shape = manifest["input"]["from"], manifest["input"]["shape"]
        ends = [o["from"] for o in manifest["outputs"]]
        names = [manifest["input"]["name"], *(o["name"] for o in manifest["outputs"])]
        network = manifest["network"]
        pinned, files = (source["name"], source["files"]) if source else (None, None)
    except (KeyError, TypeError, ValueError) as exc:
        raise ExportError(f"{MANIFEST} is not a valid export manifest: {exc!r}") from exc
    if manifest.get("export") != "export/1" or kind not in FORMATS or Path(name).name != name:
        raise ExportError(f"{MANIFEST}: not an export/1 of {list(FORMATS)} with a file beside it")
    if pinned is None:
        raise ExportError(
            f"{MANIFEST} names no published model: the export of a local model has no address "
            "to load the original from"
        )
    file = folder / name
    if (found := _sha256(file)) != digest:
        raise ExportError(f"{name}: its SHA-256 is {found}, {MANIFEST} says {digest}")
    model = load(pinned, trust_code=trust_code, backend="torch")  # the build that was exported
    if (model.provenance or {}).get("files") != files:
        raise ExportError(f"{pinned} has other files than the model that was exported")
    cut = find_cut(model.graph, model.executor, start, ends)
    if cut.nodes != network or cut.ends != ends:
        raise ExportError(f"{MANIFEST}: its network is not the one of {pinned} from {start}")
    _want(model, cut)
    if kind == "onnx":
        run = onnx_runner(file, names)
        import onnxruntime  # its GPU builds are other packages: the version is read here

        engine = f"onnxruntime {onnxruntime.__version__}"
    else:
        run = tflite_runner(file, names, shape)
        engine = f"ai-edge-litert {metadata.version('ai-edge-litert')}"
    replace = _replacer(cut, run)
    first = next(n for n in cut.nodes if start in model.graph.nodes[n].inputs.values())
    model.executor.stand_ins = {n: replace if n == first else _skip for n in cut.nodes}
    precision = manifest.get("precision", "float32")  # a folder of v0.1.7 has no such field
    made = kind if precision == "float32" else f"{kind} {precision}"
    model.export = {"format": made, "sha256": digest, "engine": engine}
    return model


def _skip(values: dict[str, Any]) -> None:
    """A node inside the exported file: the first one already gave the outputs of the file."""


def _want(model: GraphModel, cut: Cut) -> None:
    """Ask the nodes for the ends of `cut`: one given by hand may be an output no node is
    asked for."""
    for key in cut.ends:
        node, _, port = key.partition(":")
        built = model.executor.node(node)
        built.wanted = frozenset({*built.wanted, port})


def _replacer(
    cut: Cut, network: Callable[[np.ndarray], list[np.ndarray]]
) -> Callable[[dict[str, Any]], None]:
    """Adds the ends of `cut` to the values, computed by `network` from its start."""

    def replace(values: dict[str, Any]) -> None:
        outs = network(values[cut.start].detach().cpu().numpy())
        for key, out in zip(cut.ends, outs, strict=True):
            values[key] = torch.from_numpy(out)

    return replace


def _values(
    model: GraphModel,
    inputs: dict[str, Any],
    replace: Callable[[dict[str, Any]], None] | None = None,
    cut: Cut | None = None,
) -> dict[str, Any]:
    """Every value of the graph on `inputs`, deterministic; with `replace`, the nodes of
    `cut` are not run and `replace(values)` adds their outputs when they are first needed."""
    from tysirai.models.fidelity import _deterministic

    # text inputs of a fidelity set (questions) are lists of strings: copied, not cloned
    values: dict[str, Any] = {
        k: v.clone() if isinstance(v, torch.Tensor) else list(v) for k, v in inputs.items()
    }
    inside = set(cut.nodes) if cut is not None else set()
    done = False
    with _deterministic():
        for name in model.executor.order:
            if name in inside:
                continue
            if replace is not None and not done and cut is not None:
                reads = set(model.graph.nodes[name].inputs.values())
                if reads & set(cut.ends):
                    replace(values)
                    done = True
            model.executor.step(name, values)
        if replace is not None and not done:
            replace(values)
    return values


def _onnx_export(net: nn.Module, x: torch.Tensor, cut: Cut, file: Path) -> list[str]:
    """Write `net` to `file`; return the ONNX names of its input and outputs."""
    try:
        import onnxscript  # noqa: F401  # the dynamo exporter needs it
    except ImportError as exc:
        raise ImportError(
            "the ONNX export needs onnx and onnxscript: pip install 'tysirai[onnx]'"
        ) from exc
    names = ["input", *(re.sub(r"\W", "_", key) for key in cut.ends)]
    # the trace excludes a batch of 1, which transformers treat apart; `export` checks it alone
    batch = torch.export.Dim("batch", min=2)
    try:  # the exporter prints its progress: keep stdout for the command (--json)
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            program = torch.onnx.export(
                net,
                (x,),
                dynamo=True,
                input_names=names[:1],
                output_names=names[1:],
                dynamic_shapes={"x": {0: batch}},
                verbose=False,
            )
            assert program is not None  # it is one with dynamo=True
            # each node keeps the Python stack that made it, with the paths and the user name of
            # this computer; the file can be published
            for graph in program.model.graphs():
                for node in graph:
                    node.metadata_props.pop("pkg.torch.onnx.stack_trace", None)
            program.save(str(file), external_data=False)
    except Exception as exc:  # the exporter raises many types; name the step that failed
        raise ExportError(f"torch.onnx.export failed: {exc}") from exc
    return names


def _passed(
    model: GraphModel,
    cut: Cut,
    inputs: dict[str, torch.Tensor],
    expected: dict[str, Any],
    network: Callable[[np.ndarray], list[np.ndarray]],
    card: Any,
    atol: float,
    rtol: float,
) -> tuple[FidelityReport, dict[str, float], list[str]]:
    """`_check`, raising `ExportError` when an output differs."""
    report, diffs, differ = _check(model, cut, inputs, expected, network, card, atol, rtol)
    if not report.ok:
        failing = "; ".join(f"{r.name}: {r.detail}" for r in report.failures)
        raise ExportError(f"the exported network changes the outputs: {failing}")
    return report, diffs, differ


def _runs(
    model: GraphModel,
    cut: Cut,
    inputs: dict[str, torch.Tensor],
    expected: dict[str, Any],
    network: Callable[[np.ndarray], list[np.ndarray]],
    card: Any,
    atol: float,
    rtol: float,
) -> tuple[FidelityReport, dict[str, float], list[str]]:
    """`_check` of a file of reduced precision, whose outputs may differ: it must run and give
    finite values where the network does."""
    report, diffs, differ = _check(model, cut, inputs, expected, network, card, atol, rtol)
    if not diffs:  # the run itself failed
        raise ExportError(report.failures[0].detail)
    if broken := [key for key, diff in diffs.items() if not math.isfinite(diff)]:
        raise ExportError(f"the reduced precision gives values that are not finite: {broken}")
    return report, diffs, differ


def _calibration(
    model: GraphModel, cut: Cut, split: str, samples: int, seed: int
) -> tuple[dict[str, Any], Any]:
    """The record of the calibration samples, and their rows."""
    from tysirai.catalog.benchmarks import test_parts
    from tysirai.catalog.scanner import Registry
    from tysirai.data.loaders import read_split, resolve_split
    from tysirai.eval.protocol import scored_by

    dataset, colon, part = split.rpartition(":")
    if not colon or not dataset or not part:
        raise ExportError(f"calibration {split!r}: expected dataset@version:split")
    if len(model.graph.document.inputs) != 1:
        raise ExportError("int8 is made for models with one input, the image")
    registry = Registry()
    source = resolve_split(dataset, part, registry=registry, needs=["image"], stacklevel=4)
    dataset = f"{source.card.name}@{source.card.version}"
    refs = [*test_parts(dataset, part), *scored_by(dataset, part)]
    if refs or part.lower().startswith("test"):
        why = f"tested on by {', '.join(refs)}" if refs else "named as a test split"
        raise ExportError(f"{dataset} {part} is {why}: calibrate on a split that no test uses")
    data = read_split(source, registry)
    if "image" not in data.column_names:
        raise ExportError(f"{dataset} has no media 'image' to calibrate on")
    chosen = sorted(random.Random(seed).sample(range(len(data)), min(samples, len(data))))
    rows = data.select(chosen)
    record = {
        "dataset": dataset, "split": part, "seed": seed, "samples": len(chosen),
        "ids": [str(i) for i in rows["sample_id"]],
    }  # fmt: skip
    return record, rows


def _pixels(model: GraphModel, cut: Cut, rows: Any) -> Iterator[np.ndarray]:
    """What the network reads for each row, a batch of one."""
    from tysirai.eval.prefix import to_tensor

    (name,) = model.graph.document.inputs
    for row in rows:
        values: dict[str, Any] = {name: to_tensor(row["image"])[None]}
        with torch.inference_mode():
            for node in cut.before:
                model.executor.step(node, values)
        yield values[cut.start].cpu().numpy()


def _fp16(source: Path, file: Path) -> None:
    """The weights and the arithmetic in float16; the input and the outputs stay float32."""
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    try:
        onnx.save(convert_float_to_float16(onnx.load(source), keep_io_types=True), file)
    except Exception as exc:  # the converter raises many types
        raise ExportError(f"the conversion to fp16 failed: {exc}") from exc


def _int8(source: Path, file: Path, name: str, pixels: Iterator[np.ndarray]) -> None:
    """Static quantization of ONNX Runtime, with one scale per channel of the weights. Operators
    without an int8 version (LSTM) stay in float32. In a network with layer normalization, only
    convolutions and matrix products are converted: with all the operators, the default, the
    outputs of a vision transformer are lost."""
    import onnx
    from onnxruntime.quantization import CalibrationDataReader, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def get_next(self) -> dict[str, np.ndarray] | None:
            batch = next(pixels, None)
            return None if batch is None else {name: batch}

    ready = file.with_name("prepared.onnx")
    try:
        quant_pre_process(str(source), str(ready))
        norms = any(n.op_type == "LayerNormalization" for n in onnx.load(ready).graph.node)
        only = ["Conv", "Gemm", "MatMul"] if norms else None  # None: every operator it can
        quantize_static(
            str(ready), str(file), Reader(), op_types_to_quantize=only, per_channel=True
        )
    except Exception as exc:  # the quantizer raises many types
        raise ExportError(f"the conversion to int8 failed: {exc}") from exc


def onnx_runner(file: Path | bytes, names: list[str]) -> Callable[[np.ndarray], list[np.ndarray]]:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError("the check needs onnxruntime: pip install 'tysirai[onnx]'") from exc
    source = file if isinstance(file, bytes) else str(file)
    session = ort.InferenceSession(source, providers=["CPUExecutionProvider"])
    return lambda x: list(session.run(names[1:], {names[0]: x}))


def _onnx2tf(onnx_file: Path, folder: Path) -> tuple[Path, str]:
    """Convert with onnx2tf, in its own environment; return the float32 file and the
    converter used. The input keeps its layout (`-k`), so the file reads what the ONNX
    file reads."""
    found = shutil.which("onnx2tf")
    uvx = shutil.which("uvx")
    if found is not None:
        command, used = [found], "onnx2tf on the PATH"
    elif uvx is not None:
        command, used = [uvx, "--python", "3.12", "--from", ONNX2TF, "onnx2tf"], ONNX2TF
    else:
        raise ExportError(
            "TensorFlow Lite needs onnx2tf (Python 3.12 or later) in its own environment: "
            "uv tool install onnx2tf, or install uv so that uvx runs it"
        )
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "NO_COLOR": "1"}
    # an argument list without a shell: the program is onnx2tf or a pinned uvx, the rest are paths
    done = subprocess.run(
        [*command, "-i", str(onnx_file), "-o", str(folder), "-k", "input"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, check=False,
    )  # fmt: skip
    made = folder / f"{onnx_file.stem}_float32.tflite"
    if done.returncode != 0 or not made.is_file():
        tail = re.sub(r"\x1b\[[0-9;]*m", "", (done.stderr or done.stdout)).strip()[-1500:]
        raise ExportError(f"onnx2tf failed (exit {done.returncode}): {tail}")
    return made.rename(folder.parent / "model.tflite"), used


def tflite_runner(
    file: Path | bytes, names: list[str], shape: Sequence[Any] | None = None
) -> Callable[[np.ndarray], list[np.ndarray]]:
    """Runs the TensorFlow Lite file one sample at a time: its batch size is 1. With `shape`, its
    input must have it."""
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError as exc:
        raise ImportError("the check needs ai-edge-litert: pip install 'tysirai[tflite]'") from exc
    # the bytes, as a path stays open on Windows
    data = file if isinstance(file, bytes) else file.read_bytes()
    interpreter = Interpreter(model_content=data)
    interpreter.allocate_tensors()
    (given,) = interpreter.get_input_details()
    if shape is not None and list(given["shape"][1:]) != list(shape[1:]):
        raise ExportError(
            f"the TensorFlow Lite input has the shape {list(given['shape'])}, "
            f"the network reads {['batch', *shape[1:]]}"
        )
    found = {d["name"]: d["index"] for d in interpreter.get_output_details()}
    missing = [n for n in names[1:] if n not in found]
    if missing:
        raise ExportError(
            f"the TensorFlow Lite file has no output {missing}; it has {sorted(found)}"
        )

    def run(batch: np.ndarray) -> list[np.ndarray]:
        rows: list[list[np.ndarray]] = [[] for _ in names[1:]]
        for row in batch:
            interpreter.set_tensor(given["index"], row[None].astype(given["dtype"]))
            interpreter.invoke()
            for out, name in zip(rows, names[1:], strict=True):
                out.append(interpreter.get_tensor(found[name]).copy())
        return [np.concatenate(out) for out in rows]

    return run


def _check(
    model: GraphModel,
    cut: Cut,
    inputs: dict[str, torch.Tensor],
    expected: dict[str, Any],
    network: Callable[[np.ndarray], list[np.ndarray]],
    card: Any,
    atol: float,
    rtol: float,
) -> tuple[FidelityReport, dict[str, float], list[str]]:
    """Run the graph with `network` in place of the nodes of `cut` on the fidelity set;
    compare every expected output, and measure the largest difference of each output of
    the network."""
    from tysirai.models.cards import Tolerance
    from tysirai.models.fidelity import FidelityReport, OutputResult, _compare

    diffs: dict[str, float] = {}
    differ: list[str] = []
    reference = _values(model, inputs)
    try:
        got = _values(model, inputs, _replacer(cut, network), cut)
    except Exception as exc:  # a failure of the exported network is a failed check
        report = FidelityReport([OutputResult("<run>", False, f"the export failed: {exc}")])
        return report, diffs, differ
    for key in cut.ends:
        a, b = reference[key].detach().cpu().double(), got[key].double()
        # equal infinities (a masked logit) differ by 0, not by nan
        apart = torch.where(a == b, 0.0, (a - b).abs())
        diffs[key] = float(apart.max()) if a.numel() else 0.0
        if bool((apart > atol + rtol * a.abs()).any()):
            differ.append(key)
    public = {k: got[ref] for k, ref in model.graph.document.outputs.items()}
    report = FidelityReport()
    for output in sorted(expected):
        if output not in public:
            report.results.append(OutputResult(output, False, "not returned by the model"))
            continue
        tol = card.fidelity.tolerances.get(output)
        tol = Tolerance(
            atol=max(atol, tol.atol if tol else 0.0), rtol=max(rtol, tol.rtol if tol else 0.0)
        )
        report.results.append(_compare(output, public[output], expected[output], tol))
    return report, diffs, differ


def _port(name: str, key: str, value: torch.Tensor) -> dict[str, Any]:
    shape: list[Any] = ["batch", *value.shape[1:]]
    return {
        "name": name,
        "from": key,
        "shape": shape,
        "dtype": str(value.dtype).removeprefix("torch."),
    }


def _sha256(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def _tysirai_version() -> str:
    from tysirai import __version__

    return __version__


def _versions() -> dict[str, str]:
    out = {}
    for package in ("tysirai", "torch", "onnx", "onnxscript", "onnxruntime", "ai-edge-litert"):
        try:
            out[package] = _tysirai_version() if package == "tysirai" else metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return out
