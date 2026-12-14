"""Export the network of a published model to ONNX, checked against its fidelity set.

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

The folder gets the ONNX file and `tysirai-export.json`: the model and its provenance, the
input and outputs with the graph values they stand for, the nodes left in Python, the check
and the versions of the tools.

Built on: torch.onnx (the dynamo exporter, with onnxscript), onnx, onnxruntime.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import nn

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from tysirai.core.executor import Executor
    from tysirai.core.graph import Graph
    from tysirai.core.model import GraphModel
    from tysirai.hosts.base import Store
    from tysirai.models.fidelity import FidelityReport

__all__ = ["FORMATS", "MANIFEST", "Cut", "ExportError", "ExportResult", "export", "find_cut"]

FORMATS = ("onnx",)
MANIFEST = "tysirai-export.json"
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
    wanted = list(ends) or [_last_tensor(graph, ref) for ref in graph.document.outputs.values()]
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


def _last_tensor(graph: Graph, ref: str) -> str:
    """From a public output, step back over the nodes whose output is not a tensor."""
    while ":" in ref and graph.output_port(ref).kind != "tensor":
        node = ref.split(":", 1)[0]
        bound = graph.nodes[node].inputs
        if len(bound) != 1:
            raise ExportError(f"{node} gives {ref} from {len(bound)} values: give the ends")
        ref = next(iter(bound.values()))
    return ref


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
    trust_code: bool = False,
    hosts: Sequence[Store] | None = None,
    say: Callable[[str], None] | None = None,
) -> ExportResult:
    """Export the network of model `name` into `out` (default `<name>-<version>-<format>`)
    and check it on the fidelity set of the model."""
    from tysirai.api import fetch, load
    from tysirai.models.fidelity import load_set

    if to not in FORMATS:
        raise ExportError(f"format {to!r}: expected one of {list(FORMATS)}")
    say = say or (lambda message: None)
    model = load(name, hosts=hosts, trust_code=trust_code)
    card = model.card
    if card is None or card.fidelity is None:
        raise ExportError(f"{name}: no card with a fidelity set, so the export cannot be checked")
    folder, _ = fetch(name, hosts=hosts)
    title = f"{card.name}@{card.version}"
    target = (
        Path(out) if out is not None else Path(f"{card.name.split('/')[-1]}-{card.version}-{to}")
    )
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise ExportError(f"{target} is not an empty folder")
    model.eval()
    cut = find_cut(model.graph, model.executor, start, ends)
    say(f"network of {title}: {cut.start} -> {', '.join(cut.ends)} ({len(cut.nodes)} nodes)")
    inputs, expected = load_set(folder / card.fidelity.set)
    values = _values(model, inputs)
    x = values[cut.start]
    if not isinstance(x, torch.Tensor) or x.ndim == 0 or x.shape[0] < 2:
        raise ExportError(f"{cut.start}: expected a batch of at least 2 tensors to trace")
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp) / "model.onnx"
        names = _onnx_export(_Network(model.executor, cut).eval(), x.clone(), cut, file)
        say("checking the export on the fidelity set")
        report, diffs = _check(model, cut, inputs, expected, file, names, card, atol, rtol)
        if not report.ok:
            failing = "; ".join(f"{r.name}: {r.detail}" for r in report.failures)
            raise ExportError(f"the exported network changes the outputs: {failing}")
        target.mkdir(parents=True, exist_ok=True)
        shutil.move(str(file), target / file.name)
    file = target / "model.onnx"
    manifest = {
        "export": "export/1",
        "model": title,
        "provenance": model.provenance,
        "format": to,
        "file": file.name,
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        "input": _port(names[0], cut.start, x),
        "outputs": [_port(n, key, values[key]) for n, key in zip(names[1:], cut.ends, strict=True)],
        "network": cut.nodes,
        "python": {"before": cut.before, "after": cut.after},
        "check": {
            "set": card.fidelity.set,
            "samples": int(x.shape[0]),
            "atol": atol,
            "rtol": rtol,
            "max_abs_diff": diffs,
            "outputs": report.to_dict()["results"],
        },
        "tools": _versions(),
    }
    (target / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return ExportResult(target, file, manifest)


def _values(
    model: GraphModel,
    inputs: dict[str, torch.Tensor],
    replace: Callable[[dict[str, Any]], None] | None = None,
    cut: Cut | None = None,
) -> dict[str, Any]:
    """Every value of the graph on `inputs`, deterministic; with `replace`, the nodes of
    `cut` are not run and `replace(values)` adds their outputs when they are first needed."""
    from tysirai.models.fidelity import _deterministic

    values: dict[str, Any] = {k: v.clone() for k, v in inputs.items()}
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
    batch = torch.export.Dim("batch")
    try:  # the exporter prints its progress: keep stdout for the command (--json)
        with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
            torch.onnx.export(
                net,
                (x,),
                str(file),
                dynamo=True,
                input_names=names[:1],
                output_names=names[1:],
                dynamic_shapes={"x": {0: batch}},
                external_data=False,
                verbose=False,
            )
    except Exception as exc:  # the exporter raises many types; name the step that failed
        raise ExportError(f"torch.onnx.export failed: {exc}") from exc
    return names


def _check(
    model: GraphModel,
    cut: Cut,
    inputs: dict[str, torch.Tensor],
    expected: dict[str, Any],
    file: Path,
    names: list[str],
    card: Any,
    atol: float,
    rtol: float,
) -> tuple[FidelityReport, dict[str, float]]:
    """Run the graph with the exported network on the fidelity set; compare every expected
    output, and measure the largest difference of each output of the network."""
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError("the check needs onnxruntime: pip install 'tysirai[onnx]'") from exc
    from tysirai.models.cards import Tolerance
    from tysirai.models.fidelity import FidelityReport, OutputResult, _compare

    session = ort.InferenceSession(str(file), providers=["CPUExecutionProvider"])
    diffs: dict[str, float] = {}

    def replace(values: dict[str, Any]) -> None:
        x = values[cut.start].detach().cpu().numpy()
        outs = session.run(names[1:], {names[0]: x})
        for key, out in zip(cut.ends, outs, strict=True):
            values[key] = torch.from_numpy(out)

    reference = _values(model, inputs)
    try:
        got = _values(model, inputs, replace, cut)
    except Exception as exc:  # a failure of the exported network is a failed check
        return FidelityReport([OutputResult("<run>", False, f"the export failed: {exc}")]), diffs
    for key in cut.ends:
        a, b = reference[key].detach().cpu().double(), got[key].double()
        diffs[key] = float((a - b).abs().max()) if a.numel() else 0.0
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
    return report, diffs


def _port(name: str, key: str, value: torch.Tensor) -> dict[str, Any]:
    shape: list[Any] = ["batch", *value.shape[1:]]
    return {
        "name": name,
        "from": key,
        "shape": shape,
        "dtype": str(value.dtype).removeprefix("torch."),
    }


def _versions() -> dict[str, str]:
    out = {}
    for package in ("tysirai", "torch", "onnx", "onnxscript", "onnxruntime"):
        try:
            out[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            continue
    return out
