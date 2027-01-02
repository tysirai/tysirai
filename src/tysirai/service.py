"""Service functions: the logic of each command, shared by the entry points.

The Python API, the CLI, the MCP server and the HTTP API call these functions. Each takes plain
arguments and returns a plain value (dict, list, string), and prints nothing. A failure is a
`ServiceError` with the message the CLI prints: `UsageError` for a wrong request (exit code 2 of
the CLI), `ServiceError` for a request that failed (exit code 1). The governance of the MCP
server (roots, trusted graphs, licenses) stays in the MCP server: these functions are not
limited.

Imports are made in the functions, so `import tysirai.service` stays light.
"""

from __future__ import annotations

import functools
import json
import re
import threading
import warnings
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tysirai.core.schema import load_yaml
from tysirai.hosts.names import redact_text

Say = Callable[[str], None] | None


class ServiceError(Exception):
    """A request that failed. `problems` lists the errors when there are several. The text shows
    no credentials of a URL, whatever library wrote it."""

    def __init__(self, message: str, problems: Sequence[str] = ()) -> None:
        super().__init__(redact_text(message))
        self.problems = [redact_text(p) for p in problems]


class UsageError(ServiceError):
    """A wrong request: a malformed name or option, a missing folder."""


class NotFoundError(UsageError):
    """A request for a run, a board or an item that does not exist."""


def _check_bool(name: str, value: Any) -> None:
    """A flag of a front end that sends JSON ("false" is a true string) must be a bool."""
    if not isinstance(value, bool):
        raise UsageError(f"{name} must be true or false, got {value!r}")


@contextmanager
def _raised(
    usage: tuple[type[BaseException], ...] = (), failed: tuple[type[BaseException], ...] = ()
) -> Iterator[None]:
    """Turn the errors of a library call into service errors; `usage` is tested first. A
    catalog that cannot be fetched (offline, for example) is a failure of every call."""
    from tysirai.catalog.source import CatalogUnavailableError

    failed = (*failed, CatalogUnavailableError)
    try:
        yield
    except usage as exc:
        raise UsageError(str(exc) or type(exc).__name__) from exc
    except failed as exc:
        raise ServiceError(str(exc) or type(exc).__name__) from exc


_WARNINGS = threading.Lock()


@contextmanager
def _warnings(into: list[str]) -> Iterator[None]:
    """Collect the warnings of a call as messages, so an entry point shows them after it.
    `catch_warnings` changes the warning state of the whole process, so the calls that collect
    warnings run one at a time."""
    with _WARNINGS, warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            yield
        finally:
            into.extend(str(w.message) for w in caught)


# --- graphs -------------------------------------------------------------------------------


def _untrusted(doc: Any, trust_code: bool) -> str | None:
    """The refusal of a graph that names code outside the registered node types and plain
    `torch.nn` classes, checked before building it: resolving such a type imports it."""
    from tysirai.core.model import untrusted_types
    from tysirai.core.registry import REGISTRY

    risky = [] if trust_code else untrusted_types(doc)
    if not risky:
        return None
    typos = {t: REGISTRY.close_names(t.partition("@")[0]) for t in risky}
    if all("@" in t and close for t, close in typos.items()):  # misspelled names, not code
        return "; ".join(
            f"nodes.{name}.type: unknown node type {spec.type!r}{typos[spec.type]}"
            for name, spec in doc.nodes.items()
            if spec.type in typos
        )
    return (
        f"the graph names code that building it would run: {risky}; "
        f"review it, then pass trust_code (--trust-code) if you trust it{''.join(typos.values())}"
    )


def validate(
    file: Path | dict[str, Any],
    *,
    trust_code: bool = False,
    guard: Callable[[str], None] | None = None,
    part: bool = False,
    shapes: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Check a graph without loading any weight, given by its file or as the document:
    `valid`, `errors`, and `document`, the document migrated to the current schema when it is
    valid. Unless `trust_code`, a graph that names unregistered code is invalid.

    The components of a stack are read by their graph alone; one that cannot be read (offline,
    or not found) is a service error, since the stack is then neither valid nor invalid.
    `guard` is called with the name of each component before it is read, and may refuse it; with
    a guard, the modules of this machine (`tysirai.modules`) are not read. The outputs of a
    `part` of a graph (a module) may have no semantic tag. `shapes` gives the `shape` (without
    the batch) and the optional `dtype` of graph inputs: each node is then run on the `meta`
    device (`tysirai.core.shapes`), and one that does not take the sizes it gets is an error."""
    from tysirai.core.compose import check_stack
    from tysirai.core.graph import Graph, GraphError
    from tysirai.core.schema import SchemaError, parse_document, read_raw
    from tysirai.core.schema.migrate import migrate
    from tysirai.modules import expand

    given = isinstance(file, dict)
    source = "document" if given else str(file)
    try:
        raw = dict(file) if isinstance(file, dict) else read_raw(file)
        migrated, _ = migrate(raw, source=source)
        doc = parse_document(migrated, source=source)
        flat = doc if guard is not None else expand(doc)[0]
        refused = _untrusted(flat, trust_code)
        if refused:
            return {"file": source, "valid": False, "errors": [refused], "document": None}
        if any(spec.type == "graph" for spec in flat.nodes.values()):
            if shapes:
                raise UsageError("shapes are checked for a graph, not for a stack")
            opened = functools.partial(_component, guard=guard)
            check_stack(flat, opened, trust_code=trust_code, part=part)
        else:
            Graph.build(flat, part=part)
            if shapes:
                from tysirai.core.shapes import preview

                try:
                    found = preview(flat, shapes, trust_code=trust_code)
                except ValueError as exc:
                    raise UsageError(str(exc)) from None
                notes = [f"nodes.{n}: {v['note']}" for n, v in found.items() if v["note"]]
                if notes:
                    return {"file": source, "valid": False, "errors": notes, "document": None}
    except (SchemaError, GraphError) as exc:
        return {"file": source, "valid": False, "errors": list(exc.errors), "document": None}
    except OSError as exc:
        raise ServiceError(f"cannot read {file}: {exc}") from exc
    return {"file": source, "valid": True, "errors": [], "document": doc.to_dict()}


def _flat_graph(doc: Any, trust_code: bool) -> Any:
    """The graph of a document as `validate` checks it: modules expanded, and a stack inlined
    with the graphs of its components, without any weight (#683). Raises `ServiceError` for
    unregistered code unless `trust_code`."""
    from tysirai.core.compose import check_stack
    from tysirai.core.graph import Graph, GraphError
    from tysirai.core.schema import SchemaError
    from tysirai.modules import expand

    with _raised(failed=(SchemaError, GraphError)):
        flat = expand(doc)[0]
    refused = _untrusted(flat, trust_code)
    if refused:
        raise ServiceError(refused)
    with _raised(failed=(SchemaError, GraphError)):
        if any(spec.type == "graph" for spec in flat.nodes.values()):
            opened = functools.partial(_component, guard=None)
            return check_stack(flat, opened, trust_code=trust_code)
        return Graph.build(flat)


def _component(name: str, guard: Callable[[str], None] | None) -> Any:
    """The graph of a component of a stack, without its weights."""
    from tysirai.api import read_graph
    from tysirai.core.graph import GraphError
    from tysirai.core.model import IntegrityError
    from tysirai.core.schema import SchemaError
    from tysirai.hosts.base import HostError
    from tysirai.hosts.base import NotFoundError as NotOnHost
    from tysirai.hosts.names import RefError

    if guard is not None:
        guard(name)
    try:
        return read_graph(name)
    except RefError as exc:
        raise GraphError([str(exc)]) from None
    except (NotOnHost, FileNotFoundError) as exc:
        raise NotFoundError(f"the component {name} cannot be read: {exc}") from exc
    except (HostError, IntegrityError, SchemaError, OSError) as exc:
        raise ServiceError(f"the component {name} cannot be read: {exc}") from exc


LAYERS = (
    "Linear", "Conv2d", "BatchNorm2d", "LayerNorm", "ReLU", "GELU", "Sigmoid", "Dropout",
    "MaxPool2d", "AdaptiveAvgPool2d", "Upsample", "Flatten",
)  # fmt: skip
"""The `torch.nn` layers that the Design tab lists; a graph may name any other one."""


def nodes_list() -> dict[str, Any]:
    """The node types for the Design tab: `nodes`, the registered ones and the `LAYERS`, with
    their ports, arguments, taxonomy role and first line of documentation, and `inputs`, the
    types that an input of a graph may have.
    Every version is given: `face.Align5@1` (one face) is not an older `face.Align5@2`."""
    import inspect

    from tysirai.core.graph import input_types
    from tysirai.core.registry import REGISTRY, RegistryError
    from tysirai.core.shapes import DTYPES, input_spec

    nodes = []
    for text in [*REGISTRY.names(), *(f"torch.nn.{name}" for name in LAYERS)]:
        try:
            found = REGISTRY.resolve(text)
        except RegistryError:  # removed
            continue
        cls = found.node_class
        roles = [*found.roles, *cls.roles_for({})]
        args = [
            {
                "name": p.name,
                "type": p.annotation
                if isinstance(p.annotation, str)
                else inspect.formatannotation(p.annotation),
                "required": p.default is p.empty,
                "default": None if p.default is p.empty else to_json(p.default),
            }
            for p in inspect.signature(found.target.__init__).parameters.values()
            if p.name != "self"
            and p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
            and not (found.wraps and p.name in ("device", "dtype"))
        ]
        nodes.append(
            {
                "type": text,
                "doc": (inspect.getdoc(found.target) or "").partition("\n\n")[0].replace("\n", " "),
                "group": "layer" if found.wraps else sorted(roles)[0] if roles else "",
                "inputs": _ports(cls.inputs),
                "outputs": _ports(cls.outputs),
                "args": args,
            }
        )
    inputs = {name: input_spec(name) for name in sorted(input_types())}
    return {"nodes": nodes, "inputs": inputs, "dtypes": list(DTYPES)}


def _ports(ports: Any) -> dict[str, dict[str, Any]]:
    return {k: {"type": p.describe(), "optional": p.optional} for k, p in ports.items()}


def design(
    document: dict[str, Any],
    inputs: dict[str, dict[str, Any]] | None = None,
    *,
    part: bool = False,
) -> dict[str, Any]:
    """A graph that is being drawn: `valid` and `errors`, as `validate` gives them, and `nodes`,
    the ports of each node. The ports are given for an unfinished graph too. `valid` is null
    when a component cannot be read (offline, or not found). With `inputs`, the
    `shape` (without the batch) and the `dtype` of the graph inputs by name, a node has
    `shapes` and `dtypes`, those of its outputs, and `note`, what does not fit
    (`tysirai.core.shapes`). `part` is for a module that is being edited: its outputs need no
    semantic tag. A valid graph with modules has `flat`, the graph without them."""
    try:
        report = validate(document, part=part)
        valid, errors = report["valid"], report["errors"]
    except ServiceError as exc:
        valid, errors = None, [str(exc)]
    nodes, slots = document.get("nodes"), document.get("slots")
    slots = slots if isinstance(slots, dict) else {}
    ports = {
        str(name): _node_ports(spec, slots)
        for name, spec in (nodes.items() if isinstance(nodes, dict) else ())
    }
    if inputs is not None:
        for name, seen in _shapes(document, inputs).items():
            ports[name].update(seen)
    answer = {"valid": valid, "errors": errors, "nodes": ports}
    if valid and '"module://' in json.dumps(document):
        answer["flat"] = _flat(document)[0].to_dict()
    return answer


def _flat(document: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """A valid document without its modules, and the graph of each module node."""
    from tysirai.core.schema import load_document
    from tysirai.modules import expand

    return expand(load_document(document))


def _shapes(
    document: dict[str, Any], inputs: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """The shape preview of a graph that names trusted types only; nothing for another."""
    from tysirai.core.graph import GraphError
    from tysirai.core.model import untrusted_types
    from tysirai.core.registry import RegistryError
    from tysirai.core.schema import SchemaError, parse_document
    from tysirai.core.shapes import preview
    from tysirai.modules import is_module, part

    try:  # a graph without an output yet has shapes too
        doc = parse_document({**document, "outputs": document.get("outputs") or {"y": "x:y"}})
        parts = {name: part(name, spec) for name, spec in doc.nodes.items() if is_module(spec)}
        if any(untrusted_types(d) for d in (doc, *parts.values())):
            return {}
    except (SchemaError, GraphError, RegistryError, ImportError):  # the errors of `validate` say it
        return {}
    try:
        return preview(doc, inputs, parts)
    except (SchemaError, GraphError, RegistryError, ImportError):
        return {}
    except ValueError as exc:
        raise UsageError(str(exc)) from exc


def _node_ports(spec: Any, slots: dict[str, Any]) -> dict[str, Any]:
    """The ports of one node; `known` is false when they cannot be told, and `validate` gives
    the reason. No unregistered code is imported."""
    from tysirai.core.graph import Graph, GraphError
    from tysirai.core.model import untrusted_types
    from tysirai.core.registry import REGISTRY, RegistryError
    from tysirai.core.schema import NodeSpec, SchemaError, parse_document
    from tysirai.modules import is_module, part

    unknown = {"known": False, "inputs": {}, "outputs": {}}
    if not isinstance(spec, dict):
        return unknown
    try:
        if spec.get("type") == "graph":
            slot = re.fullmatch(r"\$\{(\w+)\}", str(spec.get("source", "")))
            source = slots.get(slot[1]) if slot else spec.get("source")
            used = NodeSpec(type="graph", source=str(source or "?"), args=spec.get("args") or {})
            if is_module(used):
                return _module_ports(part("n", used))
            inner = _component(str(source or ""), None)
            if untrusted_types(inner):
                return unknown
            graph = Graph.build(inner)
            inputs = {k: graph.input_port(k)[0] for k in inner.inputs}
            outputs = {k: graph.output_port(ref) for k, ref in inner.outputs.items()}
        else:  # alone in a document, so that the schema and the trust rule are the usual ones
            alone = parse_document(
                {
                    "schema": "graph/1",
                    "inputs": {"x": "tensor"},
                    "nodes": {"n": {**spec, "inputs": {}}},
                    "outputs": {"y": "n:y"},
                }
            )
            if untrusted_types(alone):
                return unknown
            cls = REGISTRY.resolve(alone.nodes["n"].type).node_class
            inputs, outputs = dict(cls.inputs), dict(cls.outputs_for(alone.nodes["n"].args))
    except (ServiceError, GraphError, SchemaError, RegistryError, ImportError):
        return unknown
    except (KeyError, TypeError, ValueError):  # arguments that do not fit yet
        return unknown
    return {"known": True, "inputs": _ports(inputs), "outputs": _ports(outputs)}


def _module_ports(inner: Any) -> dict[str, Any]:
    """The ports of a module: those of its nodes that read its inputs and give its outputs."""
    nodes = {name: _node_ports(spec.model_dump(), {}) for name, spec in inner.nodes.items()}
    blank = {"type": "", "optional": False}
    inputs = {k: {"type": kind, "optional": False} for k, kind in inner.inputs.items()}
    for name, spec in inner.nodes.items():
        for port, ref in spec.inputs.items():
            if ref in inputs and port in nodes[name]["inputs"]:
                inputs[ref] = {**nodes[name]["inputs"][port], "optional": False}
    outputs = {}
    for public, ref in inner.outputs.items():
        name, _, port = ref.partition(":")
        outputs[public] = nodes[name]["outputs"].get(port, blank)
    return {"known": True, "inputs": inputs, "outputs": outputs}


def modules_list() -> list[dict[str, Any]]:
    """The modules of this machine: their versions, and the source, documentation and settings
    (with their default values) of the latest one. A file that cannot be read has `error`."""
    from tysirai import modules

    rows: list[dict[str, Any]] = []
    base = modules.root()
    for folder in sorted(base.iterdir()) if base.is_dir() else ():
        if not (numbers := modules.versions(folder.name)):
            continue
        row: dict[str, Any] = {"name": folder.name, "versions": numbers}
        row["source"] = f"{modules.SCHEME}{folder.name}@v{numbers[-1]}"
        try:
            module = modules.read(row["source"])
            row.update(doc=module.doc, settings=module.defaults())
        except modules.ModuleError as exc:
            row["error"] = str(exc)
        rows.append(row)
    return rows


def module_get(name: str, version: int) -> dict[str, Any]:
    """One version of a module: its file, and `defaults`, the values of its settings."""
    from tysirai import modules

    try:
        module = modules.read(f"{modules.SCHEME}{name}@v{version}")
    except modules.ModuleError as exc:
        raise NotFoundError(str(exc)) from exc
    return {**module.to_dict(), "source": module.source, "defaults": module.defaults()}


def module_save(
    name: str, graph: dict[str, Any], settings: dict[str, list[str]], doc: str = ""
) -> dict[str, Any]:
    """Save a graph as the next version of a module (`tysirai.modules`); returns it as
    `module_get`. The slots are filled by their models; parameters and runtime are left out."""
    from tysirai import modules
    from tysirai.core.schema import load_document

    report = validate(graph, part=True)
    if not report["valid"]:
        raise UsageError("the module is not valid", report["errors"])
    document = load_document(graph)
    for spec in document.nodes.values():
        if slot := re.fullmatch(r"\$\{(\w+)\}", spec.source or ""):
            spec.source = document.slots[slot[1]]
    kept = document.model_copy(update={"slots": {}, "params": {}, "runtime": None, "task": None})
    with _raised(usage=(modules.ModuleError,), failed=(OSError,)):
        saved = modules.write(name, kept, settings, doc)
    return module_get(saved.name, saved.version)


def run_image(
    document: dict[str, Any], image: Path, *, device: str | None = None
) -> dict[str, Any]:
    """Run a graph or a stack on one image file: `outputs` (a large tensor is given by its
    shape), the `size` of the image (height, width), the `device`, and the `models` of the
    components. The graph has one input, of type `image`."""
    _check_device(device)
    import torch

    from tysirai.api import build
    from tysirai.core.graph import GraphError
    from tysirai.core.model import UntrustedCodeError
    from tysirai.core.schema import SchemaError
    from tysirai.devices import as_device, default_device
    from tysirai.runtime.sinks import plain

    kinds = document.get("inputs")
    if not isinstance(kinds, dict) or list(kinds.values()) != ["image"]:
        raise UsageError(f"the graph needs one input, of type image, not {kinds}")
    with _raised(
        usage=(SchemaError, GraphError, ValueError),
        failed=(UntrustedCodeError, OSError, RuntimeError, ImportError),
    ):
        pixels = read_image(image, upright=True)
        on = as_device(device or default_device())
        model = build(document).eval().to(on)
        with torch.inference_mode():
            outputs = model(**{next(iter(kinds)): pixels.to(on)})
    return {
        "outputs": {k: plain(to_json(v)) for k, v in outputs.items()},  # NaN is no JSON
        "size": list(pixels.shape[2:]),
        "device": str(on),
        "models": dict(model.components),
    }


MAX_VALUES = 4096
"""A tensor output with more values is returned as its shape and type only (7.7, item 5.2)."""


def to_json(value: Any) -> Any:
    """An output as a JSON value: tensors as lists (or their shape when large)."""
    import torch

    if isinstance(value, torch.Tensor):
        if value.numel() > MAX_VALUES:
            return {"shape": list(value.shape), "dtype": str(value.dtype).removeprefix("torch.")}
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(k): to_json(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_json(v) for v in value]
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return str(value)


def read_image(path: Path, *, upright: bool = False) -> Any:
    """An image file as a uint8 tensor (1, 3, H, W), the input of the image ports; `upright`
    turns a photo as its EXIF orientation says, as a browser shows it."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    from tysirai.data.images import rgb

    with Image.open(path) as image:
        turned = ImageOps.exif_transpose(image) if upright else image
        array = np.asarray(rgb(turned, path.name), dtype=np.uint8)
    return torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0)


def describe(path: Path, *, trust_code: bool = False) -> dict[str, Any]:
    """The public inputs, outputs and parameters of a saved model folder or a graph file:
    `config`, the graph file read, and `slots`. Unless `trust_code`, a graph that names
    unregistered code is refused."""
    from tysirai.core.graph import GraphError
    from tysirai.core.model import CONFIG_NAME, IntegrityError, graph_slots, verify_folder
    from tysirai.core.schema import SchemaError, load_document

    config = path / CONFIG_NAME if path.is_dir() else path
    with _raised(failed=(SchemaError, GraphError, IntegrityError, OSError)):
        if path.is_dir():
            verify_folder(path)  # checksums only; no node is built and no weight is read
        doc = load_document(config)
    graph = _flat_graph(doc, trust_code)
    return {"config": str(config), "slots": [asdict(s) for s in graph_slots(graph)]}


def render(
    file: Path, fmt: str = "dot", output: Path | None = None, *, trust_code: bool = False
) -> dict[str, Any]:
    """Render a graph: `dot` and `mermaid` give `text` (and write it to `output` when given);
    `png` and `svg` need graphviz and give `written`, the image file. Unless `trust_code`, a
    graph that names unregistered code is refused."""
    from tysirai.core.graph import GraphError
    from tysirai.core.schema import SchemaError, load_document

    if fmt not in ("dot", "mermaid", "png", "svg"):
        raise UsageError(f"format: expected dot, mermaid, png or svg, got {fmt!r}")
    with _raised(failed=(SchemaError, GraphError)):
        doc = load_document(file)
    graph = _flat_graph(doc, trust_code)
    if fmt in ("dot", "mermaid"):
        text = graph.to_dot() if fmt == "dot" else graph.to_mermaid()
        if output is not None:
            try:
                output.write_text(text, encoding="utf-8", newline="\n")
            except OSError as exc:
                raise ServiceError(f"cannot write {output}: {exc}") from exc
        return {"text": text, "written": None if output is None else str(output)}
    with _raised(failed=(RuntimeError, OSError)):
        written = graph.render(output or file.with_suffix(f".{fmt}"), fmt=fmt)
    return {"text": None, "written": str(written)}


# --- models -------------------------------------------------------------------------------


def models_get(name: str, *, backend: str | None = None) -> dict[str, Any]:
    """Download a model into the local cache and check its files: `folder`, `name` (resolved
    version), `host`, `revision`, and `warnings`. Of a model with several builds, only `backend`
    is downloaded, by default the one of its card."""
    from tysirai.api import check_model_files, fetch, find_outside
    from tysirai.core.model import verify_folder
    from tysirai.hosts import HostError, IntegrityError
    from tysirai.hosts.names import RefError
    from tysirai.models.cards import build_folder, folder_card

    caught: list[str] = []
    with (
        _raised(usage=(RefError,), failed=(HostError, IntegrityError, OSError, ValueError)),
        _warnings(caught),
    ):
        if (found := find_outside(name, stacklevel=2)) is not None:  # its files are checked
            about, local = found.about, found.about.host == "folder"
            return {
                "folder": str(found.folder),
                "name": None if local else found.name,
                "host": None if local else about.host,
                "revision": about.commit or None,
                "warnings": caught,
            }
        folder, resolved = fetch(name, backend=backend)
        card = folder_card(folder)
        rebuilt = resolved is not None and check_model_files(resolved, card, backend)
        if not rebuilt:  # a rebuild model has no weights here (tysirai models rebuild)
            # the model checksums, without building the model
            verify_folder(build_folder(folder, card, backend))
    record: dict[str, Any] = {"folder": str(folder), "name": None, "host": None, "revision": None}
    if resolved is not None:
        record.update(
            name=f"{resolved.repo}@{resolved.version}",
            host=resolved.host,
            revision=resolved.revision,
        )
    return {**record, "warnings": caught}


def models_save(
    name: str, folder: Path, *, full: bool = False, task: str | None = None
) -> dict[str, Any]:
    """Save a model into the new or empty `folder` (`GraphModel.save_pretrained`): `folder`, `name`
    (with its version or commit), `full` and `warnings`. `task` as for `tysirai.load`."""
    from tysirai.api import load
    from tysirai.hosts import HostError, IntegrityError
    from tysirai.hosts.names import RefError

    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise UsageError(f"{folder} is not an empty folder")
    caught: list[str] = []
    failed = (HostError, IntegrityError, OSError, RuntimeError, ValueError)
    with _raised(usage=(RefError,), failed=failed), _warnings(caught):
        model = load(name, task=task)
        model.save_pretrained(folder, full=full)
    return {"folder": str(folder), "name": model.loaded_from, "full": full, "warnings": caught}


def models_rebuild(name: str, originals: Sequence[Path], *, trust_code: bool = False) -> str:
    """Make the weights of a rebuild model from its original files, into the local cache;
    returns the folder."""
    from tysirai.api import rebuild_model
    from tysirai.hosts import HostError, IntegrityError
    from tysirai.hosts.names import RefError
    from tysirai.models.cards import CardError
    from tysirai.models.remap import RemapError
    from tysirai.models.safety import UnsafeCheckpointError

    failed = (
        CardError, HostError, IntegrityError, RemapError, UnsafeCheckpointError, OSError,
        ValueError, KeyError,
    )  # fmt: skip
    with _raised(usage=(RefError,), failed=failed):
        return str(rebuild_model(name, list(originals), trust_code=trust_code))


def models_check(
    name: str,
    *,
    weights: Path | None = None,
    trust_code: bool = False,
    backend: str | None = None,
) -> dict[str, Any]:
    """Run a model on its fidelity set: `name`, `ok`, `results` (one per output), `warnings` and
    `comparison`, what the card records about the original code (None when it says nothing)."""
    from tysirai.hosts import HostError, IntegrityError
    from tysirai.hosts.names import COMMIT, RefError
    from tysirai.models.cards import CardError
    from tysirai.models.fidelity import FidelityError, check_model

    caught: list[str] = []
    # ValueError: a build that the model does not have
    failed = (
        CardError,
        FidelityError,
        HostError,
        IntegrityError,
        OSError,
        RuntimeError,
        ValueError,
    )
    with _raised(usage=(RefError,), failed=failed), _warnings(caught):
        if COMMIT.fullmatch(name.rpartition("@")[2]) and not Path(name).is_dir():
            raise FidelityError(f"{name}: a model of another library has no fidelity set")
        card, report = check_model(name, trust_code=trust_code, weights=weights, backend=backend)
    made = card.lineage.comparison
    return {
        "name": f"{card.name}@{card.version}",
        **report.to_dict(),
        "warnings": caught,
        "comparison": None if made is None else made.model_dump(mode="json", exclude_none=True),
    }


# --- data ---------------------------------------------------------------------------------


def data_scan(
    paths: Sequence[Path] = (), verify: bool = False, protocol: str | None = None
) -> dict[str, Any]:
    """Recognize copies of the catalog datasets under `paths` (default: `data_roots` of the
    configuration), check their files and record them: `copies`, `damaged` (files changed),
    `lost` (recorded copies no longer found) and `registry`, the file written. `verify` hashes
    every file again, also those whose size and time did not change.

    `protocol` (`age@v2`, or `org/dataset/age@v2`) checks only the files that a protocol of the
    `protocols.yaml` of a dataset needs, and records nothing: `protocol`, and per folder in
    `copies` the files `needed` and `found` of each test set, `missing` and `ready`."""
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.protocols import ProtocolFileError
    from tysirai.catalog.scanner import Registry, ScanError, damaged, scan
    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.catalog.tiers import all_cards
    from tysirai.hosts.config import ConfigError, load_config

    with _raised(
        usage=(ProtocolFileError,),
        failed=(CardError, CatalogUnavailableError, ConfigError, ScanError, OSError, ValueError),
    ):
        roots = list(paths) or [Path(p) for p in load_config().data_roots]
        if not roots:
            raise UsageError("give a folder, or set data_roots in the configuration")
        absent = [str(r) for r in roots if not r.is_dir()]
        if absent:
            raise UsageError(f"not a folder: {', '.join(absent)}")
        if protocol is not None:
            return _scan_protocol(roots, protocol, verify)
        cards = all_cards()
        with Registry.locked() as registry:
            copies = scan(roots, cards, registry, verify=verify)
            lost = registry.update(copies, roots)
            registry.save()
    return {
        "copies": [c.summary() for c in copies],
        "damaged": [c.summary() for c in damaged(copies)],
        "lost": [c.summary() for c in lost],
        "registry": str(registry.path),
    }


def _scan_protocol(roots: Sequence[Path], name: str, verify: bool) -> dict[str, Any]:
    from tysirai.catalog.protocols import find_protocol, needed
    from tysirai.catalog.scanner import Registry, check_listed, listed_folders
    from tysirai.catalog.tiers import list_cards

    source = find_protocol(name, list_cards())
    if source is None:
        raise UsageError(f"no protocols.yaml of a dataset has {name!r}, e.g. org/dataset/age@v2")
    card = source.found.card
    media = set((source.entry.get("inputs") or {}).values())
    if used := media & {a.field for a in card.alternatives.values()}:
        # shortcut: only the official files are checked by protocol
        raise UsageError(
            f"{source.name} reads {', '.join(map(str, used))}: scan without --protocol"
        )
    assert card.listed is not None
    sets = needed(source)
    want = frozenset[str]().union(*sets.values())
    registry = None if verify else Registry()
    copies = []
    for _, listed, folder in listed_folders(list(roots), [(card, card.listed)]):
        # shortcut: nothing is recorded, so a new copy is hashed again by the next scan
        copy, found = check_listed(card, listed, folder, registry, want)
        if found:
            tests = {k: {"needed": len(v), "found": len(v & found)} for k, v in sets.items()}
            copies.append(
                {
                    "root": copy.root,
                    "tests": tests,
                    "needed": len(want),
                    "found": len(want & found),
                    "missing": copy.missing,
                    "changed": copy.changed,
                    "ready": want <= found,
                }
            )
    return {"protocol": source.name, "copies": copies}


def _dataset_split(text: str) -> tuple[str, str]:
    """`NAME@VERSION:SPLIT` as the dataset and its split."""
    name, _, split = text.rpartition(":") if isinstance(text, str) else ("", "", "")
    if not name or not split:
        raise UsageError(f"{text!r}: expected DATASET:SPLIT, e.g. tysirai/IC13-STR@v1:test")
    return name, split


def data_overlap(
    left: str, right: str, out: Path, control: str | None = None, max_distance: int = 4
) -> dict[str, Any]:
    """Compare the images of two local splits (`DATASET:SPLIT`) by content and write the
    `overlap/1` report into the new file `out` (`tysirai.data.overlap`). `control` is a split known
    to hold no copy. Returns the report with the pairs counted by level: they can be many, and the
    result of a job is read with the list of jobs."""
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.scanner import ScanError
    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.catalog.tiers import CatalogError
    from tysirai.data.loaders import DataNotFoundError
    from tysirai.data.overlap import compare_splits
    from tysirai.hosts.names import RefError

    out = Path(out)
    first, second = _dataset_split(left), _dataset_split(right)
    third = None if control is None else _dataset_split(control)
    if type(max_distance) is not int or not 0 <= max_distance <= 64:  # HTTP passes any JSON
        raise UsageError("max_distance is a number of bits, 0 to 64")
    if out.exists():  # it may hold a review
        raise UsageError(f"{out} exists; give a new file")
    failed = (
        CardError, CatalogError, CatalogUnavailableError, DataNotFoundError, ScanError,
        ImportError, OSError, ValueError,
    )  # fmt: skip
    with _raised(usage=(RefError,), failed=failed):
        report = compare_splits(*first, *second, control=third, max_distance=max_distance)
        out.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(report, indent=2) + "\n"
        with open(out, "x", encoding="utf-8", newline="\n") as file:  # not one made meanwhile
            file.write(text)
    pairs = {str(level): [p for p in report["pairs"] if p["level"] == level] for level in (1, 2)}
    found = {k: {"pairs": len(v), "left": len({p["left"] for p in v})} for k, v in pairs.items()}
    return {**report, "pairs": found, "out": str(out)}


def data_audit(name: str, others: Sequence[str] = ()) -> dict[str, Any]:
    """What can make a result on a dataset wrong, found in the local copy (`tysirai.data.audit`):
    `findings`, each with its `check`, `level` (`problem` or `note`), `where`, the number of
    `samples`, a `text` and `examples`. `others` are datasets to search for the same files.
    Nothing is changed."""
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.protocols import ProtocolFileError
    from tysirai.catalog.scanner import ScanError
    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.catalog.tiers import CatalogError
    from tysirai.data.audit import audit
    from tysirai.data.loaders import DataNotFoundError
    from tysirai.hosts.names import RefError

    failed = (
        CardError, CatalogError, CatalogUnavailableError, DataNotFoundError, ProtocolFileError,
        ScanError, ImportError, OSError, ValueError,
    )  # fmt: skip
    with _raised(usage=(RefError,), failed=failed):
        return audit(name, others)


def data_make(name: str, source: Path, out: Path, variant: str | None = None) -> dict[str, Any]:
    """Write a variant of a dataset from its official files in the folder `source` into the new
    folder `out`, and record the copy (`tysirai.data.makers`). `variant` can be left out when one
    variant of the card has a maker."""
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.scanner import ScanError
    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.catalog.tiers import CatalogError
    from tysirai.data.makers import MakerError, make_variant
    from tysirai.hosts.integrity import IntegrityError
    from tysirai.hosts.names import RefError

    failed = (
        CardError, CatalogError, CatalogUnavailableError, IntegrityError, MakerError, ScanError,
        OSError,
    )  # fmt: skip
    with _raised(usage=(RefError,), failed=failed):
        return make_variant(name, variant, source, out).summary()


def data_download(
    name: str,
    to: Path,
    yes: bool = False,
    alternative: str | None = None,
    only: Sequence[str] = (),
) -> dict[str, Any]:
    """The archives of a dataset (`org/name@v1`, or a card folder as `file://PATH`) that are not
    in the folder `to` yet; with `yes` they are downloaded and checked against the card
    (`tysirai.data.archives`). `alternative` names data of the card from somebody other than the
    authors, which is then downloaded in place of the official files; without it, the result
    lists the `alternatives`. `only` names some of the archives, where `*` is anything."""
    from tysirai.data import archives

    _check_bool("yes", yes)
    with _archive_errors():
        release = archives.read(name)
        known = {k: v.model_dump(mode="json") for k, v in release.alternatives.items()}
        if alternative is not None:
            release = release.alternative(alternative)
        release = release.only(only) if only else release
        plan = archives.plan_download(release, Path(to))
        if yes:
            archives.download(plan)
    files = {n: {"files": 1, "size": a.size} for n, a in plan.todo.items()}
    if alternative is None:
        return {**_archive_plan(plan, files, yes), "alternatives": known}
    return {**_archive_plan(plan, files, yes), "alternative": known[alternative]}


def data_extract(
    name: str,
    source: Path,
    to: Path | None = None,
    yes: bool = False,
    alternative: str | None = None,
    only: Sequence[str] = (),
) -> dict[str, Any]:
    """The files that the archives in `source` would give in the folder `to` (default:
    `source`), by the `files.yaml` of the card; with `yes` they are written. `alternative` takes
    the archives of an alternative of the card, and `only` some archives by name."""
    from tysirai.data import archives

    _check_bool("yes", yes)
    with _archive_errors():
        target = Path(source if to is None else to)
        release = archives.read(name)
        if alternative is not None:
            release = release.alternative(alternative)
        release = release.only(only) if only else release
        plan = archives.plan_extract(release, Path(source), target)
        if yes:
            archives.extract(plan)
    files = {
        Path(a).name: {"files": len(f), "size": sum(size for *_, size in f)}
        for a, f in plan.todo.items()
    }
    return _archive_plan(plan, files, yes)


@contextmanager
def _archive_errors() -> Iterator[None]:
    from tysirai.catalog.tiers import CatalogError
    from tysirai.data.archives import ArchiveError
    from tysirai.hosts.config import ConfigError
    from tysirai.hosts.names import RefError

    with _raised(usage=(RefError,), failed=(ArchiveError, CatalogError, ConfigError, OSError)):
        yield


def _archive_plan(plan: Any, files: dict[str, Any], done: bool) -> dict[str, Any]:
    return {
        "dataset": plan.release.name,
        "license": plan.release.license,
        "source": plan.release.source,
        "folder": str(plan.folder),
        "todo": files,
        "ready": plan.ready,
        "skipped": plan.skipped,
        "missing": plan.missing,
        "size": plan.size,
        "done": done or not files,
    }


@contextmanager
def _dataset_errors() -> Iterator[None]:
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.protocols import ProtocolFileError
    from tysirai.catalog.scanner import ScanError
    from tysirai.catalog.tiers import CatalogError
    from tysirai.data.loaders import DataNotFoundError
    from tysirai.hosts import HostError
    from tysirai.hosts.config import ConfigError
    from tysirai.hosts.names import RefError

    with _raised(
        usage=(RefError, ProtocolFileError),
        failed=(
            CardError, CatalogError, ConfigError, DataNotFoundError, HostError, ImportError,
            ScanError, OSError, ValueError,
        ),
    ):  # fmt: skip
        yield


def data_init(
    path: str,
    name: str | None = None,
    *,
    version: str = "v1",
    inputs: Sequence[str] = (),
    task: str = "unknown",
    to: Path | None = None,
    subset: str | None = None,
) -> dict[str, Any]:
    """Make a dataset of the user `name` (`org/name`) from the folder or file `path`, which stays
    as it is, or from `hf://datasets/user/name`, which has its own name (`subset` is
    one of its configurations): the data in parquet files and a draft card.
    Gives `dataset`, `card` (the file), `splits`, `inputs` and `labels`."""
    from tysirai.data import own

    with _dataset_errors():
        if path.startswith("hf://"):
            if name is not None or to is not None:
                raise UsageError("a dataset of Hugging Face keeps its name: no name and folder")
            made = own.from_hub(path, download=True, inputs=inputs, subset=subset)
        elif subset is not None:
            raise UsageError("subset: only a dataset of Hugging Face has subsets")
        elif name is None:
            raise UsageError("give the dataset a name, org/name, for example me/photos")
        else:
            made = own.from_files(path, name, version=version, inputs=inputs, task=task, to=to)
    return {
        "dataset": made.ref,
        "card": str(made.found.folder / "card.yaml"),
        "splits": made.splits,
        "inputs": dict(made.card.samples.media),
        "labels": {name: layer.type for name, layer in made.card.layers.items()},
    }


def data_folds(dataset: str, name: str, **rule: Any) -> dict[str, Any]:
    """Divide a dataset by a rule and save the folds as the benchmark `name` (`age/my-5fold@v1`);
    `rule` is that of `Dataset.make_folds`. Gives the size of each part of each fold."""
    from tysirai.catalog.protocols import fold_codes, fold_parts
    from tysirai.data.dataset import open_dataset

    with _dataset_errors():
        made = open_dataset(dataset)
        made.make_folds(name, **rule)
        folds = [
            {
                part: len(fold_codes(made.found, f"{name}#{i}" + f"-{part}" * (part != "test")))
                for part in parts
            }
            for i, parts in enumerate(fold_parts(made.found, name))
        ]
    return {"dataset": made.ref, "benchmark": name, "folds": folds}


def data_publish(
    dataset: str, *, public: bool = False, files: bool = False, to: Path | None = None
) -> dict[str, Any]:
    """Publish the card of a dataset with its protocols and folds, and with `files` the data, to
    Hugging Face with the login of the user, or to the folder `to`. Private without `public`."""
    from tysirai.data.dataset import open_dataset

    with _dataset_errors():
        made = open_dataset(dataset)
        address = made.publish(private=not public, data=files, to=to)
    return {"dataset": made.ref, "address": address, "files": files, "private": not public}


def evaluate_suite(name: str, suite: str, **options: Any) -> dict[str, Any]:
    """Evaluate a model on each protocol of a suite; `options` are `device`, `batch_size`, `limit`,
    `trust_code` and `progress`. Gives `suite`, `runs`, `scores` and `average`."""
    from tysirai.eval import suite as module
    from tysirai.eval.evaluator import EvaluationError
    from tysirai.eval.protocol import ProtocolError

    _check_device(options.get("device"))
    _check_positive(batch_size=options.get("batch_size", 64), limit=options.get("limit"))
    with (
        _dataset_errors(),
        _raised(usage=(ProtocolError, module.SuiteError), failed=(EvaluationError, RuntimeError)),
    ):
        made = module.evaluate_suite(name, suite, **options)
    return {
        "suite": made.suite.ref,
        "runs": {one: run.id for one, run in made.runs.items()},
        "scores": made.scores,
        "average": made.average,
    }


def runs_folds(run_ids: Sequence[str], *, name: str | None = None) -> dict[str, Any]:
    """Join the runs of the models of a cross-validation, one for each fold: `id`, `reused`,
    `path` and `metrics`, with the mean and the standard deviation over the folds."""
    from tysirai.runs.combine import CombineError, join_folds
    from tysirai.runs.store import RunError, RunStore

    store = RunStore()
    with _raised(usage=(CombineError,), failed=(RunError, OSError, ValueError)):
        found = []
        for rid in run_ids:
            if (run := store.get(rid)) is None:
                raise UsageError(f"no run {rid} in the run store")
            found.append(run)
        made = join_folds(found, name=name, store=store)
    return {
        "complete": True, "id": made.id, "reused": made.reused, "path": str(made.path),
        "metrics": made.metrics,
    }  # fmt: skip


def data_list() -> list[dict[str, Any]]:
    """The datasets of the catalogs, their terms, and the splits available locally."""
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.scanner import Registry, ScanError
    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.catalog.tiers import list_cards
    from tysirai.hosts.names import RefError

    failed = (CardError, CatalogUnavailableError, ScanError, OSError, ValueError)
    with _raised(usage=(RefError,), failed=failed):
        found = list_cards()
        registry = Registry()
    rows: list[dict[str, Any]] = []
    for name, item in sorted(found.items()):
        card = item.card
        rows.append(
            {
                "name": f"{name}@{card.version}",
                "splits": {k: v.size for k, v in card.splits.items()},
                "layers": {k: v.type for k, v in card.layers.items()},
                "license": card.license.name,
                "allowed_uses": card.governance.allowed_uses,
                "local": sorted(s for s in card.splits if registry.find(name, card.version, s)),
            }
        )
    return rows


def data_prepare(
    name: str,
    field: str,
    *,
    device: str | None = None,
    batch_size: int = 64,
    progress: Say = None,
) -> dict[str, Any]:
    """Make a field that the `protocols.yaml` of a dataset makes from another one (`face`), for
    every sample, and keep it in the cache folder: the numbers of `samples`, of those `made` by
    this call, of those where the model found nothing (`not_found`) and of those without the
    field it is made from (`left_out`), and the `folders`."""
    _check_device(device)
    _check_positive(batch_size=batch_size)
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.scanner import ScanError
    from tysirai.catalog.tiers import CatalogError
    from tysirai.data.fields import prepare
    from tysirai.hosts import HostError, IntegrityError

    failed = (CardError, HostError, ImportError, IntegrityError, LookupError, OSError,
              RuntimeError, ScanError, ValueError)  # fmt: skip
    with _raised(failed=failed):
        try:
            return prepare(name, field, device=device, batch_size=batch_size, progress=progress)
        except CatalogError as exc:
            raise NotFoundError(str(exc)) from exc


def protocol_names(protocol: str) -> list[str]:
    """The protocols to evaluate for `protocol`: one for each label of an entry of a file whose
    target has several labels with their metrics, or `protocol` itself."""
    from tysirai.eval.protocol import protocol_names as names

    with _exchange_errors():
        return names(protocol)


def protocol_check(name: str, *, trust_code: bool = False) -> dict[str, Any]:
    """What a protocol of a dataset gives, `org/dataset/age@v2` or the YAML file of an own one:
    the fields a sample has (`returns`), its `sets` with the number of samples (None when it is
    known only with a copy of the data) and the split of each, for a training recipe, the `scored`
    sets, the protocol of each label (`labels`) when the target has several with metrics, and why
    the data cannot be read (`data`) or a model cannot be evaluated (`evaluate`), None when it can.
    With `trust_code`, the functions of Python files that the protocol names can run."""
    from dataclasses import replace

    from tysirai.catalog.derived import bases, closure, trusting_code
    from tysirai.catalog.protocols import ProtocolFileError, kept_codes, parts_of, test_sets
    from tysirai.catalog.scanner import Registry, ScanError
    from tysirai.data.loaders import DataNotFoundError, read_split, resolve_split
    from tysirai.eval.protocol import (
        ProtocolError,
        find_source,
        load_protocol,
        protocol_names,
        returned,
        split_fields,
    )  # fmt: skip

    with _exchange_errors(), trusting_code(trust_code):
        source = find_source(name)
        if source is None:
            raise NotFoundError(f"no protocols.yaml of a dataset has {name!r}")
        card, fields, sets = source.found.card, returned(source), parts_of(source)
        models, derived = split_fields(source)
        known = {*card.samples.media, *card.layers, *source.fields}
        known |= {a.field for a in card.alternatives.values() if a.field}
        used = [*fields, *(s for spec in closure(fields, derived).values() for s in spec.source)]
        if lost := [field for field in used if field not in known]:
            raise UsageError(f"{source.name}: {card.name} has no field {lost}; it has {[*known]}")
        data, reasons = None, []
        scored: list[str] = []
        protocols = []
        names = protocol_names(name)
        try:
            scored = [*test_sets(source)]
        except ProtocolFileError as exc:
            reasons.append(str(exc))
        for one in names if scored else []:
            try:
                protocol = load_protocol(one)
                if problems := protocol.check_datasets([source.found.catalog]):
                    raise ProtocolError(problems, protocol.ref)
                protocols.append(protocol)
            except (ProtocolError, ProtocolFileError) as exc:
                reasons.append(str(exc))
        needs = {p.target for p in protocols if p.target}
        for field in fields:  # a model makes its field from another one, which must be there
            made = bases([field], derived) & models.keys()
            needs |= {models[m].source for m in made} if made else {field}
        dropped = source.entry["data"].get("missing") == "drop"
        sizes: dict[str, int | None] = dict.fromkeys(sets)
        registry = Registry()
        try:
            for spec in closure(fields, derived).values():
                if spec.apply:
                    spec.make()  # the function is there, and may run
            for key, splits in sets.items():
                found = [
                    resolve_split(
                        f"{card.name}@{card.version}", split, catalogs=[source.found.catalog],
                        needs=needs, missing="drop" if dropped else "error", registry=registry,
                        fields=derived,
                    )
                    for split in splits
                ]  # fmt: skip
                sizes[key] = sum(each.size for each in found)
                classes = [p for p in protocols if p.is_multiclass and key in scored]
                for each in found if classes else []:
                    labels = closure([p.target for p in classes if p.target], derived)
                    rows = read_split(replace(each, fields=labels), registry)  # no media
                    for protocol in classes:  # every label must be a class
                        try:
                            protocol.class_numbers(list(rows[protocol.target]))
                        except ValueError as exc:
                            reasons.append(f"{key}: {exc}")
        except (DataNotFoundError, ScanError, ValueError) as exc:
            data = str(exc)
        if not dropped and all("?" not in split for of in sets.values() for split in of):
            for key, splits in sets.items():  # whole splits: the card knows their sizes
                if sizes[key] is None:
                    sizes[key] = sum(
                        card.splits[split].size
                        if split in card.splits and card.removed is None
                        else len(kept_codes(source.found, split))
                        for split in splits
                    )
    return {
        "protocol": source.name,
        "dataset": f"{card.name}@{card.version}",
        "returns": ["sample_id", *fields],
        "sets": {k: {"samples": sizes[k], "split": v} for k, v in sets.items()},
        "scored": scored,
        "labels": names if names != [name] else [],
        "data": data,
        "evaluate": "; ".join(dict.fromkeys(reasons)) or None,
    }


def protocol_export(name: str, out: Path, yes: bool = False) -> dict[str, Any]:
    """What an export of the protocol `name` (`org/dataset/age@v2`) would have: the `files` with
    their sizes, the `names` of the data (`hidden` or `readable`), the `test_sets`, the `metrics`,
    the `model` of a made field. With `yes` it is written to the zip file `out`."""
    from tysirai.eval import exchange

    _check_bool("yes", yes)
    with _exchange_errors():
        export = exchange.write_export(name, Path(out) if yes else None)
        return {**export.about(), "written": str(out) if yes else None}


def protocol_import(path: Path) -> dict[str, Any]:
    """Read an export into the folder of imported protocols: what `protocol_export` gives, and
    the `folder`, None when the same protocol was known already."""
    from tysirai.eval import exchange

    with _exchange_errors():
        export, folder = exchange.import_protocol(Path(path))
        return {**export.about(), "folder": None if folder is None else str(folder)}


@contextmanager
def _exchange_errors() -> Iterator[None]:
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.protocols import ProtocolFileError
    from tysirai.catalog.tiers import CatalogError
    from tysirai.eval.exchange import ExchangeError
    from tysirai.eval.protocol import ProtocolError

    failed = (CardError, CatalogError, ExchangeError, OSError, ProtocolError, ProtocolFileError)
    with _raised(failed=failed):
        yield


def data_show(name: str) -> dict[str, Any]:
    """One dataset (`org/name@v2`; without a version, the latest): its `fields`, `splits`,
    `protocols` and `alternatives`, the `copies` that the last scan recorded, the splits that no
    copy has (`absent`) and the commands that get them (`get`). Reads no file of the data."""
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.names import load_names
    from tysirai.catalog.protocols import ProtocolFileError, dataset_entries
    from tysirai.catalog.scanner import Registry, ScanError
    from tysirai.catalog.tiers import CatalogError, find_card
    from tysirai.eval.protocol import ProtocolError, dataset_protocols

    failed = (CardError, ProtocolError, ProtocolFileError, ScanError, OSError, ValueError)
    with _raised(failed=failed):
        try:
            found = find_card(name)
        except CatalogError as exc:
            raise NotFoundError(str(exc)) from exc
        card, names, registry = found.card, load_names(), Registry()
        ref = f"{card.name}@{card.version}"
        entries, made = dataset_entries(found)
        of_catalog = dataset_protocols(_catalog_protocols().values(), names)
        absent = [s for s in card.splits if not registry.find(card.name, card.version, s)]
    others = card.alternatives
    fields: list[dict[str, Any]] = [
        {"name": key, "type": kind, "from": "card"} for key, kind in card.samples.media.items()
    ]
    for key, layer in card.layers.items():
        fields.append(
            {"name": key, "type": layer.type, "from": "card", "sensitive": layer.is_sensitive}
        )
    for key, listed in card.alternative_lists.items():
        fields.append(
            {
                "name": others[key].field,
                "type": "image",
                "from": f"alternative {key}",
                "samples": len(listed.samples),
            }
        )
    for key, about in made.items():
        fields.append(
            {
                "name": key,
                "type": "image",
                "from": f"field {about.get('from')}",
                "by": about.get("model") or about.get("graph") or about.get("apply"),
            }
        )
    copies = [
        {
            "variant": copy.variant,
            "root": copy.root,
            "there": Path(copy.root).is_dir(),
            "splits_ok": copy.splits_ok,
            "missing": len(copy.missing),
            "changed": len(copy.changed),
            "scanned": copy.scanned,
        }
        for copy in registry.copies.values()
        if copy.name in names.all(card.name) and copy.version == card.version
    ]
    here = {c["variant"] for c in copies if c["there"] and not c["missing"] and not c["changed"]}
    get = []
    if absent and card.files is not None and card.files.archives:
        get.append(f"tysirai data download {ref} --to FOLDER")
    for key, item in others.items():
        if key not in here and item.archives:
            get.append(f"tysirai data download {ref} --alternative {key} --to FOLDER")
    return {
        "name": ref,
        "title": card.title,
        "status": card.governance.status,
        "license": card.license.name,
        "allowed_uses": card.governance.allowed_uses,
        "source": card.acquire.source,
        "splits": {key: split.size for key, split in card.splits.items()},
        "fields": fields,
        "protocols": [
            *({"name": key, "draft": e.get("status") == "draft"} for key, e in entries.items()),
            *(
                {"name": p["name"], "draft": False}
                for p in of_catalog.get(card.name, [])
                if names.same_version(ref, p["dataset"])
            ),
        ],
        "alternatives": {
            key: {"what": item.what, "url": item.url, "here": key in here}
            for key, item in others.items()
        },
        "copies": copies,
        "absent": absent,
        "get": get,
    }


# --- evaluation and training --------------------------------------------------------------


def _check_device(device: str | None) -> None:
    """Refuse a device name that PyTorch does not know, as a usage error."""
    if device is None:
        return
    from tysirai.devices import as_device

    try:
        as_device(device)
    except (RuntimeError, ValueError) as exc:
        raise UsageError(
            f"unknown device {device!r}: use cpu, cuda, npu, xpu or mps, with an index if "
            "there are several (cuda:1)"
        ) from exc


def _check_positive(**values: int | None) -> None:
    """Refuse a count below 1 (`limit=0`, `batch_size=-1`) as a usage error, before any model
    is loaded (#688); `None` is no value."""
    wrong = [k for k, v in values.items() if v is not None and v < 1]
    if wrong:
        raise UsageError(f"{' and '.join(wrong)} must be at least 1")


def evaluate(
    name: str,
    protocol: str,
    *,
    device: str | None = None,
    batch_size: int = 64,
    limit: int | None = None,
    trust_code: bool = False,
    datasets: Sequence[str] | None = None,
    overrides: dict[str, Any] | None = None,
    shard: tuple[int, int] | None = None,
    allow_withdrawn: bool = False,
    samples: Path | None = None,
    backend: str | None = None,
    corruptions: str | None = None,
    task: str | None = None,
    classes: Mapping[str, str | int] | str | None = None,
    progress: Say = None,
) -> dict[str, Any]:
    """Evaluate a model on a protocol; the run is written to the run store (or reused). Gives
    `id`, `reused`, `path` and `metrics`, or `complete: false` for a shard of a run not complete
    yet. A withdrawn dataset is refused unless `allow_withdrawn`. `samples` is the folder of the
    samples of a generation protocol (`tysirai sample`), kept after the run. `backend` is the
    build of the model, by default the one of its card; `task` is that of `tysirai.load`;
    `classes` are those of a model of another library, as in `tysirai.evaluate`. `corruptions`
    names a set of changes of the images, whose scores are added to the usual ones."""
    _check_device(device)
    _check_positive(batch_size=batch_size, limit=limit)
    from tysirai.api import load
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.scanner import ScanError
    from tysirai.catalog.tiers import CatalogError
    from tysirai.data.loaders import DataNotFoundError, allowing_withdrawn
    from tysirai.eval.evaluator import EvaluationError, refuse_problems
    from tysirai.eval.evaluator import evaluate as run_evaluation
    from tysirai.eval.protocol import ProtocolError, load_protocol
    from tysirai.hosts import HostError, IntegrityError
    from tysirai.hosts.names import RefError
    from tysirai.runs.store import RunError

    failed = (
        CardError, CatalogError, DataNotFoundError, EvaluationError, HostError,
        ImportError, IntegrityError, RunError, ScanError, OSError, RuntimeError, ValueError,
    )  # fmt: skip
    _check_bool("allow_withdrawn", allow_withdrawn)
    with (
        _raised(usage=(RefError, ProtocolError), failed=failed),
        allowing_withdrawn(allow_withdrawn),
    ):
        model: Any = name
        if backend is not None or task is not None:
            asked = load_protocol(protocol)  # refused before the model is downloaded
            asked = asked.subset(list(datasets)) if datasets else asked
            refuse_problems(asked.corrupted(corruptions) if corruptions else asked)
            model = load(
                name, trust_code=trust_code, overrides=overrides, backend=backend, task=task
            )
            overrides = None  # they are in the model
        run = run_evaluation(
            model, protocol, device=device, batch_size=batch_size, limit=limit,
            trust_code=trust_code, progress=progress,
            datasets=list(datasets) if datasets else None, overrides=overrides or None,
            shard=shard, samples=samples, corruptions=corruptions, classes=classes,
        )  # fmt: skip
    if run is None:  # a shard, the run not complete yet
        return {"complete": False}
    return {
        "complete": True, "id": run.id, "reused": run.reused, "path": str(run.path),
        "metrics": run.metrics,
    }  # fmt: skip


def check_evaluation(
    name: str,
    protocol: str,
    *,
    device: str | None = None,
    batch_size: int = 64,
    limit: int | None = None,
    trust_code: bool = False,
    datasets: Sequence[str] | None = None,
    overrides: dict[str, Any] | None = None,
    allow_withdrawn: bool = False,
    backend: str | None = None,
    corruptions: str | None = None,
    task: str | None = None,
    classes: Mapping[str, str | int] | str | None = None,
) -> list[dict[str, Any]]:
    """Check an evaluation before it runs: one entry per check, as `doctor`, with the status
    `not checked` too. Nothing is downloaded and no run is written."""
    from tysirai.check import check_evaluation as check
    from tysirai.data.loaders import allowing_withdrawn

    _check_positive(batch_size=batch_size, limit=limit)
    with allowing_withdrawn(allow_withdrawn):
        checks = check(
            name, protocol, device=device, batch_size=batch_size, limit=limit,
            trust_code=trust_code, datasets=datasets, overrides=overrides, backend=backend,
            corruptions=corruptions, task=task, classes=classes,
        )  # fmt: skip
    return [asdict(c) for c in checks]


def evaluate_checkpoints(
    out: Path,
    protocol: str,
    *,
    every: int = 1,
    allow_test: bool = False,
    device: str | None = None,
    batch_size: int = 64,
    limit: int | None = None,
    trust_code: bool = False,
    progress: Say = None,
) -> list[dict[str, Any]]:
    """Evaluate the checkpoints of a training folder on a protocol, one row per checkpoint. A
    protocol that is not on validation splits only is refused unless `allow_test`."""
    _check_device(device)
    _check_positive(batch_size=batch_size, limit=limit, every=every)
    _check_bool("allow_test", allow_test)
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.scanner import ScanError
    from tysirai.catalog.tiers import CatalogError
    from tysirai.data.loaders import DataNotFoundError
    from tysirai.eval.protocol import ProtocolError
    from tysirai.hosts.names import RefError
    from tysirai.train.progress import evaluate_checkpoints as run_all

    failed = (CardError, CatalogError, DataNotFoundError, ScanError, OSError, RuntimeError,
              ValueError)  # fmt: skip
    with _raised(usage=(RefError, ProtocolError, FileNotFoundError), failed=failed):
        return run_all(
            out, protocol, every=every, allow_test=allow_test, device=device,
            batch_size=batch_size, limit=limit, trust_code=trust_code, progress=progress,
        )  # fmt: skip


def benchmark_latency(
    name: str,
    protocol: str = "str/benchmark@v1",
    dataset: str | None = None,
    *,
    n: int = 200,
    warmup: int = 10,
    repeats: int = 2,
    batch_size: int = 1,
    device: str | None = None,
    trust_code: bool = False,
) -> dict[str, Any]:
    """Time a model on a text or image classification protocol: latency, throughput and peak
    memory."""
    _check_device(device)
    _check_positive(batch_size=batch_size, repeats=repeats)
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.scanner import ScanError
    from tysirai.catalog.tiers import CatalogError
    from tysirai.data.loaders import DataNotFoundError
    from tysirai.eval.evaluator import EvaluationError
    from tysirai.eval.latency import benchmark_latency as time_model
    from tysirai.eval.protocol import ProtocolError
    from tysirai.hosts import HostError, IntegrityError
    from tysirai.hosts.names import RefError

    failed = (
        CardError, CatalogError, DataNotFoundError, EvaluationError, HostError,
        IntegrityError, ScanError, OSError, RuntimeError,
    )  # fmt: skip
    with _raised(usage=(RefError, ProtocolError, ValueError), failed=failed):
        result: dict[str, Any] = time_model(
            name, protocol, dataset, n=n, warmup=warmup, repeats=repeats,
            batch_size=batch_size, device=device, trust_code=trust_code,
        )  # fmt: skip
    return result


def export(
    name: str,
    out: Path | None = None,
    *,
    to: str = "onnx",
    start: str | None = None,
    ends: Sequence[str] = (),
    atol: float = 1e-4,
    rtol: float = 1e-4,
    precision: str = "float32",
    calibrate: str | None = None,
    samples: int = 500,
    seed: int = 0,
    blocks: bool = False,
    trust_code: bool = False,
    progress: Say = None,
) -> dict[str, Any]:
    """Export the network of a model (ONNX, TensorFlow Lite, list of layers), checked on its
    fidelity set: `file`, the exported file, and `manifest`."""
    from tysirai.catalog.benchmarks import BenchmarkError
    from tysirai.catalog.scanner import ScanError
    from tysirai.catalog.tiers import CatalogError
    from tysirai.data.loaders import DataNotFoundError
    from tysirai.eval.protocol import ProtocolError
    from tysirai.hosts import HostError, IntegrityError
    from tysirai.hosts.names import RefError
    from tysirai.models.cards import CardError
    from tysirai.models.export import ExportError
    from tysirai.models.export import export as export_model
    from tysirai.models.fidelity import FidelityError

    failed = (
        BenchmarkError, CardError, CatalogError, DataNotFoundError, ExportError, FidelityError,
        HostError, ImportError, IntegrityError, OSError, ProtocolError, RuntimeError,
        ScanError,
    )  # fmt: skip
    with _raised(usage=(RefError,), failed=failed):
        result = export_model(
            name, out, to=to, start=start, ends=tuple(ends), atol=atol, rtol=rtol,
            precision=precision, calibrate=calibrate, samples=samples, seed=seed,
            blocks=blocks, trust_code=trust_code, say=progress,
        )  # fmt: skip
    return {"file": str(result.file), "manifest": result.manifest}


def train(
    recipe: Path,
    out: Path,
    *,
    resume: bool = False,
    stop_after: int | None = None,
    device: str | None = None,
    trust_code: bool = False,
    seed: int | None = None,
    track: str | None = None,
    workers: int = 0,
    allow_withdrawn: bool = False,
    overrides: Mapping[str, Any] | None = None,
    progress: Say = None,
    overfit: int | None = None,
    detect_anomaly: bool = False,
) -> str:
    """Train the model of a recipe (the train extra); returns the folder of the model. A
    withdrawn dataset is refused unless `allow_withdrawn`. `overrides` sets fields of a
    `recipe/1` recipe by their dotted names (`{"optimizer.lr": 0.001}`). `overfit` and
    `detect_anomaly` make a test without a model, as in `tysirai.train`, and return `out`."""
    _check_device(device)
    from pydantic import ValidationError

    from tysirai.core.model import UntrustedCodeError
    from tysirai.data.loaders import DataNotFoundError, allowing_withdrawn
    from tysirai.train.losses import LossError
    from tysirai.train.trainer import TrainingError
    from tysirai.train.trainer import train as train_model

    _check_bool("allow_withdrawn", allow_withdrawn)
    try:
        with (
            _raised(
                usage=(ValidationError, LossError, TrainingError, ValueError),
                failed=(DataNotFoundError, UntrustedCodeError, OSError, RuntimeError),
            ),
            allowing_withdrawn(allow_withdrawn),
        ):
            given: Any = recipe if not overrides else _recipe_with(recipe, overrides)
            folder = train_model(
                given, out, resume=resume, device=device, stop_after=stop_after,
                trust_code=trust_code, progress=progress, seed=seed, track=track,
                workers=workers, overfit=overfit, detect_anomaly=detect_anomaly,
            )  # fmt: skip
    except ImportError as exc:
        extra = "mlflow" if "mlflow" in str(exc) else "train"
        raise UsageError(f"{exc}; install 'tysirai[{extra}]'") from exc
    return str(folder)


def sample(
    name: str,
    out: Path,
    *,
    n: int,
    first_seed: int = 0,
    solver: str | None = None,
    steps: int = 50,
    batch_size: int = 64,
    device: str | None = None,
    resume: bool = False,
    shard: tuple[int, int] | None = None,
    trust_code: bool = False,
    progress: Say = None,
    precision: str = "no",
    condition: Mapping[str, int | Sequence[int]] | None = None,
    guidance: float = 1.0,
    backend: str | None = None,
) -> dict[str, Any]:
    """Draw `n` samples of a generative model into the folder `out` (`tysirai.sampling`)."""
    _check_device(device)
    from tysirai.hosts import HostError, IntegrityError
    from tysirai.hosts.names import RefError
    from tysirai.sampling import sample as draw

    failed = (HostError, ImportError, IntegrityError, OSError, RuntimeError)
    with _raised(usage=(RefError, ValueError), failed=failed):
        return draw(
            name, out, n=n, first_seed=first_seed, solver=solver, steps=steps,
            batch_size=batch_size, device=device, resume=resume, shard=shard,
            trust_code=trust_code, progress=progress, precision=precision, backend=backend,
            condition=condition, guidance=guidance,
        )  # fmt: skip


def check_training(
    recipe: Path,
    out: Path,
    *,
    resume: bool = False,
    device: str | None = None,
    trust_code: bool = False,
    allow_withdrawn: bool = False,
    overrides: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Check a training before it runs, as `check_evaluation`; `out` is not written."""
    from tysirai.check import check_training as check
    from tysirai.data.loaders import allowing_withdrawn

    with _raised(usage=(ValueError,)), allowing_withdrawn(allow_withdrawn):
        checks = check(
            recipe, out, resume=resume, device=device, trust_code=trust_code, overrides=overrides
        )
    return [asdict(c) for c in checks]


def sweep(
    path: Path | None,
    out: Path,
    *,
    devices: Sequence[str] | None = None,
    trust_code: bool = False,
    progress: Say = None,
    show: bool = False,
) -> dict[str, Any]:
    """Train every configuration of a sweep file (`sweep/1`: a recipe and the values of some
    of its fields) into `out`, one process per configuration and one at a time per device;
    complete configurations are skipped. Gives the summary of `out/sweep.json`, with the
    ranking of the configurations. With `show`, only the summary of the last sweep is read, and
    `path` can be None."""
    from tysirai.train.sweep import SweepError, read_summary, run_sweep

    try:
        if show:
            return read_summary(out)
        if path is None:
            raise SweepError("give a sweep file, or `show` to read the last result")
        for device in devices or ():
            _check_device(device)
        if not path.is_file():
            raise UsageError(f"no file {path}")
        return run_sweep(
            path, out, devices=list(devices) if devices else [None], trust_code=trust_code,
            say=progress or (lambda _: None),
        )  # fmt: skip
    except SweepError as exc:
        raise UsageError(str(exc)) from exc
    except OSError as exc:
        raise ServiceError(str(exc)) from exc


def _recipe_with(path: Path, overrides: Mapping[str, Any]) -> Any:
    """The `recipe/1` recipe of `path` with `overrides` set; a usage error for another kind."""
    import yaml

    from tysirai.train.recipe import Recipe

    try:
        kind = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("recipe")
    except (OSError, yaml.YAMLError, AttributeError) as exc:
        raise UsageError(f"{path}: not a recipe ({exc})") from exc
    if kind != "recipe/1":
        raise UsageError(f"{path}: fields are set on a recipe/1 recipe only, not {kind!r}")
    return Recipe.load(path, overrides)


def save_design(document: dict[str, Any], recipe: dict[str, Any]) -> dict[str, str]:
    """Write a drawn graph and the recipe that trains it into a new folder
    `<home>/designs/<id>/` (`TYSIRAI_HOME`): `graph.json` and `recipe.json`. `recipe` is a
    `recipe/1` without `recipe` and `model`. The modules of the graph are inlined. Returns
    the arguments of `train`: `recipe`, and `out`, a folder beside it."""
    from datetime import UTC, datetime
    from uuid import uuid4

    from pydantic import ValidationError

    from tysirai.core.compose import resolve
    from tysirai.core.graph import Graph
    from tysirai.hosts.config import home

    if taken := sorted({"recipe", "model"} & set(recipe)):
        raise UsageError(f"recipe: {taken} are written by the Design tab")
    report = validate(document)
    if not report["valid"]:
        raise UsageError("the graph is not valid", report["errors"])
    flat, parts = _flat(document)
    if any(spec.type == "graph" for spec in flat.nodes.values()):
        raise UsageError(
            "a graph with a published model inside is not trained; draw it from blocks and layers"
        )
    folder = home() / "designs" / f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    # absolute: a relative name would first be looked for in the folder of the server
    whole = {"recipe": "recipe/1", "model": str((folder / "graph.json").resolve()), **recipe}
    try:
        from tysirai.train.recipe import Recipe

        parsed = Recipe.model_validate(whole)
    except ImportError as exc:
        raise UsageError(f"{exc}; install 'tysirai[train]'") from exc
    except ValidationError as exc:
        problems = [f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors()]
        raise UsageError("the recipe is not valid", problems) from exc
    if parsed.loss is None:
        raise UsageError("recipe: the Design tab trains with a loss, not with an objective")
    logits = resolve(parsed.loss.logits, parts)  # an output of a module is that of a node inside
    node, _, port = (logits or "").partition(":")
    nodes = Graph.build(flat.to_dict()).nodes
    if node not in nodes or port not in nodes[node].outputs:
        raise UsageError(f"loss.logits: the graph has no output {parsed.loss.logits}")
    whole["loss"] = {**whole["loss"], "logits": logits}
    folder.mkdir(parents=True)
    for name, content in (
        ("graph.json", flat.to_dict() if parts else document),
        ("recipe.json", whole),
    ):
        (folder / name).write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
    return {"recipe": str(folder / "recipe.json"), "out": str(folder / "train")}


# --- pipelines ----------------------------------------------------------------------------


def run(
    pipeline: Path,
    *,
    stream: bool = False,
    device: str | None = None,
    overrides: dict[str, Any] | None = None,
    slots: dict[str, str] | None = None,
    trust_code: bool = False,
    commands: Iterable[str] | None = None,
    do: Sequence[str] = (),
    place: dict[str, str] | None = None,
    stop: threading.Event | None = None,
    backend: str | None = None,
) -> dict[str, Any]:
    """Run a pipeline file: its source, its graph and its sinks. In `stream` mode, `commands`
    gives the live commands (`pause`, `resume`, `set NODE.ARG VALUE`, pack commands). Returns the
    counts of items read, processed, skipped and paused, and why the run `ended`; a camera that
    stops giving frames is an error. `stop`, when set, ends the run.
    `backend` is the build of every model of the graph."""
    _check_device(device)
    from pydantic import ValidationError

    from tysirai.core.model import UntrustedCodeError
    from tysirai.core.schema import SchemaError
    from tysirai.runtime.pipeline import run as run_pipeline

    if isinstance(do, str):  # one command, not its characters
        do = [do]
    with _raised(
        usage=(SchemaError, ValidationError, ValueError),
        failed=(UntrustedCodeError, OSError, RuntimeError, ImportError),
    ):
        counts: dict[str, Any] = run_pipeline(
            pipeline, stream=stream, device=device, overrides=overrides or {},
            slots=slots or {}, trust_code=trust_code, commands=commands, do=list(do),
            place=place or {}, stop=stop, backend=backend,
        )  # fmt: skip
    return counts


def doctor(
    stack: Path | None,
    *,
    device: str | None = None,
    slots: dict[str, str] | None = None,
    trust_code: bool = False,
    source: str | None = None,
    fps: float | None = None,
    place: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Check this machine and a stack before a run: one check per area, with its `status`
    (ok, warn, fail) and a fix; without a stack, the machine and the versions only. Nothing
    changes, except downloads into the caches."""
    from tysirai.doctor import diagnose

    checks = diagnose(
        stack, device=device, slots=slots or {}, trust_code=trust_code, source=source, fps=fps,
        place=place or {},
    )  # fmt: skip
    return [asdict(c) for c in checks]


# --- runs and boards ----------------------------------------------------------------------


def _named(ref: str | None, asked: str | None) -> bool:
    """Whether `ref` (`name@version`) is the one `asked`: with its version, or any version of a
    name without one; everything matches `None`."""
    return asked is None or (ref is not None and asked in (ref, ref.partition("@")[0]))


def runs_list(
    *,
    dataset: str | None = None,
    model: str | None = None,
    protocol: str | None = None,
    outdated: bool = False,
) -> list[dict[str, Any]]:
    """The runs of the run store; a run that cannot be read has its `error`, and no filter
    leaves it out. `dataset`, `model` (also a model that reused the run) and `protocol` keep the
    runs that used them; a name without a version matches every version, and a renamed dataset is
    found under each of its names. `outdated` keeps the runs with a dataset whose card in the
    catalogs is not the card of the run any more, and adds `cards`: each dataset with `same`,
    `changed` or `unknown` (not in the catalogs)."""
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.names import Names, NamesError, load_names
    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.catalog.tiers import all_cards
    from tysirai.runs.store import RunError, RunStore, canonical_hash

    _check_bool("outdated", outdated)
    now: dict[str, str] = {}
    if outdated:
        with _raised(failed=(CardError, OSError)):
            now = {
                f"{c.name}@{c.version}": canonical_hash(c.model_dump(mode="json"))
                for c in all_cards()
            }
    with _raised(failed=(NamesError, OSError)):
        try:
            names = load_names() if dataset or outdated else Names()
        except CatalogUnavailableError:  # offline: the names as the runs have them
            names = Names()

    def current(ref: str) -> str:
        return ref.replace(ref.partition("@")[0], names.current(ref), 1)

    store = RunStore()
    rows: list[dict[str, Any]] = []
    with _raised(failed=(OSError,)):
        ids = store.ids()
    for rid in ids:
        try:
            found = store.get(rid)
        except (RunError, OSError, ValueError) as exc:  # ValueError: a file that is not JSON
            rows.append({"id": rid, "error": str(exc) or type(exc).__name__})
            continue
        assert found is not None
        used = {d["dataset"]: d["card_sha256"] for d in found.record["identity"]["data"]}
        row = {
            "id": rid,
            "model": found.record["model"]["name"],
            "models": [m.get("name") for m in found.models],  # with the models that reuse it
            "protocol": found.record["protocol"],
            "datasets": list(used),
            "limit": found.record["identity"]["limit"],
            "device": found.record["settings"]["device"],
            "finished": found.record["finished"],
        }
        if not (
            _named(row["protocol"], protocol)
            and any(_named(m, model) for m in row["models"])
            and any(_named(current(d), dataset and current(dataset)) for d in used)
        ):
            continue
        if outdated:
            row["cards"] = {
                d: "unknown" if card is None else "same" if card == sha else "changed"
                for d, sha in used.items()
                for card in [now.get(d) or now.get(current(d))]
            }
            if set(row["cards"].values()) <= {"same"}:
                continue
        rows.append(row)
    return rows


def runs_score(run_id: str, metrics: list[str]) -> dict[str, Any]:
    """Score a stored run again from its predictions with `metrics` of the family of its
    protocol, for example `ece` and `brier` (#696); the model does not run again. The intervals
    are those of the family, as in an evaluation with the first metric as primary (multi-label
    protocols: always the interval of `auroc_mean`, which takes minutes on a large split)."""
    from tysirai.eval.protocol import Protocol, ProtocolError, load_protocol
    from tysirai.eval.scorers import score_records
    from tysirai.runs.store import RunError, RunStore

    if not metrics:
        raise UsageError("name at least one metric")
    with _raised(failed=(RunError, OSError, ValueError)):
        run = RunStore().get(run_id)
    if run is None:
        raise UsageError(f"no run {run_id} in the run store")
    with _raised(failed=(OSError, ValueError)):
        protocol = load_protocol(run.record["protocol"])
    data = protocol.model_dump(exclude_unset=True) | {"metrics": metrics, "primary": metrics[0]}
    if "mae" not in metrics:
        data.pop("by_layers", None)  # the MAE per value of a layer
    try:
        again = Protocol.model_validate(data)
    except (ProtocolError, ValueError) as exc:
        raise UsageError(str(exc)) from exc
    again._folder = protocol._folder
    out: dict[str, Any] = {"id": run.id, "protocol": protocol.ref, "datasets": {}}
    clean: dict[str, Any] = {}
    with _raised(failed=(OSError, ValueError)):
        # a run of `evaluate --datasets` has some of the datasets only
        again = again.subset(list(run.metrics["datasets"]))
        for entry in again.datasets:
            scores, _ = score_records(again, entry, run.predictions(entry.name))
            clean[entry.name], out["datasets"][entry.name] = scores, scores.as_dict()
        if (given := run.metrics.get("corruptions")) is not None:
            out["corruptions"] = _changed_scores(run, again, clean, given)
    return out


def _changed_scores(
    run: Any, protocol: Any, clean: dict[str, Any], given: dict[str, Any]
) -> dict[str, Any]:
    """The scores on the changed images of a run, from its predictions, with the metrics of
    `protocol`; `clean` are those of the images as they are, and `given` is the `corruptions` of
    the metrics of the run."""
    from tysirai.eval.corruptions import Corruption, summary
    from tysirai.eval.protocol import Corruptions
    from tysirai.eval.scorers import score_records

    spec = Corruptions(set=given["set"], levels=given["levels"])
    changed = []
    for entry in protocol.datasets:
        for name, levels in given["datasets"][entry.name]["scores"].items():
            for level in levels:
                change = Corruption(spec.set, name, int(level))
                records = run.predictions(f"{entry.name}@{change}")
                scores, _ = score_records(protocol, entry, records, interval=False)
                changed.append((entry.name, change, scores))
    return summary(protocol.model_copy(update={"corruptions": spec}), clean, changed)


def runs_combine(
    run_ids: Sequence[str],
    *,
    weights: Sequence[float] | None = None,
    name: str | None = None,
    missing: str = "none",
) -> dict[str, Any]:
    """Combine runs of the run store (#961): the mean of their predictions as a run of its own,
    with its scores, those of its members, and the paired difference to the best one."""
    from tysirai.runs import combine as module
    from tysirai.runs.store import RunError, RunStore

    store = RunStore()
    found = []
    with _raised(failed=(RunError, OSError, ValueError)):
        for rid in run_ids:
            if (run := store.get(rid)) is None:
                raise UsageError(f"no run {rid} in the run store")
            found.append(run)
    try:
        made = module.combine_runs(found, weights=weights, name=name, missing=missing, store=store)
        return {**module.summary(made, found), "reused": made.reused}
    except module.CombineError as exc:
        raise UsageError(str(exc), exc.errors) from exc
    except ImportError as exc:  # scipy, for the intervals and the comparison
        raise ServiceError(f'{exc}: pip install "tysirai[report]"') from exc
    except (RunError, OSError, ValueError) as exc:
        raise ServiceError(str(exc) or type(exc).__name__) from exc


def runs_merge(source: Path) -> dict[str, Any]:
    """Copy the complete runs of another store into the run store, and the finished shard files
    of the runs it makes in shards: `copied`, `same`, `conflicts`, `invalid`, `shards`."""
    from tysirai.runs.store import RunStore, merge_runs

    if not source.is_dir():
        raise UsageError(f"not a folder: {source}")
    with _raised(failed=(OSError, RuntimeError)):
        return asdict(merge_runs(RunStore(source), RunStore()))


def board_file(spec: str) -> Path:
    """A board name of the catalog (`str` gives `<catalog>/boards/str.yaml`), or a file."""
    path = Path(spec)
    if path.suffix in (".yaml", ".yml") or path.is_file():
        return path
    from tysirai.catalog.source import core_root

    return core_root() / "boards" / f"{spec}.yaml"


def leaderboard_build(spec: str, out: Path, runs: Sequence[Path] = ()) -> dict[str, Any]:
    """Build a board from the runs of `runs` (default: the run store): one checked run per
    model. Gives `out`, `rows`, `skipped`, and `lower_is_better` and `unit` (the symbol of a
    physical unit, or None) of the primary metric."""
    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.eval.metrics.card import unit_symbol
    from tysirai.eval.protocol import ProtocolError
    from tysirai.hosts.names import RefError
    from tysirai.runs.leaderboard import BoardError, build_board, load_board
    from tysirai.runs.store import RunStore

    with _raised(usage=(BoardError, CatalogUnavailableError, RefError)):
        board = load_board(board_file(spec))
    stores = [RunStore(p) for p in runs] if runs else [RunStore()]
    try:
        report = build_board(board, stores, out)
    except BoardError as exc:  # a ValueError: caught first, with its list of problems
        raise ServiceError(str(exc), exc.errors) from exc
    except (CatalogUnavailableError, ProtocolError, OSError, RuntimeError, ValueError) as exc:
        raise ServiceError(str(exc) or type(exc).__name__) from exc
    return {
        "out": str(report.out),
        "rows": report.rows,
        "skipped": list(report.skipped),
        "lower_is_better": board.primary.lower_is_better,
        "unit": unit_symbol(board.primary.metric),
    }


def report(spec: Path, out: Path, runs: Sequence[Path] = ()) -> list[str]:
    """Write the LaTeX tables of a report specification from the runs of `runs` (default: the
    run store); returns the paths of the files."""
    from tysirai.eval.protocol import ProtocolError
    from tysirai.hosts.names import RefError
    from tysirai.runs.report import ReportError, build_report, load_report
    from tysirai.runs.store import RunStore

    with _raised(usage=(ReportError,)):
        loaded = load_report(spec)
    stores = [RunStore(p) for p in runs] if runs else [RunStore()]
    try:
        return [str(p) for p in build_report(loaded, stores, out)]
    except ReportError as exc:  # a ValueError: caught first, with its list of problems
        raise ServiceError(str(exc), exc.errors) from exc
    except ImportError as exc:  # rapidfuzz, when published predictions are scored again
        raise ServiceError(f'{exc}: pip install "tysirai[report]"') from exc
    except (ProtocolError, RefError, OSError, RuntimeError, ValueError) as exc:
        raise ServiceError(str(exc) or type(exc).__name__) from exc


def compare(
    run_ids: Sequence[str],
    *,
    metric: str | None = None,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
    latex: Path | None = None,
    runs: Sequence[Path] = (),
) -> dict[str, Any]:
    """Paired differences, intervals and tests between runs of one protocol (#695), from the
    run store (or the stores of `runs`); with `latex`, the table is also written there."""
    from tysirai.eval.protocol import ProtocolError
    from tysirai.runs import compare as module
    from tysirai.runs.store import RunError, RunStore

    if not 0.5 < confidence < 1 or resamples < 100:
        raise UsageError("confidence is between 0.5 and 1, and resamples at least 100")
    stores = [RunStore(p) for p in runs] if runs else [RunStore()]
    found = []
    with _raised(failed=(RunError, OSError, ValueError)):
        for rid in run_ids:
            run = next((r for s in stores if (r := s.get(rid)) is not None), None)
            if run is None:
                raise UsageError(f"no run {rid} in the run store")
            found.append(run)
    try:
        result = module.compare_runs(
            found, metric=metric, confidence=confidence, resamples=resamples, seed=seed
        )
    except module.CompareError as exc:
        raise UsageError(str(exc), exc.errors) from exc
    except (ProtocolError, OSError, ValueError) as exc:
        raise ServiceError(str(exc) or type(exc).__name__) from exc
    if latex is not None:
        with _raised(failed=(OSError,)):
            latex.write_text(module.latex(result), encoding="utf-8", newline="\n")
        result["latex"] = str(latex)
    return result


def score_file(
    path: Path, protocol: str, *, name: str | None = None, progress: Say = None
) -> dict[str, Any]:
    """Score a prediction file made outside TysirAI on a single-label or text protocol (#705),
    with the labels of the local copies; the run goes to the run store."""
    from tysirai.catalog.scanner import ScanError
    from tysirai.eval.evaluator import EvaluationError
    from tysirai.eval.from_file import FileScoringError
    from tysirai.eval.from_file import score_file as score
    from tysirai.eval.protocol import ProtocolError
    from tysirai.runs.store import RunError

    if not path.is_file():
        raise UsageError(f"no file {path}")
    try:
        run = score(path, protocol, name=name, say=progress or (lambda _: None))
    except FileScoringError as exc:
        raise UsageError(str(exc), exc.errors) from exc
    except (
        ProtocolError, ScanError, EvaluationError, RunError, LookupError, OSError, ValueError
    ) as exc:  # fmt: skip
        raise ServiceError(str(exc) or type(exc).__name__) from exc
    return {"id": run.id, "reused": run.reused, **run.metrics}


# --- catalog ------------------------------------------------------------------------------


def catalog_status(*, latest: bool = True) -> dict[str, Any]:
    """The catalog setting, the version in use and, with `latest`, the latest version (or
    `latest_error`)."""
    from tysirai.catalog.source import status
    from tysirai.hosts.names import RefError

    with _raised(usage=(RefError,)):
        report: dict[str, Any] = status(latest=latest)
    return report


def catalog_refresh() -> str:
    """Fetch the latest version of the catalog (or the pinned one) and use it from now on;
    returns the version in use."""
    from tysirai.catalog.source import CatalogUnavailableError, core_root, in_use
    from tysirai.hosts.names import RefError

    with _raised(usage=(RefError,), failed=(CatalogUnavailableError,)):
        core_root(refresh=True)
    return str(in_use())


def run_details(run_id: str) -> dict[str, Any]:
    """One run of the run store: `id`, `path`, its `record` and its `metrics`."""
    from tysirai.runs.store import RunError, RunStore

    store = RunStore()
    with _raised(failed=(OSError,)):
        known = run_id in store.ids()  # a plain id of the store: no path reaches outside it
    if not known:
        raise NotFoundError(f"no run {run_id} in the run store")
    with _raised(failed=(RunError, OSError, ValueError)):
        found = store.get(run_id)
    if found is None:
        raise NotFoundError(f"no run {run_id} in the run store")
    return {
        "id": found.id,
        "path": str(found.path),
        "record": found.record,
        "metrics": found.metrics,
    }


def _primary(run_id: str, metric: str) -> dict[str, float | None]:
    """The value of one metric in each group of datasets of a run (`averages` of its metrics);
    empty when the run cannot be read."""
    from tysirai.runs.store import RunError, RunStore

    try:
        found = RunStore().get(run_id)
    except (RunError, OSError, ValueError):
        return {}
    averages = (found.metrics if found is not None else {}).get("averages", {})
    return {group: values.get(metric) for group, values in averages.items() if metric in values}


def board(spec: str) -> dict[str, Any]:
    """A board of the catalog (or a specification file) with the local runs of its models on
    its protocols: `name`, `title`, `protocols`, `primary`, `models`, `runs` (as `runs_list`
    gives them, with `primary`: the value of the primary metric in each group of datasets of
    the run), `missing`, the models without a local run, and `unreadable`, the runs of the
    store that cannot be read."""
    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.hosts.names import RefError
    from tysirai.runs.leaderboard import BoardError, load_board

    with _raised(usage=(RefError,), failed=(CatalogUnavailableError,)):
        path = board_file(spec)
    if not path.is_file():
        raise NotFoundError(f"no board {spec}")
    with _raised(usage=(BoardError,)):
        found = load_board(path)
    refs = [e.ref for e in found.entries]
    rows = runs_list()
    runs = [
        r
        for r in rows
        if "error" not in r
        and r["protocol"] in refs
        and any(m in found.model_names for m in r.get("models") or [r["model"]])
    ]
    covered = {m for r in runs for m in r.get("models") or [r["model"]]}
    runs = [{**r, "primary": _primary(r["id"], found.primary.metric)} for r in runs]
    return {
        "name": found.name,
        "title": found.title,
        "protocols": refs,
        "primary": found.primary.metric,
        "lower_is_better": found.primary.lower_is_better,
        "models": found.model_names,
        "runs": runs,
        "missing": [m for m in found.model_names if m not in covered],
        "unreadable": [r for r in rows if "error" in r],  # runs that may be of this board
    }


# --- search and literature ----------------------------------------------------------------

KINDS = ("model", "dataset", "protocol", "board")

LITERATURE = "tysirai/literature@v3"
"""The version of the literature tables that this release reads: a tag of the dataset repository
on the Hub, moved by the release pull request (CONTRIBUTING.md). The setting `TYSIRAI_LITERATURE`
names another version, `tysirai/literature` for the latest, or an address that is read at each
call and has no version (`https://tysirai.com/literature`, `file:///path/to/build`)."""
STATUSES = ("reproduced", "differs", "not_comparable", "not_on_board", "no_board", "not_covered")
"""The statuses of a reported result after the join with the boards (`literature-table/1`)."""
MAX_REPORTED = 200
"""Reported results in one answer of `literature`; the answer gives the total."""


def _catalog_protocols() -> dict[str, Any]:
    """The protocols of the `protocols/` folders of the catalogs, by name: the extra catalogs
    first, as `load_protocol` searches, so a name is taken from the first."""
    from tysirai.catalog.source import core_root
    from tysirai.catalog.tiers import catalog_dirs
    from tysirai.eval.protocol import Protocol, load_all

    protocols: dict[str, Protocol] = {}
    for each in [*catalog_dirs(core=False), core_root()]:
        for path in sorted((each / "protocols").glob("*/*.yaml")):
            for protocol in load_all(path):
                protocols.setdefault(protocol.ref, protocol)
    return protocols


def _items() -> list[dict[str, Any]]:
    """The searchable records of the catalogs: datasets, protocols, boards and board models."""
    from tysirai.catalog.names import load_names
    from tysirai.catalog.source import core_root
    from tysirai.catalog.tiers import list_cards
    from tysirai.eval.protocol import Protocol, dataset_protocols, protocol_path
    from tysirai.runs.leaderboard import load_board

    root = core_root()
    protocols = _catalog_protocols()
    specs = [load_board(path) for path in sorted((root / "boards").glob("*.yaml"))]
    boards: dict[str, list[str]] = {}
    for spec in specs:
        for entry in spec.entries:
            boards.setdefault(entry.ref, []).append(spec.name)
    of_dataset = dataset_protocols(protocols.values(), load_names())

    items: list[dict[str, Any]] = []
    for found in list_cards().values():
        card = found.card
        items.append(
            {
                "kind": "dataset",
                "name": f"{card.name}@{card.version}",
                "title": card.title,
                "tasks": list(card.tasks),
                "license": card.license.name,
                "protocols": [
                    {**p, "boards": boards.get(p["name"], [])}
                    for p in of_dataset.get(card.name, [])
                ],
            }
        )
    for protocol in protocols.values():
        items.append(
            {
                "kind": "protocol",
                "name": protocol.ref,
                "title": protocol.title,
                "task": protocol.task,
                "datasets": list(dict.fromkeys(e.dataset for e in protocol.datasets)),
                "boards": boards.get(protocol.ref, []),
            }
        )
    for spec in specs:
        refs = [e.ref for e in spec.entries]
        task = protocols[refs[0]].task if refs[0] in protocols else None
        if task is None and protocol_path(refs[0], root).is_file():
            task = Protocol.load(protocol_path(refs[0], root)).task
        items.append(
            {
                "kind": "board",
                "name": spec.name,
                "title": spec.title,
                "protocol": spec.protocol or refs,
                "task": task,
                "models": spec.model_names,
            }
        )
        for model in spec.model_names:  # the models of the boards; `search` adds their licenses
            items.append({"kind": "model", "name": model, "board": spec.name, "task": task})
    return items


def _details(item: dict[str, Any]) -> dict[str, Any]:
    """The full record of a catalog item."""
    from tysirai.catalog.tiers import find_card
    from tysirai.eval.protocol import load_protocol

    if item["kind"] == "dataset":
        card = find_card(item["name"]).card
        return card.model_dump(mode="json", exclude={"variants"})
    if item["kind"] == "protocol":
        return load_protocol(item["name"]).model_dump(mode="json")
    return {}


def model_licenses(name: str) -> tuple[dict[str, str] | None, str | None]:
    """The licenses of the card of a published model, read alone through the current hosts
    (not the weights), and `None`; or `None` and why they could not be read. A model without
    a card has no licenses: it matches no license."""
    import yaml

    from tysirai.api import resolve_ref
    from tysirai.core.model import IntegrityError
    from tysirai.hosts.base import FileReader, HostError, NotFoundError
    from tysirai.hosts.names import RefError, parse_ref
    from tysirai.models.cards import CARD_NAME, CardError, ModelCard

    try:
        ref = parse_ref(name)
        store, resolved = resolve_ref(ref)
        if CARD_NAME not in resolved.files:
            return None, None
        if not isinstance(store, FileReader):
            return None, f"host {store.name!r} reads whole versions only"
        data = store.read_file(resolved, CARD_NAME)
        card = ModelCard.parse(load_yaml(data, name, strict=False), name)
    except yaml.YAMLError:
        return None, "the card is not valid YAML"
    # only the errors that name the model keep their text; the others can hold a path of the
    # host or of its cache, which a search result never gives
    except (RefError, NotFoundError, CardError) as exc:
        return None, str(exc)
    except OSError:
        return None, "the card cannot be read"
    except IntegrityError:
        return None, "the files of the model do not match their record"
    except HostError:
        return None, "the host cannot be read"
    return card.licenses.model_dump(mode="json"), None


def search(
    query: str = "", kind: str | None = None, license: str | None = None
) -> list[dict[str, Any]]:
    """Models, datasets, protocols and boards of the catalogs whose record contains every word
    of `query`, of one `kind`, under `license` (for a model, that of its weights, read from its
    card without the weights; a model whose card cannot be read is listed with the reason)."""
    if kind is not None and kind not in KINDS:
        raise UsageError(f"kind: expected one of {', '.join(KINDS)}, got {kind!r}")
    words = query.lower().split()
    found = []
    for item in _catalog_items():
        if kind is not None and item["kind"] != kind:
            continue
        if not all(w in json.dumps(item).lower() for w in words):
            continue
        if license is not None and item["kind"] == "model":
            licenses, unknown = model_licenses(item["name"])
            if unknown is not None:  # not checked: listed with the reason, not dropped
                found.append({**item, "licenses": None, "licenses_unknown": unknown})
            elif licenses is not None and licenses["weights"].lower() == license.lower():
                found.append({**item, "licenses": licenses})
            continue
        if license is not None and str(item.get("license", "")).lower() != license.lower():
            continue
        found.append(item)
    return found


def catalog_item(name: str) -> dict[str, Any] | None:
    """The record of a dataset, protocol or board of the catalogs, with its `details`; `None`
    when no such item is in the catalogs (a model is read with `describe` or the hosts)."""
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.tiers import CatalogError
    from tysirai.eval.protocol import ProtocolError

    for item in _catalog_items():
        if item["kind"] != "model" and item["name"] == name:
            try:
                return {**item, "details": _details(item)}
            except (
                KeyError,
                CatalogError,
                CardError,
                ProtocolError,
                OSError,
            ) as exc:  # the catalog changed
                # the type only: the message of a protocol error names a local file
                raise ServiceError(
                    f"{name}: its record cannot be read ({type(exc).__name__})"
                ) from exc
    return None


def _catalog_items() -> list[dict[str, Any]]:
    """`_items`, with a catalog that cannot be fetched or read as a service error."""
    from tysirai.catalog.cards import CardError
    from tysirai.catalog.names import NamesError
    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.eval.protocol import ProtocolError
    from tysirai.hosts.names import RefError
    from tysirai.runs.leaderboard import BoardError

    failed = (CatalogUnavailableError, NamesError, CardError, ProtocolError, BoardError, OSError)
    with _raised(usage=(RefError,), failed=failed):
        return _items()


def _literature_file(
    name: str, schema: str, lists: tuple[str, ...] = ("topics",)
) -> dict[str, Any]:
    """A file of the literature tables, checked for its schema and its `lists`, with the
    `version` it was read from, if it has one."""
    import os
    import urllib.request

    base = (os.environ.get("TYSIRAI_LITERATURE") or LITERATURE).rstrip("/")
    version = None
    try:
        if "://" in base:
            with urllib.request.urlopen(f"{base}/{name}", timeout=30) as response:
                doc = json.load(response)
        else:
            folder, version = _literature_version(base)
            doc = json.loads((folder / "tables" / name).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        # the address is a setting of the host: it may hold a path or a token, so it is not given
        raise ServiceError(f"the literature table {name} cannot be read") from exc
    if (
        not isinstance(doc, dict)
        or doc.get("schema") != schema
        or not all(isinstance(doc.get(key), list) for key in lists)
    ):
        raise ServiceError(f"the literature table {name} is not a {schema} document")
    return {"version": version, **doc} if version else doc


def _literature_version(name: str) -> tuple[Path, str]:
    """The folder of a published version of the tables, checked against its SHA-256 and kept in
    the cache, and the name of that version."""
    from tysirai.hosts import HostError, IntegrityError
    from tysirai.hosts.names import RefError, parse_ref
    from tysirai.hosts.resolver import dataset_host

    with _raised(usage=(RefError,), failed=(HostError, IntegrityError, OSError)):
        ref = parse_ref(name)
        host = dataset_host(ref.repo.partition("/")[0])
        found = host.resolve(ref.repo, ref.version)
        return host.fetch(found), f"{found.repo}@{found.version}"


def _topics_with(dataset: str) -> list[str]:
    """The topics whose index entry names the dataset; an index without names gives none."""
    topics = _literature_file("index.json", "literature-index/1")["topics"]
    return [
        t["topic"]
        for t in topics
        if isinstance(t, dict) and dataset in (t.get("dataset_names") or ())
    ]


def literature(
    topic: str | None = None,
    dataset: str | None = None,
    metric: str | None = None,
    year: int | None = None,
    status: str | None = None,
    query: str = "",
    limit: int = 50,
) -> dict[str, Any]:
    """The topics of the literature tables, or the reported results of one topic that pass every
    filter, up to `limit` (at most `MAX_REPORTED`), with their papers; `total` counts all that
    match, and `version` names the tables. A filter without a topic is refused. A `dataset` that
    the topic does not have adds a `hint`: the datasets of the topic and the topics that have
    this dataset."""
    if topic is None:
        if dataset or metric or year is not None or status or query:
            raise UsageError("a filter needs a topic; without topic and filters: the topics")
        return _literature_file("index.json", "literature-index/1")
    if not re.fullmatch(r"[a-z0-9-]+", topic):  # the name goes into the address
        raise UsageError(f"topic: expected a name like 'facial-age-estimation', got {topic!r}")
    if status is not None and status not in STATUSES:
        raise UsageError(f"status: expected one of {', '.join(STATUSES)}, got {status!r}")
    table = _literature_file(f"{topic}.json", "literature-table/1", ("papers", "results"))
    try:
        papers = {p["id"]: p for p in table["papers"]}
        words = query.lower().split()
        found = [
            r
            for r in table["results"]
            if (dataset is None or r["dataset"] == dataset)
            and (metric is None or r["metric"] == metric)
            and (year is None or papers[r["paper"]]["year"] == year)
            and (status is None or r["status"] == status)
            and all(w in json.dumps([r, papers[r["paper"]]]).lower() for w in words)
        ]
        shown = found[: max(0, min(limit, MAX_REPORTED))]
        answer = {
            **({"version": table["version"]} if "version" in table else {}),
            "topic": topic,
            "coverage": table.get("coverage"),
            "total": len(found),
            "results": shown,
            "papers": {i: papers[i] for i in dict.fromkeys(r["paper"] for r in shown)},
        }
        names = sorted({r["dataset"] for r in table["results"]})
        if dataset is not None and dataset not in names:
            # an empty answer would read as "no paper reports this dataset" (issue #592)
            answer["hint"] = {"datasets": names, "topics_with_dataset": _topics_with(dataset)}
        return answer
    except (KeyError, TypeError) as exc:  # a row without its paper, a paper without its year
        raise ServiceError(f"the literature table of {topic} misses a field: {exc}") from exc
