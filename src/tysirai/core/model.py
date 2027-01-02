"""GraphModel: a graph configuration with its weights, saved to and loaded from a folder.

A saved model is a folder with:

- `config.json`: the graph document (current schema version);
- `model.safetensors`: the weights;
- the files of the nodes that keep some of their own (`Node.save_files`);
- `tysirai.json`: framework version, schema version, node types used, the SHA-256 of the
  other files, and for a stack the record of its components.

Pickle files are never loaded. Hosts (Hugging Face and others) publish this same folder.

A graph can name code by dotted path, and building it calls that code with the arguments of
the graph. A folder is loaded with `trust_code=False` (the default of `GraphModel.from_pretrained`
and `tysirai.load`): only registered node types (from installed packages) and plain
`torch.nn` classes are allowed, checked before any code named by the graph is imported.

Built on: torch, safetensors.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import torch
from safetensors.torch import load_model, save_model
from torch import nn

from tysirai.core.executor import Executor
from tysirai.core.graph import Graph
from tysirai.core.node import has_files
from tysirai.core.registry import REGISTRY, Registry
from tysirai.core.schema import CURRENT_SCHEMA, GraphDocument, load_document
from tysirai.core.versions import parse_type_name

CONFIG_NAME = "config.json"
WEIGHTS_NAME = "model.safetensors"
META_NAME = "tysirai.json"
OUR_FILES = frozenset(
    {CONFIG_NAME, WEIGHTS_NAME, META_NAME, "generation.json", "layers.json", "license",
     "manifest.json", "readme.md", "training.json", "tysirai_card.yaml",
     "tysirai_card.draft.yaml"}
)  # fmt: skip
"""Names in a model folder that no node can take, in lower case."""
SEP = "__"
"""Between the name of a component of a stack and the names of its inlined nodes (`det__yunet`)."""
_TORCH_CLASS = re.compile(r"torch\.nn\.[A-Z][A-Za-z0-9]*")


class IntegrityError(RuntimeError):
    """A file of a saved model does not match its recorded checksum."""


class UntrustedCodeError(RuntimeError):
    """A graph names code outside the trusted node types and `trust_code` is off."""


@dataclass(frozen=True)
class Slot:
    """A public input, output or parameter of a model."""

    kind: str
    """`In`, `Out` or `Param`."""
    name: str
    type: str
    semantic: str | None = None


ORIGIN = (
    "card", "loaded_from", "provenance", "training_record", "checkpoint", "export", "outside",
    "components", "component_provenance", "component_records",
)  # fmt: skip
"""The attributes of a `GraphModel` that say where it is from."""


@dataclass
class ComponentRecord:
    """What a saved stack says of a component beside its model and provenance."""

    slot: str | None = None
    """The slot that gave its source."""
    files: dict[str, str] = field(default_factory=dict)
    """For a local folder: the SHA-256 of its files."""
    weights: str | None = None
    """Hash of its weights in the stack when this was built or loaded; not written."""
    changed: bool = False
    """Its weights are not those of the component any more."""
    origin: Any = field(default=None, repr=False, compare=False)
    """What the leak check reads of the component: its `ORIGIN` attributes, without the weights.
    Set by `compose`, else by the first evaluation; not written."""


def read_components(
    entries: Any,
) -> tuple[dict[str, str], dict[str, dict[str, Any]], dict[str, ComponentRecord]]:
    """`components`, `component_provenance` and `component_records` of a model, from the
    `components` of its `tysirai.json`."""
    if not isinstance(entries, dict) or not all(
        isinstance(e, dict)
        and isinstance(e.get("model"), str)
        and isinstance(e.get("slot", ""), str)
        and all(isinstance(e.get(k, {}), dict) for k in ("provenance", "files"))
        for e in entries.values()
    ):
        raise IntegrityError(f"{META_NAME}: 'components' is not a record of components")
    records = {
        n: ComponentRecord(e.get("slot"), e.get("files", {}), changed=bool(e.get("changed")))
        for n, e in entries.items()
    }
    given = {n: e["provenance"] for n, e in entries.items() if "provenance" in e}
    return {n: e["model"] for n, e in entries.items()}, given, records


class GraphModel(nn.Module):
    """A graph and its weights, runnable as a `torch.nn.Module`.

    The constructor is for a graph that you trust: a node type can be the path of any class or
    function, and building it imports and runs it. For a file of someone else use `tysirai.build`
    or `from_pretrained`, which refuse such types unless `trust_code=True`."""

    def __init__(self, source: Graph | GraphDocument | str | Path | Mapping[str, Any]) -> None:
        super().__init__()
        self.graph = source if isinstance(source, Graph) else Graph.build(source)
        self.executor = Executor(self.graph)
        self.loaded_from: str | None = None
        """Resolved name the model was loaded from (`org/name@v1`), set by `tysirai.load`."""
        self.provenance: dict[str, Any] | None = None
        """Where the files came from: name, host, revision and SHA-256 of every file."""
        self.overrides: dict[str, Any] = {}
        """Node arguments changed at load time (`{"processing.keep_ratio": True}`)."""
        self.components: dict[str, str] = {}
        """Sub-graph node name to the model it was built from, for a stack (`core.compose`)."""
        self.oracle_nodes: frozenset[str] = frozenset()
        """Nodes that a slot of `compose` replaced by an oracle (`tysirai.nodes.oracle`)."""
        self.component_provenance: dict[str, dict[str, Any]] = {}
        """Sub-graph node name to the `provenance` of its published component, for a stack."""
        self.component_records: dict[str, ComponentRecord] = {}
        """Sub-graph node name to the rest of its record, for a stack."""
        self.saved_files: dict[str, str] = {}
        """SHA-256 of the files of the folder this model was loaded from (`from_pretrained`)."""
        self.checkpoint: dict[str, Any] | None = None
        """For the model of a training checkpoint: its `step`, and the `training` splits for the
        leak check (`tysirai.train.progress`)."""
        self.training_record: dict[str, Any] | None = None
        """For a published model: the splits that trained and chose it (`training.json`), for the
        leak check. Set by `tysirai.load` from a file of the version, else by the first
        evaluation from the host; empty when there is none."""
        self.export: dict[str, str] | None = None
        """For a model whose network runs from an exported file (`models.export.load_export`):
        the `format`, the `sha256` of the file and the `engine` that runs it."""
        self.card: Any = None
        """The model card of the folder, if it has one (`ModelCard`), set by `tysirai.load`."""
        self.backend = "torch"
        """The build of the model (`torch`, `onnx`, ...), set by `tysirai.load`."""
        self.generation: dict[str, Any] | None = None
        """`generation.json` of a generative model, for `tysirai.sample`; set by `tysirai.load`."""
        self.outside: dict[str, Any] | None = None
        """For a model of another library: its `host`, `repository`, `commit` and `license`, for the
        draft card of a saved folder; set by `tysirai.load`."""

    @property
    def document(self) -> GraphDocument:
        return self.graph.document

    def forward(self, **inputs: Any) -> dict[str, Any]:
        """Run the graph; return the public outputs."""
        return self.executor(**inputs)

    def slots(self) -> list[Slot]:
        """Public inputs, outputs and parameters."""
        return graph_slots(self.graph)

    def describe(self) -> str:
        """Text listing of the slots, one per line."""
        lines = []
        for s in self.slots():
            tag = f" [{s.semantic}]" if s.semantic and s.kind == "In" else ""
            lines.append(f"{s.kind:<6}{s.name:<24}{s.type}{tag}")
        return "\n".join(lines)

    def _pinned_json(self) -> str:
        """The graph as JSON. Registered node types are written with their resolved version, so a
        later release that adds a new version cannot change what this model computes."""
        doc = self.document.model_copy(deep=True)
        for name, bound in self.graph.nodes.items():
            if bound.node_type.registered:
                doc.nodes[name].type = bound.node_type.name
        return doc.to_json()

    def _with_weights(self) -> GraphModel:
        """This model with the weights that its nodes read from a repository inside the graph."""
        doc, states = self.document.model_copy(deep=True), {}
        for name in self.executor.keys:
            node = self.executor.node(name)
            states[name] = node.state_dict()
            if getattr(node, "fetches", False):
                try:
                    changed, states[name] = node.with_weights()
                except ValueError as exc:
                    raise ValueError(f"nodes.{name}: {exc}") from exc
                doc.nodes[name].args |= changed
        made = GraphModel(doc)
        for name, state in states.items():
            made.executor.node(name).load_state_dict(state)
        return made

    def save_pretrained(self, path: str | Path, *, full: bool = False) -> Path:
        """Write `config.json`, `model.safetensors`, the files of the nodes and `tysirai.json`
        into `path`.

        A model of another library is saved with its repository, its commit and the SHA-256 of its
        files, and reads its weights from there. With `full`, the weights are in the folder too, so
        it loads without network. Both get a draft card, `tysirai_card.draft.yaml`."""
        if self.outside is not None and self.outside["repository"] is None:
            full = True  # from a local folder, which another computer does not have
        source = self._with_weights() if full else self
        folder = Path(path)
        folder.mkdir(parents=True, exist_ok=True)
        extra = self._save_node_files(folder)
        (folder / CONFIG_NAME).write_text(source._pinned_json(), encoding="utf-8", newline="\n")
        save_model(source.executor, str(folder / WEIGHTS_NAME))
        meta = {
            "framework": "tysirai",
            "framework_version": _framework_version(),
            "schema": CURRENT_SCHEMA,
            "nodes": sorted({n.node_type.name for n in self.graph.nodes.values()}),
            "files": {n: _sha256(folder / n) for n in (CONFIG_NAME, WEIGHTS_NAME, *extra)},
            **({"components": self._component_entries()} if self.components else {}),
        }
        (folder / META_NAME).write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        if self.outside is not None:
            from tysirai.models.outside import write_draft

            write_draft(folder, self.outside)
        return folder

    def keep_components(self, source: GraphModel) -> None:
        """Take the record of the components of `source`, whose nodes this model has too."""
        self.components = dict(source.components)
        self.component_provenance = dict(source.component_provenance)
        self.component_records = dict(source.component_records)

    def component_weights(self) -> dict[str, str]:
        """A hash of the weights of each component, from its nodes in this graph."""
        hashes = {name: hashlib.sha256() for name in self.components}
        for node in sorted(self.executor.keys):
            owners = [name for name in hashes if node.startswith(f"{name}{SEP}")]
            if not owners:
                continue
            h = hashes[max(owners, key=len)]  # `a__b` owns `a__b__n`, not `a`
            for name, tensor in sorted(self.executor.node(node).state_dict().items()):
                t = tensor.detach().to("cpu").contiguous()
                h.update(f"{node}.{name}|{t.dtype}|{tuple(t.shape)}\n".encode())
                h.update(t.reshape(-1).view(torch.uint8).numpy())
        return {name: h.hexdigest() for name, h in hashes.items()}

    def changed_components(self) -> set[str]:
        """The components whose weights are not those that they came with."""
        now, found = self.component_weights(), self.component_records
        return {
            name
            for name, record in found.items()
            if record.changed or record.weights not in (None, now.get(name))
        }

    def _component_entries(self) -> dict[str, dict[str, Any]]:
        """The `components` of `tysirai.json`. The path of a local folder is not written, since
        the file is made to be published."""
        changed = self.changed_components()
        entries = {}
        for name, model in self.components.items():
            record = self.component_records.get(name, ComponentRecord())
            provenance = self.component_provenance.get(name)
            hosted = provenance is not None or model.startswith("oracle:")
            entry: dict[str, Any] = {"model": model if hosted else "local"}
            if record.slot is not None:
                entry["slot"] = record.slot
            if provenance is not None:
                entry["provenance"] = provenance
            if record.files:
                entry["files"] = record.files
            if name in changed:
                entry["changed"] = True
            entries[name] = entry
        return entries

    def _read_components(self, entries: Any) -> None:
        """Fill the record of the components from `tysirai.json`. The oracles are not restored:
        an evaluation refuses a saved graph that asks for the ground truth."""
        found = read_components(entries)
        nodes = self.document.nodes
        for name in entries:
            if name not in nodes and not any(n.startswith(f"{name}{SEP}") for n in nodes):
                raise IntegrityError(f"{META_NAME}: the graph has no nodes of component {name!r}")
        self.components, self.component_provenance, self.component_records = found
        for name, value in self.component_weights().items():
            self.component_records[name].weights = value

    def _save_node_files(self, folder: Path) -> list[str]:
        """Let each node write its files; return their names, each checked as a load does."""
        names: list[str] = []
        written: set[str] = set()
        for node in self.executor.keys:
            for name in self.executor.node(node).save_files(folder):
                check_node_file(folder, name)
                place = os.path.realpath(folder / name).casefold()  # also through a link
                if place in written:
                    raise ValueError(f"node {node!r}: {name!r} is written twice")
                written.add(place)
                names.append(name)
        return names

    def node_files(self) -> dict[str, str]:
        """The files of the nodes as `node:name` with their SHA-256, which the state dict does not
        cover."""
        found: dict[str, str] = {}
        for key in self.executor.keys:
            if has_files(node := self.executor.node(key)):
                with tempfile.TemporaryDirectory() as tmp:  # two nodes may use one name
                    for name in node.save_files(Path(tmp)):
                        check_node_file(Path(tmp), name)
                        found[f"{key}:{name}"] = _sha256(Path(tmp) / name)
        return found

    @classmethod
    def from_pretrained(
        cls,
        path: str | Path,
        *,
        strict: bool = True,
        trust_code: bool = False,
        overrides: Mapping[str, Any] | None = None,
    ) -> GraphModel:
        """Load a saved model, in evaluation mode (`.train()` to train it further). Checksums
        are checked before anything is read.

        With `trust_code=False` (the default), a graph that names other code than registered
        node types and plain `torch.nn` classes is refused before any code it names is
        imported.
        `overrides` sets node arguments before the graph is built, as `{"node.arg": value}`
        (for example `{"processing.keep_ratio": True}`); the weights are the saved ones, and
        the graph, so its hash, is the changed one.
        """
        folder = Path(path)
        meta = verify_folder(folder)
        doc = load_document(folder / CONFIG_NAME)
        if overrides:  # only the changes, compared as JSON as the graph hash is: 1.0 is not 1
            saved = doc
            doc = override_args(doc, overrides)
            overrides = {
                k: v for k, v in overrides.items() if _json(_arg(doc, k)) != _json(_arg(saved, k))
            }
        if not trust_code:
            risky = untrusted_types(doc)
            if risky:
                raise UntrustedCodeError(
                    f"{CONFIG_NAME} names code that building the model would run: {risky}. "
                    "Review the file, then load with trust_code=True if you trust its publisher"
                )
        try:
            model = cls(doc)
        except TypeError as exc:
            if not overrides:
                raise
            raise ValueError(f"overrides {dict(overrides)}: {exc}") from None
        for key in overrides or {}:  # a node the outputs do not need is never built
            node, _, arg = key.partition(".")
            target = model.graph.nodes[node].node_type.target
            try:
                params = inspect.signature(target).parameters
            except (TypeError, ValueError):  # no signature to read: the build decides
                continue
            open_kwargs = any(p.kind is p.VAR_KEYWORD for p in params.values())
            if arg not in params and not open_kwargs:
                raise ValueError(f"override {key!r}: {node} does not take the argument {arg!r}")
        recorded = meta.get("nodes")
        resolved = sorted({n.node_type.name for n in model.graph.nodes.values()})
        if recorded is not None and sorted(recorded) != resolved:
            raise IntegrityError(
                f"node types {resolved} do not match the types recorded at save time {recorded}"
            )
        try:
            load_model(model.executor, str(folder / WEIGHTS_NAME), strict=strict)
        except RuntimeError as exc:
            nodes = [model.executor.node(name) for name in model.executor.keys]
            hints = [h for n in nodes if (h := getattr(n, "version_hint", None))]
            if not hints:
                raise
            raise RuntimeError(f"{exc}\n{'; '.join(hints)}") from exc
        for name in model.executor.keys:
            model.executor.node(name).load_files(folder)
        model.saved_files = dict(meta["files"])
        if "components" in meta:
            model._read_components(meta["components"])
        model.overrides = dict(overrides or {})
        return model.eval()


_ABSENT = object()


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=repr)


def _arg(doc: GraphDocument, key: str) -> Any:
    node, _, arg = key.partition(".")
    return doc.nodes[node].args.get(arg, _ABSENT)


def override_args(doc: GraphDocument, overrides: Mapping[str, Any]) -> GraphDocument:
    """A copy of `doc` with node arguments set, from `{"node.arg": value}`.

    An unknown node is an error here; an argument the node does not accept fails when the
    graph is built.
    """
    doc = doc.model_copy(deep=True)
    for key, value in overrides.items():
        node, _, arg = key.partition(".")
        if not node or not arg:
            raise ValueError(f"override {key!r}: expected 'node.argument'")
        if node not in doc.nodes:
            raise ValueError(f"override {key!r}: no node {node!r} (nodes: {sorted(doc.nodes)})")
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"override {key!r}: {value!r} cannot be saved as JSON: {exc}"
            ) from None
        doc.nodes[node].args[arg] = value
    return doc


def graph_slots(graph: Graph) -> list[Slot]:
    """Public inputs, outputs and parameters of a graph, without building any node."""
    doc = graph.document
    out: list[Slot] = []
    for name, kind in doc.inputs.items():
        port, _ = graph.input_port(name)
        out.append(Slot("In", name, kind, port.semantic))
    for public, ref in doc.outputs.items():
        port = graph.output_port(ref)
        out.append(Slot("Out", public, port.describe(), port.semantic))
    for public, ref in doc.params.items():
        node, _, arg = ref.partition(".")
        value = doc.nodes[node].args.get(arg)
        out.append(Slot("Param", public, f"{ref} = {value!r}"))
    return out


def untrusted_types(doc: GraphDocument, registry: Registry | None = None) -> list[str]:
    """Node types of `doc` that are neither registered nor a plain `torch.nn` class.

    Nothing is imported: registered types come from the registry and installed plugins.
    Factories (`build: factory`) are always untrusted unless registered.
    """
    registered = {n.rpartition("@")[0] for n in (registry or REGISTRY).names()}
    found = set()
    for spec in doc.nodes.values():
        if spec.type == "graph":  # a component: checked when it is loaded (core.compose)
            continue
        try:
            name = parse_type_name(spec.type).name
        except ValueError:
            found.add(spec.type)
            continue
        if name in registered:
            continue
        if spec.build == "class" and _TORCH_CLASS.fullmatch(spec.type):
            continue
        found.add(spec.type)
    return sorted(found)


def untrusted_errors(doc: GraphDocument) -> list[str]:
    """An error for each node of `doc` whose type is code that resolving it would import. A
    name with a version and a name that cannot be parsed are not: the registry refuses them
    before any import."""

    def is_path(type_: str) -> bool:
        try:
            return parse_type_name(type_).version is None
        except ValueError:
            return False

    risky = {t for t in untrusted_types(doc) if is_path(t)}
    return [
        f"nodes.{name}.type: {spec.type!r} is no node type, but code that building it would run; "
        f"pass trust_code=True if you trust it{REGISTRY.close_names(spec.type)}"
        for name, spec in doc.nodes.items()
        if spec.type in risky
    ]


def verify_folder(folder: Path) -> dict[str, Any]:
    """Check the checksums of a saved model folder; return the content of `tysirai.json`."""
    meta_path = folder / META_NAME
    if not meta_path.is_file():
        raise FileNotFoundError(f"{meta_path} not found; is this a saved tysirai model?")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IntegrityError(f"{META_NAME} is not valid UTF-8 JSON: {exc}") from None
    files = meta.get("files") if isinstance(meta, dict) else None
    if not isinstance(files, dict):
        raise IntegrityError(f"{META_NAME} has no 'files' mapping")
    missing = {CONFIG_NAME, WEIGHTS_NAME} - set(files)
    if missing:
        raise IntegrityError(f"{META_NAME} has no checksum for {sorted(missing)}")
    for name, digest in files.items():
        if name not in (CONFIG_NAME, WEIGHTS_NAME):
            check_node_file(folder, name)
        file = folder / name
        if not file.is_file():
            raise IntegrityError(f"{name} is missing")
        if _sha256(file) != digest:
            raise IntegrityError(f"{name} does not match its recorded SHA-256")
    return meta


def check_node_file(folder: Path, name: str) -> None:
    """Raise `IntegrityError` unless `name` can be a file of a node in `folder`: a relative path
    that stays inside, also through links, and is none of our own files."""
    check_relative(name)
    if name != PurePosixPath(name).as_posix():  # `./config.json` is `config.json`
        raise IntegrityError(f"invalid file path {name!r}: write it as {PurePosixPath(name)}")
    if name.casefold() in OUR_FILES:
        raise IntegrityError(f"{name!r} is a file of the model, not of a node")
    root = os.path.realpath(folder)
    if not os.path.realpath(os.path.join(root, name)).startswith(root.rstrip(os.sep) + os.sep):
        raise IntegrityError(f"{name!r} is outside the folder")


_PLAIN = re.compile(r"(?:\w[\w. -]*/)*\w[\w. -]*")  # every part starts with a letter, digit or _


def check_relative(rel: str) -> None:
    """Raise `IntegrityError` unless `rel` is a safe relative POSIX path: no absolute path,
    drive letter, backslash, NUL character, empty part, `.` or `..`."""
    if _PLAIN.fullmatch(rel):  # most of the 500,000 names of a list, 10 x faster
        return
    path = PurePosixPath(rel)
    if (
        not rel
        or "\\" in rel
        or "\0" in rel
        or path.is_absolute()
        or not path.parts  # "." has no parts
        or ":" in path.parts[0]
        or any(p in ("", ".", "..") for p in path.parts)
    ):
        raise IntegrityError(f"invalid file path {rel!r} in the manifest")


def _framework_version() -> str:
    """The version of the code that runs (that of the checkout in a source tree, #418)."""
    from tysirai import __version__

    return __version__


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
