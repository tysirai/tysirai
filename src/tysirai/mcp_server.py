"""MCP server: TysirAI models and catalogs as tools for agent frameworks (TYSIR.md 7.7).

    tysirai mcp --root FOLDER [--root FOLDER2] [--http [--port 8000]]

Tools of the first version:

1. `search`: models, datasets, protocols and boards of the catalogs, by words, kind or license
   (for a model, the license of its weights, read from its card without the weights).
2. `describe`: the card of a model, dataset, protocol or board; for a model, its ports too.
3. `run`: a pinned model, or a stack of `compose`, on image files in `eager` mode; JSON outputs
   with the provenance.
4. `validate`: checks a graph document (a file under a root, or the document itself).
5. `compose`: builds a stack from its components and slots (a file under a root, or the
   document), with pinned models or model folders under the roots; a valid stack is kept as
   `stack:<server>-N` for `run`, with the licenses of each component.
6. `evaluate` and `run_status`, only with `--allow-evaluate`: start an evaluation of a pinned
   model on a protocol in the background, then read its progress and its metrics.
7. `stream_start`, `stream_read`, `stream_command` and `stream_stop`, only with
   `--allow-stream`: run a pipeline file in `stream` mode, read the lines of its JSONL sinks,
   pause, resume, set an argument or swap a constant, and stop it.
8. `export`, only with `--allow-export`: export the network of a pinned model to ONNX or
   TensorFlow Lite in the background, checked on its fidelity set, into `exports/<job>/` under
   the first root; `run_status` reads its progress and its manifest.

9. `literature`: the results that papers report on a topic (TYSIR.md 9.5), by dataset, metric,
   year, status or words, each with its paper, its source, its `checked` flag and, when a
   board has the model, our value. The values are copied from papers, not run here.

Rules (7.7, items 5 and 6): `trust_code` is always false; a model name must be pinned
(`org/name@v1`, `hf://org/name@v1`) or a `file://` folder under a root; files are read only
under the `--root` folders and no URL of the agent is fetched (the literature tables are read
from one fixed address, `LITERATURE`); nothing is trained or published, and nothing
is written except the run folders of `evaluate`, the session folders of the stream
sessions (`streams/<session>/` under the first root) and the export folders
(`exports/<job>/` under the first root) when they are allowed. Over HTTP the
server binds to the local machine only, since it has no authentication.

The tools are plain methods of `Tools`, so they are tested without a transport; `build_server`
registers them on the `MCPServer` of the official SDK.

Built on: mcp (MCPServer), tysirai.api (fetch, load), the catalogs, pillow, urllib.
"""

from __future__ import annotations

import contextlib
import json
import os
import queue
import re
import threading
import urllib.request
import uuid
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tysirai.core.model import CONFIG_NAME, GraphModel, graph_slots

KINDS = ("model", "dataset", "protocol", "board")
MAX_VALUES = 4096
"""A tensor output with more values is returned as its shape and type only (7.7, item 5.2)."""

MAX_PENDING = 8
STREAM_SINKS = frozenset({"io.JSONL@1", "io.VideoWriter@1"})
"""The sinks of a stream session: they write only their `path`, which the server moves into
the folder of the session."""
STREAM_COMMANDS = frozenset({"pause", "resume", "set", "swap"})
"""Live commands an agent may send; registered commands (`gallery DIR`) may read paths."""
MAX_LINES = 1000
MAX_COMMANDS = 64
"""Live commands that may wait for the pipeline of a session; a later one is refused."""
"""Evaluations queued or running at once; `evaluate` refuses more."""

LITERATURE = "https://tysirai.com/literature"
"""Where the literature tables are published (the build of `tysirai/literature`); the setting
`TYSIRAI_LITERATURE` names another address or a local build (`file:///path/to/build`)."""
STATUSES = ("reproduced", "differs", "not_comparable", "not_on_board", "no_board", "not_covered")
"""The statuses of a reported result after the join with the boards (`literature-table/1`)."""
MAX_REPORTED = 200
"""Reported results in one answer of `literature`; the answer gives the total."""

MAX_STACKS = 8
"""Stacks built by `compose` and kept for `run`; the oldest is dropped past this number."""


class ToolError(ValueError):
    """A refused or failed request; the message is returned to the agent."""


class Tools:
    """The tools of the server, for the files under `roots`."""

    def __init__(
        self,
        roots: list[Path],
        *,
        allow_evaluate: bool = False,
        allow_stream: bool = False,
        allow_export: bool = False,
    ) -> None:
        if not roots:
            raise ToolError("at least one --root folder is needed")
        self.roots = [Path(r).expanduser().resolve() for r in roots]
        for root in self.roots:
            if not root.is_dir():
                raise ToolError(f"{root} is not a folder")
        self._models: dict[str, tuple[GraphModel, Any, str, threading.Lock]] = {}
        self._loading = threading.Lock()
        self.allow_evaluate = allow_evaluate
        self._jobs: dict[str, dict[str, Any]] = {}
        self._evaluating = threading.Lock()  # one evaluation at a time: they share the GPU
        self._stacks: dict[str, dict[str, Any]] = {}  # name (stack:<server>-N) to its provenance
        self._composed = 0
        self._server = uuid.uuid4().hex[:8]  # a stack name of an earlier server is unknown here
        self._admitting = threading.Lock()  # the count of pending jobs and the insert together
        self.allow_stream = allow_stream
        self.allow_export = allow_export
        self._sessions: dict[str, dict[str, Any]] = {}

    # --- search and describe ---------------------------------------------------------------

    def search(
        self, query: str = "", kind: str | None = None, license: str | None = None
    ) -> list[dict[str, Any]]:
        """Items whose record contains every word of `query`, of one `kind`, under `license`."""
        if kind is not None and kind not in KINDS:
            raise ToolError(f"kind: expected one of {', '.join(KINDS)}, got {kind!r}")
        words = query.lower().split()
        found = []
        for item in _items():
            if kind is not None and item["kind"] != kind:
                continue
            if not all(w in json.dumps(item).lower() for w in words):
                continue
            if license is not None and item["kind"] == "model":
                licenses, unknown = _model_licenses(item["name"])
                if unknown is not None:  # not checked: listed with the reason, not dropped
                    found.append({**item, "licenses": None, "licenses_unknown": unknown})
                elif licenses is not None and licenses["weights"].lower() == license.lower():
                    found.append({**item, "licenses": licenses})
                continue
            if license is not None and str(item.get("license", "")).lower() != license.lower():
                continue
            found.append(item)
        return found

    def describe(self, name: str) -> dict[str, Any]:
        """The record of a dataset, protocol or board of the catalogs, or the card and ports of
        a pinned model."""
        local = name.startswith("file://")  # a local model needs no catalog
        for item in [] if local else _items():
            if item["kind"] != "model" and item["name"] == name:
                return {**item, "details": _details(item)}
        folder, pinned = self._model_folder(name)
        from tysirai.core.schema.graph import load_document
        from tysirai.models.cards import CARD_NAME, ModelCard

        card = ModelCard.load(folder) if (folder / CARD_NAME).is_file() else None
        slots = graph_slots(_trusted_graph(load_document(folder / CONFIG_NAME)))
        return {
            "kind": "model",
            "name": pinned,
            "card": None
            if card is None
            else card.model_dump(mode="json", exclude={"files", "fidelity"}),
            "ports": [asdict(s) for s in slots],
        }

    def literature(
        self,
        topic: str | None = None,
        dataset: str | None = None,
        metric: str | None = None,
        year: int | None = None,
        status: str | None = None,
        query: str = "",
        limit: int = 50,
    ) -> dict[str, Any]:
        """The topics of the literature tables, or the reported results of one topic that pass
        every filter, with their papers."""
        if topic is None:
            return _literature("index.json", "literature-index/1")
        if not re.fullmatch(r"[a-z0-9-]+", topic):  # the name goes into the address
            raise ToolError(f"topic: expected a name like 'age', got {topic!r}")
        if status is not None and status not in STATUSES:
            raise ToolError(f"status: expected one of {', '.join(STATUSES)}, got {status!r}")
        table = _literature(f"{topic}.json", "literature-table/1", ("papers", "results"))
        try:
            return self._reported(topic, table, dataset, metric, year, status, query, limit)
        except (KeyError, TypeError) as exc:  # a row without its paper, a paper without its year
            raise ToolError(f"the literature table of {topic} misses a field: {exc}") from exc

    @staticmethod
    def _reported(
        topic: str,
        table: dict[str, Any],
        dataset: str | None,
        metric: str | None,
        year: int | None,
        status: str | None,
        query: str,
        limit: int,
    ) -> dict[str, Any]:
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
        return {
            "topic": topic,
            "coverage": table.get("coverage"),
            "total": len(found),
            "results": shown,
            "papers": {i: papers[i] for i in dict.fromkeys(r["paper"] for r in shown)},
        }

    # --- run -------------------------------------------------------------------------------

    def run(self, model: str, files: list[str]) -> dict[str, Any]:
        """Run a pinned model on image files; one result per file, and the provenance."""
        if not files:
            raise ToolError("files: give at least one image file")
        paths = [self._file(f) for f in files]
        graph_model, card, pinned, lock = self._model(model)
        inputs = [s for s in graph_slots(graph_model.graph) if s.kind == "In"]
        if len(inputs) != 1 or inputs[0].type != "image":
            ports = ", ".join(f"{s.name}: {s.type}" for s in inputs)
            raise ToolError(f"{pinned}: run takes models with one image input, not ({ports})")
        import torch

        results = []
        for given, path in zip(files, paths, strict=True):
            image = _read_image(path)
            # the SDK runs tools in threads; a model and its nodes (an OpenCV detector) are not
            # safe to call from two threads at once
            with lock, torch.no_grad():
                outputs = graph_model(**{inputs[0].name: image})
            results.append({"file": given, "outputs": {k: to_json(v) for k, v in outputs.items()}})
        # a stack keeps its provenance in place of a card: read with the model, so an
        # eviction during the run cannot lose it
        provenance = card if isinstance(card, dict) else _provenance(graph_model, card)
        return {"model": pinned, "provenance": provenance, "results": results}

    # --- validate --------------------------------------------------------------------------

    def validate(
        self, path: str | None = None, document: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Check a graph without loading any weight: a file under a root, or the document."""
        from tysirai.core.graph import GraphError
        from tysirai.core.schema import SchemaError, parse_document, read_raw
        from tysirai.core.schema.migrate import migrate

        if (path is None) == (document is None):
            raise ToolError("give either path or document")
        source = path or "document"
        file = self._file(path) if path is not None else None  # a refusal is a tool error
        try:
            raw = read_raw(file) if file is not None else dict(document or {})
            migrated, _ = migrate(raw, source=source)
            _trusted_graph(parse_document(migrated, source=source))
        except (SchemaError, GraphError) as exc:
            return {"valid": False, "errors": list(exc.errors)}
        except ToolError as exc:
            return {"valid": False, "errors": [str(exc)]}
        return {"valid": True, "errors": []}

    # --- compose ---------------------------------------------------------------------------

    def compose(
        self,
        path: str | None = None,
        document: dict[str, Any] | None = None,
        slots: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Build a stack from its components (TYSIR.md 5.8): a stack file under a root, or the
        document, with `slots` filled by pinned models or model folders under the roots. A
        valid stack is kept as `stack:<server>-N` for `run`; its ports and its components (with
        their licenses) are returned. An invalid one gives its errors."""
        from tysirai.api import load
        from tysirai.core.compose import ORACLE, compose
        from tysirai.core.graph import GraphError
        from tysirai.core.model import IntegrityError, UntrustedCodeError, untrusted_types
        from tysirai.core.schema import SchemaError, load_document, read_raw
        from tysirai.core.types import PortTypeError

        if (path is None) == (document is None):
            raise ToolError("give either path or document")
        file = self._file(path) if path is not None else None
        licenses: dict[str, Any] = {}

        def open_model(name: str) -> GraphModel:
            # trust_code stays false; a name is pinned, or a folder under the roots (7.7, 6.1)
            _, pinned = self._model_folder(name)
            loaded = load(pinned, trust_code=False)
            if loaded.card is None and _fetching(loaded.document):
                raise ToolError(
                    f"{name}: it has nodes that fetch files by themselves "
                    f"{_fetching(loaded.document)}, so it needs a card with their licenses"
                )
            licenses[name] = (  # from the card of this load; keyed as `components` gives it
                loaded.card.licenses.model_dump(mode="json")
                if loaded.card is not None
                else "not stated: the model has no card"
            )
            return loaded

        def check(ref: str) -> None:
            if ref.startswith("file://"):
                self._model_folder(ref)
            elif not ref.startswith(ORACLE):
                _pinned(ref)

        try:
            raw = read_raw(file) if file is not None else dict(document or {})
            doc = load_document(raw)
        except SchemaError as exc:
            return {"valid": False, "errors": list(exc.errors)}
        filled = {**doc.slots, **(slots or {})}
        for name in (slots or {}).values():
            if name:  # an empty slot is reported by compose, as when it is left out
                check(name)
        for spec in doc.nodes.values():  # every component compose opens, before any fetch
            if spec.type != "graph" or spec.source is None:
                continue
            if not (spec.source.startswith("${") and spec.source.endswith("}")):
                if spec.source.startswith(ORACLE):  # only a slot value takes the oracle form
                    return {"valid": False, "errors": [f"{spec.source}: an oracle fills a slot"]}
                check(spec.source)
                continue
            slot = spec.source[2:-1]
            value = filled.get(slot)
            if value:
                check(value)
                if value.startswith(ORACLE) and doc.slots.get(slot):
                    check(doc.slots[slot])  # an oracle opens the default of its slot
        try:
            risky = untrusted_types(doc)  # checked before any component is fetched
            if risky:
                raise ToolError(f"the stack names code outside the registered node types: {risky}")
            fetching = _fetching(doc)
            if fetching:  # its repository would bypass the pinned components and their licenses
                raise ToolError(
                    f"nodes that fetch their own weights go in a pinned model: {fetching}"
                )
            with self._loading:  # one cache fill at a time, as for run
                model = compose(doc, open_model, slots=slots).eval()
        except (SchemaError, GraphError) as exc:
            return {"valid": False, "errors": list(exc.errors)}
        except (
            ToolError,
            PortTypeError,
            ValueError,
            LookupError,
            TypeError,
            UntrustedCodeError,
            IntegrityError,
        ) as exc:
            return {"valid": False, "errors": [str(exc)]}
        except FileNotFoundError:  # its text holds a path: the agent gets the fact only
            return {"valid": False, "errors": ["a component folder misses one of its files"]}
        components = {
            node: {
                "model": ref,
                **{k: v for k, v in model.component_provenance.get(node, {}).items()
                   if k not in ("name", "files")},
                "licenses": licenses.get(ref, "not stated: the model has no card"),
            }
            for node, ref in model.components.items()
        }  # fmt: skip
        ports = [asdict(s) for s in graph_slots(model.graph)]  # before the stack is kept
        with self._loading:  # two calls at once get two names
            self._composed += 1
            name = f"stack:{self._server}-{self._composed}"
            self._models[name] = (
                model,
                {"name": name, "components": components},
                name,
                threading.Lock(),
            )
            self._stacks[name] = self._models[name][1]
            while len(self._stacks) > MAX_STACKS:
                old = next(iter(self._stacks))
                del self._stacks[old], self._models[old]
        return {"valid": True, "model": name, "ports": ports, "components": components}

    # --- stream sessions -------------------------------------------------------------------

    def stream_start(
        self, path: str, device: str | None = None, slots: dict[str, str] | None = None
    ) -> dict[str, Any]:
        """Run a pipeline file under the roots in `stream` mode, in the background (TYSIR.md
        7.7, item 9.2). Its source reads a file under the roots or a local camera; its sinks
        (JSONL and video) write into `streams/<session>/` under the first root, under the file
        names they give. One session runs at a time: they share the device."""
        from tysirai.core.schema import SchemaError, read_raw
        from tysirai.runtime.pipeline import SINKS, SOURCES, _load_io

        if not self.allow_stream:
            raise ToolError("stream sessions are off: start the server with --allow-stream")
        file = self._file(path)
        try:
            raw = read_raw(file)
        except (SchemaError, OSError, ValueError) as exc:  # its text holds the absolute path
            raise ToolError(self._redact(str(exc))) from None
        _load_io()
        session = uuid.uuid4().hex[:12]
        folder = self.roots[0] / "streams" / session
        if not folder.resolve().is_relative_to(self.roots[0]):  # a linked streams/ leads out
            raise ToolError("streams/ of the first --root points outside it")
        nodes = raw.get("nodes", {}) if isinstance(raw, dict) else {}
        sinks: dict[str, str] = {}
        jsonl: list[str] = []  # by type: io.JSONL@1 writes any file name
        for name, spec in nodes.items():
            kind, args = spec.get("type"), spec.setdefault("args", {})
            if kind in SOURCES:
                camera = args.get("camera")
                if camera is not None and (
                    isinstance(camera, bool) or not isinstance(camera, int | str)
                ):
                    raise ToolError(f"{name}: camera is a device number or a file under the roots")
                for key in ("path", "camera"):
                    value = args.get(key)
                    if isinstance(value, str):  # a camera number stays: a local device
                        args[key] = str(self._beside(file, value))
            elif kind in SINKS:
                if kind not in STREAM_SINKS:
                    raise ToolError(f"{name}: a stream session writes {sorted(STREAM_SINKS)} only")
                if not isinstance(args.get("path"), str):
                    raise ToolError(f"{name}: a sink needs its path")
                args["path"] = str(folder / Path(args["path"]).name)
                if args["path"] in {str(self.roots[0] / p) for p in sinks.values()}:
                    raise ToolError(f"{name}: two sinks write {Path(args['path']).name}")
                sinks[name] = (Path("streams") / session / Path(args["path"]).name).as_posix()
                if kind == "io.JSONL@1":
                    jsonl.append(name)
            elif (
                spec.get("type") == "graph"
                and isinstance(spec.get("source"), str)
                and not spec["source"].startswith("${")
            ):
                self._reference(spec["source"])
        # the defaults too, even when overridden: composing loads them before the overrides
        for value in [*(raw.get("slots") or {}).values(), *(slots or {}).values()]:
            self._reference(value)  # checked before any fetch
        fetching = sorted(
            f"{n}: {spec.get('type')}"
            for n, spec in nodes.items()
            if spec.get("type") not in (None, "graph", *SOURCES, *SINKS)
            and _fetching_type(spec["type"])
        )
        if fetching:  # as for compose: their repository would bypass the pinned components
            raise ToolError(f"nodes that fetch their own weights go in a pinned model: {fetching}")
        commands: queue.Queue[str | None] = queue.Queue(MAX_COMMANDS)
        state: dict[str, Any] = {
            "session": session,
            "state": "running",
            "sinks": sinks,
            "_jsonl": jsonl,
        }
        with self._admitting:
            if any(s["state"] == "running" for s in self._sessions.values()):
                raise ToolError("a stream session is running; stop it first")
            self._sessions[session] = state
        thread = threading.Thread(
            target=self._stream, args=(state, raw, device, slots, commands), daemon=True
        )
        state["_commands"], state["_thread"] = commands, thread
        state["_stopping"] = threading.Event()
        try:
            thread.start()
        except RuntimeError:  # no thread for the worker: free the slot for a later start
            with self._admitting:
                del self._sessions[session]
            raise ToolError("the server cannot start the session now; try again later") from None
        return {"session": session, "state": "running", "sinks": sinks}

    def stream_read(
        self, session: str, sink: str | None = None, offset: int = 0, limit: int = 100
    ) -> dict[str, Any]:
        """The state of a session (running, done with its counts, failed with the error) and
        the complete lines of a JSONL sink from line `offset`, at most `limit` of them."""
        state = self._session(session)
        jsonl = state["_jsonl"]
        public = {k: v for k, v in state.items() if not k.startswith("_")}
        if offset < 0 or not 1 <= limit <= MAX_LINES:
            raise ToolError(f"offset must be 0 or more and limit from 1 to {MAX_LINES}")
        if sink is None and not jsonl:  # video sinks only: the state alone
            return {**public, "sink": None, "lines": [], "next": offset}
        if sink is None:
            if len(jsonl) != 1:
                raise ToolError(f"name the sink to read, one of {sorted(jsonl)}")
            sink = jsonl[0]
        if sink not in jsonl:
            raise ToolError(f"{sink}: no such JSONL sink, expected one of {sorted(jsonl)}")
        lines: list[Any] = []
        file = self.roots[0] / state["sinks"][sink]
        if file.is_file():
            with file.open("rb") as handle:  # a line being written may end inside a character
                for i, line in enumerate(handle):
                    if i < offset:
                        continue
                    if not line.endswith(b"\n") or len(lines) == limit:
                        break  # a line being written is read next time
                    # a component given as a folder names where it is: shown as <root>
                    lines.append(self._redacted(json.loads(line)))
        return {**public, "sink": sink, "lines": lines, "next": offset + len(lines)}

    def stream_command(self, session: str, line: str) -> dict[str, Any]:
        """Send a live command: `pause`, `resume`, `set NODE.ARG VALUE` or `swap KEY VALUE`."""
        state = self._session(session)
        word = line.split(None, 1)[0] if line.strip() else ""
        if word not in STREAM_COMMANDS:
            raise ToolError(f"expected one of {sorted(STREAM_COMMANDS)}; stop with stream_stop")
        if state["state"] != "running":
            raise ToolError(f"{session} is {state['state']}")
        if word == "set":  # tuning values only: no name, file or checksum of a model
            parts = line.split()
            try:
                value = json.loads(parts[2]) if len(parts) == 3 else None
            except json.JSONDecodeError:
                value = None
            node, _, arg = parts[1].partition(".") if len(parts) > 1 else ("", "", "")
            if not (node and arg) or isinstance(value, bool) or not isinstance(value, int | float):
                raise ToolError("set takes NODE.ARG and a number")
        try:
            state["_commands"].put_nowait(line)
        except queue.Full:
            raise ToolError(f"{MAX_COMMANDS} commands wait already; send it again later") from None
        return {"session": session, "sent": line}

    def stream_stop(self, session: str, wait: float = 30.0) -> dict[str, Any]:
        """Stop a session: no new frame is read, those in flight finish and the sinks close.
        Waits up to `wait` seconds for the end, then gives the state."""
        state = self._session(session)
        if state["state"] == "running":
            state["_stopping"].set()
            with contextlib.suppress(queue.Full):  # a full queue: the flag stops it alone
                state["_commands"].put_nowait("cancel")
            state["_thread"].join(timeout=max(0.0, min(wait, 300.0)))
        return {k: v for k, v in state.items() if not k.startswith("_")}

    def _redact(self, text: str) -> str:
        """`text` with each root given as `<root>`: as written, in POSIX form, and escaped as in a
        repr (the paths of an OSError) or in JSON (the lines of a sink)."""
        for root in self.roots:
            plain, posix = str(root), root.as_posix()
            slashed = plain.replace("\\", "\\\\")
            forms = {plain, posix, slashed, slashed.replace("'", "\\'"), json.dumps(plain)[1:-1]}
            for form in sorted(forms, key=len, reverse=True):  # the escaped forms first
                text = text.replace(form, "<root>")
        return text

    def _redacted(self, value: Any) -> Any:
        """A decoded JSON value with `_redact` applied to every string in it."""
        if isinstance(value, str):
            return self._redact(value)
        if isinstance(value, list):
            return [self._redacted(v) for v in value]
        if isinstance(value, dict):
            return {k: self._redacted(v) for k, v in value.items()}
        return value

    def _beside(self, file: Path, value: str) -> Path:
        """A file named by a pipeline file, read from its folder when relative; under the roots.
        Errors give the path as the pipeline wrote it, not where the roots are."""
        if "://" in value:
            raise ToolError(f"{value}: only local files under the roots are read, not URLs")
        path = Path(value).expanduser()
        path = (path if path.is_absolute() else file.parent / path).resolve()
        if not any(path.is_relative_to(root) for root in self.roots):
            raise ToolError(f"{value}: outside the --root folders")
        if not path.is_file():
            raise ToolError(f"{value}: no such file")
        return path

    def _session(self, session: str) -> dict[str, Any]:
        if not self.allow_stream:
            raise ToolError("stream sessions are off: start the server with --allow-stream")
        if session not in self._sessions:
            raise ToolError(f"{session}: no such session")
        return self._sessions[session]

    def _reference(self, name: str) -> None:
        """A model reference of a pipeline: pinned, or a folder under the roots; not fetched."""
        from tysirai.core.compose import ORACLE

        if name.startswith("file://"):
            from tysirai.hosts.names import RefError, parse_ref

            try:  # as the loader reads it (file:///C:/... on Windows)
                path = parse_ref(name).path
            except RefError as exc:
                raise ToolError(str(exc)) from None
            assert path is not None
            folder = Path(path).expanduser().resolve()
            if not any(folder.is_relative_to(root) for root in self.roots):
                raise ToolError(f"{name}: outside the --root folders")
            _no_links_out(folder, name)
        elif not name.startswith(ORACLE):
            _pinned(name)
        if not name.startswith(ORACLE):
            self._component_card(name)

    def _component_card(self, name: str) -> None:
        """Refuse a component whose graph names code outside the registered types, or holds
        nodes that fetch files by themselves without a card (as compose does). Its graph and
        file list are read, not its weights."""
        from tysirai.api import resolve_ref
        from tysirai.core.model import IntegrityError, untrusted_types
        from tysirai.core.schema import SchemaError, load_document
        from tysirai.hosts.base import FileReader, HostError
        from tysirai.hosts.names import RefError, parse_ref
        from tysirai.models.cards import CARD_NAME

        try:
            ref = parse_ref(name)
            if ref.kind == "file":
                assert ref.path is not None
                folder = Path(ref.path).expanduser().resolve()
                data, carded = (folder / CONFIG_NAME).read_bytes(), (folder / CARD_NAME).is_file()
            else:
                store, resolved = resolve_ref(ref)  # the host the run loads it from
                if not isinstance(store, FileReader):
                    return  # read whole at the run; such a host serves published models only
                data, carded = store.read_file(resolved, CONFIG_NAME), CARD_NAME in resolved.files
            raw = json.loads(data)
            if not isinstance(raw, dict):  # a string would be read as a path
                raise ValueError("not a graph")
            doc = load_document(raw)
        except (RefError, HostError, OSError, IntegrityError, SchemaError, ValueError):
            raise ToolError(f"{name}: the graph of the component cannot be read") from None
        risky = untrusted_types(doc)
        if risky:
            raise ToolError(f"{name}: it names code outside the registered node types: {risky}")
        if not carded and _fetching(doc):
            raise ToolError(
                f"{name}: it has nodes that fetch files by themselves {_fetching(doc)}, "
                "so it needs a card with their licenses"
            )

    def _stream(
        self,
        state: dict[str, Any],
        raw: dict[str, Any],
        device: str | None,
        slots: dict[str, str] | None,
        commands: queue.Queue[str | None],
    ) -> None:
        from tysirai.runtime.pipeline import run

        def lines() -> Any:
            while (line := commands.get()) is not None:
                if state["_stopping"].is_set():  # a stop goes before the commands still queued
                    yield "cancel"
                    return
                yield line

        try:
            counts = run(  # the stop flag also stops the source directly, before any read
                raw, stream=True, device=device, slots=slots, commands=lines(),
                stop=state["_stopping"],
            )  # fmt: skip
            state.update(state="done", counts=counts)
        except Exception as exc:  # the agent reads the failure through stream_read
            state.update(state="failed", error=f"{type(exc).__name__}: {self._redact(str(exc))}")
        finally:
            while True:  # the commands never read are dropped, then the thread ends
                try:
                    commands.get_nowait()
                except queue.Empty:
                    break
            commands.put(None)  # ends the command thread of the pipeline

    # --- evaluate and run_status ------------------------------------------------------------

    def evaluate(
        self,
        model: str,
        protocol: str,
        limit: int | None = None,
        datasets: list[str] | None = None,
    ) -> dict[str, Any]:
        """Start the evaluation of a pinned model on a protocol in the background; return the
        job id that `run_status` reads.

        The evaluation reads the registered local copies of the datasets of the protocol, which
        are outside the `--root` folders: the roots limit the files an agent names, not the
        datasets the catalog knows.
        """
        if not self.allow_evaluate:
            raise ToolError("evaluate is off: start the server with --allow-evaluate")
        if limit is not None and limit < 1:
            raise ToolError("limit must be positive")
        # the name is checked now; a download happens in the job, so its failure is reported
        # by run_status and the agent gets its job id at once
        pinned = self._model_folder(model)[1] if model.startswith("file://") else _pinned(model)
        state = self._admit({"model": pinned, "protocol": protocol})
        self._start(state, self._evaluate, (state, pinned, protocol, limit, datasets))
        return {"job": state["job"], "state": "queued"}

    def export(self, model: str, to: str = "onnx") -> dict[str, Any]:
        """Start the export of the network of a pinned model (`onnx` or `tflite`) in the
        background, checked on its fidelity set, into `exports/<job>/` under the first root;
        return the job id that `run_status` reads."""
        from tysirai.models.export import FORMATS

        if not self.allow_export:
            raise ToolError("export is off: start the server with --allow-export")
        if to not in FORMATS:
            raise ToolError(f"format {to!r}: expected one of {list(FORMATS)}")
        pinned = self._model_folder(model)[1] if model.startswith("file://") else _pinned(model)
        exports = (self.roots[0] / "exports").resolve()
        if not exports.is_relative_to(self.roots[0]):  # a link that leads out of the root
            raise ToolError("exports/ under the first root leads outside it")
        state = self._admit({"model": pinned, "format": to})
        self._start(state, self._export, (state, pinned, to, exports / state["job"]))
        return {"job": state["job"], "state": "queued"}

    def _start(self, state: dict[str, Any], target: Callable[..., None], args: tuple) -> None:
        """Run a job in its own thread; if no thread can start, free its slot."""
        try:
            threading.Thread(target=target, args=args, daemon=True).start()
        except RuntimeError:
            with self._admitting:
                del self._jobs[state["job"]]
            raise ToolError("the server cannot start the job now; try again later") from None

    def _admit(self, fields: dict[str, Any]) -> dict[str, Any]:
        """A new queued job, refused when too many jobs are pending."""
        job = uuid.uuid4().hex[:12]
        state: dict[str, Any] = {"job": job, **fields, "state": "queued", "progress": []}
        with self._admitting:
            pending = sum(j["state"] in ("queued", "running") for j in self._jobs.values())
            if pending >= MAX_PENDING:
                raise ToolError(f"{pending} jobs are queued or running; wait for one to end")
            self._jobs[job] = state
        return state

    def run_status(self, job: str) -> dict[str, Any]:
        """The state of an evaluation or an export: queued, running, done (for an evaluation,
        the run id, its folder and the metrics; for an export, its folder, file and manifest)
        or failed (with the error)."""
        if not (self.allow_evaluate or self.allow_export):
            raise ToolError(
                "run_status is off: start the server with --allow-evaluate or --allow-export"
            )
        if job not in self._jobs:
            raise ToolError(f"{job}: no such job")
        state = self._jobs[job]
        return {**state, "progress": list(state["progress"])}

    def _evaluate(
        self,
        state: dict[str, Any],
        pinned: str,
        protocol: str,
        limit: int | None,
        datasets: list[str] | None,
    ) -> None:
        from tysirai.eval.evaluator import evaluate
        from tysirai.models.cards import CARD_NAME, ModelCard

        with self._evaluating:
            state["state"] = "running"
            try:
                # the card first: a fetch that fails after the run would fail a finished job
                folder, _ = self._model_folder(pinned)
                card = ModelCard.load(folder) if (folder / CARD_NAME).is_file() else None
                run = evaluate(
                    pinned,
                    protocol,
                    limit=limit,
                    datasets=datasets,
                    trust_code=False,
                    progress=state["progress"].append,
                )
            except Exception as exc:  # the agent reads the failure through run_status
                state.update(state="failed", error=f"{type(exc).__name__}: {exc}")
                return
            licenses = (
                "not stated: the model has no card"
                if card is None
                else card.licenses.model_dump(mode="json")
            )
            state.update(
                state="done",
                run=run.id,
                path=str(run.path),
                metrics=to_json(run.metrics),
                licenses=licenses,
            )

    def _export(self, state: dict[str, Any], pinned: str, to: str, folder: Path) -> None:
        from tysirai.models.export import export

        with self._evaluating:  # one job at a time: they share the device
            state["state"] = "running"
            try:
                result = export(
                    pinned,
                    folder,
                    to=to,
                    trust_code=False,
                    say=state["progress"].append,
                )
            except Exception as exc:  # the agent reads the failure through run_status
                state.update(state="failed", error=f"{type(exc).__name__}: {exc}")
                return
            state.update(
                state="done",
                path=str(result.folder),
                file=str(result.file),
                manifest=result.manifest,
            )

    # --- checks ----------------------------------------------------------------------------

    def _file(self, given: str) -> Path:
        """A file under a root; a relative path is read from the first root."""
        if "://" in given:
            raise ToolError(f"{given}: only local files under the roots are read, not URLs")
        path = Path(given).expanduser()
        path = (path if path.is_absolute() else self.roots[0] / path).resolve()
        if not any(path.is_relative_to(root) for root in self.roots):
            raise ToolError(f"{given}: outside the --root folders")
        if not path.is_file():
            raise ToolError(f"{given}: no such file")
        return path

    def _model_folder(self, name: str) -> tuple[Path, str]:
        """The folder of a pinned model, fetched through the hosts, and its pinned name."""
        from tysirai.api import fetch
        from tysirai.hosts.names import LATEST, RefError, parse_ref

        try:
            ref = parse_ref(name)
        except RefError as exc:
            raise ToolError(str(exc)) from None
        if ref.kind == "file":
            assert ref.path is not None
            folder = Path(ref.path).expanduser().resolve()
            if not any(folder.is_relative_to(root) for root in self.roots):
                raise ToolError(f"{name}: outside the --root folders")
            _no_links_out(folder, name)
            return folder, f"file://{folder.as_posix()}"
        if ref.version is None or ref.version == LATEST:
            raise ToolError(f"{name}: give a pinned version, for example {ref.repo}@v1")
        folder, _ = fetch(name)
        return folder, name

    def _model(self, name: str) -> tuple[GraphModel, Any, str, threading.Lock]:
        """A loaded model (kept for the next calls), its card if it has one, its pinned name,
        and the lock that its calls hold."""
        from tysirai.api import load
        from tysirai.models.cards import CARD_NAME, ModelCard

        found = self._models.get(name)  # one read: a stack may be evicted meanwhile
        if found is not None:  # a loaded model does not wait for another one to load
            return found
        with self._loading:
            if name not in self._models:  # a pinned name does not change: resolved once
                folder, pinned = self._model_folder(name)
                # trust_code stays false: a graph that names foreign code is refused (7.7, 6.1)
                model = load(pinned, trust_code=False).eval()
                card = ModelCard.load(folder) if (folder / CARD_NAME).is_file() else None
                self._models[name] = (model, card, pinned, threading.Lock())
            return self._models[name]


def _pinned(name: str) -> str:
    """A model name with a pinned version, checked without fetching anything."""
    from tysirai.hosts.names import LATEST, RefError, parse_ref

    try:
        ref = parse_ref(name)
    except RefError as exc:
        raise ToolError(str(exc)) from None
    if ref.version is None or ref.version == LATEST:
        raise ToolError(f"{name}: give a pinned version, for example {ref.repo}@v1")
    return name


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


def _read_image(path: Path) -> Any:
    """An image file as a uint8 tensor (1, 3, H, W), the input of the image ports."""
    import numpy as np
    import torch
    from PIL import Image

    with Image.open(path) as image:
        array = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0)


def _provenance(model: GraphModel, card: Any) -> dict[str, Any]:
    """Version, host, licenses and training data of a loaded model (decision 18)."""
    record: dict[str, Any] = {"name": model.loaded_from}
    record.update({k: v for k, v in (model.provenance or {}).items() if k != "files"})
    if card is None:  # a local model folder may have no card: say so, never omit the fields
        record["licenses"] = "not stated: the model has no card"
        record["training_data"] = "not stated: the model has no card"
    else:
        record["licenses"] = card.licenses.model_dump(mode="json")
        record["training_data"] = [d.model_dump(mode="json") for d in card.lineage.training_data]
    return record


def _trusted_graph(doc: Any) -> Any:
    """Build a graph only if it names registered node types and plain `torch.nn` classes, so
    inspecting an untrusted graph never imports the code it names (trust_code stays false)."""
    from tysirai.core.graph import Graph
    from tysirai.core.model import untrusted_types

    risky = untrusted_types(doc)
    if risky:
        raise ToolError(f"the graph names code outside the registered node types: {risky}")
    return Graph.build(doc)


def _no_links_out(folder: Path, name: str) -> None:
    """Refuse a model folder with a link that leads the readers out of it."""
    for child in folder.rglob("*"):
        if not child.resolve().is_relative_to(folder):
            raise ToolError(f"{name}: {child.name} points outside the model folder")


def _model_licenses(name: str) -> tuple[dict[str, str] | None, str | None]:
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
        card = ModelCard.parse(yaml.safe_load(data), name)
    except yaml.YAMLError:
        return None, "the card is not valid YAML"
    # only the errors that name the model keep their text; the others can hold a path of the
    # host or of its cache, never given to the agent
    except (RefError, NotFoundError, CardError) as exc:
        return None, str(exc)
    except OSError:
        return None, "the card cannot be read"
    except IntegrityError:
        return None, "the files of the model do not match their record"
    except HostError:
        return None, "the host cannot be read"
    return card.licenses.model_dump(mode="json"), None


def _literature(name: str, schema: str, lists: tuple[str, ...] = ("topics",)) -> dict[str, Any]:
    """A file of the published literature tables, checked for its schema and its `lists`."""
    base = (os.environ.get("TYSIRAI_LITERATURE") or LITERATURE).rstrip("/")
    try:
        with urllib.request.urlopen(f"{base}/{name}", timeout=30) as response:
            doc = json.load(response)
    except (OSError, ValueError) as exc:
        # the address is a setting of the host: it may hold a path or a token, so it is not given
        raise ToolError(f"the literature table {name} cannot be read") from exc
    if (
        not isinstance(doc, dict)
        or doc.get("schema") != schema
        or not all(isinstance(doc.get(key), list) for key in lists)
    ):
        raise ToolError(f"the literature table {name} is not a {schema} document")
    return doc


def _items() -> list[dict[str, Any]]:
    """The searchable records of the catalogs: datasets, protocols, boards and board models."""
    from tysirai.catalog.source import core_root
    from tysirai.catalog.tiers import list_cards
    from tysirai.eval.protocol import Protocol, protocol_path
    from tysirai.runs.leaderboard import load_board

    root = core_root()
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
            }
        )
    tasks = {}
    for path in sorted((root / "protocols").glob("*/*.yaml")):
        protocol = Protocol.load(path)
        tasks[protocol.ref] = protocol.task
        items.append(
            {
                "kind": "protocol",
                "name": protocol.ref,
                "title": protocol.title,
                "task": protocol.task,
            }
        )
    for path in sorted((root / "boards").glob("*.yaml")):
        board = load_board(path)
        refs = [e.ref for e in board.entries]
        task = tasks.get(refs[0])
        if task is None and protocol_path(refs[0], root).is_file():
            task = Protocol.load(protocol_path(refs[0], root)).task
        items.append(
            {
                "kind": "board",
                "name": board.name,
                "title": board.title,
                "protocol": board.protocol or refs,
                "task": task,
                "models": list(board.models),
            }
        )
        for model in board.models:  # the models of the boards; `search` adds their licenses
            items.append({"kind": "model", "name": model, "board": board.name, "task": task})
    return items


def _details(item: dict[str, Any]) -> dict[str, Any]:
    """The full record of a catalog item for `describe`."""
    from tysirai.catalog.source import core_root
    from tysirai.catalog.tiers import list_cards
    from tysirai.eval.protocol import Protocol, protocol_path

    if item["kind"] == "dataset":
        name = item["name"].rsplit("@", 1)[0]
        card = list_cards()[name].card
        return card.model_dump(mode="json", exclude={"variants"})
    if item["kind"] == "protocol":
        return Protocol.load(protocol_path(item["name"], core_root())).model_dump(mode="json")
    return {}


def build_server(
    roots: list[Path],
    expose: list[str] | tuple[str, ...] = (),
    *,
    allow_evaluate: bool = False,
    allow_stream: bool = False,
    allow_export: bool = False,
) -> Any:
    """The `MCPServer` with the six base tools, for the files under `roots`, one tool for each
    pinned model of `expose` (loaded now, so a wrong name stops the start), and `evaluate` and
    `run_status` when `allow_evaluate` is set, the stream session tools when `allow_stream`
    is set, and `export` (with `run_status`) when `allow_export` is set."""
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError as SDKToolError

    from tysirai import __version__

    tools = Tools(
        roots, allow_evaluate=allow_evaluate, allow_stream=allow_stream, allow_export=allow_export
    )

    def answer(call: Callable[[], Any]) -> Any:
        """The result of a tool, or its error as a message the agent can read (the SDK hides
        the message of other exceptions)."""
        try:
            return call()
        except Exception as exc:  # every failure of a tool is reported to the agent
            raise SDKToolError(str(exc)) from exc

    server = MCPServer(
        name="tysirai",
        version=__version__,
        instructions=(
            "TysirAI models and catalogs. Use search to find models, datasets, protocols and "
            "boards, describe to read a card and the ports of a model, run to apply a pinned "
            "model to image files under the server's roots, validate to check a graph, and "
            "compose to build a stack of components that run then takes. "
            "Use literature for the results that papers report on a topic: they are copied "
            "from papers, not run here, and checked says whether a person compared the value. "
            "Every run result carries the licenses of the model: some are non-commercial."
        ),
    )

    @server.tool()
    def search(query: str = "", kind: str | None = None, license: str | None = None) -> list[dict]:
        """Find models, datasets, protocols and boards. `query`: words that must all appear;
        `kind`: model, dataset, protocol or board; `license`: an exact license name (for a
        model, that of its weights)."""
        return answer(lambda: tools.search(query, kind, license))

    @server.tool()
    def describe(name: str) -> dict:
        """The card of a pinned model (org/name@v1) with its ports, or the record of a dataset
        (org/name@v1), a protocol (pack/name@v1) or a board."""
        return answer(lambda: tools.describe(name))

    @server.tool()
    def run(model: str, files: list[str]) -> dict:
        """Run a pinned model (org/name@v1), or a stack built by compose (stack:<server>-N), on
        image files under the server's roots. Returns the outputs of each file and the provenance
        (version, licenses, training data; for a stack, those of each component)."""
        return answer(lambda: tools.run(model, files))

    @server.tool()
    def validate(path: str | None = None, document: dict | None = None) -> dict:
        """Check a graph without running it: a graph file under the roots, or the document."""
        return answer(lambda: tools.validate(path, document))

    @server.tool()
    def compose(
        path: str | None = None, document: dict | None = None, slots: dict[str, str] | None = None
    ) -> dict:
        """Build a stack of components: a stack file under the roots, or the document; `slots`
        maps each slot to a pinned model (org/name@v1) or a model folder under the roots. If
        valid, gives the name (stack:<server>-N) to pass to run, its ports and the licenses of each
        component; else the errors."""
        return answer(lambda: tools.compose(path, document, slots))

    @server.tool()
    def literature(
        topic: str | None = None,
        dataset: str | None = None,
        metric: str | None = None,
        year: int | None = None,
        status: str | None = None,
        query: str = "",
        limit: int = 50,
    ) -> dict:
        """Results that papers report, copied from the papers and not run here. Without `topic`:
        the topics. With `topic` (age): the results filtered by `dataset` (MORPH-II-Age), `metric`
        (mae, cs@5, accuracy), `year` of the paper, `status` (reproduced, differs,
        not_comparable, not_on_board, no_board, not_covered) and `query` (words that must all
        appear), up to `limit`; `total` counts all that match and `papers` describes the papers
        of the results. Each result has its `source`, the protocol the paper states, `checked`
        (false: no person compared it with the paper yet) and `ours` when a board has the model.
        Values under different stated protocols are not comparable."""
        return answer(lambda: tools.literature(topic, dataset, metric, year, status, query, limit))

    taken = {"search", "describe", "run", "validate", "compose", "literature"}
    if allow_evaluate or allow_export:
        taken.add("run_status")

        @server.tool()
        def run_status(job: str) -> dict:
            """The state of an evaluation or export job: queued, running, done (an evaluation:
            run id, folder, metrics; an export: folder, file, manifest) or failed (error), with
            its progress messages."""
            return answer(lambda: tools.run_status(job))

    if allow_export:
        taken.add("export")

        @server.tool()
        def export(model: str, to: str = "onnx") -> dict:
            """Start the export of the network of a pinned model (org/name@v1) to onnx or tflite,
            checked on the model's fidelity set; files go to exports/<job>/ under the first
            root. Returns a job id for run_status."""
            return answer(lambda: tools.export(model, to))

    if allow_evaluate:
        taken.add("evaluate")

        @server.tool()
        def evaluate(
            model: str, protocol: str, limit: int | None = None, datasets: list[str] | None = None
        ) -> dict:
            """Start the evaluation of a pinned model (org/name@v1) on a protocol (pack/name@v1),
            on the datasets of the local registry; `limit`: the first samples of each dataset;
            `datasets`: a subset of the protocol's datasets. Returns a job id for run_status."""
            return answer(lambda: tools.evaluate(model, protocol, limit, datasets))

    if allow_stream:
        taken |= {"stream_start", "stream_read", "stream_command", "stream_stop"}

        @server.tool()
        def stream_start(
            path: str, device: str | None = None, slots: dict[str, str] | None = None
        ) -> dict:
            """Run a pipeline file under the roots in stream mode, in the background. Its sinks
            (JSONL, video) write into streams/<session>/ under the first root. Returns the
            session id and the sink files."""
            return answer(lambda: tools.stream_start(path, device, slots))

        @server.tool()
        def stream_read(
            session: str, sink: str | None = None, offset: int = 0, limit: int = 100
        ) -> dict:
            """The state of a session (running, done, failed) and the lines of a JSONL sink
            from line `offset`; pass `next` as the offset of the following call."""
            return answer(lambda: tools.stream_read(session, sink, offset, limit))

        @server.tool()
        def stream_command(session: str, line: str) -> dict:
            """Send a live command: pause, resume, set NODE.ARG VALUE or swap KEY VALUE (a JSON
            value for a CONSTANT link)."""
            return answer(lambda: tools.stream_command(session, line))

        @server.tool()
        def stream_stop(session: str, wait: float = 30.0) -> dict:
            """Stop a session (no new frame; those in flight finish; the sinks close) and give
            its state after up to `wait` seconds."""
            return answer(lambda: tools.stream_stop(session, wait))

    def reported(fn: Callable[..., Any]) -> Callable[..., Any]:
        def call(files: list[str]) -> Any:
            return answer(lambda: fn(files))

        call.__annotations__ = fn.__annotations__  # the schemas are read from the annotations
        return call

    for name in expose:
        fn, tool, description = model_tool(tools, name)
        if tool in taken:
            raise ToolError(f"{name}: its tool name {tool} is already used; expose it once")
        taken.add(tool)
        server.add_tool(reported(fn), name=tool, description=description, structured_output=True)
    return server


def model_tool(tools: Tools, name: str) -> tuple[Callable[..., Any], str, str]:
    """A tool for one pinned model: the function, its name and its description. The input and
    output schemas come from the ports of the graph (TYSIR.md 7.7, item 4)."""
    from typing import Annotated

    from pydantic import Field
    from typing_extensions import TypedDict

    graph_model, card, pinned, _ = tools._model(name)
    slots = graph_slots(graph_model.graph)
    inputs = [s for s in slots if s.kind == "In"]
    if len(inputs) != 1 or inputs[0].type != "image":
        raise ToolError(f"{pinned}: only models with one image input can be exposed")
    port = inputs[0]

    def described(slot: Any) -> Any:
        tag = (
            f" [{slot.semantic}]" if slot.semantic and f"[{slot.semantic}]" not in slot.type else ""
        )
        text = f"{slot.type}{tag}: a batch of one, the output for this file"
        return Annotated[Any, Field(description=text)]

    # functional TypedDicts: output names such as text:labels are keys, and the classes are
    # local, so the class syntax (string annotations) could not be resolved by the SDK
    outputs_type = TypedDict(  # type: ignore[misc]
        "Outputs", {s.name: described(s) for s in slots if s.kind == "Out"}
    )
    result_type = TypedDict(  # type: ignore[name-match]  # noqa: UP013
        "Result", {"file": str, "outputs": outputs_type}
    )
    answer_type = TypedDict(  # type: ignore[name-match]  # noqa: UP013
        "Answer", {"model": str, "provenance": dict[str, Any], "results": list[result_type]}
    )

    def run(files: list[str]) -> Any:
        return tools.run(name, files)  # the name of the start, so the loaded model is reused

    run.__annotations__ = {
        "files": Annotated[
            list[str],
            Field(
                description=f"image files under the roots, for the input {port.name} ({port.type})"
            ),
        ],
        "return": answer_type,
    }
    short = pinned.removeprefix("file://").rstrip("/").rsplit("/", 1)[-1]
    tool = re.sub(r"[^A-Za-z0-9_-]", "_", short)
    task = card.task if card is not None else graph_model.graph.document.task
    licenses = (
        ", ".join(f"{k} {v}" for k, v in card.licenses.model_dump().items())
        if card is not None
        else "not stated"
    )
    ins = f"{port.name}: {port.type}"
    outs = ", ".join(f"{s.name}: {s.type}" for s in slots if s.kind == "Out")
    description = f"{pinned} ({task}): {ins} -> {outs}. Licenses: {licenses}."
    return run, tool, description


def _fetching_type(kind: str) -> bool:
    """True for a registered node type that fetches files by itself (`Node.fetches`); an
    unknown type is left to the run, which refuses it."""
    from tysirai.core.registry import REGISTRY
    from tysirai.core.versions import parse_type_name

    try:
        name = parse_type_name(kind).name
    except ValueError:
        return False
    if name not in {n.rpartition("@")[0] for n in REGISTRY.names()}:
        return False  # never imported here: resolving a dotted name would run its module
    try:
        return bool(REGISTRY.resolve(kind).node_class.fetches)
    except LookupError:
        return False


def _fetching(doc: Any) -> list[str]:
    """The nodes of a graph document that fetch files by themselves (`Node.fetches`)."""
    return sorted(
        f"{n}: {s.type}"
        for n, s in doc.nodes.items()
        if s.type != "graph" and _fetching_type(s.type)
    )
