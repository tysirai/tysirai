"""MCP stream sessions (#295): start a pipeline in stream mode, read its JSONL sink, send live
commands and stop it; the paths stay under the roots and the sinks write a session folder."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch

pytest.importorskip("mcp")

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.mcp_server import ToolError, Tools
from tysirai.runtime.pipeline import register_sink, register_source


@register_node("mcpstream.Scale@1")
class Scale(Node):
    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "D", semantic="features")}

    def __init__(self) -> None:
        super().__init__()
        self.scale = 1.0

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": self.scale * inputs["x"]}


@register_source("mcpstream.Ticks@1")
class Ticks:
    """Items `x` = [[i, i]]; after `hold` items it waits for `Ticks.gate`."""

    types: ClassVar[dict[str, str]] = {"x": "features"}
    values: ClassVar[tuple[str, ...]] = ("index",)
    paced = False
    gate = threading.Event()

    def __init__(self, n: int = 100, hold: int = 2) -> None:
        self.n, self.hold = n, hold

    def __iter__(self):  # type: ignore[no-untyped-def]
        for i in range(self.n):
            if i >= self.hold:
                assert Ticks.gate.wait(10)
            yield {"x": torch.full((1, 2), float(i)), "index": i}


@register_sink("mcpstream.Other@1")
class Other:
    def __init__(self, path: str = "") -> None:
        pass


def pipeline_doc(**changes: Any) -> dict[str, Any]:
    nodes = {
        "ticks": {"type": "mcpstream.Ticks@1", "args": {"n": 100, "hold": 2}},
        "s": {"type": "mcpstream.Scale@1", "inputs": {"x": "ticks:x"}},
        "log": {
            "type": "io.JSONL@1",
            "args": {"path": "logs/out.jsonl"},
            "inputs": {"i": "ticks:index", "y": "s:y"},
        },
    }
    nodes.update(changes)
    return {"schema": "graph/1", "nodes": nodes}


def started(tmp_path: Path, doc: dict[str, Any]) -> tuple[Tools, Path]:
    root = tmp_path / "root"
    root.mkdir(exist_ok=True)
    (root / "pipe.json").write_text(json.dumps(doc), encoding="utf-8")
    return Tools([root], allow_stream=True), root


def lines_of(tools: Tools, session: str, count: int) -> list[Any]:
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        read = tools.stream_read(session)
        if len(read["lines"]) >= count or read["state"] != "running":
            return list(read["lines"])
        time.sleep(0.02)
    raise AssertionError("no lines")


def test_stream_sessions_are_off_by_default(tmp_path: Path) -> None:
    _, root = started(tmp_path, pipeline_doc())
    with pytest.raises(ToolError, match="--allow-stream"):
        Tools([root]).stream_start("pipe.json")
    with pytest.raises(ToolError, match="--allow-stream"):
        Tools([root]).stream_read("x")


@pytest.mark.parametrize("sink", ["io.JSONL@1", "io.JSONL@2"])
def test_a_stream_session_runs_reads_and_stops(tmp_path: Path, sink: str) -> None:
    Ticks.gate.clear()
    doc = pipeline_doc()
    doc["nodes"]["log"]["type"] = sink
    tools, root = started(tmp_path, doc)
    begun = tools.stream_start("pipe.json", device="cpu")
    session = begun["session"]
    assert begun["sinks"] == {"log": f"streams/{session}/out.jsonl"}
    try:
        lines = lines_of(tools, session, 3)  # the header, then items 0 and 1
        assert [line["i"] for line in lines[1:]] == [0, 1] and lines[2]["y"] == [[1.0, 1.0]]
        assert tools.stream_command(session, "set s.scale 3")["sent"] == "set s.scale 3"
        assert tools.stream_command(session, "pause")["sent"] == "pause"
        with pytest.raises(ToolError, match="expected one of"):
            tools.stream_command(session, "gallery /elsewhere")  # may read any path
        with pytest.raises(ToolError, match="a stream session is running"):
            tools.stream_start("pipe.json")
        later = tools.stream_read(session, "log", offset=1, limit=1)
        assert [line["i"] for line in later["lines"]] == [0] and later["next"] == 2
    finally:
        threading.Timer(0.2, Ticks.gate.set).start()  # the source reads again, then sees cancel
        stopped = tools.stream_stop(session, wait=10)
    assert stopped["state"] == "done" and stopped["counts"]["read"] < 100
    assert (root / "streams" / session / "out.jsonl").is_file()
    assert not (root / "logs").exists()  # the sink wrote the session folder only
    with pytest.raises(ToolError, match="is done"):
        tools.stream_command(session, "resume")


def test_stream_paths_and_models_stay_under_the_roots(tmp_path: Path) -> None:
    video = {"type": "io.Video@1", "args": {"path": "../outside.mp4"}}
    tools, _ = started(tmp_path, pipeline_doc(ticks=video, s={**pipeline_doc()["nodes"]["s"]}))
    (tmp_path / "outside.mp4").write_bytes(b"")
    with pytest.raises(ToolError, match="outside the --root folders"):
        tools.stream_start("pipe.json")
    url = {"type": "io.Video@1", "args": {"camera": "rtsp://host/stream"}}
    tools, _ = started(tmp_path, pipeline_doc(ticks=url))
    with pytest.raises(ToolError, match="not URLs"):
        tools.stream_start("pipe.json")
    other = {"type": "mcpstream.Other@1", "args": {"path": "x"}, "inputs": {}}
    tools, _ = started(tmp_path, pipeline_doc(other=other))
    with pytest.raises(ToolError, match="writes"):
        tools.stream_start("pipe.json")
    tools, _ = started(tmp_path, {**pipeline_doc(), "slots": {"m": "tysirai/x"}})
    with pytest.raises(ToolError, match="pinned version"):
        tools.stream_start("pipe.json")
    slotted = {**pipeline_doc(), "slots": {"m": "tysirai/x"}}  # an unpinned default
    tools, _ = started(tmp_path, slotted)
    with pytest.raises(ToolError, match="pinned version"):  # composing would load it first
        tools.stream_start("pipe.json", slots={"m": "oracle:x"})
    assert tools._sessions == {}  # nothing started


def component(folder: Path, nodes: dict[str, Any] | None = None) -> str:
    """A component folder with a graph and no card; its reference as the loader reads it."""
    folder.mkdir(parents=True, exist_ok=True)
    nodes = {"s": {"type": "mcpstream.Scale@1", "inputs": {"x": "x"}}, **(nodes or {})}
    graph = {
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": nodes,
        "outputs": {"y": "s:y"},
    }
    (folder / "config.json").write_text(json.dumps(graph), encoding="utf-8")
    return "file://" + ("/" if folder.drive else "") + folder.as_posix()  # file:///C:/...


def link(path: Path, target: Path) -> None:
    try:
        path.symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        pytest.skip("this system cannot make links")


def test_stream_links_out_of_the_roots_are_refused(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "weights.bin").write_bytes(b"")
    model = tmp_path / "root" / "model"
    model.mkdir(parents=True)
    link(model / "weights.bin", outside / "weights.bin")
    tools, root = started(tmp_path, {**pipeline_doc(), "slots": {"m": f"file://{model}"}})
    with pytest.raises(ToolError, match="points outside the model folder"):
        tools.stream_start("pipe.json")
    tools, root = started(tmp_path, pipeline_doc())
    link(root / "streams", outside)
    with pytest.raises(ToolError, match="points outside it"):
        tools.stream_start("pipe.json")
    assert tools._sessions == {}


def test_stream_read_finds_the_jsonl_sinks_by_type(tmp_path: Path) -> None:
    tools, root = started(tmp_path, pipeline_doc())
    sinks = {"log": "streams/s/out.log", "video": "streams/s/out.mp4"}
    tools._sessions["s"] = {"session": "s", "state": "done", "sinks": sinks, "_jsonl": ["log"]}
    (root / "streams" / "s").mkdir(parents=True)
    (root / "streams" / "s" / "out.log").write_text('{"i": 0}\n', encoding="utf-8")
    assert tools.stream_read("s")["lines"] == [{"i": 0}]  # any file name of io.JSONL@1
    with (root / "streams" / "s" / "out.log").open("ab") as handle:
        handle.write('{"name": "é'.encode()[:-1])  # a write cut inside a character
    assert tools.stream_read("s")["lines"] == [{"i": 0}]  # read on the next call
    with pytest.raises(ToolError, match="no such JSONL sink"):
        tools.stream_read("s", "video")


def test_the_stream_tools_are_listed_only_when_allowed(tmp_path: Path) -> None:
    import asyncio

    from mcp import Client

    from tysirai.mcp_server import build_server

    _, root = started(tmp_path, pipeline_doc())
    names = {"stream_start", "stream_read", "stream_command", "stream_stop"}

    async def listed(allow: bool) -> set[str]:
        async with Client(build_server([root], allow_stream=allow)) as client:
            return {t.name for t in (await client.list_tools()).tools}

    assert not names & asyncio.run(listed(False))
    assert names <= asyncio.run(listed(True))


def test_a_session_that_cannot_start_frees_its_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tools, _ = started(tmp_path, pipeline_doc())

    def no_thread(self: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", no_thread)
    with pytest.raises(ToolError, match="cannot start the session"):
        tools.stream_start("pipe.json")
    assert tools._sessions == {}  # a later start is admitted


def test_a_session_without_jsonl_sinks_gives_its_state(tmp_path: Path) -> None:
    tools, _ = started(tmp_path, pipeline_doc())
    sinks = {"video": "streams/s/out.mp4"}
    tools._sessions["s"] = {"session": "s", "state": "running", "sinks": sinks, "_jsonl": [],
                            "_commands": __import__("queue").SimpleQueue()}  # fmt: skip
    read = tools.stream_read("s")
    assert read["state"] == "running" and read["lines"] == [] and read["sink"] is None
    for line in ('set s.model_id "other"', "set s.scale", "set s.scale true"):
        with pytest.raises(ToolError, match="a number"):
            tools.stream_command("s", line)
    assert tools.stream_command("s", "set s.scale 2.5")["sent"] == "set s.scale 2.5"


def test_a_failed_session_gives_no_path_of_the_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tysirai.runtime.pipeline

    tools, root = started(tmp_path, pipeline_doc())

    def failing(*args: Any, **kwargs: Any) -> Any:
        raise OSError(f"cannot open {root / 'clip.mp4'} or {root.as_posix()}/clip.mp4")

    monkeypatch.setattr(tysirai.runtime.pipeline, "run", failing)
    session = tools.stream_start("pipe.json", device="cpu")["session"]
    state = tools.stream_stop(session, wait=10)
    assert state["state"] == "failed" and state["error"].count("<root>") == 2, state
    assert str(root) not in state["error"] and root.as_posix() not in state["error"]


def test_the_roots_are_hidden_in_every_form(tmp_path: Path) -> None:
    tools, root = started(tmp_path, pipeline_doc())
    text = f"{root} | {root.as_posix()} | {repr(str(root))[1:-1]}"
    assert tools._redact(text) == "<root> | <root> | <root>"
    (root / "bad.json").write_text("{ not json", encoding="utf-8")
    with pytest.raises(ToolError) as error:
        tools.stream_start("bad.json")
    assert str(root) not in str(error.value) and root.as_posix() not in str(error.value)


def test_quoted_roots_sink_lines_and_full_queues(tmp_path: Path) -> None:
    import queue

    root = tmp_path / "it's"
    root.mkdir()
    tools = Tools([root], allow_stream=True)
    escaped = str(root).replace("\\", "\\\\").replace("'", "\\'")  # repr with both quotes
    assert tools._redact(f"[Errno 2] '{escaped}/x\"y'") == "[Errno 2] '<root>/x\"y'"
    (root / "streams" / "s").mkdir(parents=True)
    header = {"provenance": {"m": {"model": f"file://{root.as_posix()}/model"}}}
    (root / "streams" / "s" / "out.jsonl").write_text(json.dumps(header) + "\n", encoding="utf-8")
    commands: queue.Queue[str | None] = queue.Queue(1)
    tools._sessions["s"] = {"session": "s", "state": "running", "_commands": commands,
                            "sinks": {"log": "streams/s/out.jsonl"}, "_jsonl": ["log"]}  # fmt: skip
    line = tools.stream_read("s")["lines"][0]
    assert line["provenance"]["m"]["model"] == "file://<root>/model"
    tools.stream_command("s", "pause")
    with pytest.raises(ToolError, match="commands wait already"):
        tools.stream_command("s", "resume")


def test_stream_arguments_are_checked_and_strings_redacted(tmp_path: Path) -> None:
    root = tmp_path / "dé"  # escaped as \u00e9 in the sink line
    root.mkdir()
    tools = Tools([root], allow_stream=True)
    (root / "streams" / "s").mkdir(parents=True)
    header = {"model": f"file://{root.as_posix()}/m", "list": [str(root)]}
    line = json.dumps(header) + "\n"
    (root / "streams" / "s" / "out.jsonl").write_text(line, encoding="utf-8")
    import queue

    tools._sessions["s"] = {"session": "s", "state": "running", "_commands": queue.Queue(4),
                            "sinks": {"log": "streams/s/out.jsonl"}, "_jsonl": ["log"]}  # fmt: skip
    assert tools.stream_read("s")["lines"] == [{"model": "file://<root>/m", "list": ["<root>"]}]
    tools._sessions["v"] = {**tools._sessions["s"], "sinks": {}, "_jsonl": []}
    with pytest.raises(ToolError, match="offset must be"):
        tools.stream_read("v", offset=-1)  # checked for a video-only session too
    with pytest.raises(ToolError, match=r"NODE\.ARG"):
        tools.stream_command("s", "set scale 3")
    tools._reference(component(root / "model"))


def test_two_sinks_with_one_file_name_are_refused(tmp_path: Path) -> None:
    twin = {**pipeline_doc()["nodes"]["log"], "args": {"path": "other/out.jsonl"}}
    tools, _ = started(tmp_path, pipeline_doc(twin=twin))
    with pytest.raises(ToolError, match=r"two sinks write out\.jsonl"):
        tools.stream_start("pipe.json")
    assert tools._sessions == {}


def test_stream_pipelines_refuse_self_fetching_nodes_and_odd_cameras(tmp_path: Path) -> None:
    face = {"type": "face.AdaFace@1", "inputs": {"faces": "ticks:x"}}
    tools, _ = started(tmp_path, pipeline_doc(f=face))
    with pytest.raises(ToolError, match=r"fetch their own weights.*face\.AdaFace@1"):
        tools.stream_start("pipe.json")
    for camera in (1.5, True, [0]):
        video = {"type": "io.Video@1", "args": {"camera": camera}}
        tools, _ = started(tmp_path, pipeline_doc(ticks=video))
        with pytest.raises(ToolError, match="device number"):
            tools.stream_start("pipe.json")
    assert tools._sessions == {}


def test_stream_components_without_a_card_refuse_self_fetching_nodes(tmp_path: Path) -> None:
    from tysirai.mcp_server import _fetching_type

    ref = component(
        tmp_path / "root" / "model", {"f": {"type": "face.AdaFace@1", "inputs": {"faces": "x"}}}
    )
    tools, _ = started(tmp_path, {**pipeline_doc(), "slots": {"m": ref}})
    with pytest.raises(ToolError, match=r"face\.AdaFace@1.*needs a card"):
        tools.stream_start("pipe.json")
    elsewhere = tmp_path / "elsewhere"  # a valid graph outside the component
    component(elsewhere)
    target = json.dumps(str(elsewhere / "config.json"))
    (tmp_path / "root" / "model" / "config.json").write_text(target, encoding="utf-8")
    with pytest.raises(ToolError, match="cannot be read"):  # a string is not read as a path
        tools.stream_start("pipe.json")
    assert tools._sessions == {}
    assert not _fetching_type("mcpstream_never_imported.Node@1")  # not imported to find out
    import sys

    assert "mcpstream_never_imported" not in sys.modules


def test_explicit_hub_addresses_are_read_from_their_own_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tysirai.hosts.resolver
    from tysirai.hosts import huggingface
    from tysirai.hosts.base import Resolved

    folder = tmp_path / "graph"
    component(folder, {"f": {"type": "face.AdaFace@1", "inputs": {"faces": "x"}}})
    asked = []

    class Hub:  # the host `api.load` uses for an explicit address
        def __init__(self, name: str, org: str, cache: Path) -> None:
            asked.append(org)

        def resolve(self, repo: str, version: str | None) -> Resolved:
            return Resolved(repo, "v1", "hf", files={"config.json": ""})

        def read_file(self, resolved: Resolved, rel: str) -> bytes:
            return (folder / rel).read_bytes()

    def no_hosts() -> Any:
        raise AssertionError("an explicit address does not go through the configured hosts")

    monkeypatch.setattr(huggingface, "HuggingFaceHost", Hub)
    monkeypatch.setattr(tysirai.hosts.resolver, "open_hosts", no_hosts)
    tools, _ = started(tmp_path, {**pipeline_doc(), "slots": {"m": "hf://other/model@v1"}})
    with pytest.raises(ToolError, match="needs a card"):
        tools.stream_start("pipe.json")
    assert asked == ["other"]


def test_a_stream_model_outside_the_roots_is_refused(tmp_path: Path) -> None:
    tools, _ = started(tmp_path, pipeline_doc())
    with pytest.raises(ToolError, match="outside the --root folders"):
        tools._reference(component(tmp_path / "outside"))
