"""Pipelines (#244): source and sink nodes taken out of the graph, `tysirai run` in eager and
stream mode, the video source and the sinks."""

from __future__ import annotations

import json
import os
import threading
import time
import weakref
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.schema.graph import SchemaError
from tysirai.core.types import Port, Tensor
from tysirai.runtime import pipeline
from tysirai.runtime.pipeline import apply_sets, frame_group, register_sink, register_source, split


@register_node("pipetest.Double@1")
class Double(Node):
    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "D", semantic="features")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": 2 * inputs["x"]}


@register_source("pipetest.Numbers@1")
class Numbers:
    """Items `x` = [[i, i]] for i < `n`, with `index` = i for the sinks."""

    types: ClassVar[dict[str, str]] = {"x": "features"}
    values: ClassVar[tuple[str, ...]] = ("index",)
    paced = False

    def __init__(self, n: int = 5) -> None:
        self.n = n

    def __iter__(self):  # type: ignore[no-untyped-def]
        for i in range(self.n):
            yield {"x": torch.full((1, 2), float(i)), "index": i}


@register_sink("pipetest.Collect@1")
class Collect:
    """Keeps what it is given, in `Collect.seen`; stops the run after `stop_after` items."""

    seen: ClassVar[list[dict[str, Any]]] = []
    info: ClassVar[dict[str, Any]] = {}

    def __init__(self, stop_after: int | None = None) -> None:
        self.stop_after, self.stopped, self.closed = stop_after, False, False

    def start(self, info: dict[str, Any]) -> None:
        Collect.info = info

    def write(self, values: dict[str, Any], item: dict[str, Any]) -> None:
        Collect.seen.append(values)
        self.stopped = self.stop_after is not None and len(Collect.seen) >= self.stop_after

    def close(self) -> None:
        self.closed = True
        Collect.closes.append("collect")

    closes: ClassVar[list[str]] = []


@register_sink("pipetest.BadClose@1")
class BadClose(Collect):
    def close(self) -> None:
        Collect.closes.append("bad")
        raise OSError("disk full")


def doc(**sink_args: Any) -> dict[str, Any]:
    return {
        "schema": "graph/1",
        "nodes": {
            "numbers": {"type": "pipetest.Numbers@1", "args": {"n": 6}},
            "double": {"type": "pipetest.Double@1", "inputs": {"x": "numbers:x"}},
            "sink": {
                "type": "pipetest.Collect@1",
                "args": sink_args,
                "inputs": {"y": "double:y", "i": "numbers:index"},
            },
        },
    }


def test_split_turns_the_source_into_inputs_and_the_sinks_into_outputs() -> None:
    p = split(doc())
    assert p.source == "numbers" and p.inputs == {"x": "x"}
    assert p.graph["inputs"] == {"x": "features"}
    assert p.graph["nodes"]["double"]["inputs"] == {"x": "x"}
    assert set(p.graph["nodes"]) == {"double"}
    assert p.outputs == {"double:y": "pipeline_0"}
    assert p.graph["outputs"] == {"pipeline_0": "double:y"}
    assert p.sinks["sink"][2] == {"y": "double:y", "i": "numbers:index"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d["nodes"].pop("sink"), "at least one sink"),
        (lambda d: d["nodes"].pop("numbers"), "at least one source"),
        (lambda d: d["nodes"]["double"].update(inputs={"x": "numbers:z"}), "no output 'z'"),
        (lambda d: d["nodes"]["numbers"].update(inputs={"a": "b"}), "takes no inputs"),
        (lambda d: d["nodes"]["sink"]["inputs"].update(z="nowhere:y"), "not a node output"),
        (lambda d: d["nodes"]["double"].update(inputs={"x": "sink:y"}), "gives no outputs"),
    ],
)
def test_split_refuses_a_wrong_pipeline(change: Any, message: str) -> None:
    d = doc()
    change(d)
    with pytest.raises(ValueError, match=message):
        split(d)


@register_node("pipetest.Add@1")
class Add(Node):
    inputs: ClassVar[dict[str, Port]] = {"a": Tensor("B", "D"), "b": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "D", semantic="features")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": inputs["a"] + inputs["b"]}


@pytest.mark.parametrize("stream", [False, True])
def test_two_sources_are_read_in_lockstep(stream: bool) -> None:
    d = {
        "schema": "graph/1",
        "nodes": {
            "left": {"type": "pipetest.Numbers@1", "args": {"n": 6}},
            "right": {"type": "pipetest.Numbers@1", "args": {"n": 4}},
            "add": {"type": "pipetest.Add@1", "inputs": {"a": "left:x", "b": "right:x"}},
            "sink": {"type": "pipetest.Collect@1",
                     "inputs": {"y": "add:y", "i": "left:index", "j": "right:index"}},
        },
    }  # fmt: skip
    p = split(d)
    assert p.inputs == {"left_x": "left_x", "right_x": "right_x"}
    assert p.graph["inputs"] == {"left_x": "features", "right_x": "features"}
    assert p.graph["nodes"]["add"]["inputs"] == {"a": "left_x", "b": "right_x"}
    Collect.seen.clear()
    counts = pipeline.run(d, device="cpu", stream=stream)
    assert counts["processed"] == 4  # the shortest source ends the run
    assert [(v["i"], v["j"]) for v in Collect.seen] == [(i, i) for i in range(4)]
    assert [float(v["y"][0, 0]) for v in Collect.seen] == [2.0 * i for i in range(4)]


@register_source("pipetest.Underscore@1")
class Underscore:
    types: ClassVar[dict[str, str]] = {"b_x": "features"}

    def __iter__(self) -> Any:
        yield {"b_x": torch.zeros(1, 2)}


def test_two_sources_cannot_give_one_item_key() -> None:
    d = {
        "schema": "graph/1",
        "nodes": {
            "a": {"type": "pipetest.Underscore@1"},
            "a_b": {"type": "pipetest.Numbers@1"},
            "add": {"type": "pipetest.Add@1", "inputs": {"a": "a:b_x", "b": "a_b:x"}},
            "sink": {"type": "pipetest.Collect@1", "inputs": {"y": "add:y"}},
        },
    }
    with pytest.raises(ValueError, match=r"a:b_x and a_b:x are both the item key 'a_b_x'"):
        split(d)


def test_every_source_is_closed_when_one_close_fails() -> None:
    from tysirai.runtime.pipeline import Zip

    closed = []

    class Part:
        types: ClassVar[dict[str, str]] = {}

        def __init__(self, name: str, fails: bool) -> None:
            self.name, self.fails = name, fails

        def __iter__(self) -> Any:
            return iter([{}])

        def close(self) -> None:
            closed.append(self.name)
            if self.fails:
                raise OSError("cannot close")

    for order in (("bad", "ok"), ("ok", "bad")):
        closed.clear()
        with pytest.raises(OSError, match="cannot close"):
            Zip({n: Part(n, n == "bad") for n in order}).close()
        assert sorted(closed) == ["bad", "ok"]


def test_split_leaves_the_document_as_it_is() -> None:
    d = doc()
    split(d)
    assert d == doc()


def test_overrides_set_node_arguments_on_a_copy() -> None:
    d = doc()
    changed = apply_sets(d, {"numbers.n": 2})
    assert changed["nodes"]["numbers"]["args"]["n"] == 2 and d["nodes"]["numbers"]["args"]["n"] == 6
    with pytest.raises(ValueError, match="no node 'nope'"):
        apply_sets(d, {"nope.n": 1})


@pytest.mark.parametrize("stream", [False, True])
def test_eager_and_stream_runs_give_every_item_to_the_sinks(stream: bool) -> None:
    Collect.seen.clear()
    counts = pipeline.run(doc(), stream=stream, device="cpu", overrides={"numbers.n": 4})
    assert counts == {
        "read": 4, "processed": 4, "skipped": 0, "paused": 0, "ended": "end of source",
    }  # fmt: skip
    assert [v["i"] for v in Collect.seen] == [0, 1, 2, 3]
    assert all(torch.equal(v["y"], torch.full((1, 2), 2.0 * v["i"])) for v in Collect.seen)
    assert Collect.info["stream"] is stream and Collect.info["overrides"] == {"numbers.n": 4}


def test_every_sink_is_closed_even_if_one_fails() -> None:
    d = doc()
    d["nodes"] = {"bad": {**d["nodes"]["sink"], "type": "pipetest.BadClose@1"}, **d["nodes"]}
    Collect.closes.clear()
    with pytest.raises(OSError, match="disk full"):
        pipeline.run(d, device="cpu", overrides={"numbers.n": 1})
    assert sorted(Collect.closes) == ["bad", "collect"]


def test_a_sink_built_is_closed_when_a_later_one_cannot_be_built() -> None:
    d = doc()
    d["nodes"]["wrong"] = {**d["nodes"]["sink"], "args": {"nope": 1}}
    Collect.closes.clear()
    with pytest.raises(TypeError, match="nope"):
        pipeline.run(d, device="cpu")
    assert Collect.closes == ["collect"]


def test_a_set_stop_ends_an_eager_run() -> None:
    Collect.seen.clear()
    stop = threading.Event()
    stop.set()
    counts = pipeline.run(doc(), device="cpu", overrides={"numbers.n": 4}, stop=stop)
    assert counts["processed"] == 0 and Collect.seen == []
    assert counts["ended"] == "cancelled"


def test_a_sink_can_stop_the_run() -> None:
    Collect.seen.clear()
    counts = pipeline.run(doc(stop_after=2), device="cpu")
    assert counts["processed"] == 2 and len(Collect.seen) == 2
    assert counts["ended"] == "cancelled"


def test_live_commands_pause_and_set_arguments(capsys: pytest.CaptureFixture[str]) -> None:
    from types import SimpleNamespace

    calls: list[tuple[str, str, Any]] = []
    stream = type(
        "S",
        (),
        {
            "set_param": lambda self, *a: calls.append(a),
            "swap_constant": lambda self, key, value: calls.append((key, "swap", value.tolist())),
        },
    )()
    det = SimpleNamespace(score_threshold=0.5)
    model = SimpleNamespace(executor=SimpleNamespace(node=lambda name: det))
    context = pipeline.RunContext(model, "cpu", stream)
    pipeline.register_command("echo")(lambda context, rest: f"echo {rest}")
    paused = threading.Event()
    lines = [
        "pause\n",
        "set det.score_threshold 0.9\n",
        'set det.score_threshold "high"\n',  # not a number: refused before it is queued
        "set nonsense\n",
        "echo a b\n",
        "echo\tc\n",  # a tab after the command word
        "resume\n",
        "cancel\n",
        "pause\n",  # after cancel: not read
    ]
    stop = threading.Event()
    pipeline._commands(lines, context, paused, stop)
    assert calls == [("det", "score_threshold", 0.9)]
    assert not paused.is_set() and stop.is_set()
    err = capsys.readouterr().err
    assert "score_threshold queued: 0.9" in err and "echo a b" in err and "echo c" in err
    assert "ignored 'set nonsense'" in err and "is float, not str" in err
    assert "cancelled" in err
    eager = pipeline.RunContext(model, "cpu")  # no stream: set at once
    assert pipeline.command(eager, "set det.score_threshold 1") == "det.score_threshold set to 1"
    assert det.score_threshold == 1.0 and isinstance(det.score_threshold, float)
    pipeline.command(eager, "set det.score_threshold 0.4")  # still a float: accepted


def test_a_swap_waits_for_the_stream_to_start() -> None:
    calls: list[str] = []
    stream = type("S", (), {"swap_constant": lambda self, key, value: calls.append(key)})()
    context = pipeline.RunContext(None, "cpu", stream)
    started = threading.Event()
    args = (["swap gal:emb [1]\n"], context, threading.Event(), threading.Event(), started)
    worker = threading.Thread(target=pipeline._commands, args=args)
    worker.start()
    worker.join(0.2)
    assert worker.is_alive() and calls == []  # held, not lost
    started.set()
    worker.join(5)
    assert calls == ["gal:emb"]


def test_resume_and_cancel_are_read_while_a_swap_waits() -> None:
    release, entered, calls = threading.Event(), threading.Event(), []

    def swap(self: Any, key: str, value: Any) -> None:
        entered.set()
        assert release.wait(5)  # no first value yet: the swap waits
        calls.append(key)

    context = pipeline.RunContext(None, "cpu", type("S", (), {"swap_constant": swap})())
    paused, stop = threading.Event(), threading.Event()

    def lines() -> Any:
        yield from ["pause\n", "swap gal:emb [1]\n"]
        assert entered.wait(5)  # the swap is under way, not only queued
        yield from ["resume\n", "cancel\n"]

    worker = threading.Thread(target=pipeline._commands, args=(lines(), context, paused, stop))
    worker.start()
    assert stop.wait(5) and not paused.is_set()  # read behind the waiting swap
    assert calls == []
    release.set()
    worker.join(5)
    assert calls == ["gal:emb"] and not worker.is_alive()


def test_waiting_swaps_are_capped_and_the_names_of_the_runtime_are_kept(
    capsys: pytest.CaptureFixture[str],
) -> None:
    release, entered, calls = threading.Event(), threading.Event(), []

    def swap(self: Any, key: str, value: Any) -> None:
        entered.set()
        assert release.wait(5)
        calls.append(key)

    context = pipeline.RunContext(None, "cpu", type("S", (), {"swap_constant": swap})())
    stop = threading.Event()

    def lines() -> Any:
        yield "swap k0 [1]\n"
        assert entered.wait(5)  # k0 is under way: the next ones queue behind it
        yield from (f"swap k{i} [1]\n" for i in range(1, pipeline.MAX_SWAPS + 3))
        yield "cancel\n"

    worker = threading.Thread(
        target=pipeline._commands, args=(lines(), context, threading.Event(), stop)
    )
    worker.start()
    assert stop.wait(5)  # cancel is read behind the waiting swaps
    release.set()
    worker.join(5)
    assert calls == ["k0"]  # the swap under way ends; those queued before cancel are dropped
    assert "too many swaps wait" in capsys.readouterr().err
    with pytest.raises(ValueError, match="a command of the runtime"):
        pipeline.register_command("cancel")


def test_the_swap_worker_ends_with_the_run_and_drops_swaps_after_a_cancel() -> None:
    release, more, entered, calls = threading.Event(), threading.Event(), threading.Event(), []

    def swap(self: Any, key: str, value: Any) -> None:
        entered.set()
        assert release.wait(5)
        calls.append(key)

    context = pipeline.RunContext(None, "cpu", type("S", (), {"swap_constant": swap})())
    stop = threading.Event()

    def lines() -> Any:
        yield "swap a [1]\n"
        yield "swap b [1]\n"  # queued behind a, which waits
        assert more.wait(5)  # stdin stays open after the run ends

    reader = threading.Thread(
        target=pipeline._commands, args=(lines(), context, threading.Event(), stop)
    )
    reader.start()
    assert entered.wait(5)  # a is under way, b queued behind it
    stop.set()  # the run ends (a cancel, or the end of the video)
    release.set()
    deadline = time.monotonic() + 5
    while any(t.name == "swaps" for t in threading.enumerate()) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not any(t.name == "swaps" for t in threading.enumerate())
    assert calls == ["a"]  # b was queued before the end: dropped
    more.set()
    reader.join(5)


def test_do_commands_run_before_any_sink_opens() -> None:
    seen: list[Any] = []
    pipeline.register_command("count")(
        lambda context, rest: seen.append((len(Collect.seen), context.stream)) or ""
    )
    Collect.seen.clear()
    pipeline.run(doc(), stream=True, device="cpu", overrides={"numbers.n": 2}, do=["count"])
    assert seen == [(0, None)] and len(Collect.seen) == 2  # applied at once, not queued
    with pytest.raises(ValueError, match="expected one of"):
        pipeline.run(doc(), device="cpu", do=["nonsense"])


def test_the_readers_of_a_lifo_key_share_one_executor() -> None:
    from types import SimpleNamespace

    def node(*refs: str) -> SimpleNamespace:
        return SimpleNamespace(inputs={f"in{i}": ref for i, ref in enumerate(refs)})

    nodes = {
        "pre": node("images"),
        "prep": node("pre:x"),
        "det": node("images", "prep:x"),
        "filt": node("det:x"),  # between two readers: in the group
        "quality": node("det:x"),  # read by no reader: its own executor
        "align": node("images", "filt:x"),
    }
    order = ["pre", "prep", "det", "filt", "quality", "align"]
    assert frame_group(order, nodes, "images") == ["pre", "prep", "det", "filt", "align"]
    assert frame_group(order, nodes, "nothing") == []


def _clip(path: Path, frames: int = 6) -> None:
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"mp4v"), 25, (64, 48))
    for i in range(frames):
        writer.write(np.full((48, 64, 3), 20 * i, np.uint8))
    writer.release()


def test_the_video_source_gives_frames_with_their_index(tmp_path: Path) -> None:
    from tysirai.runtime.sources import Video

    _clip(tmp_path / "clip.mp4")
    video = Video(path=str(tmp_path / "clip.mp4"), every=2, limit=2)
    items = list(video)
    assert [i["index"] for i in items] == [0, 2] and items[0]["images"].shape == (1, 3, 48, 64)
    assert items[1]["frames"].tolist() == [2] and video.fps == pytest.approx(12.5)
    assert video.paced and not Video(camera=0).paced
    with pytest.raises(ValueError, match="either path or camera"):
        Video()


def test_jsonl_writes_a_header_and_one_line_per_row(tmp_path: Path) -> None:
    from tysirai.runtime.sinks import JSONL

    sink = JSONL(str(tmp_path / "log" / "out.jsonl"), rows="boxes")
    sink.start({"models": {"det": {"model": "m"}}})
    boxes = torch.tensor([[1.0, 2, 3, 4], [5, 6, 7, 8]])
    sink.write({"frame": 7, "boxes": boxes, "age": torch.tensor([30.5, float("nan")])}, {})
    sink.write({"frame": 8, "boxes": torch.zeros(0, 4), "age": torch.zeros(0)}, {})
    sink.close()
    lines = [json.loads(line) for line in (tmp_path / "log" / "out.jsonl").read_text().splitlines()]
    assert lines[0] == {"models": {"det": {"model": "m"}}}
    assert lines[1:] == [
        {"frame": 7, "boxes": [1.0, 2.0, 3.0, 4.0], "age": 30.5},
        {"frame": 7, "boxes": [5.0, 6.0, 7.0, 8.0], "age": None},
    ]


def test_jsonl_2_splits_the_named_inputs_only(tmp_path: Path) -> None:
    from tysirai.runtime.sinks import JSONL, JSONL2

    def lines(sink: JSONL) -> list[dict[str, Any]]:
        sink.start({})
        for frame, faces in enumerate((1, 2, 0, 3, 2)):
            values = {"frame": torch.tensor([frame]), "track": torch.arange(faces)}
            sink.write({**values, "size": torch.tensor([480, 640])}, {})
        sink.close()
        return [json.loads(line) for line in sink.path.read_text().splitlines()]

    got = lines(JSONL2(str(tmp_path / "2.jsonl"), rows=["track"], header=False))
    assert [(r["frame"], r["track"]) for r in got] == [
        (0, 0), (1, 0), (1, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1),
    ]  # fmt: skip
    assert all(r["size"] == [480, 640] for r in got)
    assert len(lines(JSONL2(str(tmp_path / "all.jsonl"), header=False))) == 5  # one per item
    with pytest.warns(UserWarning, match="split in some images") as told:
        old = lines(JSONL(str(tmp_path / "1.jsonl"), rows="track", header=False))
    assert len(told) == 2 and old[1]["size"] == 480  # `frame` and `size`, once; version 1 stays


def test_jsonl_2_refuses_rows_that_do_not_fit(tmp_path: Path) -> None:
    from tysirai.runtime.sinks import JSONL2

    for rows in ("track", []):
        with pytest.raises(ValueError, match="rows is a list"):
            JSONL2(str(tmp_path / "x.jsonl"), rows=rows)  # type: ignore[arg-type]
    sink = JSONL2(str(tmp_path / "x.jsonl"), rows=["track", "age"], header=False)
    sink.start({})
    with pytest.raises(ValueError, match=r"\['age'\] are not inputs"):
        sink.write({"track": [1]}, {})
    with pytest.raises(ValueError, match="'track': 2, 'age': 1"):
        sink.write({"track": [1, 2], "age": torch.tensor([30.0])}, {})
    with pytest.raises(ValueError, match="'age': None"):
        sink.write({"track": [1], "age": 30.0}, {})
    sink.close()


def test_jsonl_leaves_the_file_as_it_is_when_the_header_cannot_be_written(
    tmp_path: Path,
) -> None:
    from tysirai.runtime.sinks import JSONL

    log = tmp_path / "log.jsonl"
    log.write_text("kept\n")
    with pytest.raises(TypeError):
        JSONL(str(log)).start({"bad": object()})
    with pytest.raises(UnicodeEncodeError):  # a surrogate-escaped file name
        JSONL(str(log)).start({"pipeline": "g\udcff.json"})
    assert log.read_text() == "kept\n"


def test_the_video_writer_draws_the_boxes_and_labels(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    from tysirai.runtime.sinks import VideoWriter, annotate

    image = torch.zeros(1, 3, 120, 160, dtype=torch.uint8)
    boxes = torch.tensor([[20.0, 40, 50, 50]])
    plain = annotate(image)
    drawn = annotate(image, boxes, ["#1 30y"])
    assert plain.sum() == 0 and drawn[40, 20:70].any() and drawn[:40].any()  # box, then label
    sink = VideoWriter(str(tmp_path / "out.mp4"), label="#{track} {age:.0f}y")
    sink.start({"fps": 10.0})
    for _ in range(3):
        sink.write({"images": image, "boxes": boxes, "track": [1], "age": [30.2]}, {})
    sink.write({"images": None, "boxes": boxes, "track": [1], "age": [30.2]}, {})  # too late
    sink.close()
    capture = cv2.VideoCapture(str(tmp_path / "out.mp4"))
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    capture.release()
    with pytest.raises(ValueError, match="label"):
        sink.write({"images": image, "boxes": boxes}, {})  # no `track` for the label


@pytest.mark.parametrize("kind", ["VideoWriter", "VideoWriter2"])
def test_a_video_keeps_its_size_when_the_images_change(tmp_path: Path, kind: str) -> None:
    cv2 = pytest.importorskip("cv2")
    from tysirai.runtime import sinks

    def write(sink: Any, sizes: list[tuple[int, int]]) -> None:
        sink.start({})
        try:
            for i, (h, w) in enumerate(sizes):
                image = torch.full((1, 3, h, w), 200, dtype=torch.uint8)
                sink.write({"images": image}, {"time": i / 10})
        finally:
            sink.close()

    turned = [(48, 64)] * 2 + [(64, 48)] * 3
    path = tmp_path / "fit.mp4"
    with pytest.warns(UserWarning, match="image 3 is 48 x 64, .* is 64 x 48") as told:
        write(getattr(sinks, kind)(str(path), fps=10), turned)
    assert len(told) == 1
    capture, frames = cv2.VideoCapture(str(path)), []
    while (read := capture.read())[0]:
        frames.append(read[1])
    capture.release()
    assert len(frames) == 5 and {f.shape for f in frames} == {(48, 64, 3)}
    assert frames[0].min() > 150  # filled
    assert frames[-1][:, :10].max() < 60 and frames[-1][:, -10:].max() < 60  # black borders
    assert frames[-1][:, 24:40].min() > 150
    with pytest.raises(ValueError, match="image 3 is 48 x 64"):
        write(getattr(sinks, kind)(str(tmp_path / "e.mp4"), fps=10, resize="error"), turned)
    with pytest.raises(ValueError, match="fit or error"):
        getattr(sinks, kind)(str(path), resize="crop")


def test_tysirai_run_runs_a_pipeline_file(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from tysirai.cli.main import app

    Collect.seen.clear()
    file = tmp_path / "pipeline.json"
    file.write_text(json.dumps(doc()), encoding="utf-8")
    result = CliRunner().invoke(app, ["run", str(file), "--device", "cpu", "--set", "numbers.n=3"])
    assert result.exit_code == 0, result.output
    assert "read 3, processed 3, skipped 0" in result.output and len(Collect.seen) == 3
    bad = CliRunner().invoke(app, ["run", str(file), "--set", "nope.n=1"])
    assert bad.exit_code == 2 and "no node 'nope'" in bad.output


def test_each_sink_reference_has_its_own_output() -> None:
    d = doc()
    d["nodes"]["a__b"] = {"type": "pipetest.Double@1", "inputs": {"x": "numbers:x"}}
    d["nodes"]["sink"]["inputs"].update(first="a__b:y", second="double:y")
    p = split(d)
    assert len(set(p.outputs.values())) == len(p.outputs) == 2  # `double:y` read twice: shared


def test_a_sink_cannot_write_the_source_or_another_sink(tmp_path: Path) -> None:
    from tysirai.runtime.pipeline import _check_paths

    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"video")
    d = {
        "schema": "graph/1",
        "nodes": {
            "video": {"type": "io.Video@1", "args": {"path": str(clip)}},
            "double": {"type": "pipetest.Double@1", "inputs": {"x": "video:images"}},
            "log": {"type": "io.JSONL@1", "args": {"path": str(clip)}, "inputs": {"y": "double:y"}},
        },
    }
    with pytest.raises(ValueError, match="same file"):
        _check_paths(split(d))
    assert clip.read_bytes() == b"video"
    d["nodes"]["log"]["args"]["path"] = str(tmp_path / "log.jsonl")
    d["nodes"]["every2"] = {"type": "io.Video@1", "args": {"path": str(clip), "every": 2}}
    _check_paths(split(d))  # two sources may read one file
    del d["nodes"]["every2"]
    document = tmp_path / "pipeline.json"  # a sink on the pipeline file, the source elsewhere
    d["nodes"]["log"]["args"]["path"] = str(document)
    with pytest.raises(ValueError, match="log and the pipeline file"):
        _check_paths(split(d), document)
    d["nodes"]["log"]["args"]["path"] = str(tmp_path / "log.jsonl")
    d["nodes"]["out"] = {
        "type": "io.JSONL@1",
        "args": {"path": str(tmp_path / "." / "log.jsonl")},
        "inputs": {"y": "double:y"},
    }
    with pytest.raises(ValueError, match="same file"):
        _check_paths(split(d))
    del d["nodes"]["out"]
    d["nodes"]["video"]["args"] = {"camera": "rtsp://cam/log.jsonl"}
    d["nodes"]["log"]["args"]["path"] = "log.jsonl"
    _check_paths(split(d))  # a stream URL is not a local file
    if os.name != "nt":  # one POSIX file: a sink path is always a local file
        d["nodes"]["log"]["args"]["path"] = f"{tmp_path}/a://b.jsonl"  # keeps the ://
        d["nodes"]["out"] = {
            **d["nodes"]["log"],
            "args": {"path": str(tmp_path / "a:" / "b.jsonl")},
        }
        with pytest.raises(ValueError, match="same file"):
            _check_paths(split(d))
        del d["nodes"]["out"]
    d["nodes"]["log"]["args"]["path"] = str(tmp_path / "log.jsonl")
    # a string camera is opened as a file too
    d["nodes"]["video"]["args"] = {"camera": str(tmp_path / "log.jsonl")}
    with pytest.raises(ValueError, match="same file"):
        _check_paths(split(d))


def test_the_header_hides_the_password_of_a_url() -> None:
    from tysirai.runtime.pipeline import _redact

    assert _redact("rtsp://admin:secret@10.0.0.2/live") == "rtsp://***@10.0.0.2/live"
    assert _redact("clip.mp4") == "clip.mp4" and _redact(3) == 3
    assert _redact({"urls": ["rtsp://u:p@h/x", 1]}) == {"urls": ["rtsp://***@h/x", 1]}
    assert _redact(Path("out") / "log.jsonl") == str(Path("out") / "log.jsonl")

    class Target:  # any os.PathLike, not only pathlib
        def __fspath__(self) -> str:
            return "rtsp://u:p@cam/live"

    assert _redact(Target()) == "rtsp://***@cam/live"
    # no user in the authority; the query and fragment are dropped (they can hold a token)
    assert _redact("rtsp://camera.example?contact=alice@example.net") == "rtsp://camera.example"
    assert _redact("rtsp:/\t/u:p@cam/live") == "rtsp://***@cam/live"  # parsers drop tabs
    # an authority nested in another URL, as FFmpeg reads it
    assert (
        _redact("concat:rtsp://u:p@cam/a|rtsp://v:q@cam/b")
        == "concat:rtsp://***@cam/a|rtsp://***@cam/b"
    )
    assert _redact("rtsp://h/x#a@b") == "rtsp://h/x"
    assert _redact("rtsp://u:p@h/x?token=1#f") == "rtsp://***@h/x"
    assert _redact("http://[") == "http://["  # not a URL: kept as text
    assert _redact("rtsp://u:p@[bad/x") == "rtsp://***@[bad/x"  # malformed: still masked
    assert _redact(" rtsp://u:p@[bad/x") == " rtsp://***@[bad/x"
    assert _redact("\x01rtsp://u:p@[bad/x") == "\x01rtsp://***@[bad/x"  # as urlsplit strips


def test_a_late_item_keeps_its_values_but_not_its_image(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(pipeline, "KEPT", 2)

    class Late:  # gives one output, for the first input, after every input was sent
        def run_indexed(self, inputs):  # type: ignore[no-untyped-def]
            list(inputs)
            yield 0, {}

    source = [{"images": torch.zeros(1), "frames": torch.tensor([i]), "index": i} for i in range(5)]
    got: list[Any] = []
    counts = {"read": 0, "processed": 0, "skipped": 0, "paused": 0}
    pipeline._streamed(
        Late(), source, lambda item: {}, lambda item, out: got.append(item) or False,
        counts, None, {"images"},
    )  # fmt: skip
    assert got[0]["images"] is None and got[0]["frames"].tolist() == [0]


@register_source("pipetest.Frames@1")
class Frames:
    """Images `images` of the value i for i < `n`, and `frames` = [i], faster than any node."""

    types: ClassVar[dict[str, str]] = {"images": "image", "frames": "frame_index"}
    paced = False

    def __init__(self, n: int = 12) -> None:
        self.n = n

    def __iter__(self):  # type: ignore[no-untyped-def]
        for i in range(self.n):
            yield {
                "images": torch.full((1, 3, 2, 2), i, dtype=torch.uint8),
                "frames": torch.tensor([i]),
            }


@register_node("pipetest.SlowValue@1")
class SlowValue(Node):
    """The value of each image, after 20 ms."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "D", semantic="features")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        time.sleep(0.02)
        return {"y": inputs["images"].float().mean(dim=(2, 3))}


@register_node("pipetest.Numbered@1")
class Numbered(SlowValue):
    """`SlowValue` that also reads the frame index."""

    inputs: ClassVar[dict[str, Port]] = {**SlowValue.inputs, "frames": Tensor("B", dtype="int64")}


@register_node("pipetest.Index@1")
class Index(Node):
    """The frame index as a feature; reads no image."""

    inputs: ClassVar[dict[str, Port]] = {"frames": Tensor("B", dtype="int64")}
    outputs: ClassVar[dict[str, Port]] = SlowValue.outputs

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": inputs["frames"].float()[:, None]}


def slow(edges: dict[str, Any] | None = None, sources: int = 1) -> dict[str, Any]:
    """A source, a slow node and a sink that reads both; `sources`: 2 adds a second camera."""
    cam = {"type": "pipetest.Frames@1", "args": {}}
    d: dict[str, Any] = {
        "schema": "graph/1",
        "nodes": {
            "cam": cam,
            "value": {"type": "pipetest.SlowValue@1", "inputs": {"images": "cam:images"}},
            "sink": {
                "type": "pipetest.Collect@1",
                "inputs": {"y": "value:y", "image": "cam:images"},
            },
        },
    }
    if sources == 2:
        d["nodes"]["left"] = cam
        d["nodes"]["other"] = {"type": "pipetest.SlowValue@1", "inputs": {"images": "left:images"}}
        d["nodes"]["sink"]["inputs"]["other"] = "other:y"
    if edges is not None:
        d["runtime"] = {"edges": edges}
    return d


@pytest.mark.parametrize(
    ("edges", "sources"),
    [
        ({"cam:images": {"policy": "FIFO", "max": 5}}, 1),
        ({"cam:images": {"policy": "BROADCAST", "max": 5}}, 1),
        ({"images": {"max": 5}}, 1),  # the name of the graph input, and FIFO by default
        ({"cam:images": {"max": 5}, "left:images": {"max": 5}}, 2),
    ],
)
def test_a_fifo_queue_of_a_source_keeps_every_frame(
    monkeypatch: pytest.MonkeyPatch, edges: dict[str, Any], sources: int
) -> None:
    monkeypatch.setattr(pipeline, "KEPT", 2)  # fewer than the queue holds
    Collect.seen.clear()
    counts = pipeline.run(slow(edges, sources), stream=True, device="cpu")
    assert (counts["read"], counts["processed"], counts["skipped"]) == (12, 12, 0)
    assert [int(v["y"][0, 0]) for v in Collect.seen] == list(range(12))
    # the sinks still get the image of a frame that waited in the queue
    assert [int(v["image"][0, 0, 0, 0]) for v in Collect.seen] == list(range(12))


@pytest.mark.parametrize("queue", [{"max": 30}, {"policy": "BATCH", "max": 10, "timeout_ms": 0}])
def test_a_frame_keeps_its_image_when_only_the_other_camera_drops_frames(
    monkeypatch: pytest.MonkeyPatch, queue: dict[str, Any]
) -> None:
    """The frames of `cam` wait in a queue longer than KEPT; `left` keeps the newest only."""
    monkeypatch.setattr(pipeline, "KEPT", 12)
    monkeypatch.setattr(SlowValue, "rowwise", True)
    Collect.seen.clear()
    d = slow({"cam:images": queue, "left:images": {"policy": "LIFO", "max": 1}}, 2)
    d["nodes"]["cam"] = d["nodes"]["left"] = {"type": "pipetest.Frames@1", "args": {"n": 60}}
    counts = pipeline.run(d, stream=True, device="cpu")
    assert counts["processed"] == len(Collect.seen) > 1 and counts["skipped"] > 0
    for v in Collect.seen:
        assert v["image"] is not None and int(v["image"][0, 0, 0, 0]) == int(v["y"][0, 0])


@register_source("pipetest.Many@1")
class Many(Frames):
    """Like `Frames`, a frame each millisecond; counts the images that are still in memory."""

    alive: ClassVar[list[weakref.ref[torch.Tensor]]] = []
    most: ClassVar[int] = 0

    def __iter__(self):  # type: ignore[no-untyped-def]
        Many.alive, Many.most = [], 0
        for i in range(self.n):
            image = torch.full((1, 3, 2, 2), i % 256, dtype=torch.uint8)
            item = {"images": image, "frames": torch.tensor([i])}
            del image
            Many.alive = [ref for ref in Many.alive if ref() is not None]
            Many.alive.append(weakref.ref(item["images"]))
            Many.most = max(Many.most, len(Many.alive))
            yield item
            del item
            time.sleep(0.001)


@register_node("pipetest.AtOnce@1")
class AtOnce(Node):
    """The value of each image, at once."""

    inputs: ClassVar[dict[str, Port]] = SlowValue.inputs
    outputs: ClassVar[dict[str, Port]] = SlowValue.outputs

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": inputs["images"].float().mean(dim=(2, 3))}


@register_node("pipetest.Later@1")
class Later(Node):
    """Its input, after `delay` seconds."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = SlowValue.outputs

    def __init__(self, delay: float = 0.0) -> None:
        super().__init__()
        self.delay = delay

    def forward(self, **inputs: Any) -> dict[str, Any]:
        time.sleep(self.delay)
        return {"y": inputs["x"]}


def test_images_are_freed_when_a_link_inside_the_graph_drops_frames(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The camera never waits: the link before the slow node drops what comes too early."""
    monkeypatch.setattr(pipeline, "KEPT", 12)
    Collect.seen.clear()
    d = slow({"cam:images": {"max": 5}, "fast:y": {"policy": "LIFO", "max": 1}})
    d["nodes"] |= {
        "cam": {"type": "pipetest.Many@1", "args": {"n": 300}},
        "fast": {"type": "pipetest.AtOnce@1", "inputs": {"images": "cam:images"}},
        "value": {"type": "pipetest.Later@1", "args": {"delay": 0.5}, "inputs": {"x": "fast:y"}},
    }
    counts = pipeline.run(d, stream=True, device="cpu")
    assert counts["skipped"] > 200
    assert Many.most < 60


def test_a_frame_keeps_its_image_in_a_long_row_of_nodes(monkeypatch: pytest.MonkeyPatch) -> None:
    """The links without a setting hold frames too, before the slow node at the end."""
    monkeypatch.setattr(pipeline, "KEPT", 12)
    Collect.seen.clear()
    d = slow({"cam:images": {"max": 5}, "left:images": {"policy": "LIFO", "max": 1}}, 2)
    d["nodes"]["cam"] = d["nodes"]["left"] = {"type": "pipetest.Many@1", "args": {"n": 120}}
    d["nodes"]["step0"] = {"type": "pipetest.AtOnce@1", "inputs": {"images": "cam:images"}}
    for i in range(1, 9):
        d["nodes"][f"step{i}"] = {"type": "pipetest.Later@1", "inputs": {"x": f"step{i - 1}:y"}}
    last = {"type": "pipetest.Later@1", "args": {"delay": 0.02}, "inputs": {"x": "step8:y"}}
    d["nodes"]["value"] = last
    d["nodes"]["other"] = {"type": "pipetest.AtOnce@1", "inputs": {"images": "left:images"}}
    pipeline.run(d, stream=True, device="cpu")
    assert len(Collect.seen) > 1
    for v in Collect.seen:
        assert v["image"] is not None and int(v["image"][0, 0, 0, 0]) == int(v["y"][0, 0])


@pytest.mark.parametrize(
    ("edges", "more"),
    [
        ({}, 0),  # LIFO
        ({"value:y": {"max": 100}}, 100),
        ({"cam:images": {"max": 200}, "value:y": {"max": 100}}, 300),
        ({"cam:images": {"policy": "BATCH", "max": 10}}, 38),  # and 8 of `value:y`
        ({"cam:frames": {"max": 500}}, 0),  # no image
    ],
)
def test_the_queues_that_drop_nothing_count_for_the_images_that_wait(
    monkeypatch: pytest.MonkeyPatch, edges: dict[str, Any], more: int
) -> None:
    seen: list[Any] = []
    monkeypatch.setattr(pipeline, "_streamed", lambda *args: seen.append(args[9]))
    monkeypatch.setattr(SlowValue, "rowwise", True)
    d = slow(edges)
    reads = {"images": "cam:images", "frames": "cam:frames"}
    d["nodes"]["value"] = {"type": "pipetest.Numbered@1", "inputs": reads}
    pipeline.run(d, stream=True, device="cpu")
    assert seen == [pipeline.KEPT + more]


def test_images_that_only_a_sink_reads_are_freed(monkeypatch: pytest.MonkeyPatch) -> None:
    """The queue of the frame index holds 4096 items: it does not bound the images."""
    seen: list[Any] = []
    monkeypatch.setattr(pipeline, "_streamed", lambda *args: seen.append((args[6], args[9])))
    d = slow()
    d["nodes"]["value"] = {"type": "pipetest.Index@1", "inputs": {"frames": "cam:frames"}}
    pipeline.run(d, stream=True, device="cpu")
    assert seen == [({"images"}, pipeline.KEPT)]


def test_an_image_input_without_settings_keeps_the_newest_frame() -> None:
    for edges in (None, {"value:y": {"max": 3}}, {"cam:images": {"policy": "LIFO", "max": 2}}):
        Collect.seen.clear()
        counts = pipeline.run(slow(edges), stream=True, device="cpu")
        assert counts["skipped"] > 0 and counts["processed"] + counts["skipped"] == 12
        assert int(Collect.seen[-1]["y"][0, 0]) == 11  # the newest is not dropped


@pytest.mark.parametrize(
    ("edges", "message"),
    [
        ({"cam:frames": {"max": 5}}, "runtime.edges.cam:frames: no node reads it"),
        ({"cam:nope": {"max": 5}}, "runtime.edges.cam:nope: 'cam' has no output 'nope'"),
        ({"cam:images": {"max": 5}, "images": {"max": 4}}, "images.* is set twice"),
        ({"images": {"max": 5}, "cam:images": {"max": 5}}, "images.* is set twice"),
        ({"sink:y": {"max": 5}}, "runtime.edges.sink:y: unknown node"),
    ],
)
def test_a_wrong_edge_of_a_source_is_refused(edges: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        pipeline.run(slow(edges), stream=True, device="cpu")


@pytest.mark.parametrize(
    "runtime", [[1], {"edges": [1]}, {"edges": {"cam:images": 3}}, {"edges": {1: {"max": 5}}}]
)
def test_malformed_runtime_settings_are_refused_as_in_a_graph(runtime: Any) -> None:
    with pytest.raises(SchemaError, match="runtime"):
        pipeline.run(slow() | {"runtime": runtime}, device="cpu")


@pytest.mark.parametrize(
    ("policy", "freed"), [("FIFO", set()), ("BROADCAST", set()), ("CONSTANT", {"images"})]
)
def test_waiting_images_are_kept_only_when_no_frame_is_dropped(
    monkeypatch: pytest.MonkeyPatch, policy: str, freed: set[str]
) -> None:
    seen: list[Any] = []
    monkeypatch.setattr(pipeline, "_streamed", lambda *args: seen.append(args[6]))
    d = slow({"cam:images": {"policy": policy}})
    reads = {"images": "cam:images", "frames": "cam:frames"}  # CONSTANT needs a streaming key too
    d["nodes"]["value"] = {"type": "pipetest.Numbered@1", "inputs": reads}
    pipeline.run(d, stream=True, device="cpu")
    assert seen == [freed]


def test_two_image_inputs_read_by_one_node_share_one_executor() -> None:
    from types import SimpleNamespace

    nodes = {
        "a": SimpleNamespace(inputs={"x": "left"}),
        "b": SimpleNamespace(inputs={"x": "right"}),
        "both": SimpleNamespace(inputs={"l": "left", "r": "right", "x": "a:y"}),
    }
    model = SimpleNamespace(
        executor=SimpleNamespace(order=["a", "b", "both"]),
        document=SimpleNamespace(nodes=nodes, runtime=None),
    )
    seen: dict = {}

    def fake(executor: Any, **kw: Any) -> None:
        seen.update(kw)

    import tysirai.runtime.stream as stream_module

    original = stream_module.StreamExecutor
    stream_module.StreamExecutor = fake  # type: ignore[assignment,misc]
    try:
        pipeline._stream_executor(model, {"left": "image", "right": "image"})
    finally:
        stream_module.StreamExecutor = original  # type: ignore[misc]
    assert seen["executors"] == {"frame_0": ["a", "b", "both"]}

    # merged from `a` on, the group also takes `h`, which `b` waits for
    nodes["h"] = SimpleNamespace(inputs={"x": "frames"})
    nodes["b"] = SimpleNamespace(inputs={"x": "right", "z": "h:y"})
    model.executor.order = ["a", "h", "b", "both"]
    stream_module.StreamExecutor = fake  # type: ignore[assignment,misc]
    try:
        pipeline._stream_executor(model, {"left": "image", "right": "image", "frames": "index"})
    finally:
        stream_module.StreamExecutor = original  # type: ignore[misc]
    assert seen["executors"] == {"frame_0": ["a", "h", "b", "both"]}


def test_the_video_source_stops_at_its_limit_without_reading_further(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tysirai.data.readers.video import Frame
    from tysirai.runtime import sources

    asked: list[int] = []

    def frames(target: Any, every: int = 1):  # type: ignore[no-untyped-def]
        for i in range(10):
            asked.append(i)
            yield Frame(i, i / 30, torch.zeros(3, 2, 2, dtype=torch.uint8))

    monkeypatch.setattr(sources.Video, "_open", lambda self: None)  # no real camera
    monkeypatch.setattr(sources, "read_video", frames)
    assert [i["index"] for i in sources.Video(camera=0, limit=2)] == [0, 1] and asked == [0, 1]


def test_a_camera_is_released_even_when_its_reader_never_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tysirai.runtime import sources

    released: list[int] = []
    camera = type("Capture", (), {"release": lambda self: released.append(1)})()

    def opened(self: Any) -> None:
        self.capture, self.rate = camera, 25.0

    def broken(target: Any, every: int = 1) -> Any:
        raise RuntimeError("no reader")  # fails before its generator holds the camera

    monkeypatch.setattr(sources.Video, "_open", opened)
    monkeypatch.setattr(sources, "read_video", broken)
    video = sources.Video(camera=0)
    assert video.fps == 25.0
    with pytest.raises(RuntimeError, match="no reader"):
        list(video)
    assert released == [1] and video.capture is None


class FakeCamera:
    """A camera that gives 3 black frames at `rate` (0: no rate), and counts its opens."""

    opened: ClassVar[list[Any]] = []

    def __init__(self, source: Any, rate: float = 25.0, works: bool = True) -> None:
        FakeCamera.opened.append(source)
        self.rate, self.works, self.left, self.released = rate, works, 3, False

    def isOpened(self) -> bool:
        return self.works and not self.released

    def get(self, prop: int) -> float:
        return self.rate

    def read(self) -> tuple[bool, Any]:
        assert not self.released, "read after release"
        self.left -= 1
        return self.left >= 0, torch.zeros(2, 2, 3, dtype=torch.uint8).numpy()

    def release(self) -> None:
        self.released = True


@pytest.mark.parametrize(("rate", "works", "fps"), [(25.0, True, 12.5), (0.0, True, 15.0),
                                                    (25.0, False, 15.0)])  # fmt: skip
def test_a_camera_rate_is_read_from_the_capture_that_gives_the_frames(
    monkeypatch: pytest.MonkeyPatch, rate: float, works: bool, fps: float
) -> None:
    cv2 = pytest.importorskip("cv2")
    from tysirai.runtime.sources import Video

    FakeCamera.opened.clear()
    monkeypatch.setattr(cv2, "VideoCapture", lambda s: FakeCamera(s, rate, works))
    video = Video(camera=0, every=2)
    assert video.fps == fps  # over every; 30 when the camera gives no rate or does not open
    if works:
        camera = video.capture
        items = iter(video)
        assert next(items)["index"] == 0 and video.fps == fps  # read again: not reopened
        assert [i["index"] for i in items] == [2] and FakeCamera.opened == [0]  # one open
        assert camera.released and video.capture is None  # the reader released it
        unread = Video(camera=0)
        assert unread.fps == (rate or 30.0)
        held = unread.capture
        unread.close()  # never iterated: close releases the camera
        assert held.released and unread.capture is None
        FakeCamera.opened.clear()
        first = Video(camera=0)
        frames = iter(first)
        assert next(frames)["index"] == 0  # iterated before the rate is asked for
        assert first.fps == (rate or 30.0) and FakeCamera.opened == [0]  # not opened again
    else:
        assert video.capture is None


def test_a_placed_node_runs_on_its_device_with_its_inputs_moved() -> None:
    Collect.seen.clear()
    pipeline.run(doc(), device="cpu", overrides={"numbers.n": 2}, place={"double": "meta"})
    assert [v["y"].device.type for v in Collect.seen] == ["meta", "meta"]  # moved at the link
    Collect.seen.clear()
    pipeline.run(
        doc(), stream=True, device="cpu", overrides={"numbers.n": 2}, place={"double": "meta"}
    )
    assert [v["y"].device.type for v in Collect.seen] == ["meta", "meta"]  # stream mode too
    Collect.seen.clear()
    pipeline.run(doc(), device="cpu", overrides={"numbers.n": 2}, place={"double": "cpu"})
    assert torch.equal(Collect.seen[1]["y"], torch.full((1, 2), 2.0))  # same values
    with pytest.raises(ValueError, match="no node or component named"):
        pipeline.run(doc(), device="cpu", place={"nope": "cpu"})


def test_a_component_is_placed_with_all_its_inlined_nodes() -> None:
    d = doc()
    d["nodes"]["comp__double"] = d["nodes"].pop("double")
    d["nodes"]["sink"]["inputs"]["y"] = "comp__double:y"
    d["runtime"] = {"placement": {"comp": "meta"}}  # from the file
    Collect.seen.clear()
    pipeline.run(d, device="cpu", overrides={"numbers.n": 1})
    assert Collect.seen[0]["y"].device.type == "meta"
    d["runtime"] = None  # an explicit null section: no placement
    Collect.seen.clear()
    pipeline.run(d, device="cpu", overrides={"numbers.n": 1})
    assert Collect.seen[0]["y"].device.type == "cpu"


def test_io_video_1_keeps_the_released_camera_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai.runtime import sources

    def never(self: Any) -> None:
        raise AssertionError("@1 does not open a camera for its rate")

    asked: list[Any] = []

    def frames(target: Any, every: int = 1):  # type: ignore[no-untyped-def]
        asked.append(target)
        yield from ()

    monkeypatch.setattr(sources.Video, "_open", never)
    monkeypatch.setattr(sources, "read_video", frames)
    video = pipeline.SOURCES["io.Video@1"](camera=0, every=2)
    assert video.fps == 15.0 and list(video) == [] and asked == [0]  # the camera, not a capture
    with pytest.raises(ValueError, match=r"io\.Video@1: give either"):
        pipeline.SOURCES["io.Video@1"]()


def test_io_video_1_probes_a_file_on_each_read(monkeypatch: pytest.MonkeyPatch) -> None:
    cv2 = pytest.importorskip("cv2")
    rates = iter([25.0, 50.0, 0.0])

    class Capture:
        def __init__(self, target: str) -> None:
            self.rate = next(rates)

        def get(self, prop: int) -> float:
            return self.rate

        def release(self) -> None:
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    video = pipeline.SOURCES["io.Video@1"](path="clip.mp4")
    assert [video.fps, video.fps, video.fps] == [25.0, 50.0, 30.0]  # a replaced file, then none


def test_a_camera_whose_rate_cannot_be_read_is_released(monkeypatch: pytest.MonkeyPatch) -> None:
    cv2 = pytest.importorskip("cv2")
    released: list[int] = []

    class Capture:
        def __init__(self, target: int) -> None:
            pass

        def isOpened(self) -> bool:
            return not released

        def get(self, prop: int) -> float:
            raise RuntimeError("the driver failed")

        def release(self) -> None:
            released.append(1)

    from tysirai.runtime.sources import Video  # registers the sources too

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    video = Video(camera=0)
    with pytest.raises(RuntimeError, match="driver failed"):
        next(iter(video))
    assert released and video.capture is None  # nothing left for close
    from pathlib import PurePath

    assert Video(path=PurePath("clip.mp4")).target == "clip.mp4"  # a file name, not a capture


def test_io_video_2_reads_the_rate_of_each_new_capture(monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai.runtime import sources

    rates = iter([25.0, 50.0])

    def opened(self: Any) -> None:
        self.capture, self.rate = None, next(rates)

    monkeypatch.setattr(sources.Video, "_open", opened)
    monkeypatch.setattr(sources, "read_video", lambda target, every=1: (f for f in ()))
    video = pipeline.SOURCES["io.Video@2"](camera=0)
    assert video.fps == 25.0 and list(video) == []
    assert video.fps == 50.0  # the camera was opened again: its rate now, not the old one


def test_read_video_releases_a_given_capture_that_is_not_open() -> None:
    pytest.importorskip("cv2")
    from tysirai.data.readers.video import read_video

    released: list[int] = []
    capture = type(
        "Capture", (), {"isOpened": lambda self: False, "release": lambda self: released.append(1)}
    )()
    with pytest.raises(OSError, match="cannot open"):
        next(read_video(capture))
    assert released == [1]


@register_node("pipetest.Mean@1")
class Mean(Node):
    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", 3, "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", "D", semantic="features")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": inputs["x"].float().mean((1, 2, 3))[:, None]}


def video_doc(log: Path, **video: Any) -> dict[str, Any]:
    return {
        "schema": "graph/1",
        "nodes": {
            "video": {"type": "io.Video@2", "args": video},
            "mean": {"type": "pipetest.Mean@1", "inputs": {"x": "video:images"}},
            "log": {
                "type": "io.JSONL@1",
                "args": {"path": str(log), "header": False},
                "inputs": {"y": "mean:y", "index": "video:index"},
            },
        },
    }


@pytest.fixture
def camera(monkeypatch: pytest.MonkeyPatch) -> None:
    """A live camera that is lost after 3 frames, and announces no number of frames."""
    cv2 = pytest.importorskip("cv2")

    class Live(FakeCamera):
        def get(self, prop: int) -> float:
            return -1.0 if prop == cv2.CAP_PROP_FRAME_COUNT else self.rate

    monkeypatch.setattr(cv2, "VideoCapture", Live)


@pytest.mark.parametrize("stream", [False, True])
def test_a_lost_camera_fails_the_run_with_its_log_kept(
    camera: None, tmp_path: Path, stream: bool
) -> None:
    from typer.testing import CliRunner

    from tysirai.cli.main import app

    log, file = tmp_path / "log.jsonl", tmp_path / "pipeline.json"
    with pytest.raises(pipeline.SourceLostError, match=r"^the camera 0 .* after 3 frames"):
        pipeline.run(video_doc(log, camera=0), device="cpu", stream=stream)
    lines = log.read_text(encoding="utf-8").splitlines()  # closed: every line is on disk
    assert json.loads(lines[-1])["index"] == 2 and (stream or len(lines) == 3)
    file.write_text(json.dumps(video_doc(log, camera=0)), encoding="utf-8")
    args = ["run", str(file), "--device", "cpu", *(["--stream"] if stream else [])]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 1 and "gives no frame any more" in result.output


@pytest.mark.parametrize("stream", [False, True])
def test_a_camera_run_ended_on_purpose_is_a_success(
    camera: None, tmp_path: Path, stream: bool
) -> None:
    log = tmp_path / "log.jsonl"
    # the limit is the last frame the camera gives: it is not asked for one more
    counts = pipeline.run(video_doc(log, camera=0, limit=3), device="cpu", stream=stream)
    assert counts["read"] == 3 and counts["ended"] == "limit"
    stop = threading.Event()
    stop.set()
    counts = pipeline.run(video_doc(log, camera=0), device="cpu", stream=stream, stop=stop)
    assert counts["ended"] == "cancelled"
    d = video_doc(log, camera=0)
    d["nodes"]["window"] = {  # as `q` in the window
        "type": "pipetest.Collect@1", "args": {"stop_after": 1}, "inputs": {"y": "mean:y"},
    }  # fmt: skip
    Collect.seen.clear()
    assert pipeline.run(d, device="cpu", stream=stream)["ended"] == "cancelled"


@pytest.mark.parametrize("stream", [False, True])
def test_a_cut_file_ends_with_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], stream: bool
) -> None:
    cv2 = pytest.importorskip("cv2")
    whole, cut, log = tmp_path / "whole.mkv", tmp_path / "cut.mkv", tmp_path / "log.jsonl"
    writer = cv2.VideoWriter(str(whole), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (64, 48))
    if not writer.isOpened():
        pytest.skip("this OpenCV writes no MKV")
    noise = torch.randint(0, 255, (40, 48, 64, 3), dtype=torch.uint8).numpy()
    for image in noise:
        writer.write(image)
    writer.release()
    counts = pipeline.run(
        video_doc(log, path=str(whole), realtime=False), device="cpu", stream=stream
    )
    assert counts["read"] == 40 and counts["ended"] == "end of file"
    assert "warning" not in capsys.readouterr().err
    cut.write_bytes(whole.read_bytes()[: whole.stat().st_size // 2])
    counts = pipeline.run(
        video_doc(log, path=str(cut), realtime=False), device="cpu", stream=stream
    )
    assert 0 < counts["read"] < 40 and counts["ended"] == "file incomplete"
    told = capsys.readouterr().err
    assert f"gave {counts['read']} frames, its header announces 40" in told


@pytest.mark.parametrize(
    ("args", "read", "announced", "ended"),
    [
        ({"path": "a.mp4"}, 300, 300, "end of file"),
        ({"path": "a.mp4"}, 295, 300, "end of file"),  # an estimate of the container
        ({"path": "a.mp4"}, 150, 300, "file incomplete"),
        ({"path": "a.h264"}, 150, 0, "end of file"),  # no announced number
        ({"camera": "http://host/a.mp4"}, 300, 300, "end of file"),  # a file by its address
        ({"camera": 0}, 300, 0, "source lost"),
    ],
)
def test_why_a_video_ended(args: dict[str, Any], read: int, announced: int, ended: str) -> None:
    from tysirai.runtime.sources import Video

    video = Video(**args)
    video._end(read, announced)
    assert video.ended == ended and bool(video.note) == (ended != "end of file")


def test_the_lost_camera_of_several_is_named(camera: None) -> None:
    from tysirai.runtime.sources import Video

    both = pipeline.Zip({"left": Video(camera=0, limit=9), "right": Video(camera=1)})
    assert len(list(both)) == 3 and both.ended == "source lost"
    assert both.note.startswith("left: the camera 0 gives no frame")


def test_set_takes_a_value_with_spaces() -> None:
    from types import SimpleNamespace

    from tysirai.runtime.pipeline import RunContext, command

    node = SimpleNamespace(mean=[0.1, 0.2], title="a")
    context = RunContext(SimpleNamespace(executor=SimpleNamespace(node=lambda name: node)), "cpu")
    for line in ("set n.mean [0.5,0.5]", "set n.mean [0.5, 0.25]", 'set n.title "two words"'):
        command(context, line)  # type: ignore[arg-type]
    assert (node.mean, node.title) == ([0.5, 0.25], "two words")


def _video(path: Path, times: list[float]) -> Path:
    """A video whose frame `i` is shown at `times[i]` seconds."""
    from fractions import Fraction

    av = pytest.importorskip("av")
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=30)
        codec = stream.codec_context
        codec.width, codec.height, codec.pix_fmt = 64, 48, "yuv420p"
        stream.time_base = codec.time_base = Fraction(1, 1000)
        for i, at in enumerate(times):
            image = torch.full((48, 64, 3), i, dtype=torch.uint8).numpy()
            frame = av.VideoFrame.from_ndarray(image, format="bgr24")
            frame.pts, frame.time_base = round(at * 1000), Fraction(1, 1000)
            out.mux(stream.encode(frame))
        out.mux(stream.encode())
    return path


@pytest.mark.parametrize("suffix", ["mp4", "mkv"])
def test_io_video_3_gives_the_timestamps_of_a_file(tmp_path: Path, suffix: str) -> None:
    from tysirai.runtime.sources import Video3

    pytest.importorskip("cv2")
    varies = [i / 30 for i in range(30)] + [1 + i / 10 for i in range(20)]  # 30, then 10 a second
    source = Video3(path=_video(tmp_path / f"varies.{suffix}", varies))
    assert source.times == "timestamps"
    assert [i["time"] for i in source] == pytest.approx(varies, abs=1e-3)
    kept = [i["time"] for i in Video3(path=source.target, every=7)]
    assert kept == pytest.approx(varies[::7], abs=1e-3)
    assert source.ended == "end of file" and not source.note  # the MKV announces 90 frames


def test_io_video_3_gives_the_times_of_io_video_2_at_a_constant_rate(tmp_path: Path) -> None:
    from tysirai.runtime.sources import Video, Video3

    cv2 = pytest.importorskip("cv2")
    even = tmp_path / "even.mp4"
    writer = cv2.VideoWriter(str(even), cv2.VideoWriter.fourcc(*"mp4v"), 25, (64, 48))
    for _ in range(30):
        writer.write(torch.zeros((48, 64, 3), dtype=torch.uint8).numpy())
    writer.release()
    old = [i["time"] for i in Video(path=even)]
    assert [i["time"] for i in Video3(path=even)] == pytest.approx(old, abs=1e-3)


def test_io_video_3_reads_the_clock_for_a_camera(
    monkeypatch: pytest.MonkeyPatch, camera: None
) -> None:
    from tysirai.data.readers import video as reader
    from tysirai.runtime.sources import Video, Video3

    ticks = iter([100.0, 100.2, 100.4])  # 5 frames a second; the camera declares 25
    monkeypatch.setattr(reader, "clock", type("Clock", (), {"monotonic": lambda: next(ticks)}))
    source = Video3(camera=0)
    assert source.times == "clock" and source.fps == 25.0
    assert [i["time"] for i in source] == pytest.approx([0.0, 0.2, 0.4])
    assert [i["time"] for i in Video(camera=0)] == pytest.approx([0.0, 0.04, 0.08])
    both = pipeline.Zip({"a": Video3(camera=0), "b": Video(camera=0)})
    assert both.times == {"a": "clock"}  # `b` declares none: the frame rate


def test_a_file_without_good_timestamps_takes_the_frame_rate() -> None:
    cv2 = pytest.importorskip("cv2")
    from tysirai.data.readers.video import read_video

    class Zeros(FakeCamera):
        def get(self, prop: int) -> float:
            return self.rate if prop == cv2.CAP_PROP_FPS else 0.0

    found = [f.time for f in read_video(Zeros(0), times="timestamps")]
    assert found == pytest.approx([0.0, 0.04, 0.08])
    with pytest.raises(ValueError, match="unknown times"):
        next(read_video(Zeros(0), times="later"))


def test_a_video_places_each_frame_at_its_time(tmp_path: Path) -> None:
    from tysirai.runtime.sinks import VideoWriter2

    def order(times: list[float | None]) -> list[int]:
        sink, put = VideoWriter2(str(tmp_path / "x.mp4"), fps=10), []
        sink._write = lambda frame: put.append(int(frame.max()))  # type: ignore[method-assign]
        for i, at in enumerate(times, 1):
            image = torch.full((1, 3, 4, 4), i, dtype=torch.uint8)
            sink.write({"images": image}, {} if at is None else {"time": at})
        sink.close()
        return put

    assert order([0.0, 0.1, 0.2]) == [1, 2, 3]
    assert order([0.0, 0.3, 0.4]) == [1, 1, 1, 2, 3]  # skipped frames: the one before stays
    assert order([0.2, 0.3]) == [1, 1, 1, 2]  # the first frames were skipped
    assert order([0.0, 0.1, 0.12, 0.2]) == [1, 3, 4]  # two frames for one place: the later one
    assert order([None, None, None]) == [1, 2, 3]  # a source without times
    assert order([]) == []


def test_a_stream_that_skips_frames_writes_a_video_as_long_as_its_source(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    source = _video(tmp_path / "in.mp4", [i / 25 for i in range(50)])

    class Slow(Mean):
        def forward(self, **inputs: Any) -> dict[str, Any]:
            time.sleep(0.15)
            return super().forward(**inputs)

    register_node("pipetest.SlowMean@1")(Slow)
    log, out = tmp_path / "log.jsonl", tmp_path / "out.mp4"
    d = video_doc(log, path=str(source))
    d["nodes"]["video"]["type"] = "io.Video@3"
    d["nodes"]["mean"]["type"] = "pipetest.SlowMean@1"
    d["nodes"]["log"]["args"]["header"] = True
    d["nodes"]["log"]["inputs"]["time"] = "video:time"
    d["nodes"]["out"] = {
        "type": "io.VideoWriter@2", "args": {"path": str(out)},
        "inputs": {"images": "video:images"},
    }  # fmt: skip
    counts = pipeline.run(d, device="cpu", stream=True)
    assert counts["skipped"] > 0
    header, *rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    assert header["time"] == "timestamps"
    capture = cv2.VideoCapture(str(out))
    frames, rate = capture.get(cv2.CAP_PROP_FRAME_COUNT), capture.get(cv2.CAP_PROP_FPS)
    capture.release()
    assert frames == round(rows[-1]["time"] * rate) + 1 and rate == pytest.approx(25, rel=0.02)
    assert abs(frames - 50) <= 1  # the last frame is never skipped


@pytest.mark.parametrize("suffix", ["mp4", "mkv"])
def test_a_whole_file_with_a_variable_rate_is_not_called_cut(tmp_path: Path, suffix: str) -> None:
    from tysirai.runtime.sources import Video

    pytest.importorskip("cv2")
    times = [i / 30 for i in range(60)] + [2 + i / 10 for i in range(40)]
    video = Video(path=_video(tmp_path / f"phone.{suffix}", times))  # the MKV announces 180
    assert len(list(video)) == 100 and video.ended == "end of file" and not video.note


@pytest.mark.parametrize("stream", [False, True])
def test_a_run_names_the_runtime_settings_without_an_effect_once(stream: bool) -> None:
    d = doc()
    d["runtime"] = {"deterministic": True}
    with pytest.warns(UserWarning, match="settings deterministic of the graph") as caught:
        pipeline.run(d, stream=stream, device="cpu")
    assert sum("have no effect" in str(w.message) for w in caught) == 1
