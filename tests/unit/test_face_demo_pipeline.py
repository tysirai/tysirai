"""The face demo as pipeline parts: face.DemoLog@1, face.DemoVideo@1 and the commands (#244)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tysirai.packs.face import demo
from tysirai.runtime import pipeline


def values(identity: bool = True) -> dict[str, Any]:
    out = {
        "frame": 7,
        "time": 0.23333,
        "track": torch.tensor([3, -1]),
        "box": torch.tensor([[10.04, 20.06, 30.0, 40.0], [1.0, 2.0, 3.0, 4.0]]),
        "score": torch.tensor([0.91234, 0.5]),
        "age": torch.tensor([31.26, math.nan]),
        "quality": torch.tensor([0.6543, 0.1]),
    }
    if identity:
        out |= {
            "identity": torch.tensor([1, -1]),
            "similarity": torch.tensor([0.71234, 0.1]),
            "gallery": torch.tensor([2, 2]),
        }
    return out


def test_the_rows_are_the_lines_of_the_face_demo_log() -> None:
    rows = demo.face_rows(values(), ["ann", "bob"], min_quality=0.3)
    assert rows[0] == {
        "frame": 7, "time": 0.233, "track": 3, "box": [10.0, 20.1, 30.0, 40.0], "score": 0.912,
        "age": 31.3, "quality": 0.654, "identity": "bob", "similarity": 0.712, "gallery": 2,
    }  # fmt: skip
    assert rows[1]["age"] is None and rows[1]["identity"] is None  # below min_quality; no match
    assert "identity" not in demo.face_rows(values(), [], None)[0]  # no gallery yet


def gallery_context(names: list[str]) -> Any:
    node = SimpleNamespace(names=names)
    executor = SimpleNamespace(keys=["gallery"], node=lambda name: node)
    return pipeline.RunContext(SimpleNamespace(executor=executor), "cpu")


def test_the_log_takes_the_names_of_the_gallery_node(tmp_path: Path) -> None:
    sink = demo.DemoLog(str(tmp_path / "faces.jsonl"), min_quality=0.3)
    sink.bind(gallery_context(["ann", "bob"]), {"identity": "gallery:identity"})
    with pytest.raises(ValueError, match="must read gallery:similarity"):
        demo.DemoLog("x.jsonl").bind(gallery_context([]), {"similarity": "other:similarity"})
    sink.start({"tysirai": "x"})
    sink.write(values(), {})
    sink.close()
    lines = [json.loads(line) for line in (tmp_path / "faces.jsonl").read_text().splitlines()]
    assert lines[0] == {"tysirai": "x", "gallery_people": 2, "min_quality": 0.3}
    assert [line["identity"] for line in lines[1:]] == ["bob", None]

    context = gallery_context([])  # an enrolment of the node `gallery` counts only for it
    context.state["face.gallery"] = SimpleNamespace(active=2)
    own, other = demo.DemoLog("a.jsonl"), demo.DemoLog("b.jsonl", gallery="other")
    context.model.executor.keys.append("other")
    own.bind(context, {})
    other.bind(context, {})
    assert (own.active, other.active) == (2, 0)


def test_the_video_labels_are_those_of_the_face_demo() -> None:
    rows = demo.face_rows(values(), ["ann", "bob"], None)
    assert [demo.label(row) for row in rows] == ["#3 31y q0.65 bob", "#-1 ?y q0.10"]
    sink = demo.DemoVideo("out.mp4")
    sink.bind(gallery_context([]), {})
    pytest.importorskip("cv2")
    read = {k: v for k, v in values(False).items() if k not in ("frame", "time")}  # as wired
    frame = sink.frame({"images": torch.zeros(1, 3, 60, 80, dtype=torch.uint8), **read})
    assert frame is not None and frame.shape == (60, 80, 3) and frame.any()
    assert sink.frame({"images": None, **read}) is None  # too late in stream mode


def test_the_threshold_command_checks_its_value() -> None:
    det = SimpleNamespace(score_threshold=0.5)
    executor = SimpleNamespace(keys=["det"], node=lambda name: det)
    context = pipeline.RunContext(SimpleNamespace(executor=executor), "cpu")
    assert pipeline.command(context, "threshold 0.8") == "detection threshold set to 0.8"
    queued: list[Any] = []
    stream = SimpleNamespace(set_param=lambda *a: queued.append(a))
    live = pipeline.RunContext(context.model, "cpu", stream)
    assert pipeline.command(live, "threshold 0.7") == "detection threshold queued: 0.7"
    assert queued == [("det", "score_threshold", 0.7)]
    assert det.score_threshold == 0.8
    with pytest.raises(ValueError, match=r"in \(0, 1\)"):
        pipeline.command(context, "threshold 2")


def test_the_gallery_command_keeps_one_enrolment_per_run(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Path] = []

    class Fake:
        def __init__(self, stack: Any, device: str) -> None:
            pass

        def __call__(self, folder: Path) -> int:
            calls.append(folder)
            return 2

    monkeypatch.setattr(demo, "Enrolment", Fake)
    context = pipeline.RunContext(SimpleNamespace(), "cpu")
    assert pipeline.command(context, "gallery people one") == "gallery: 2 people"
    pipeline.command(context, "gallery other")
    assert calls == [Path("people one"), Path("other")]  # a path may hold spaces
    assert isinstance(context.state["face.gallery"], Fake)
    with pytest.raises(ValueError, match="gallery DIR"):
        pipeline.command(context, "gallery")


def test_the_gallery_stack_of_the_pack_is_the_face_path_of_the_demo() -> None:
    from tysirai.core.schema.graph import load_document

    stack = Path(__file__).parents[2] / "examples" / "stacks" / "face_demo.json"
    ours, demo_nodes = load_document(demo.GALLERY_STACK).nodes, load_document(stack).nodes
    for name in ("align112", "every112", "embed"):
        assert (ours[name].type, ours[name].args) == (demo_nodes[name].type, demo_nodes[name].args)


def test_the_full_face_pipeline_can_take_a_gallery() -> None:
    from tysirai.core.schema import read_raw
    from tysirai.core.schema.graph import load_document

    path = Path(__file__).parents[2] / "examples" / "pipelines" / "face_demo_full.json"
    graph = pipeline.split(read_raw(path)).graph
    demo.check_embed(load_document(graph))  # the outputs and face path the gallery needs
