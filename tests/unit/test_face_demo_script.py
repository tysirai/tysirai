"""scripts/face_demo.py: valid JSON for a missing age, the slots actually used, and no output
over the input video."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).parents[2] / "scripts" / "face_demo.py"
_spec = importlib.util.spec_from_file_location("face_demo", SCRIPT)
assert _spec is not None and _spec.loader is not None
face_demo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(face_demo)


def test_a_missing_age_is_json_null() -> None:
    assert face_demo.finite(23.456) == 23.5
    assert face_demo.finite(math.nan) is None and face_demo.finite(math.inf) is None
    assert json.loads(json.dumps({"age": face_demo.finite(math.nan)})) == {"age": None}


def test_the_log_records_the_slots_actually_used(tmp_path: Path) -> None:
    doc = json.loads(
        (SCRIPT.parents[1] / "examples" / "stacks" / "face_age_video.json").read_text()
    )
    stack = tmp_path / "stack.yaml"  # build() reads YAML stacks too
    stack.write_text(yaml.safe_dump(doc), encoding="utf-8")
    assert face_demo.effective_slots(str(stack), {"age": "file:///x"}) == {
        "detector": "tysirai/YuNet-FaceDet@v1",
        "age": "file:///x",
    }


def test_an_output_cannot_be_the_input_video(tmp_path: Path) -> None:
    video = tmp_path / "clip.avi"
    video.write_bytes(b"x")
    face_demo.check_outputs(str(video), [str(tmp_path / "log.jsonl"), None])
    face_demo.check_outputs("0", [str(video)])  # a camera
    with pytest.raises(SystemExit, match="input video"):
        face_demo.check_outputs(str(video), [str(tmp_path / "." / "clip.avi")])


def test_threshold_commands_reach_the_detector_and_bad_ones_are_ignored() -> None:
    class Stream:
        def __init__(self) -> None:
            self.calls: list[tuple] = []

        def set_param(self, node: str, name: str, value: float) -> None:
            self.calls.append((node, name, value))

    stream = Stream()
    face_demo.control(stream, "det/yunet", ["threshold 0.8\n", "threshold 2\n", "hello\n"])
    assert stream.calls == [("det/yunet", "score_threshold", 0.8)]


def test_the_detector_is_found_by_its_threshold() -> None:
    class Executor:
        def __init__(self) -> None:
            self.keys = {"align": "a", "det/yunet": "b"}

        def node(self, name: str) -> object:
            return type("N", (), {"score_threshold": 0.6} if name == "det/yunet" else {})()

    assert face_demo.detector_node(Executor()) == "det/yunet"


def test_the_two_outputs_cannot_be_one_file(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="twice"):
        face_demo.check_outputs("0", [str(tmp_path / "a.mp4"), str(tmp_path / "." / "a.mp4")])
    face_demo.check_outputs("0", [str(tmp_path / "a.jsonl"), str(tmp_path / "a.mp4"), None])
