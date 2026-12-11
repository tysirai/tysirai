"""face.ByteTrack@1 keeps a track id from frame to frame; the video reader gives the frames in
order (face demo, step D4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("supervision")

from tysirai.packs.face.tracking import ByteTrack, ByteTrackFrames


def _frame(tracker: ByteTrack, boxes: list[list[float]]) -> list[int]:
    n = len(boxes)
    out = tracker(
        boxes=torch.tensor(boxes, dtype=torch.float32).reshape(n, 4),
        scores=torch.full((n,), 0.9),
        image=torch.zeros(n, dtype=torch.int64),
        valid=torch.ones(1, max(n, 1), dtype=torch.bool)[:, :n],
    )
    return out["track"].tolist()


def test_a_face_keeps_its_track_and_a_new_face_gets_a_new_one() -> None:
    tracker = ByteTrack()
    first = _frame(tracker, [[10, 10, 40, 40], [200, 50, 40, 40]])
    second = _frame(tracker, [[203, 52, 40, 40], [12, 11, 40, 40]])  # same faces, swapped order
    assert first[0] != first[1] and min(first) >= 0
    assert second == [first[1], first[0]]
    assert _frame(tracker, []) == []  # a frame without a face
    third = _frame(tracker, [[14, 12, 40, 40], [400, 300, 40, 40]])
    assert third[0] == first[0] and third[1] not in first
    tracker.reset()
    assert _frame(tracker, [[10, 10, 40, 40]])[0] >= 0


def test_frames_of_one_call_are_tracked_in_order() -> None:
    tracker = ByteTrack()
    out = tracker(
        boxes=torch.tensor([[10.0, 10, 40, 40], [12.0, 11, 40, 40]]),
        scores=torch.tensor([0.9, 0.9]),
        image=torch.tensor([0, 2]),  # frame 1 has no face
        valid=torch.tensor([[True], [False], [True]]),
    )
    assert out["track"][0] == out["track"][1] >= 0


def test_the_video_reader_gives_every_frame_in_order(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    from tysirai.data.readers.video import read_video

    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 24))
    for i in range(5):
        writer.write(np.full((24, 32, 3), 40 * i, np.uint8))
    writer.release()
    frames = list(read_video(path))
    assert [f.index for f in frames] == [0, 1, 2, 3, 4]
    assert frames[0].image.shape == (3, 24, 32) and frames[0].image.dtype == torch.uint8
    assert [round(f.time, 2) for f in frames] == [0.0, 0.1, 0.2, 0.3, 0.4]
    assert int(frames[4].image.float().mean()) in range(150, 170)
    assert [f.index for f in read_video(path, every=2)] == [0, 2, 4]
    with pytest.raises(OSError):
        next(read_video(tmp_path / "missing.avi"))


def _moving(tracker: ByteTrack, frames: list[int]) -> list[int]:
    """A face moving 6 pixels per frame, seen only on `frames`; its track id on each."""
    ids = []
    for f in frames:
        box = torch.tensor([[10.0 + 6 * f, 50, 40, 40]])
        inputs = {
            "boxes": box,
            "scores": torch.full((1,), 0.9),
            "image": torch.zeros(1, dtype=torch.int64),
            "valid": torch.ones(1, 1, dtype=torch.bool),
        }
        if isinstance(tracker, ByteTrackFrames):
            inputs["frames"] = torch.tensor([f])
        ids.append(int(tracker(**inputs)["track"][0]))
    return ids


def test_skipped_frames_keep_the_track_when_the_tracker_knows_the_index() -> None:
    seen = [0, 1, 2, 3, 4, *range(12, 60, 8)]  # then one frame in 8, as --stream skips them
    assert len(set(_moving(ByteTrackFrames(), seen))) == 1
    assert len(set(_moving(ByteTrack(), seen))) > 1  # @1 predicts one frame ahead only


def test_a_frame_index_that_goes_back_starts_a_new_video() -> None:
    tracker = ByteTrackFrames()
    assert len(set(_moving(tracker, [0, 1, 2]))) == 1
    before = tracker.tracker
    _moving(tracker, [0, 1])
    assert tracker.tracker is not before and tracker.last == 1  # a new tracker for a new video
    with pytest.raises(ValueError, match="one index per image"):
        tracker(
            boxes=torch.zeros(0, 4),
            scores=torch.zeros(0),
            image=torch.zeros(0, dtype=torch.int64),
            valid=torch.ones(2, 1, dtype=torch.bool),
            frames=torch.tensor([5]),
        )


@pytest.mark.parametrize("rate", [30, 60])
def test_a_long_gap_gives_what_every_frame_gives(rate: int) -> None:
    """A face back after a long gap gets a new track, as when the tracker sees every frame."""

    def run(tracker: ByteTrackFrames, f: int, faces: int = 1) -> list[int]:
        return tracker(
            boxes=torch.tensor([[10.0, 50, 40, 40]] * faces).reshape(faces, 4),
            scores=torch.full((faces,), 0.9),
            image=torch.zeros(faces, dtype=torch.int64),
            valid=torch.ones(1, faces, dtype=torch.bool),
            frames=torch.tensor([f]),
        )["track"].tolist()

    gap, full = ByteTrackFrames(frame_rate=rate), ByteTrackFrames(frame_rate=rate)
    for f in range(3):
        before = run(gap, f)
        run(full, f)
    for f in range(3, 1000):
        run(full, f, faces=0)
    assert run(full, 1000) != before  # every frame: the lost track is gone
    assert run(gap, 1000) != before  # the gap gives the same outcome
