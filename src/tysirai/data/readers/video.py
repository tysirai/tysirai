"""Video reader: the frames of a video file or a camera, in order (face demo, step D4).

Built on: OpenCV (`cv2.VideoCapture`), torch.
"""

from __future__ import annotations

from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from tysirai.hosts.names import redact

__all__ = ["Frame", "read_video", "redact"]


@dataclass(frozen=True)
class Frame:
    """One frame: its index in the video, its time in seconds, and the image as a `3, H, W`
    uint8 RGB tensor."""

    index: int
    time: float
    image: torch.Tensor


def read_video(
    source: str | Path | int | Any, every: int = 1
) -> Generator[Frame, None, tuple[int, int]]:
    """The frames of `source` (a file, the number of a camera, or a `cv2.VideoCapture` already
    open, which is released at the end), keeping one frame in `every`. The time is the index
    over the frame rate, or the capture clock when the source gives no frame rate (some
    cameras). OpenCV does not say why a source stopped, so the generator returns the number of
    frames read and the number the header announces (0: none, as for a live camera). Some
    containers give an estimate, the duration times the rate: a file read up to its duration has
    all its frames, so the number read is given for both."""
    if every < 1:
        raise ValueError("every must be at least 1")
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("the video reader needs OpenCV: pip install 'tysirai[face]'") from exc
    if isinstance(source, int | str | Path):
        capture = cv2.VideoCapture(source if isinstance(source, int) else str(source))
    else:
        capture = source
    try:  # from here the capture is released, also a given one whose setup fails
        if not capture.isOpened():
            raise OSError(f"cannot open the video {redact(source)!r}")
        fps = capture.get(cv2.CAP_PROP_FPS) or 0.0
        index, shown = 0, 0.0
        while True:
            ok, bgr = capture.read()
            if not ok:
                announced = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
                whole = fps and shown >= 0.98 * announced / fps - 2 / fps
                return index, index if announced and whole else announced
            shown = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if index % every == 0:
                time = index / fps if fps else capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                rgb = torch.from_numpy(bgr[..., ::-1].copy()).permute(2, 0, 1)
                yield Frame(index, time, rgb)
            index += 1
    finally:
        capture.release()
