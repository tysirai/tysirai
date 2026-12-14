"""Video reader: the frames of a video file or a camera, in order (face demo, step D4).

Built on: OpenCV (`cv2.VideoCapture`), torch.
"""

from __future__ import annotations

import os
import re
from collections.abc import Generator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

__all__ = ["Frame", "read_video", "redact"]


@dataclass(frozen=True)
class Frame:
    """One frame: its index in the video, its time in seconds, and the image as a `3, H, W`
    uint8 RGB tensor."""

    index: int
    time: float
    image: torch.Tensor


def redact(value: object) -> object:
    """`value` without the user and password of a URL (`rtsp://user:pass@host`), and without
    its query and fragment, which can hold a token too."""
    if isinstance(value, Mapping):  # a structured argument: every value in it
        return {key: redact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    if isinstance(value, os.PathLike):  # a path is written as its text, masked as one
        value = os.fsdecode(value)
    if not isinstance(value, str):
        return value
    # every authority, also one nested in another URL (`concat:rtsp://user:pass@host`), and
    # without parsing, which fails on some URLs (`http://[`)
    # URL parsers drop tabs and line breaks (`rtsp:/\t/user:pass@host` still opens)
    value = re.sub(r"//[^/?#]*@", "//***@", re.sub(r"[\t\r\n]", "", value))
    return re.split(r"[?#]", value, maxsplit=1)[0] if "://" in value else value


def read_video(source: str | Path | int | Any, every: int = 1) -> Generator[Frame, None, None]:
    """The frames of `source` (a file, the number of a camera, or a `cv2.VideoCapture` already
    open, which is released at the end), keeping one frame in `every`. The time is the index
    over the frame rate, or the capture clock when the source gives no frame rate (some
    cameras)."""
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
        index = 0
        while True:
            ok, bgr = capture.read()
            if not ok:
                return
            if index % every == 0:
                time = index / fps if fps else capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
                rgb = torch.from_numpy(bgr[..., ::-1].copy()).permute(2, 0, 1)
                yield Frame(index, time, rgb)
            index += 1
    finally:
        capture.release()
