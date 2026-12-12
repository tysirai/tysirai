"""Source nodes of pipelines (`tysirai.runtime.pipeline`).

`io.Video@1` reads a video file or a camera. Its items are `images` (`1, 3, H, W` uint8 RGB, a
graph input of type `image`), `frames` (the index of the frame in the video, type
`frame_index`), and, for sinks only, `time` (seconds) and `index` (the same index as a number).

Built on: OpenCV through `tysirai.data.readers.video`, torch.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

import torch

from tysirai.data.readers.video import read_video
from tysirai.runtime.pipeline import register_source

__all__ = ["Video"]


@register_source("io.Video@1")
class Video:
    """The frames of `path` (a file) or `camera` (a number or a stream URL), keeping one frame
    in `every`, at most `limit` frames. A file is paced at its own frame rate in stream mode
    (`realtime`, true by default), as a camera would give it."""

    types: ClassVar[dict[str, str]] = {"images": "image", "frames": "frame_index"}
    values: ClassVar[tuple[str, ...]] = ("time", "index")

    def __init__(
        self,
        path: str | None = None,
        camera: int | str | None = None,
        every: int = 1,
        limit: int | None = None,
        realtime: bool = True,
    ) -> None:
        if (path is None) == (camera is None):
            raise ValueError("io.Video@1: give either path or camera")
        if every < 1 or (limit is not None and limit < 1):
            raise ValueError("io.Video@1: every and limit must be at least 1")
        self.target: str | int = path if path is not None else camera  # type: ignore[assignment]
        self.every, self.limit, self.file = every, limit, path is not None
        self.paced = realtime and self.file

    @property
    def fps(self) -> float:
        """The rate of the frames given: that of the file, or 30 for a camera or a file that
        gives none, over `every`."""
        if not self.file:
            return 30.0 / self.every  # shortcut: cameras are not probed (a second open can fail)
        import cv2

        capture = cv2.VideoCapture(str(self.target))
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        capture.release()
        return float(fps) / self.every

    def __iter__(self) -> Iterator[dict[str, Any]]:
        frames = read_video(self.target, every=self.every)
        try:
            n = 0
            while self.limit is None or n < self.limit:  # never asks for a frame past the limit
                frame = next(frames, None)
                if frame is None:
                    return
                n += 1
                yield {
                    "images": frame.image[None],
                    "frames": torch.tensor([frame.index], dtype=torch.int64),
                    "time": frame.time,
                    "index": frame.index,
                }
        finally:
            frames.close()  # releases the camera
