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
        self.capture: Any = None  # a camera opened to read its rate, kept for the frames
        self.rate: float | None = None  # read once: a second read must not open the camera

    @property
    def fps(self) -> float:
        """The rate of the frames given, over `every`: that of the file or the camera, or 30
        when it gives none. A camera is opened once: the capture that gave the rate also gives
        the frames, since a second open can fail. `close` releases it if no frame is read."""
        if self.rate is None:
            self._open()
        return (self.rate or 30.0) / self.every

    def _open(self) -> None:
        """Open the source and read its rate; the capture of a camera is kept for the frames,
        stored before its rate is read so that `close` releases it even after an interrupt."""
        import cv2

        self.close()  # a retry after an interrupted probe does not strand the first handle
        capture = cv2.VideoCapture(
            self.target if isinstance(self.target, int) else str(self.target)
        )
        if not self.file:
            self.capture = capture
        try:
            self.rate = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) if capture.isOpened() else 0.0
        finally:
            if self.file or not capture.isOpened():
                capture.release()
                self.capture = None

    def close(self) -> None:
        """Release a camera opened for its rate whose frames were never read."""
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def __iter__(self) -> Iterator[dict[str, Any]]:
        if not self.file and self.rate is None:  # one capture gives the rate and the frames
            self._open()  # (not again after a failed open: the reader tries once more)
        capture, self.capture = self.capture, None  # this iteration owns it now
        frames = None
        try:
            frames = read_video(capture or self.target, every=self.every)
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
            if frames is not None:
                frames.close()  # releases the camera
            if capture is not None:  # also when the reader never started
                capture.release()
