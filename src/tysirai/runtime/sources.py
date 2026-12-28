"""Source nodes of pipelines (`tysirai.runtime.pipeline`).

`io.Video@3` reads a video file or a camera and gives each frame its real time; `io.Video@2`
gives the index over the declared frame rate instead; `io.Video@1`, as released in 0.1.1,
differs from `@2` only for a camera, whose rate it gives as 30 without reading it. Their items
are `images` (`1, 3, H, W` uint8 RGB, a graph input of type `image`), `frames` (the index of the
frame in the video, type `frame_index`), and, for sinks only, `time` (seconds) and `index` (the
same index as a number).

Built on: OpenCV through `tysirai.data.readers.video`, torch.
"""

from __future__ import annotations

import os
from collections.abc import Generator
from typing import Any, ClassVar

import torch

from tysirai.data.readers.video import read_video, redact
from tysirai.runtime.pipeline import register_source

__all__ = ["Video", "Video1", "Video3"]

FRAMES = 7
"""`cv2.CAP_PROP_FRAME_COUNT`, without the import of OpenCV."""
SHORT = 0.02
"""The part of the announced frames that a whole file may miss: some containers give an estimate
(the duration times the rate)."""


@register_source("io.Video@2")
class Video:
    """The frames of `path` (a file) or `camera` (a number or a stream URL), keeping one frame
    in `every`, at most `limit` frames. A file is paced at its own frame rate in stream mode
    (`realtime`, true by default), as a camera would give it."""

    name: ClassVar[str] = "io.Video@2"
    types: ClassVar[dict[str, str]] = {"images": "image", "frames": "frame_index"}
    values: ClassVar[tuple[str, ...]] = ("time", "index")
    ended: str | None = None
    """Why the last iteration ended: `limit`, `end of file`, `file incomplete`, `source lost`."""
    note: str = ""
    """What to tell the user about that end, for the last two."""

    def __init__(
        self,
        path: str | os.PathLike[str] | None = None,
        camera: int | str | None = None,
        every: int = 1,
        limit: int | None = None,
        realtime: bool = True,
    ) -> None:
        if (path is None) == (camera is None):
            raise ValueError(f"{self.name}: give either path or camera")
        if every < 1 or (limit is not None and limit < 1):
            raise ValueError(f"{self.name}: every and limit must be at least 1")
        # a path-like file is a file name: the reader takes any other object for a capture
        target = os.fspath(path) if path is not None else camera
        self.target: str | int = target  # type: ignore[assignment]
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
        except BaseException:  # no rate: the capture is not kept for the frames either
            capture.release()
            self.capture = None
            raise
        finally:
            if self.file or not capture.isOpened():
                capture.release()
                self.capture = None

    def close(self) -> None:
        """Release a camera opened for its rate whose frames were never read."""
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def __iter__(self) -> Generator[dict[str, Any]]:
        if not self.file and self.rate is None:  # one capture gives the rate and the frames
            self._open()  # (not again after a failed open: the reader tries once more)
        capture, self.capture = self.capture, None  # this iteration owns it now
        try:
            yield from self._items(capture or self.target)
        finally:
            if capture is not None:  # also when the reader never started
                capture.release()
            self.rate = None  # a next iteration reads the rate of the source again

    def _items(self, source: Any) -> Generator[dict[str, Any]]:
        self.ended, self.note = None, ""
        frames = read_video(source, every=self.every, **self._times(source))
        try:
            n = 0
            while self.limit is None or n < self.limit:  # never asks for a frame past the limit
                try:
                    frame = next(frames)
                except StopIteration as end:
                    self._end(*(end.value or (0, 0)))
                    return
                n += 1
                yield {
                    "images": frame.image[None],
                    "frames": torch.tensor([frame.index], dtype=torch.int64),
                    "time": frame.time,
                    "index": frame.index,
                }
            self.ended = "limit"
        finally:
            frames.close()  # releases the camera

    def _times(self, source: Any) -> dict[str, str]:
        """What the reader takes as the time of a frame."""
        return {}

    def _end(self, read: int, announced: int) -> None:
        """Record why the source gave no frame after `read` ones. A `camera` that announces a
        number of frames is a file given by its address."""
        what = redact(self.target)
        if not self.file and not announced:
            self.ended = "source lost"
            self.note = f"the camera {what!r} gives no frame any more, after {read} frames"
        elif announced - read > max(2, announced * SHORT):
            self.ended = "file incomplete"
            self.note = (
                f"{what!r} gave {read} frames, its header announces {announced}: the file may be "
                "cut or damaged"
            )
        else:
            self.ended = "end of file"


@register_source("io.Video@1")
class Video1(Video):
    """`io.Video@1`, as released in 0.1.1: the same as `io.Video@2` for a file; a camera is not
    opened for its rate, which is given as 30 over `every`."""

    name: ClassVar[str] = "io.Video@1"

    @property
    def fps(self) -> float:
        if not self.file:
            return 30.0 / self.every  # not probed: a second open of a camera can fail
        import cv2

        capture = cv2.VideoCapture(str(self.target))  # probed on each read, as released
        fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        capture.release()
        return float(fps) / self.every

    def __iter__(self) -> Generator[dict[str, Any]]:
        yield from self._items(self.target)


@register_source("io.Video@3")
class Video3(Video):
    """`io.Video@2` with the real time of each frame: its timestamp in a file, and for a camera
    the seconds since its first frame, on the clock of the machine, when the frame is read."""

    name: ClassVar[str] = "io.Video@3"

    @property
    def times(self) -> str:
        """Where the times come from, for the header of the logs."""
        if self.rate is None:
            self._open()
        return self._times(self.capture)["times"]

    def _times(self, source: Any) -> dict[str, str]:
        # a `camera` that announces a number of frames is a file given by its address
        announced = 0 if self.file or not hasattr(source, "get") else source.get(FRAMES)
        return {"times": "timestamps" if self.file or announced > 0 else "clock"}
