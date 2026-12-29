"""Sink nodes of pipelines (`tysirai.runtime.pipeline`).

1. `io.JSONL@1` writes JSON lines: a header (the models of the graph, as loaded) and one line
   per item, or with `rows: PORT` one line per row of that port. `io.JSONL@2` takes the list of
   the ports that have rows.
2. `io.VideoWriter@2` writes the frames, with boxes and labels when given, as MP4, each at its
   time; `io.VideoWriter@1` writes them one after the other.
3. `io.Window@1` shows them in a window; `q` in the window ends the run.

The video sinks read `images` (`1, 3, H, W` or `3, H, W` uint8 RGB) and, to draw, `boxes`
(`N, 4` as x, y, w, h) and any other ports as label fields, formatted by `label` (for example
`"#{track} {age:.0f}y"`). A sink opens its file on the first item. In stream mode, a frame
that comes out more than 64 frames late has no image left: it is logged but not drawn.

Built on: OpenCV, NumPy, json.
"""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tysirai.runtime.pipeline import register_sink

__all__ = ["JSONL", "JSONL2", "VideoWriter", "VideoWriter2", "Window", "annotate", "plain"]

DRAWN = ("images", "boxes")


def plain(value: Any) -> Any:
    """A value as JSON data: tensors as lists, NaN and infinities as null."""
    if torch.is_tensor(value):
        value = value.detach().cpu().tolist()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def annotate(image: torch.Tensor, boxes: Any = None, labels: list[str] | None = None) -> np.ndarray:
    """The frame as a BGR array with a box and a label per row: labels scaled to the frame,
    on a filled background, kept inside the frame."""
    import cv2

    image = image[0] if image.dim() == 4 else image
    bgr = np.ascontiguousarray(image.permute(1, 2, 0).cpu().numpy()[..., ::-1])
    if boxes is None:
        return bgr
    height, width = bgr.shape[:2]
    scale = max(0.6, min(height, width) / 500)  # readable on a small clip and on 1080p
    thick = max(1, round(scale * 1.5))
    font, green, black = cv2.FONT_HERSHEY_SIMPLEX, (0, 200, 0), (0, 0, 0)
    for i, box in enumerate(plain(boxes)):
        x, y, w, h = (int(v) for v in box)
        cv2.rectangle(bgr, (x, y), (x + w, y + h), green, thick + 1)
        label = labels[i] if labels else ""
        if not label:
            continue
        (tw, th), base = cv2.getTextSize(label, font, scale, thick)
        pad = max(2, thick)
        lx = min(max(x, 0), max(width - tw - 2 * pad, 0))  # the label stays inside the frame
        top = y - th - base - 2 * pad  # above the box, or inside it at the top edge
        ly = top if top >= 0 else max(y, 0)
        cv2.rectangle(bgr, (lx, ly), (lx + tw + 2 * pad, ly + th + base + 2 * pad), green, -1)
        cv2.putText(bgr, label, (lx + pad, ly + pad + th), font, scale, black, thick, cv2.LINE_AA)
    return bgr


def _labels(template: str | None, values: dict[str, Any], rows: int) -> list[str] | None:
    if not template:
        return None
    fields = {k: plain(v) for k, v in values.items() if k not in DRAWN}
    out = []
    for i in range(rows):
        row = {k: v[i] if isinstance(v, list) and len(v) == rows else v for k, v in fields.items()}
        row = {k: float("nan") if v is None else v for k, v in row.items()}
        try:
            out.append(template.format(**row))
        except (KeyError, IndexError, ValueError, TypeError) as error:
            raise ValueError(f"label {template!r}: {error}") from error
    return out


def _frame(values: dict[str, Any], template: str | None) -> np.ndarray | None:
    if "images" not in values:
        raise ValueError("a video sink needs the input `images`")
    if values["images"] is None:  # stream mode: a frame that came out too late keeps no image
        return None
    boxes = values.get("boxes")
    rows = len(boxes) if boxes is not None else 0
    return annotate(values["images"], boxes, _labels(template, values, rows))


@register_sink("io.JSONL@1")
class JSONL:
    """JSON lines at `path`: a header line (unless `header` is false), then one line per item,
    or one per row of the port `rows` (ports with as many rows are split, others repeated)."""

    def __init__(self, path: str, rows: str | None = None, header: bool = True) -> None:
        self.path, self.rows, self.header = Path(path), rows, header
        self.file: Any = None
        self.seen: dict[str, bool] = {}  # per input, whether it was split in the first image
        self.warned: set[str] = set()

    def start(self, info: dict[str, Any]) -> None:
        # encoded before the file is opened: a header that cannot be written truncates nothing
        line = (json.dumps(info, ensure_ascii=False) + "\n").encode() if self.header else None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.file = open(self.path, "w", encoding="utf-8")  # noqa: SIM115 (closed by close)
        if line is not None:
            self.file.write(line.decode())
            self.file.flush()

    def _line(self, data: dict[str, Any]) -> None:
        self.file.write(json.dumps(data, ensure_ascii=False) + "\n")

    def write(self, values: dict[str, Any], item: dict[str, Any]) -> None:
        data = {k: plain(v) for k, v in values.items()}
        if self.rows is None:
            self._line(data)
            self.file.flush()  # a reader follows the log while the run goes on
            return
        if self.rows not in data:
            raise ValueError(f"io.JSONL@1: rows {self.rows!r} is not an input")
        n = len(data[self.rows])
        split = {k for k, v in data.items() if isinstance(v, list) and len(v) == n}
        for i in range(n):
            self._line({k: v[i] if k in split else v for k, v in data.items()})
        self.file.flush()
        for k in data if n else ():
            if self.seen.setdefault(k, k in split) != (k in split) and k not in self.warned:
                self.warned.add(k)
                warnings.warn(
                    f"io.JSONL@1: {k!r} is split in some images and repeated in others, as its "
                    "length happens to be the number of rows; io.JSONL@2 takes the list of the "
                    "inputs that have rows",
                    stacklevel=2,
                )

    def close(self) -> None:
        if self.file is not None:
            self.file.close()


@register_sink("io.JSONL@2")
class JSONL2(JSONL):
    """`io.JSONL@1` whose `rows` is the list of the ports that have one value per row. They are
    split, and all others are repeated on every line; one number of a tensor is a number."""

    def __init__(self, path: str, rows: list[str] | None = None, header: bool = True) -> None:
        if rows is not None and (isinstance(rows, str) or not rows):
            raise ValueError(f"io.JSONL@2: rows is a list of inputs, got {rows!r}")
        super().__init__(path, None, header)
        self.split = list(rows or [])

    def write(self, values: dict[str, Any], item: dict[str, Any]) -> None:
        if absent := [k for k in self.split if k not in values]:
            raise ValueError(f"io.JSONL@2: rows {absent} are not inputs")
        single = {
            k: v.item() if k not in self.split and torch.is_tensor(v) and v.numel() == 1 else v
            for k, v in values.items()
        }
        data: dict[str, Any] = {k: plain(v) for k, v in single.items()}
        sizes = {k: len(data[k]) if isinstance(data[k], list) else None for k in self.split}
        if len(set(sizes.values())) > 1 or None in sizes.values():
            raise ValueError(f"io.JSONL@2: the rows differ in number: {sizes}")
        for i in range(next(iter(sizes.values())) or 0) if self.split else (None,):
            self._line({k: v if i is None or k not in sizes else v[i] for k, v in data.items()})
        self.file.flush()  # a reader follows the log while the run goes on


@register_sink("io.VideoWriter@1")
class VideoWriter:
    """An MP4 video at `path`, at `fps` (by default the frame rate of the source). It has the
    size of its first image; an image of another size is scaled to fit, on black (`resize: fit`),
    or stops the run (`error`)."""

    name = "io.VideoWriter@1"

    def __init__(
        self, path: str, fps: float | None = None, label: str | None = None, resize: str = "fit"
    ) -> None:
        if resize not in ("fit", "error"):
            raise ValueError(f"{self.name}: resize is fit or error, got {resize!r}")
        self.path, self.fps, self.label, self.resize = Path(path), fps, label, resize
        self.writer: Any = None
        self.size: tuple[int, int] | None = None  # width and height of the video
        self.images, self.warned = 0, False

    def start(self, info: dict[str, Any]) -> None:
        self.fps = self.fps or info.get("fps") or 30.0

    def frame(self, values: dict[str, Any]) -> np.ndarray | None:
        """The frame to write, drawn; None when it has no image left."""
        return _frame(values, self.label)

    def write(self, values: dict[str, Any], item: dict[str, Any]) -> None:
        frame = self.frame(values)
        self.images += 1
        if frame is None:
            return
        self._put(self._fitted(frame), item)

    def _fitted(self, frame: np.ndarray) -> np.ndarray:
        """The frame in the size of the video: OpenCV drops one of another size silently."""
        height, width = frame.shape[:2]
        if self.size is None:
            self.size = width, height
        if (width, height) == self.size:
            return frame
        wide, high = self.size
        said = (
            f"{self.name}: image {self.images} is {width} x {height}, and the video "
            f"{self.path.name} is {wide} x {high}"
        )
        if self.resize == "error":
            raise ValueError(said)
        if not self.warned:
            self.warned = True
            warnings.warn(f"{said}; images of another size are scaled to fit", stacklevel=2)
        import cv2

        scale = min(wide / width, high / height)
        w, h = max(1, round(width * scale)), max(1, round(height * scale))
        fitted = np.zeros((high, wide, 3), np.uint8)
        x, y = (wide - w) // 2, (high - h) // 2
        fitted[y : y + h, x : x + w] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        return fitted

    def _put(self, frame: np.ndarray, item: dict[str, Any]) -> None:
        self._write(frame)

    def _write(self, frame: np.ndarray) -> None:
        import cv2

        if self.writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            size = (frame.shape[1], frame.shape[0])
            fourcc = cv2.VideoWriter.fourcc(*"mp4v")
            self.writer = cv2.VideoWriter(str(self.path), fourcc, float(self.fps or 30.0), size)
            if not self.writer.isOpened():
                raise OSError(f"{self.name}: cannot write {self.path}")
        self.writer.write(frame)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.release()


@register_sink("io.VideoWriter@2")
class VideoWriter2(VideoWriter):
    """`io.VideoWriter@1` with each frame at the `time` of its item: a frame is repeated until the
    next one, so the video lasts as long as its source, also when frames were skipped. Of two
    frames nearer than `1 / fps`, the later one is kept."""

    name = "io.VideoWriter@2"

    def __init__(
        self, path: str, fps: float | None = None, label: str | None = None, resize: str = "fit"
    ) -> None:
        super().__init__(path, fps, label, resize)
        self.last: np.ndarray | None = None  # shown from its time on, written with the next one
        self.written = 0

    def _put(self, frame: np.ndarray, item: dict[str, Any]) -> None:
        after = self.written + (self.last is not None)  # a source without times: one by one
        time = item.get("time")
        slot = after if time is None else round(float(time) * float(self.fps or 30.0))
        # before the first frame of a stream that skipped some: that frame
        self._fill(frame if self.last is None else self.last, slot)
        self.last = frame

    def _fill(self, frame: np.ndarray, end: int) -> None:
        while self.written < end:
            self._write(frame)
            self.written += 1

    def close(self) -> None:
        try:
            if self.last is not None:
                self._fill(self.last, self.written + 1)
        finally:
            super().close()


@register_sink("io.Window@1")
class Window:
    """A window named `title`; `q` in the window ends the run."""

    def __init__(self, title: str = "tysirai", label: str | None = None) -> None:
        import cv2

        self.title, self.label, self.stopped = title, label, False
        # opened now, before any sink starts: a build without display (headless OpenCV, no
        # screen) fails here, before a log file is truncated
        cv2.namedWindow(title)

    def start(self, info: dict[str, Any]) -> None:
        pass

    def write(self, values: dict[str, Any], item: dict[str, Any]) -> None:
        import cv2

        frame = _frame(values, self.label)
        if frame is None:
            return
        cv2.imshow(self.title, frame)
        self.stopped = (cv2.waitKey(1) & 0xFF) == ord("q")

    def close(self) -> None:
        import cv2

        cv2.destroyWindow(self.title)
