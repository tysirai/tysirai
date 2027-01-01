"""Video clips of a dataset as the models read them: uint8 RGB frames `(T, 3, H, W)`.

    frames = decode_video(row["video"])   # torch.Tensor (T, 3, H, W), uint8
    few = decode_video(row["video"], frames=16)   # at most 16 of them, evenly spaced

A clip of a parquet dataset is a Hugging Face `Video` value read without decoding
(`{"bytes": ..., "path": ...}`, see `tysirai.data.loaders`); a file path or raw bytes are also
read. Every frame of the first video stream is decoded with PyAV (`frame.to_ndarray(format=
"rgb24")`), the decoder of the blink reference code. With `frames`, only the frames that
`video.SampleOrPad@1` keeps are turned into pixels, so the memory of a clip follows the frames
that are used and not its length. A clip without a frame gives `(0, 3, H, W)`;
the sampling node decides what to do with it. The rotation tag that phones write is applied, so a
frame is what a player and `tysirai.data.readers.video` show.

Live sources (files played in real time, cameras) go through `tysirai.data.readers.video`.

Built on: PyAV (the `video` extra), numpy, torch.
"""

from __future__ import annotations

import io
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch

__all__ = ["decode_video", "kept_frames"]


def kept_frames(count: int, frames: int | None) -> np.ndarray:
    """The indices of the `frames` frames kept of a clip of `count`: `linspace(0, count - 1,
    frames)` rounded down, or all of them when it has fewer (or for `None`)."""
    if frames is None or count < frames:
        return np.arange(count)
    return np.linspace(0, count - 1, frames, dtype=int)


def _open(data: bytes) -> Any:
    try:
        import av
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("clips are decoded with PyAV: pip install 'tysirai[video]'") from exc
    return av.open(io.BytesIO(data), mode="r")


def _packets(data: bytes) -> int:
    """The packets of the first video stream: as a rule its frames, counted without decoding."""
    with _open(data) as container:
        if not container.streams.video:
            raise ValueError("the file has no video stream")
        # the last packet is empty: it asks the decoder for the frames it still holds
        return sum(1 for packet in container.demux(container.streams.video[0]) if packet.size)


def _rgb(frame: Any) -> np.ndarray:
    pixels: np.ndarray = frame.to_ndarray(format="rgb24")
    return pixels


def _read(data: bytes, count: int, frames: int | None) -> tuple[np.ndarray, int, int]:
    """The kept frames `(N, 3, H, W)` of a clip that should have `count` frames, the frames it
    has, and its rotation in degrees. Every frame is decoded, since a frame is built from the
    ones before it; only the kept ones are turned into pixels, straight into one array. When there
    is no memory for `count` frames and the clip has fewer, none is given: read it again."""
    wanted = kept_frames(count, frames)
    clip: np.ndarray | None = None
    size: tuple[int, int] | None = None
    too_large: MemoryError | None = None
    seen = filled = angle = 0
    with _open(data) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            size = size or (frame.height, frame.width)
            if (frame.height, frame.width) != size:
                raise ValueError(
                    f"the frames of the clip differ in size: {size} and "
                    f"{(frame.height, frame.width)} (height, width)"
                )
            if filled < len(wanted) and wanted[filled] == seen:
                if clip is None and too_large is None:
                    try:
                        clip = np.empty((len(wanted), 3, *size), dtype=np.uint8)
                    except MemoryError as exc:  # a damaged file can have packets without a frame
                        too_large = exc
                if clip is not None:
                    clip[filled] = _rgb(frame).transpose(2, 0, 1)
                filled += 1
            seen += 1
            angle = frame.rotation  # degrees, counterclockwise; one tag for the whole stream
        if too_large is not None and seen >= count:
            raise too_large
        if clip is None:
            height, width = stream.codec_context.height, stream.codec_context.width
            clip = np.zeros((0, 3, height, width), dtype=np.uint8)
    return clip, seen, angle


def decode_video(value: Any, frames: int | None = None) -> torch.Tensor:
    """One clip as uint8 RGB frames `(T, 3, H, W)`: every frame, or with `frames` the ones that
    `kept_frames` names, for a graph that starts with `video.SampleOrPad@1` of that many frames
    (a shorter clip is given whole: the node repeats its last frame).

    `value` is a Hugging Face `Video` value without decoding (`{"bytes", "path"}`, whose
    embedded bytes are read, never the file its `path` names), the bytes of a video file, or a
    path."""
    if frames is not None and frames < 1:
        raise ValueError("frames must be at least 1")
    if isinstance(value, dict):  # a row names its clip: only its embedded bytes are read
        data = value.get("bytes")
        if not data:
            raise ValueError("the clip has no embedded bytes; pass a path to read a file")
    elif isinstance(value, bytes | bytearray):
        data = bytes(value)
    else:
        data = Path(str(value)).read_bytes()
    count = _packets(data)
    kept, seen, angle = _read(data, count, frames)
    if seen != count:  # a packet held no frame, or half of one: read again with the real count
        kept, seen, angle = _read(data, seen, frames)
    clip = torch.from_numpy(kept)
    if angle % 90:
        warnings.warn(f"the clip has a rotation of {angle} degrees: not applied", stacklevel=2)
    elif angle % 360:
        clip = torch.rot90(clip, angle // 90 % 4, (2, 3)).contiguous()
    return clip
