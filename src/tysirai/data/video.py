"""Video clips of a dataset as the models read them: uint8 RGB frames `(T, 3, H, W)`.

    frames = decode_video(row["video"])   # torch.Tensor (T, 3, H, W), uint8

A clip of a parquet dataset is a Hugging Face `Video` value read without decoding
(`{"bytes": ..., "path": ...}`, see `tysirai.data.loaders`); a file path or raw bytes are also
read. Every frame of the first video stream is decoded with PyAV (`frame.to_ndarray(format=
"rgb24")`), the decoder of the blink reference code. A clip without a frame gives `(0, 3, H, W)`;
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

__all__ = ["decode_video"]


def decode_video(value: Any) -> torch.Tensor:
    """One clip as uint8 RGB frames `(T, 3, H, W)`.

    `value` is a Hugging Face `Video` value without decoding (`{"bytes", "path"}`, whose
    embedded bytes are read, never the file its `path` names), the bytes of a video file, or a
    path."""
    try:
        import av
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("clips are decoded with PyAV: pip install 'tysirai[video]'") from exc
    if isinstance(value, dict):  # a row names its clip: only its embedded bytes are read
        data = value.get("bytes")
        if not data:
            raise ValueError("the clip has no embedded bytes; pass a path to read a file")
    elif isinstance(value, bytes | bytearray):
        data = bytes(value)
    else:
        data = Path(str(value)).read_bytes()
    with av.open(io.BytesIO(data), mode="r") as container:
        if not container.streams.video:
            raise ValueError("the file has no video stream")
        stream = container.streams.video[0]
        frames, angle = [], 0
        for frame in container.decode(stream):
            frames.append(frame.to_ndarray(format="rgb24"))
            angle = frame.rotation  # degrees, counterclockwise; one tag for the whole stream
        height, width = stream.codec_context.height, stream.codec_context.width
    if not frames:
        return torch.zeros((0, 3, height, width), dtype=torch.uint8)
    clip = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
    if angle % 90:
        warnings.warn(f"the clip has a rotation of {angle} degrees: not applied", stacklevel=2)
    else:
        clip = torch.rot90(clip, angle // 90 % 4, (2, 3))
    return clip.contiguous()
