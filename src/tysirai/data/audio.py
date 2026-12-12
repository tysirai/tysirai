"""Audio clips as the models read them: one mono waveform, float32, at the sample rate asked.

    wave = decode_audio(row["parent_audio"])           # torch.Tensor of shape (T,), 16 kHz

A clip of a parquet dataset is a Hugging Face `Audio` value read without decoding
(`{"bytes": ..., "path": ...}`, see `tysirai.data.loaders`); a file path or raw bytes are also
read. WAV files with 16-bit or 32-bit PCM, or 32-bit float samples, are decoded by the standard
library: PCM is divided by its full scale (32768 for 16 bits), as `soundfile` and `torchaudio`
do. Several channels are averaged. A clip at another rate is resampled with
`torchaudio.functional.resample` (the `audio` extra).

Built on: wave (standard library), numpy, torch; torchaudio to resample.
"""

from __future__ import annotations

import io
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch

__all__ = ["SAMPLE_RATE", "decode_audio", "read_wav"]

SAMPLE_RATE = 16000
"""The rate of the speaker models of the voice pack."""

_WAVE_FORMAT_IEEE_FLOAT = 3


def read_wav(data: bytes) -> tuple[np.ndarray, int]:
    """The samples of a WAV file as float32 `(frames, channels)`, and its sample rate."""
    fmt = int.from_bytes(data[20:22], "little") if data[:4] == b"RIFF" else None
    if fmt == _WAVE_FORMAT_IEEE_FLOAT:  # the `wave` module reads PCM only
        return _read_float_wav(data)
    with wave.open(io.BytesIO(data)) as w:
        channels, width, rate = w.getnchannels(), w.getsampwidth(), w.getframerate()
        frames = w.readframes(w.getnframes())
    if width == 2:
        samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        samples = (np.frombuffer(frames, dtype="<i4").astype(np.float64) / 2147483648.0).astype(
            np.float32
        )
    else:  # shortcut: 8 and 24-bit PCM are not read; add them when a dataset needs them
        raise ValueError(f"WAV with {8 * width}-bit samples is not supported (16 or 32 bits)")
    return samples.reshape(-1, channels), rate


def _read_float_wav(data: bytes) -> tuple[np.ndarray, int]:
    """A WAV file of 32-bit float samples: walk the RIFF chunks to `fmt ` and `data`."""
    pos, channels, rate, bits, body = 12, 0, 0, 0, b""
    while pos + 8 <= len(data):
        kind, size = data[pos : pos + 4], int.from_bytes(data[pos + 4 : pos + 8], "little")
        chunk = data[pos + 8 : pos + 8 + size]
        if kind == b"fmt ":
            channels = int.from_bytes(chunk[2:4], "little")
            rate = int.from_bytes(chunk[4:8], "little")
            bits = int.from_bytes(chunk[14:16], "little")
        elif kind == b"data":
            body = chunk
        pos += 8 + size + (size & 1)
    if bits != 32 or not channels:
        raise ValueError(f"float WAV with {bits}-bit samples is not supported (32 bits)")
    return np.frombuffer(body, dtype="<f4").reshape(-1, channels).copy(), rate


def decode_audio(value: Any, sample_rate: int = SAMPLE_RATE) -> torch.Tensor:
    """One clip as a mono float32 waveform `(T,)` at `sample_rate`.

    `value` is a Hugging Face `Audio` value without decoding (`{"bytes", "path"}`), the bytes
    of a WAV file, a path, or a waveform already decoded (`{"array", "sampling_rate"}`)."""
    if isinstance(value, dict) and "array" in value:
        samples = np.asarray(value["array"], dtype=np.float32)
        samples = samples.reshape(len(samples), -1) if samples.ndim > 1 else samples[:, None]
        rate = int(value["sampling_rate"])
    else:
        if isinstance(value, dict):
            data = value.get("bytes") or Path(str(value["path"])).read_bytes()
        elif isinstance(value, bytes | bytearray):
            data = bytes(value)
        else:
            data = Path(str(value)).read_bytes()
        samples, rate = read_wav(data)
    wave_ = torch.from_numpy(np.ascontiguousarray(samples.mean(axis=1, dtype=np.float32)))
    if rate != sample_rate:
        try:
            from torchaudio.functional import resample
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                f"a clip at {rate} Hz is resampled with torchaudio: pip install 'tysirai[audio]'"
            ) from exc
        wave_ = resample(wave_[None], rate, sample_rate)[0]
    if wave_.numel() == 0:
        raise ValueError("the clip has no samples")
    return wave_
