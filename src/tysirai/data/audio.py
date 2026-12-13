"""Audio clips as the models read them: one mono waveform, float32, at the sample rate asked.

    wave = decode_audio(row["parent_audio"])           # torch.Tensor of shape (T,), 16 kHz

A clip of a parquet dataset is a Hugging Face `Audio` value read without decoding
(`{"bytes": ..., "path": ...}`, see `tysirai.data.loaders`); a file path or raw bytes are also
read. The file is decoded with `soundfile` (WAV of any PCM width or float, FLAC, and the other
formats of libsndfile): PCM is divided by its full scale (32768 for 16 bits). Several channels
are averaged. A clip at another rate is resampled with
`torchaudio.functional.resample` (the `audio` extra).

Built on: soundfile, numpy, torch; torchaudio to resample.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import torch

__all__ = ["SAMPLE_RATE", "decode_audio", "read_wav"]

SAMPLE_RATE = 16000
"""The rate of the speaker models of the voice pack."""


def read_wav(data: bytes) -> tuple[np.ndarray, int]:
    """The samples of an audio file as float32 `(frames, channels)`, and its sample rate."""
    try:
        import soundfile
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "audio files are read with soundfile: pip install 'tysirai[audio]'"
        ) from exc
    samples, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return samples, int(rate)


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
