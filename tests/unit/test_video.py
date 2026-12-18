"""Video clips: decoding synthetic clips with PyAV, and the `video` media of a parquet card read
without decoding. The clips are made here; no real clip is used."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.data.loaders import load_dataset
from tysirai.data.video import decode_video
from tysirai.hosts.integrity import sha256_file

av = pytest.importorskip("av")


def clip(frames: int, width: int, height: int, codec: str = "mpeg4") -> bytes:
    """An MP4 clip whose frame i is filled with the grey level 20 * i."""
    out = io.BytesIO()
    with av.open(out, mode="w", format="mp4") as container:
        stream = container.add_stream(codec, rate=25)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        for i in range(frames):
            image = np.full((height, width, 3), 20 * i, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return out.getvalue()


@pytest.mark.parametrize("codec", ["mpeg4", "h264"])
@pytest.mark.parametrize(("frames", "width", "height"), [(13, 32, 32), (10, 64, 48)])
def test_decode_gives_every_frame_as_uint8_rgb(
    frames: int, width: int, height: int, codec: str
) -> None:
    if codec not in av.codecs_available:
        pytest.skip(f"this PyAV build has no {codec} encoder")
    data = clip(frames, width, height, codec)
    video = decode_video(data)
    assert video.shape == (frames, 3, height, width) and str(video.dtype) == "torch.uint8"
    levels = video.float().mean(dim=(1, 2, 3)).numpy()
    assert np.allclose(levels, 20 * np.arange(frames), atol=6)  # lossy codec
    assert decode_video({"bytes": data, "path": None}).equal(video)


def test_decode_reads_a_path(tmp_path: Path) -> None:
    path = tmp_path / "a.mp4"
    path.write_bytes(clip(4, 32, 32))
    assert decode_video(str(path)).shape == (4, 3, 32, 32)
    with pytest.raises(ValueError, match="no embedded bytes"):  # a row cannot point at a file
        decode_video({"bytes": None, "path": str(path)})


def test_a_parquet_video_column_is_read_without_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("datasets")
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "data" / "Clips"
    copy.mkdir(parents=True)
    clips = [clip(13, 32, 32), clip(10, 32, 32)]
    table = pa.table({"video": [{"bytes": c, "path": None} for c in clips], "label": [1, 0]})
    pq.write_table(table, copy / "test.parquet")
    card: dict[str, Any] = {
        "name": "lab/Clips",
        "version": "v1",
        "title": "Clips",
        "tasks": ["toy/video"],
        "license": {
            "name": "unknown",
            "redistribution": "unstated",
            "commercial": "unstated",
            "checked": "2026-12-12",
        },
        "acquire": {"access": "open", "source": "https://example.org"},
        "governance": {"access": "public", "allowed_uses": ["research"]},
        "samples": {"id": "{split}/{row}", "media": {"video": "video"}},
        "layers": {"label": {"level": "sample", "type": "class.binary", "scheme": "x"}},
        "splits": {"test": {"size": 2}},
        "variants": {
            "parquet": {
                "format": "parquet",
                "columns": {"video": "video", "label": "label"},
                "splits": {"test": ["test.parquet"]},
                "files": {"test.parquet": sha256_file(copy / "test.parquet")},
            }
        },
    }
    parsed = DatasetCard.parse(card)
    catalog = tmp_path / "catalog"
    parsed.save(catalog / "Clips")
    registry = Registry()
    registry.update(scan([copy], [parsed], registry), [copy])
    data = load_dataset("lab/Clips@v1", "test", registry=registry, catalogs=[catalog])
    row = data[0]
    assert row["sample_id"] == "test/0" and row["video"]["bytes"] == clips[0]
    assert [decode_video(r["video"]).shape[0] for r in data] == [13, 10]


def test_the_evaluator_decodes_a_clip_read_without_decoding() -> None:
    from PIL import Image

    from tysirai.eval.evaluator import _to_tensor

    data = clip(13, 32, 32)
    want = decode_video(data)
    assert _to_tensor({"bytes": data, "path": None}).equal(want)  # a row of a video column
    assert _to_tensor(data).equal(want)
    image = _to_tensor(Image.new("L", (5, 4), 7))  # an image is still converted to RGB
    assert image.shape == (3, 4, 5) and int(image.max()) == 7
