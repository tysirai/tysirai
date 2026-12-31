"""Video clips: decoding synthetic clips with PyAV, and the `video` media of a parquet card read
without decoding. The clips are made here; no real clip is used."""

from __future__ import annotations

import io
import struct
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.core.graph import Graph
from tysirai.core.registry import register_node
from tysirai.data import video as video_module
from tysirai.data.loaders import load_dataset
from tysirai.data.video import decode_video
from tysirai.hosts.integrity import sha256_file
from tysirai.nodes.video import SampleOrPad, sample_or_pad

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


def tagged(angle: int) -> bytes:
    """A clip of 32 x 64 with a color in each corner, and the rotation tag that a phone writes."""
    out = io.BytesIO()
    picture = np.zeros((32, 64, 3), np.uint8)
    picture[:16, :32], picture[:16, 32:], picture[16:, :32] = (255, 0, 0), (0, 255, 0), (0, 0, 255)
    with av.open(out, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 32, "yuv420p"
        for _ in range(3):
            container.mux(stream.encode(av.VideoFrame.from_ndarray(picture, format="rgb24")))
        container.mux(stream.encode())
    plain, one = out.getvalue(), 1 << 16
    turn = {0: (one, 0, 0, one, 0, 0), 90: (0, one, -one, 0, 32, 0),
            180: (-one, 0, 0, -one, 64, 32), 270: (0, -one, one, 0, 0, 64),
            45: (46341, 46341, -46341, 46341, 0, 0)}[angle]  # fmt: skip
    matrices = [
        struct.pack(">9i", a, b, 0, c, d, 0, x << 16, y << 16, 1 << 30)
        for a, b, c, d, x, y in ((one, 0, 0, one, 0, 0), turn)
    ]
    at = plain.index(matrices[0], plain.index(b"tkhd"))  # in the header; the frames stay
    return plain[:at] + matrices[1] + plain[at + 36 :]


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_the_two_readers_apply_the_rotation_tag(angle: int, tmp_path: Path) -> None:
    pytest.importorskip("cv2")
    from tysirai.data.readers.video import read_video

    path = tmp_path / "phone.mp4"
    path.write_bytes(tagged(angle))
    clip_ = decode_video(str(path))
    assert clip_.shape == ((3, 3, 64, 32) if angle % 180 else (3, 3, 32, 64))
    for mine, frame in zip(clip_, read_video(path), strict=True):  # #926
        assert mine.shape == frame.image.shape
        assert (mine.float() - frame.image.float()).abs().mean() < 4  # two color conversions


def test_another_angle_is_left_with_a_warning() -> None:
    with pytest.warns(UserWarning, match="45 degrees: not applied"):
        turned = decode_video(tagged(45))
    assert turned.equal(decode_video(tagged(0)))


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


def matroska(frames: int) -> bytes:
    """A clip in a container without an index, so a file cut short still opens."""
    out, rng = io.BytesIO(), np.random.default_rng(0)
    with av.open(out, mode="w", format="matroska") as container:
        stream = container.add_stream("mpeg4", rate=25)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(frames):
            image = rng.integers(0, 40, (48, 64, 3)).astype(np.uint8) + np.uint8(5 * i)
            container.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        container.mux(stream.encode())
    return out.getvalue()


@pytest.fixture
def converted(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """One item for each frame turned into RGB pixels, which is what a clip holds in memory."""
    seen: list[int] = []
    real = video_module._rgb

    def counted(frame: Any) -> Any:
        seen.append(1)
        return real(frame)

    monkeypatch.setattr(video_module, "_rgb", counted)
    return seen


@pytest.mark.parametrize("frames", [1, 7, 8, 9, 13, 40])
def test_only_the_frames_that_the_sampling_node_keeps_are_converted(
    frames: int, converted: list[int]
) -> None:
    data = matroska(frames)
    whole = decode_video(data)
    assert len(whole) == frames == len(converted)
    converted.clear()
    few = decode_video(data, frames=8)
    assert len(converted) == len(few) == min(frames, 8)
    assert few.dtype == whole.dtype and few.is_contiguous()
    assert sample_or_pad(few, 8).equal(sample_or_pad(whole, 8))


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_the_kept_frames_are_turned_like_the_whole_clip(angle: int) -> None:
    whole = decode_video(tagged(angle))
    assert decode_video(tagged(angle), frames=2).equal(sample_or_pad(whole, 2))


@pytest.mark.parametrize("off", [-12, -3, 5])
@pytest.mark.parametrize("frames", [None, 8])
def test_a_wrong_packet_count_gives_the_frames_that_are_there(
    off: int, frames: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A packet can hold no frame, half of one, or be dropped by an edit list."""
    data = matroska(20)
    want = decode_video(data, frames=frames)
    real = video_module._packets
    monkeypatch.setattr(video_module, "_packets", lambda d: real(d) + off)
    assert decode_video(data, frames=frames).equal(want)


def test_a_clip_cut_short_or_damaged_reads_as_before() -> None:
    data = matroska(30)
    cut = data[: len(data) * 9 // 10]
    whole = decode_video(cut)
    assert 8 < len(whole) < 30
    assert decode_video(cut, frames=8).equal(sample_or_pad(whole, 8))
    with av.open(io.BytesIO(data)) as container:
        packets = [bytes(p) for p in container.demux(video=0) if p.size]
    damaged = data.replace(packets[5], bytes(len(packets[5])))  # a frame that is not kept
    for frames in (None, 2):
        with pytest.raises(av.error.InvalidDataError):
            decode_video(damaged, frames=frames)


def test_more_packets_than_memory_is_not_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A damaged file can have many packets and few frames: only the frames need memory."""
    data, real = matroska(20), np.empty

    def small(shape: Any, *args: Any, **options: Any) -> Any:
        if shape[0] > 20:
            raise MemoryError("too large")
        return real(shape, *args, **options)

    want = decode_video(data)
    packets = video_module._packets
    monkeypatch.setattr(video_module.np, "empty", small)
    monkeypatch.setattr(video_module, "_packets", lambda d: packets(d) + 10**6)
    assert decode_video(data).equal(want)
    monkeypatch.setattr(video_module, "_packets", packets)
    with pytest.raises(MemoryError):  # the clip itself is too large
        decode_video(matroska(21))


def test_a_clip_is_read_for_one_frame_at_least() -> None:
    with pytest.raises(ValueError, match="frames"):
        decode_video(clip(3, 32, 32), frames=0)


def _graph(**nodes: dict[str, Any]) -> Graph:
    first = next(iter(nodes))
    return Graph.build(
        {
            "schema": "graph/1",
            "inputs": {"video": "video"},
            "nodes": nodes,
            "outputs": {"video:clip": f"{first}:video"},
        }
    )


def _sampled(**args: Any) -> dict[str, Any]:
    return {"type": "video.SampleOrPad@1", "args": args, "inputs": {"video": "video"}}


def test_the_graph_says_how_many_frames_it_keeps() -> None:
    assert SampleOrPad.keeps_frames == {"video": "num_frames"}
    assert _graph(a=_sampled(num_frames=8)).frames_kept("video") == 8
    assert _graph(a=_sampled()).frames_kept("video") == 16  # the default of the node
    assert _graph(a=_sampled(num_frames=8), b=_sampled(num_frames=8)).frames_kept("video") == 8
    # two numbers, or a node that reads the clip itself: every frame is needed
    assert _graph(a=_sampled(num_frames=8), b=_sampled(num_frames=4)).frames_kept("video") is None
    whole = {"type": "video.VideoMAEProcessor@1", "inputs": {"video": "video"}}
    assert _graph(a=_sampled(num_frames=8), b=whole).frames_kept("video") is None


@register_node("videotest.FirstFrames@1")
class FirstFrames(SampleOrPad):
    """A node of a user that builds on the sampling node, and reads other frames of the clip."""

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return super().forward(video=[clip[: self.num_frames] for clip in inputs["video"]])


@register_node("videotest.Options@1")
class Options(SampleOrPad):
    """A node of a user whose constructor does not name its arguments."""

    keeps_frames: ClassVar[dict[str, str]] = {"video": "num_frames"}

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)


def test_a_constructor_that_does_not_name_the_number_of_frames() -> None:
    node = {**_sampled(num_frames=8), "type": "videotest.Options@1"}
    assert _graph(a=node).frames_kept("video") == 8
    node["args"] = {}  # the default is not known: every frame is read
    assert _graph(a=node).frames_kept("video") is None


def test_a_node_built_on_the_sampling_node_gets_every_frame() -> None:
    node = {**_sampled(num_frames=8), "type": "videotest.FirstFrames@1"}
    assert _graph(a=node).frames_kept("video") is None
