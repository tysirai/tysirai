"""The face nodes: the similarity, the alignment of known landmarks, the choice of a face, the
missing face, and the all-faces versions (padding, detection and alignment of every face)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("cv2")

from tysirai.packs.face.nodes import (
    ARCFACE_112,
    Align5,
    Align5All,
    KeepOne,
    YuNetDetector,
    YuNetDetectorAll,
    pad_detections,
    similarity,
)

TEMPLATE = np.asarray(ARCFACE_112)


def transform(points: np.ndarray, angle: float, scale: float, shift: tuple[float, float]):
    c, s = np.cos(angle), np.sin(angle)
    return scale * points @ np.array([[c, s], [-s, c]]) + shift


def test_the_similarity_is_recovered_exactly() -> None:
    src = transform(TEMPLATE, 0.3, 2.5, (40.0, -7.0))
    matrix = similarity(src, TEMPLATE)
    mapped = src @ matrix[:, :2].T + matrix[:, 2]
    assert np.allclose(mapped, TEMPLATE, atol=1e-9)


def test_known_landmarks_land_on_the_template() -> None:
    landmarks = transform(TEMPLATE, -0.4, 3.0, (150.0, 60.0))
    image = np.zeros((500, 600, 3), np.uint8)
    for x, y in landmarks.round().astype(int):
        image[y - 3 : y + 4, x - 3 : x + 4] = 255  # a white square on each landmark
    images = [torch.from_numpy(image).permute(2, 0, 1)]
    node = Align5(crop_size=224)
    faces = node(
        images=images,
        landmarks=torch.tensor(landmarks[None], dtype=torch.float32),
        found=torch.tensor([True]),
    )["faces"]
    assert faces.shape == (1, 3, 224, 224) and faces.dtype == torch.uint8
    for x, y in (TEMPLATE * 2).round().astype(int):  # the template scaled to the crop
        assert faces[0, 0, y, x] > 200


def test_the_margin_shrinks_the_face_around_the_centre() -> None:
    node = Align5(crop_size=100, margin=1.0, template_size=100)
    assert np.allclose(node.target, (TEMPLATE - 50) / 2 + 50)


def test_a_missing_face_gives_a_black_crop() -> None:
    image = torch.full((3, 50, 60), 255, dtype=torch.uint8)
    out = Align5()(images=[image], landmarks=torch.zeros(1, 5, 2), found=torch.tensor([False]))
    faces = out["faces"]
    assert int(faces.max()) == 0


def row(x: float, y: float, w: float, h: float, score: float = 0.9) -> list[float]:
    return [x, y, w, h, *range(10), score]


def test_the_kept_face() -> None:
    faces = np.array([row(0, 0, 50, 50), row(70, 70, 20, 20)], np.float32)
    assert YuNetDetector(keep="largest").choose(faces, 160, 160) == 0
    assert YuNetDetector(keep="center").choose(faces, 160, 160) == 1
    assert YuNetDetector().choose(np.zeros((0, 15), np.float32), 160, 160) is None


def test_outputs_with_and_without_a_face(monkeypatch: pytest.MonkeyPatch) -> None:
    node = YuNetDetector()
    found = np.array([row(10, 20, 30, 40, 0.8)], np.float32)
    results = iter([found, np.zeros((0, 15), np.float32)])
    monkeypatch.setattr(node, "detect", lambda image: next(results))
    images = [torch.zeros(3, 100, 100, dtype=torch.uint8)] * 2
    out = node(images=images)
    assert out["found"].tolist() == [True, False]
    assert out["boxes"][0].tolist() == [10, 20, 30, 40]
    assert out["landmarks"][0].flatten().tolist() == list(range(10))
    assert out["scores"][0] == pytest.approx(0.8)
    assert out["boxes"][1].abs().sum() == 0 and out["scores"][1] == 0


def test_yunet_finds_no_face_in_a_plain_image() -> None:
    """Runs the pinned YuNet file (downloaded once and checked against its SHA-256); skipped
    when it cannot be downloaded. A wrong file or a detector error still fails."""
    import urllib.error

    from tysirai.hosts.pinned import fetch_pinned
    from tysirai.packs.face.nodes import YUNET_FILE, YUNET_REPOSITORY, YUNET_REVISION, YUNET_SHA256

    try:
        fetch_pinned(YUNET_REPOSITORY, YUNET_REVISION, YUNET_FILE, YUNET_SHA256)
    except (urllib.error.URLError, TimeoutError) as exc:
        pytest.skip(f"the YuNet file cannot be downloaded: {exc}")
    out = YuNetDetector(max_size=64)(images=[torch.full((3, 120, 90), 128, dtype=torch.uint8)])
    assert out["found"].tolist() == [False]


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="keep"):
        YuNetDetector(keep="first")
    with pytest.raises(ValueError, match="revision"):
        YuNetDetector(revision="main")
    with pytest.raises(ValueError, match="5 points"):
        Align5(template=[(0, 0)])
    with pytest.raises(ValueError, match="uint8 RGB"):
        YuNetDetector().detect(torch.zeros(1, 10, 10))


def test_the_cache_path_stays_in_the_cache() -> None:
    from tysirai.packs.face.nodes import YUNET_REVISION, YUNET_SHA256, fetch_pinned

    for repo, path in [("../x", "a.onnx"), ("a/b", "../../a.onnx"), ("a/b", "/etc/a"), ("a", "f")]:
        with pytest.raises(ValueError):
            fetch_pinned(repo, YUNET_REVISION, path, YUNET_SHA256)


def test_coordinates_are_restored_per_axis(monkeypatch: pytest.MonkeyPatch) -> None:
    node = YuNetDetector(max_size=64)
    seen = {}

    class Fake:
        def setInputSize(self, size):
            seen["size"] = size

        def setScoreThreshold(self, value):
            seen["threshold"] = value

        def detect(self, array):
            return 1, np.array([row(10, 20, 30, 10)], np.float32)

    monkeypatch.setattr(node, "load", lambda: Fake())
    faces = node.detect(torch.zeros(3, 333, 1000, dtype=torch.uint8))
    sx, sy = 1000 / seen["size"][0], 333 / seen["size"][1]
    assert seen["size"] == (64, 21)
    assert seen["threshold"] == node.score_threshold  # read at each step (set_param)
    assert np.allclose(faces[0, :4], [10 * sx, 20 * sy, 30 * sx, 10 * sy])
    assert np.allclose(faces[0, 4:6], [0, 1 * sy]) and faces[0, 14] == pytest.approx(0.9)


def test_a_pinned_file_is_checked_before_it_is_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib
    import io

    from tysirai.hosts import pinned

    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path))
    body = {"bytes": b"wrong"}
    opener = SimpleNamespace(open=lambda url, timeout: io.BytesIO(body["bytes"]))
    handlers: list[Any] = []
    monkeypatch.setattr(
        pinned.urllib.request, "build_opener", lambda *h: handlers.extend(h) or opener
    )
    good = hashlib.sha256(b"right").hexdigest()
    rev = "0" * 40
    with pytest.raises(ValueError, match="SHA-256"):
        pinned.fetch_pinned("a/b", rev, "f.bin", good)
    body["bytes"] = b"right"  # the bad download was not cached
    target = pinned.fetch_pinned("a/b", rev, "f.bin", good)
    assert target.read_bytes() == b"right"
    target.write_bytes(b"damaged")  # a damaged entry is downloaded again
    assert pinned.fetch_pinned("a/b", rev, "f.bin", good).read_bytes() == b"right"
    assert set(handlers) == {pinned._HttpsOnly}  # a redirect stays on https


def test_a_busy_server_is_asked_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    import io
    import urllib.error

    from tysirai.hosts import pinned
    from tysirai.hosts.base import NotFoundError

    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path))
    monkeypatch.setattr(pinned.time, "sleep", lambda seconds: None)
    answers = [503, 503, b"right"]

    def urlopen(url: str, timeout: float) -> io.BytesIO:
        answer = answers.pop(0)
        if isinstance(answer, int):
            raise urllib.error.HTTPError(url, answer, "busy", {}, None)  # type: ignore[arg-type]
        return io.BytesIO(answer)

    opener = SimpleNamespace(open=urlopen)
    monkeypatch.setattr(pinned.urllib.request, "build_opener", lambda *handlers: opener)
    good = hashlib.sha256(b"right").hexdigest()
    assert pinned.fetch_pinned("a/b", "0" * 40, "f.bin", good).read_bytes() == b"right"
    answers[:] = [404]  # a missing file is not asked again
    with pytest.raises(NotFoundError, match="busy") as caught:
        pinned.fetch_pinned("a/b", "1" * 40, "f.bin", good)
    assert isinstance(caught.value.__cause__, urllib.error.HTTPError)
    assert answers == []


def test_padding_keeps_every_face_sorted_by_score() -> None:
    out = pad_detections(
        [
            np.array([row(0, 0, 5, 5, 0.7), row(1, 1, 6, 6, 0.95)], np.float32),
            np.zeros((0, 15), np.float32),
        ]
    )
    assert out["valid"].tolist() == [[True, True], [False, False]]
    assert out["scores"][0].tolist() == pytest.approx([0.95, 0.7])
    assert out["boxes"][0, 0].tolist() == [1, 1, 6, 6]
    assert out["landmarks"].shape == (2, 2, 5, 2) and out["landmarks"][1].abs().sum() == 0


def test_padding_without_any_face() -> None:
    out = pad_detections([np.zeros((0, 15), np.float32)])
    assert out["boxes"].shape == (1, 0, 4) and out["valid"].shape == (1, 0)


def test_the_all_faces_detector_keeps_every_face(monkeypatch: pytest.MonkeyPatch) -> None:
    node = YuNetDetectorAll()
    found = iter([np.array([row(0, 0, 50, 50), row(70, 70, 20, 20)], np.float32), None])

    class Fake:
        def setInputSize(self, size):
            pass

        def setScoreThreshold(self, value):
            pass

        def detect(self, array):
            return 1, next(found)

    monkeypatch.setattr(node, "load", lambda: Fake())
    images = [
        torch.zeros(3, 160, 160, dtype=torch.uint8),
        torch.zeros(3, 90, 120, dtype=torch.uint8),
    ]
    out = node(images=images)
    assert out["valid"].tolist() == [[True, True], [False, False]]
    assert out["boxes"].shape == (2, 2, 4)


def test_the_all_faces_alignment_matches_version_1() -> None:
    """Two faces in the first image, one in the second, and padding: every valid slot gives the
    crop of version 1 on its own image, the others are black."""
    gen = torch.Generator().manual_seed(0)
    images = [torch.randint(0, 256, (3, 300, 320), dtype=torch.uint8, generator=gen) for _ in "ab"]
    points = [
        torch.tensor(transform(TEMPLATE, a, s, d), dtype=torch.float32)
        for a, s, d in [
            (0.2, 2.0, (60.0, 40.0)),
            (-0.3, 1.5, (150.0, 120.0)),
            (0.1, 2.5, (90.0, 70.0)),
        ]
    ]
    landmarks = torch.stack(
        [torch.stack([points[0], points[1]]), torch.stack([points[2], torch.zeros(5, 2)])]
    )
    valid = torch.tensor([[True, True], [True, False]])
    out = Align5All()(images=images, landmarks=landmarks, valid=valid)["faces"]
    assert out.shape == (2, 2, 3, 112, 112)

    def one(image: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return Align5()(images=[image], landmarks=p[None], found=torch.tensor([True]))["faces"][0]

    assert torch.equal(out[0, 0], one(images[0], points[0]))
    assert torch.equal(out[0, 1], one(images[0], points[1]))
    assert torch.equal(out[1, 0], one(images[1], points[2]))
    assert not torch.equal(out[0, 0], out[0, 1]) and out[1, 1].sum() == 0


def test_keep_one_takes_the_largest_valid_face() -> None:
    small = np.r_[0, 0, 10, 10, np.full(10, 1.0), 0.9].astype(np.float32)
    large = np.r_[0, 0, 40, 40, np.full(10, 2.0), 0.5].astype(np.float32)
    det = pad_detections([np.stack([small, large]), np.zeros((0, 15), np.float32)])
    out = KeepOne()(boxes=det["boxes"], landmarks=det["landmarks"], valid=det["valid"])
    assert out["found"].tolist() == [True, False]
    assert torch.equal(out["landmarks"][0], torch.full((5, 2), 2.0))  # the larger, not the first
    assert torch.equal(out["landmarks"][1], torch.zeros(5, 2))
    none = pad_detections([np.zeros((0, 15), np.float32)])  # no face in the batch: N = 0
    out = KeepOne()(boxes=none["boxes"], landmarks=none["landmarks"], valid=none["valid"])
    assert out["found"].tolist() == [False] and out["landmarks"].shape == (1, 5, 2)


def test_every_face_keeps_the_valid_faces_with_their_image() -> None:
    from tysirai.packs.face.nodes import EveryFace

    valid = torch.tensor([[True, True], [False, False], [True, False]])
    faces = torch.arange(3 * 2).view(3, 2, 1, 1, 1).expand(3, 2, 3, 4, 4).to(torch.uint8)
    out = EveryFace()(faces=faces, boxes=torch.rand(3, 2, 4), scores=torch.rand(3, 2), valid=valid)
    assert out["image"].tolist() == [0, 0, 2]
    assert out["faces"][:, 0, 0, 0].tolist() == [0, 1, 4]
    assert out["boxes"].shape == (3, 4) and out["scores"].shape == (3,)
    empty = EveryFace()(
        faces=torch.zeros(2, 0, 3, 4, 4, dtype=torch.uint8),
        boxes=torch.zeros(2, 0, 4),
        scores=torch.zeros(2, 0),
        valid=torch.zeros(2, 0, dtype=torch.bool),
    )
    assert empty["faces"].shape == (0, 3, 4, 4) and empty["image"].tolist() == []


def test_a_found_face_without_landmarks_is_refused() -> None:
    image = torch.full((3, 40, 40), 200, dtype=torch.uint8)
    points = torch.rand(2, 3, 5, 2) * 20 + 5
    points[1, 2] = 0  # as from a detector without landmarks
    valid = torch.tensor([[True, True, True], [True, True, False]])
    assert not Align5All()(images=[image] * 2, landmarks=points, valid=valid)["faces"][1, 2].any()
    valid[1, 2] = True
    with pytest.raises(ValueError, match="face 2 of image 1 has the same point"):
        Align5All()(images=[image] * 2, landmarks=points, valid=valid)
    with pytest.raises(ValueError, match="the face of image 1 has the same point"):
        Align5()(images=[image] * 2, landmarks=points[:, 2], found=valid[:, 2])
