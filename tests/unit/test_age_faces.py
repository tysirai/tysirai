"""The face nodes of the age prefix: the similarity, the alignment of known landmarks, the
choice of a face and the missing face."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("cv2")

from tysirai.packs.age.faces import (
    ARCFACE_112,
    Align5,
    YuNetDetector,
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
    from tysirai.packs.age.faces import YUNET_FILE, YUNET_REPOSITORY, YUNET_REVISION, YUNET_SHA256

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
    from tysirai.packs.age.faces import YUNET_REVISION, YUNET_SHA256, fetch_pinned

    for repo, path in [("../x", "a.onnx"), ("a/b", "../../a.onnx"), ("a/b", "/etc/a"), ("a", "f")]:
        with pytest.raises(ValueError):
            fetch_pinned(repo, YUNET_REVISION, path, YUNET_SHA256)


def test_coordinates_are_restored_per_axis(monkeypatch: pytest.MonkeyPatch) -> None:
    node = YuNetDetector(max_size=64)
    seen = {}

    class Fake:
        def setInputSize(self, size):
            seen["size"] = size

        def detect(self, array):
            return 1, np.array([row(10, 20, 30, 10)], np.float32)

    monkeypatch.setattr(node, "load", lambda: Fake())
    faces = node.detect(torch.zeros(3, 333, 1000, dtype=torch.uint8))
    sx, sy = 1000 / seen["size"][0], 333 / seen["size"][1]
    assert seen["size"] == (64, 21)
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
    monkeypatch.setattr(
        pinned.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(body["bytes"])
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
