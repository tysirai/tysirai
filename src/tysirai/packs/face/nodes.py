"""Face detection and alignment nodes.

`face.YuNetDetector@1` runs YuNet through OpenCV's `FaceDetectorYN` and keeps one face per
image; `face.Align5@1` maps the 5 landmarks to a template with a similarity transform and crops
the face. They form the age protocol prefix; a missing face is an output (`found`), not an
error.

Version 2 of both keeps every face: the detection output is padded to the largest number of
faces `N` in the batch, `(B, N, ...)`, with a `valid` mask (`DETECTIONS`); every face detector
of the pack gives this output.

Licenses: OpenCV is Apache-2.0. The YuNet model (Shiqi Yu, libfacedetection.train) is MIT; it is
downloaded from opencv/opencv_zoo at a pinned commit and checked against its SHA-256
(`tysirai.hosts.pinned`).

Built on: OpenCV (opencv-python-headless), numpy, torch.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, register_tag
from tysirai.hosts.pinned import fetch_pinned

LANDMARKS = register_tag("face.landmarks")
FOUND = register_tag("face.found")
IMAGE_INDEX = register_tag("face.image")
register_tag("age.apparent")
register_tag("age.apparent_std")

YUNET_REPOSITORY = "opencv/opencv_zoo"
YUNET_REVISION = "eb9f4f2d4b79b58e5513b5d25d5f0243a8357bf4"
YUNET_FILE = "models/face_detection_yunet/face_detection_yunet_2026may.onnx"
YUNET_SHA256 = "ebafce4e3c118d6554634be5c27ab333b4c047a9a8c3faf1d7cf93101c22f0f0"
"""YuNet with dynamic input dims, the default of opencv_zoo (MIT), 229,738 bytes."""

ARCFACE_112 = (
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
)
"""The 5-point template of a 112 x 112 crop used by OpenCV's `FaceRecognizerSF.alignCrop`: the
eye on the left of the image, the other eye, the nose tip, then the mouth corners left and
right. YuNet gives the landmarks in this order."""

__all__ = [
    "ARCFACE_112",
    "DETECTIONS",
    "KEEP",
    "YUNET_FILE",
    "YUNET_REPOSITORY",
    "YUNET_REVISION",
    "YUNET_SHA256",
    "Align5",
    "Align5All",
    "EveryFace",
    "KeepOne",
    "YuNetDetector",
    "YuNetDetectorAll",
    "fetch_pinned",
    "file_bytes",
    "pad_detections",
    "similarity",
]

KEEP = ("largest", "center")


def file_bytes(path: str | Path) -> np.ndarray:
    """The bytes of a file, for OpenCV: on Windows it cannot open a path with a letter outside the
    code page (a user named Zoë), so no model and no image is given to it by its path (#955)."""
    return np.fromfile(path, np.uint8)


_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_IMAGES = Tensor("B", 3, "H", "W", dtype="uint8", semantic="image")
_BOXES = Tensor("B", 4, semantic="det.boxes")
_POINTS = Tensor("B", 5, 2, semantic=LANDMARKS)
_FOUND = Tensor("B", dtype="bool", semantic=FOUND)
_VALID = Tensor("B", "N", dtype="bool", semantic=FOUND)
_ALL_POINTS = Tensor("B", "N", 5, 2, semantic=LANDMARKS)
DETECTIONS: dict[str, Port] = {
    "boxes": Tensor("B", "N", 4, semantic="det.boxes"),
    "landmarks": _ALL_POINTS,
    "scores": Tensor("B", "N", semantic="det.scores"),
    "valid": _VALID,
}
"""The output of a face detector that keeps every face: per image, `N` slots (the largest
number of faces in the batch) of a box `x, y, w, h`, 5 landmarks `x, y` and a score, in the
pixels of the input image, sorted by score; `valid` marks the slots that hold a face, the
others are zeros."""


def pad_detections(rows: Sequence[np.ndarray]) -> dict[str, torch.Tensor]:
    """`DETECTIONS` from one array of rows (box, 5 landmarks, score: 15 values) per image."""
    n = max((len(r) for r in rows), default=0)
    out = np.zeros((len(rows), n, 15), np.float32)
    valid = torch.zeros(len(rows), n, dtype=torch.bool)
    for b, r in enumerate(rows):
        r = r[np.argsort(-r[:, 14], kind="stable")] if len(r) else r
        out[b, : len(r)] = r
        valid[b, : len(r)] = True
    t = torch.from_numpy(out)
    return {
        "boxes": t[..., :4].clone(),
        "landmarks": t[..., 4:14].reshape(len(rows), n, 5, 2).clone(),
        "scores": t[..., 14].clone(),
        "valid": valid,
    }


def _cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("the face nodes need OpenCV: pip install 'tysirai[face]'") from exc
    return cv2


def _bgr(image: torch.Tensor) -> np.ndarray:
    """A `3, H, W` uint8 RGB tensor as a contiguous `H, W, 3` BGR array (OpenCV's order)."""
    if image.dim() != 3 or image.shape[0] != 3 or image.dtype != torch.uint8:
        raise ValueError(f"expected a 3 x H x W uint8 RGB image, got {tuple(image.shape)}")
    return np.ascontiguousarray(image.permute(1, 2, 0).flip(-1).cpu().numpy())


@register_node("face.YuNetDetector@1")
class YuNetDetector(Node):
    """Detects faces with YuNet (OpenCV `FaceDetectorYN`) and keeps one face per image.

    An image whose longer side is above `max_size` is downscaled for detection; the outputs are
    in the pixels of the input image. Per image: the box `x, y, w, h`, the 5 landmarks (eye on
    the left of the image, other eye, nose tip, left and right mouth corners, as `x, y`), the
    score, and `found`. `keep` chooses among several faces: `largest` (box area) or `center`
    (box centre nearest the image centre). Without a face, `found` is False and the other
    outputs are zeros.
    """

    fetches: ClassVar[bool] = True  # loads files of a repository by itself
    kind: ClassVar[str] = "external"
    inputs: ClassVar[dict[str, Port]] = {"images": _IMAGES}
    outputs: ClassVar[dict[str, Port]] = {
        "boxes": _BOXES,
        "landmarks": _POINTS,
        "scores": Tensor("B", semantic="det.scores"),
        "found": _FOUND,
    }
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def __init__(
        self,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        max_size: int = 640,
        keep: str = "largest",
        model: str = YUNET_REPOSITORY,
        revision: str = YUNET_REVISION,
        file: str = YUNET_FILE,
        sha256: str = YUNET_SHA256,
    ) -> None:
        super().__init__()
        if not 0.0 < score_threshold < 1.0 or not 0.0 < nms_threshold < 1.0:
            raise ValueError("score_threshold and nms_threshold must be in (0, 1)")
        if max_size < 32:
            raise ValueError("max_size must be at least 32")
        if keep not in KEEP:
            raise ValueError(f"keep must be one of {KEEP}, got {keep!r}")
        if not _COMMIT.match(revision) or not _SHA256.match(sha256):
            raise ValueError("revision must be a full commit SHA and sha256 64 hex characters")
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.max_size = max_size
        self.keep = keep
        self.model_id, self.revision, self.file, self.sha256 = model, revision, file, sha256
        self._detector: Any = None

    def load(self) -> Any:
        """The OpenCV detector, created once."""
        if self._detector is None:
            path = fetch_pinned(self.model_id, self.revision, self.file, self.sha256)
            self._detector = _cv2().FaceDetectorYN.create(
                "onnx", file_bytes(path), np.zeros(0, np.uint8), (320, 320),
                self.score_threshold, self.nms_threshold, 5000,
            )  # fmt: skip
        return self._detector

    def external_size(self) -> dict[str, int]:
        """The ONNX file is the weights; its parameters are not counted."""
        path = fetch_pinned(self.model_id, self.revision, self.file, self.sha256)
        return {"parameters": 0, "weights_bytes": path.stat().st_size}

    def detect(self, image: torch.Tensor) -> np.ndarray:
        """All faces of one image: rows of 15 values (box, 5 landmarks, score), input pixels."""
        cv2 = _cv2()
        array = _bgr(image)
        h, w = array.shape[:2]
        scale = min(1.0, self.max_size / max(h, w))
        if scale < 1.0:
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            array = cv2.resize(array, size, interpolation=cv2.INTER_AREA)
        detector = self.load()
        detector.setInputSize((array.shape[1], array.shape[0]))
        detector.setScoreThreshold(self.score_threshold)  # read at each step: set_param works
        _, faces = detector.detect(array)
        if faces is None:
            return np.zeros((0, 15), np.float32)
        faces = faces.astype(np.float32).copy()
        faces[:, 0:14:2] *= w / array.shape[1]  # x, w and the x of the landmarks
        faces[:, 1:14:2] *= h / array.shape[0]  # y, h and the y of the landmarks
        return faces

    def choose(self, faces: np.ndarray, height: int, width: int) -> int | None:
        """Index of the kept face, or None."""
        if len(faces) == 0:
            return None
        if self.keep == "largest":
            return int(np.argmax(faces[:, 2] * faces[:, 3]))
        centres = faces[:, :2] + faces[:, 2:4] / 2
        return int(np.argmin(((centres - (width / 2, height / 2)) ** 2).sum(1)))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        images = inputs["images"]
        rows = []
        for image in images:
            faces = self.detect(image)
            i = self.choose(faces, int(image.shape[1]), int(image.shape[2]))
            rows.append(faces[i] if i is not None else None)
        n = len(rows)
        boxes, points = torch.zeros(n, 4), torch.zeros(n, 5, 2)
        scores, found = torch.zeros(n), torch.zeros(n, dtype=torch.bool)
        for b, row in enumerate(rows):
            if row is not None:
                boxes[b] = torch.from_numpy(row[:4])
                points[b] = torch.from_numpy(row[4:14]).view(5, 2)
                scores[b], found[b] = float(row[14]), True
        return {"boxes": boxes, "landmarks": points, "scores": scores, "found": found}


@register_node("face.YuNetDetector@2")
class YuNetDetectorAll(YuNetDetector):
    """YuNet as in version 1, but keeps every face above `score_threshold` (`DETECTIONS`)."""

    outputs: ClassVar[dict[str, Port]] = DETECTIONS

    def __init__(
        self,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        max_size: int = 640,
        model: str = YUNET_REPOSITORY,
        revision: str = YUNET_REVISION,
        file: str = YUNET_FILE,
        sha256: str = YUNET_SHA256,
    ) -> None:
        super().__init__(
            score_threshold, nms_threshold, max_size, "largest", model, revision, file, sha256
        )

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return pad_detections([self.detect(image) for image in inputs["images"]])


def similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The least-squares similarity (rotation, uniform scale, translation) mapping `src` to
    `dst` (Umeyama, 1991), as a 2 x 3 matrix: the transform of OpenCV's `alignCrop`."""
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    s, d = src - src_mean, dst - dst_mean
    u, sigma, vt = np.linalg.svd(d.T @ s / len(src))
    sign = np.diag([1.0, np.sign(np.linalg.det(u @ vt)) or 1.0])
    rotation = u @ sign @ vt
    scale = (sigma * np.diag(sign)).sum() / (s**2).sum(1).mean()
    matrix = np.empty((2, 3))
    matrix[:, :2] = scale * rotation
    matrix[:, 2] = dst_mean - matrix[:, :2] @ src_mean
    return matrix


@register_node("face.KeepOne@1")
class KeepOne(Node):
    """Glue from a detector that keeps every face (`DETECTIONS`) to the nodes that take one face
    per image: the landmarks of the largest valid face, and `found` False for an image without
    one (its landmarks are zeros)."""

    inputs: ClassVar[dict[str, Port]] = {
        "boxes": DETECTIONS["boxes"],
        "landmarks": _ALL_POINTS,
        "valid": _VALID,
    }
    outputs: ClassVar[dict[str, Port]] = {"landmarks": _POINTS, "found": _FOUND}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        boxes, landmarks, valid = inputs["boxes"], inputs["landmarks"], inputs["valid"]
        b = len(landmarks)
        if landmarks.shape[1] == 0:  # no face in the whole batch
            return {"landmarks": landmarks.new_zeros(b, 5, 2), "found": valid.new_zeros(b)}
        area = (boxes[..., 2] * boxes[..., 3]).masked_fill(~valid, -1)
        best = area.argmax(1)
        found = valid.any(1)
        points = landmarks[torch.arange(b), best] * found[:, None, None]
        return {"landmarks": points, "found": found}


def _check_points(landmarks: torch.Tensor, found: torch.Tensor) -> None:
    """Refuse a found face whose 5 landmarks are one point: its crop would be black."""
    same = (landmarks == landmarks[..., :1, :]).all(-1).all(-1) & found.bool().to(landmarks.device)
    if same.any():
        image, *face = same.nonzero()[0].tolist()
        which = f"face {face[0]} of image {image}" if face else f"the face of image {image}"
        raise ValueError(
            f"face.Align5: {which} has the same point for all its landmarks; the detector may "
            "give none (face.UltraLight does not)"
        )


@register_node("face.Align5@1")
class Align5(Node):
    """Crops each face by mapping its 5 landmarks to a template (similarity transform, bilinear
    `cv2.warpAffine`, black border).

    `template` holds 5 points for a crop of `template_size` pixels (default: the 112 x 112
    template of OpenCV's `alignCrop`); it is scaled to `crop_size`. `margin` adds context: the
    face takes `1 / (1 + margin)` of the crop around its centre. An image without a face
    (`found` False) gives a black crop; a found face with five equal landmarks is refused.
    """

    inputs: ClassVar[dict[str, Port]] = {
        "images": _IMAGES,
        "landmarks": _POINTS,
        "found": _FOUND,
    }
    outputs: ClassVar[dict[str, Port]] = {
        "faces": Tensor("B", 3, "S", "S", dtype="uint8", semantic="face")
    }
    sizes: ClassVar[dict[str, str]] = {"S": "crop_size"}
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def __init__(
        self,
        crop_size: int = 112,
        margin: float = 0.0,
        template: Sequence[Sequence[float]] = ARCFACE_112,
        template_size: float = 112.0,
    ) -> None:
        super().__init__()
        points = np.asarray(template, dtype=np.float64)
        if points.shape != (5, 2):
            raise ValueError(f"template must be 5 points (x, y), got shape {points.shape}")
        if crop_size < 8 or margin < 0 or template_size <= 0:
            raise ValueError("crop_size must be at least 8, margin >= 0, template_size > 0")
        self.crop_size = crop_size
        centre = crop_size / 2
        self.target = (points * crop_size / template_size - centre) / (1 + margin) + centre

    def forward(self, **inputs: Any) -> dict[str, Any]:
        cv2 = _cv2()
        images, landmarks, found = inputs["images"], inputs["landmarks"], inputs["found"]
        _check_points(landmarks, found)
        size = self.crop_size
        crops = torch.zeros(len(images), 3, size, size, dtype=torch.uint8)
        for b, image in enumerate(images):
            if not bool(found[b]):
                continue
            matrix = similarity(landmarks[b].detach().cpu().double().numpy(), self.target)
            array = image.permute(1, 2, 0).cpu().numpy()
            crop = cv2.warpAffine(np.ascontiguousarray(array), matrix, (size, size))
            crops[b] = torch.from_numpy(crop).permute(2, 0, 1)
        return {"faces": crops}


@register_node("face.Align5@2")
class Align5All(Align5):
    """`face.Align5@1` for every face of `DETECTIONS`: crops `(B, N, 3, S, S)`, black where
    `valid` is False."""

    inputs: ClassVar[dict[str, Port]] = {
        "images": _IMAGES,
        "landmarks": _ALL_POINTS,
        "valid": _VALID,
    }
    outputs: ClassVar[dict[str, Port]] = {
        "faces": Tensor("B", "N", 3, "S", "S", dtype="uint8", semantic="face")
    }

    def forward(self, **inputs: Any) -> dict[str, Any]:
        images, landmarks, valid = inputs["images"], inputs["landmarks"], inputs["valid"]
        _check_points(landmarks, valid)
        b, n = valid.shape
        crops = super().forward(
            images=[image for image in images for _ in range(n)],
            landmarks=landmarks.reshape(b * n, 5, 2),
            found=valid.reshape(b * n),
        )["faces"]
        size = self.crop_size
        return {"faces": crops.view(b, n, 3, size, size)}


@register_node("face.EveryFace@1")
class EveryFace(Node):
    """Glue from the padded all-faces output (`DETECTIONS` and `face.Align5@2`) to a per-face
    model: the valid faces of the batch as one batch of faces, with the box, the score and
    the index of the image of each face, so that the results can be gathered per image."""

    inputs: ClassVar[dict[str, Port]] = {
        "faces": Tensor("B", "N", 3, "S", "S", dtype="uint8", semantic="face"),
        "boxes": DETECTIONS["boxes"],
        "scores": DETECTIONS["scores"],
        "valid": _VALID,
    }
    # the outputs have a batch of faces, not of images: `face.EveryFace@2` states it (#207)
    outputs: ClassVar[dict[str, Port]] = {
        "faces": Tensor("B", 3, "S", "S", dtype="uint8", semantic="face"),
        "boxes": Tensor("B", 4, semantic="det.boxes"),
        "scores": Tensor("B", semantic="det.scores"),
        "image": Tensor("B", dtype="int64", semantic=IMAGE_INDEX),
    }

    def forward(self, **inputs: Any) -> dict[str, Any]:
        valid = inputs["valid"]
        image = valid.nonzero()[:, 0]  # row-major: images in order, faces by score
        return {
            "faces": inputs["faces"][valid],
            "boxes": inputs["boxes"][valid],
            "scores": inputs["scores"][valid],
            "image": image,
        }


@register_node("face.EveryFace@2")
class EveryFaceSplit(EveryFace):
    """`face.EveryFace@1` as a `split` node: its outputs count faces (unit `face`), so the
    graph checks that a per-face value is not read with a per-image one, and `glue.Merge@1`
    gives the per-face values back per image (with `valid` of the detector)."""

    kind: ClassVar[str] = "split"
    unit: ClassVar[str | None] = "face"
