"""More face detectors, all with the `DETECTIONS` output: CenterFace and Ultra-Light through
OpenCV's DNN module, RetinaFace through onnxruntime, since OpenCV 4 does not load its file (#447).

1. `face.RetinaFace@1`: RetinaFace with a MobileNet-0.25 backbone (Deng et al., arXiv:1905.00641),
   5 landmarks. The file of the UniFace release `weights` (MIT), mirrored unchanged on the Hub
   (`tysirai/RetinaFace-MobileNet0.25-ONNX`), because a release asset has no commit.
2. `face.CenterFace@1`: CenterFace (Xu et al., arXiv:1911.03599), 5 landmarks. From
   Star-Clouds/CenterFace (MIT) at a pinned commit.
3. `face.UltraLight@1`: Ultra-Light-Fast RFB-640, no landmarks. From
   Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB (MIT) at a pinned commit.

Every model was trained on WIDER FACE train. The pre- and postprocessing follow the original
code (UniFace `retinaface.py` and `common.py`, CenterFace `prj-python/centerface.py`,
Ultra-Light `detect_imgs_onnx.py`), including the non-maximum suppression of each.
Each file is checked against its SHA-256 before it is used.

Built on: OpenCV (opencv-python-headless), onnxruntime, numpy.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port
from tysirai.hosts.pinned import fetch_hub, fetch_pinned
from tysirai.packs.face.nodes import (
    _COMMIT,
    _IMAGES,
    _SHA256,
    DETECTIONS,
    _bgr,
    _cv2,
    file_bytes,
    pad_detections,
)

__all__ = ["CenterFace", "RetinaFace", "UltraLight"]

HOSTS = ("github", "hub")


class _OrtNet:
    """An onnxruntime session with the three methods of a `cv2.dnn` network that the detectors
    use, so their code is the same with either."""

    def __init__(self, path: Path) -> None:
        import onnxruntime

        # on the CPU, as cv2.dnn ran it
        self.session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.blob: np.ndarray | None = None

    def setInput(self, blob: np.ndarray) -> None:
        self.blob = blob

    def getUnconnectedOutLayersNames(self) -> tuple[str, ...]:
        return tuple(o.name for o in self.session.get_outputs())

    def forward(self, names: list[str] | tuple[str, ...]) -> list[np.ndarray]:
        blob = np.ascontiguousarray(self.blob, dtype=np.float32)  # cv2.dnn takes float32 too
        return self.session.run(list(names), {self.input: blob})


class _OnnxDetector(Node):
    """An ONNX face detector run with `cv2.dnn` (or onnxruntime, `runtime = "onnxruntime"`);
    subclasses give `detect`."""

    runtime: ClassVar[str] = "opencv"

    kind: ClassVar[str] = "external"
    fetches: ClassVar[bool] = True  # loads files of a repository by itself
    inputs: ClassVar[dict[str, Port]] = {"images": _IMAGES}
    outputs: ClassVar[dict[str, Port]] = DETECTIONS
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def __init__(
        self,
        score_threshold: float,
        nms_threshold: float,
        host: str,
        model: str,
        revision: str,
        file: str,
        sha256: str,
    ) -> None:
        super().__init__()
        if not 0.0 < score_threshold < 1.0 or not 0.0 < nms_threshold < 1.0:
            raise ValueError("score_threshold and nms_threshold must be in (0, 1)")
        if host not in HOSTS:
            raise ValueError(f"host must be one of {HOSTS}, got {host!r}")
        if not _COMMIT.match(revision) or not _SHA256.match(sha256):
            raise ValueError("revision must be a full commit SHA and sha256 64 hex characters")
        self.score_threshold, self.nms_threshold = score_threshold, nms_threshold
        self.host, self.model_id, self.revision, self.file, self.sha256 = (
            host,
            model,
            revision,
            file,
            sha256,
        )
        self._net: Any = None

    def weights(self) -> Path:
        """The ONNX file, downloaded once and checked."""
        fetch = fetch_pinned if self.host == "github" else fetch_hub
        return fetch(self.model_id, self.revision, self.file, self.sha256)

    def load(self) -> Any:
        """The network (OpenCV or onnxruntime, by `runtime`), created once."""
        if self._net is None:
            if self.runtime == "onnxruntime":
                self._net = _OrtNet(self.weights())
            else:
                self._net = _cv2().dnn.readNetFromONNX(file_bytes(self.weights()))
        return self._net

    def external_size(self) -> dict[str, int]:
        """The ONNX file is the weights; its parameters are not counted."""
        return {"parameters": 0, "weights_bytes": self.weights().stat().st_size}

    def detect(self, image: torch.Tensor) -> np.ndarray:
        raise NotImplementedError

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return pad_detections([self.detect(image) for image in inputs["images"]])


def _rows(corners: np.ndarray, points: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """Rows of 15 values (box `x, y, w, h`, 5 landmarks, score) from corner boxes."""
    out = np.zeros((len(scores), 15), np.float32)
    out[:, :2] = corners[:, :2]
    out[:, 2:4] = corners[:, 2:] - corners[:, :2]
    out[:, 4:14] = points.reshape(len(scores), 10)
    out[:, 14] = scores
    return out


def _nms(
    corners: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    *,
    plus: float = 0.0,
    at_threshold: bool = False,
    candidates: int | None = None,
    eps: float = 0.0,
) -> np.ndarray:
    """Greedy non-maximum suppression of corner boxes, as the original codes do it: `plus` 1
    measures sides in inclusive pixels (RetinaFace, CenterFace), `at_threshold` also suppresses
    an overlap equal to `threshold` (CenterFace), `candidates` keeps only the best boxes first
    (Ultra-Light keeps 200), `eps` is added to the union (Ultra-Light: 1e-5, on boxes relative
    to the image). Returns the kept indices, best first."""
    order = np.argsort(-scores, kind="stable")[:candidates]
    x1, y1, x2, y2 = corners.T
    areas = (x2 - x1 + plus) * (y2 - y1 + plus)
    keep = []
    while order.size:
        i, rest = order[0], order[1:]
        keep.append(i)
        w = np.maximum(0.0, np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest]) + plus)
        h = np.maximum(0.0, np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest]) + plus)
        overlap = w * h / (areas[i] + areas[rest] - w * h + eps)
        order = rest[overlap < threshold] if at_threshold else rest[overlap <= threshold]
    return np.asarray(keep, np.int64)


RETINAFACE_REPOSITORY = "tysirai/RetinaFace-MobileNet0.25-ONNX"
RETINAFACE_REVISION = "4c01b57572d48cecc04cab22b99638469633773c"
RETINAFACE_FILE = "retinaface_mv1_0.25.onnx"
RETINAFACE_SHA256 = "b7a7acab55e104dce6f32cdfff929bd83946da5cd869b9e2e9bdffafd1b7e4a5"


def _anchors(height: int, width: int) -> np.ndarray:
    """RetinaFace priors `cx, cy, w, h` (relative) for an input of `height x width`."""
    out = []
    for step, sizes in zip((8, 16, 32), ((16, 32), (64, 128), (256, 512)), strict=True):
        rows, cols = math.ceil(height / step), math.ceil(width / step)
        for i, j in itertools.product(range(rows), range(cols)):
            for size in sizes:
                out.append(
                    (
                        (j + 0.5) * step / width,
                        (i + 0.5) * step / height,
                        size / width,
                        size / height,
                    )
                )
    return np.asarray(out, np.float32)


@register_node("face.RetinaFace@1")
class RetinaFace(_OnnxDetector):
    """RetinaFace with a MobileNet-0.25 backbone, on the image at its own size (or downscaled
    so that its longer side is at most `max_size`). `top_k` boxes enter the suppression, at
    most `keep_top_k` leave it."""

    runtime: ClassVar[str] = "onnxruntime"  # OpenCV before 5 does not load the file

    def __init__(
        self,
        score_threshold: float = 0.5,
        nms_threshold: float = 0.4,
        max_size: int = 100000,
        top_k: int = 5000,
        keep_top_k: int = 750,
        host: str = "hub",
        model: str = RETINAFACE_REPOSITORY,
        revision: str = RETINAFACE_REVISION,
        file: str = RETINAFACE_FILE,
        sha256: str = RETINAFACE_SHA256,
    ) -> None:
        super().__init__(score_threshold, nms_threshold, host, model, revision, file, sha256)
        if max_size < 32 or top_k < 1 or keep_top_k < 1:
            raise ValueError("max_size must be at least 32, top_k and keep_top_k at least 1")
        self.max_size, self.top_k, self.keep_top_k = max_size, top_k, keep_top_k

    def detect(self, image: torch.Tensor) -> np.ndarray:
        cv2 = _cv2()
        array = _bgr(image)
        h, w = array.shape[:2]
        scale = min(1.0, self.max_size / max(h, w))
        if scale < 1.0:
            array = cv2.resize(array, (max(1, round(w * scale)), max(1, round(h * scale))))
        height, width = array.shape[:2]
        blob = (array.astype(np.float32) - (104.0, 117.0, 123.0)).transpose(2, 0, 1)[None]
        net = self.load()
        net.setInput(np.ascontiguousarray(blob))
        names = net.getUnconnectedOutLayersNames()
        out = dict(zip(names, net.forward(names), strict=True))
        loc, conf, landmarks = (out[k][0] for k in ("loc", "conf", "landmarks"))
        priors = _anchors(height, width)
        scores = conf[:, 1]
        mask = scores > self.score_threshold
        loc, landmarks, priors, scores = loc[mask], landmarks[mask], priors[mask], scores[mask]
        order = np.argsort(-scores, kind="stable")[: self.top_k]
        loc, landmarks, priors, scores = loc[order], landmarks[order], priors[order], scores[order]
        centres = priors[:, :2] + loc[:, :2] * 0.1 * priors[:, 2:]
        sizes = priors[:, 2:] * np.exp(loc[:, 2:] * 0.2)
        corners = np.concatenate([centres - sizes / 2, centres + sizes / 2], 1)
        points = priors[:, None, :2] + landmarks.reshape(-1, 5, 2) * 0.1 * priors[:, None, 2:]
        factor = np.array((w, h), np.float32)  # relative to the pixels of the input image
        corners = corners * np.tile(factor, 2)
        points = points * factor
        keep = _nms(corners, scores, self.nms_threshold, plus=1.0)[: self.keep_top_k]
        return _rows(corners[keep], points[keep], scores[keep])


CENTERFACE_REPOSITORY = "Star-Clouds/CenterFace"
CENTERFACE_REVISION = "b82ec0c4844e89fd5a0305986aed9bdf33c72585"
CENTERFACE_FILE = "models/onnx/centerface.onnx"
CENTERFACE_SHA256 = "77e394b51108381b4c4f7b4baf1c64ca9f4aba73e5e803b2636419578913b5fe"


@register_node("face.CenterFace@1")
class CenterFace(_OnnxDetector):
    """CenterFace on the image resized to the next multiple of 32 (or first downscaled so that
    its longer side is at most `max_size`)."""

    def __init__(
        self,
        score_threshold: float = 0.5,
        nms_threshold: float = 0.3,
        max_size: int = 100000,
        host: str = "github",
        model: str = CENTERFACE_REPOSITORY,
        revision: str = CENTERFACE_REVISION,
        file: str = CENTERFACE_FILE,
        sha256: str = CENTERFACE_SHA256,
    ) -> None:
        super().__init__(score_threshold, nms_threshold, host, model, revision, file, sha256)
        if max_size < 32:
            raise ValueError("max_size must be at least 32")
        self.max_size = max_size
        self._shape: tuple[int, ...] | None = None  # the input size of the network loaded

    def detect(self, image: torch.Tensor) -> np.ndarray:
        cv2 = _cv2()
        array = _bgr(image)
        h, w = array.shape[:2]
        scale = min(1.0, self.max_size / max(h, w))
        height, width = (math.ceil(d * scale / 32) * 32 for d in (h, w))
        blob = cv2.dnn.blobFromImage(array, 1.0, (width, height), (0, 0, 0), swapRB=True)
        # OpenCV 4 keeps the shapes of the first input: a new size needs a new network (#447)
        if (
            int(cv2.__version__.split(".")[0]) < 5
            and self._shape is not None
            and blob.shape != self._shape
        ):
            self._net = None
        self._shape = blob.shape
        net = self.load()
        net.setInput(blob)
        heatmap, size, offset, marks = net.forward(["537", "538", "539", "540"])
        heatmap = heatmap[0, 0]
        ys, xs = np.nonzero(heatmap > self.score_threshold)
        if len(ys) == 0:
            return np.zeros((0, 15), np.float32)
        scores = heatmap[ys, xs]
        sh, sw = np.exp(size[0, 0, ys, xs]) * 4, np.exp(size[0, 1, ys, xs]) * 4
        x1 = np.clip((xs + offset[0, 1, ys, xs] + 0.5) * 4 - sw / 2, 0, width)
        y1 = np.clip((ys + offset[0, 0, ys, xs] + 0.5) * 4 - sh / 2, 0, height)
        corners = np.stack(
            [x1, y1, np.minimum(x1 + sw, width), np.minimum(y1 + sh, height)], 1
        ).astype(np.float32)
        m = marks[0][:, ys, xs].T.reshape(-1, 5, 2)  # per point: y then x
        points = np.stack(
            [m[..., 1] * sw[:, None] + x1[:, None], m[..., 0] * sh[:, None] + y1[:, None]], -1
        )
        # suppression in the pixels of the network input, as the original code
        keep = _nms(corners, scores, self.nms_threshold, plus=1.0, at_threshold=True)
        factor = np.array((w / width, h / height), np.float32)
        return _rows(corners[keep] * np.tile(factor, 2), points[keep] * factor, scores[keep])


ULTRALIGHT_REPOSITORY = "Linzaer/Ultra-Light-Fast-Generic-Face-Detector-1MB"
ULTRALIGHT_REVISION = "dffdddda9794a50607cba8f318507a28c1c27cab"
ULTRALIGHT_FILE = "models/onnx/version-RFB-640.onnx"
ULTRALIGHT_SHA256 = "8f4c659275977e7a3bfbfa339a9c769ad793df50f9c0baa8c14b11baa1646430"


@register_node("face.UltraLight@1")
class UltraLight(_OnnxDetector):
    """Ultra-Light-Fast RFB-640 on the image resized to 640 x 480 (the ONNX input is fixed). It
    gives no landmarks: the landmark slots are zeros, so its output does not feed an aligner.

    The `candidates` best boxes enter the suppression, at most `top_k` leave it (0: no limit).
    The defaults are those of the repository's demo (`detect_imgs_onnx.py`); its WIDER FACE
    evaluation (`evaluation_on_widerface.py`) uses 800 candidates, `top_k` 400 and a score
    threshold of 0.1."""

    def __init__(
        self,
        score_threshold: float = 0.7,
        nms_threshold: float = 0.3,
        candidates: int = 200,
        top_k: int = 0,
        host: str = "github",
        model: str = ULTRALIGHT_REPOSITORY,
        revision: str = ULTRALIGHT_REVISION,
        file: str = ULTRALIGHT_FILE,
        sha256: str = ULTRALIGHT_SHA256,
    ) -> None:
        super().__init__(score_threshold, nms_threshold, host, model, revision, file, sha256)
        if candidates < 1 or top_k < 0:
            raise ValueError("candidates must be at least 1 and top_k at least 0")
        self.candidates, self.top_k = candidates, top_k

    def detect(self, image: torch.Tensor) -> np.ndarray:
        cv2 = _cv2()
        array = image.permute(1, 2, 0).cpu().numpy()  # RGB, as the original code feeds it
        h, w = array.shape[:2]
        resized = cv2.resize(np.ascontiguousarray(array), (640, 480)).astype(np.float32)
        blob = ((resized - 127.0) / 128.0).transpose(2, 0, 1)[None]
        net = self.load()
        net.setInput(np.ascontiguousarray(blob))
        scores, boxes = net.forward(["scores", "boxes"])
        scores, boxes = scores[0, :, 1], boxes[0]
        mask = scores > self.score_threshold
        scores, boxes = scores[mask], boxes[mask]
        # suppression on the boxes relative to the image, as the original code
        keep = _nms(boxes, scores, self.nms_threshold, candidates=self.candidates, eps=1e-5)
        keep = keep[: self.top_k or None]
        corners = boxes[keep] * np.array((w, h, w, h), np.float32)
        return _rows(corners, np.zeros((len(keep), 5, 2), np.float32), scores[keep])
