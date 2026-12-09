"""Face tracking across the frames of a video (face demo, step D4).

`face.ByteTrack@1` gives each face a track id that is kept from frame to frame. It is stateful:
each call is the next frames of one video, in order; `reset()` starts a new video.

Built on: supervision (ByteTrack, MIT), numpy, torch.
"""

from __future__ import annotations

import warnings
from typing import Any, ClassVar

import numpy as np
import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, register_tag
from tysirai.packs.face.nodes import DETECTIONS, IMAGE_INDEX

TRACK = register_tag("face.track")

__all__ = ["TRACK", "ByteTrack"]


def _supervision() -> Any:
    try:
        import supervision
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "face tracking needs supervision: pip install 'tysirai[tracking]'"
        ) from exc
    return supervision


@register_node("face.ByteTrack@1")
class ByteTrack(Node):
    """ByteTrack (Zhang et al., ECCV 2022) through `supervision`, on the faces of
    `face.EveryFace@1`: per face its track id, or -1 for a face that starts no track (a low
    score). `valid` (the detector output) gives the number of frames, so that frames without a
    face still age the tracks."""

    inputs: ClassVar[dict[str, Port]] = {
        "boxes": Tensor("B", 4, semantic="det.boxes"),
        "scores": Tensor("B", semantic="det.scores"),
        "image": Tensor("B", dtype="int64", semantic=IMAGE_INDEX),
        "valid": DETECTIONS["valid"],
    }
    outputs: ClassVar[dict[str, Port]] = {"track": Tensor("B", dtype="int64", semantic=TRACK)}

    def __init__(
        self,
        activation_threshold: float = 0.25,
        lost_frames: int = 30,
        matching_threshold: float = 0.8,
        frame_rate: int = 30,
    ) -> None:
        super().__init__()
        self.settings = {
            "track_activation_threshold": activation_threshold,
            "lost_track_buffer": lost_frames,
            "minimum_matching_threshold": matching_threshold,
            "frame_rate": frame_rate,
        }
        self.reset()

    def reset(self) -> None:
        """Forget every track: the next call is the first frame of a new video."""
        sv = _supervision()
        with warnings.catch_warnings():  # deprecated in supervision, pinned on purpose
            warnings.simplefilter("ignore", FutureWarning)
            self.tracker = sv.ByteTrack(**self.settings)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        sv = _supervision()
        boxes = inputs["boxes"].detach().cpu().double().numpy()
        scores = inputs["scores"].detach().cpu().double().numpy()
        image = inputs["image"].cpu().numpy()
        track = np.full(len(boxes), -1, dtype=np.int64)
        for frame in range(inputs["valid"].shape[0]):
            rows = np.flatnonzero(image == frame)
            xyxy = boxes[rows].reshape(-1, 4).copy()
            xyxy[:, 2:] += xyxy[:, :2]  # x, y, w, h to x1, y1, x2, y2
            found = sv.Detections(
                xyxy=xyxy, confidence=scores[rows], data={"row": rows.astype(np.int64)}
            )
            kept = self.tracker.update_with_detections(found)
            if len(kept):
                track[kept.data["row"]] = kept.tracker_id
        return {"track": torch.from_numpy(track)}
