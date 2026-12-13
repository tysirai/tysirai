"""Video preprocessing nodes: clips of a dataset made ready for a video backbone.

    video.SampleOrPad@1        clips (B, T, 3, H, W) uint8, or a list of clips  ->  (B, N, 3, H, W)
    video.VideoMAEProcessor@1  (B, T, 3, H, W) uint8  ->  (B, T, 3, 224, 224) float32

The caller supplies the decoded clips (a dataset decoder is planned in #261). The processor
upsamples small clips (the 32 x 32 eye crops of the blink datasets) to 224 x 224, the input
size of VideoMAE.

Built on: numpy, torch, transformers (`VideoMAEImageProcessorPil`), pillow.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor

__all__ = ["SampleOrPad", "VideoMAEProcessor", "sample_or_pad"]

_CLIPS = Tensor("B", "T", "C", "H", "W", dtype="uint8", semantic="video")


def sample_or_pad(clip: torch.Tensor, num_frames: int) -> torch.Tensor:
    """`num_frames` frames of a clip `(T, 3, H, W)`: the frames at `linspace(0, T - 1, N)`
    rounded down when it is longer, the last frame repeated when it is shorter."""
    count = len(clip)
    if count == 0:
        raise ValueError("an empty clip has no frame to sample or repeat")
    if count >= num_frames:
        return clip[torch.from_numpy(np.linspace(0, count - 1, num_frames, dtype=int))]
    return torch.cat([clip, clip[-1:].expand(num_frames - count, *clip.shape[1:])])


@register_node("video.SampleOrPad@1")
class SampleOrPad(Node):
    """Every clip to `num_frames` frames (`sample_or_pad`). The clips of a list may differ in
    length, not in frame size; an empty clip is refused."""

    inputs: ClassVar[dict[str, Port]] = {"video": _CLIPS}
    outputs: ClassVar[dict[str, Port]] = {
        "video": Tensor("B", "N", "C", "H", "W", dtype="uint8", semantic="video")
    }
    sizes: ClassVar[dict[str, str]] = {"N": "num_frames"}
    ragged: ClassVar[frozenset[str]] = frozenset({"video"})

    def __init__(self, num_frames: int = 16) -> None:
        super().__init__()
        if num_frames < 1:
            raise ValueError("num_frames must be at least 1")
        self.num_frames = num_frames

    def forward(self, **inputs: Any) -> dict[str, Any]:
        video = inputs["video"]
        if isinstance(video, torch.Tensor) and len(video) == 0:  # no clip: no row
            return {"video": video.new_zeros((0, self.num_frames, *video.shape[2:]))}
        clips = list(video)
        if not clips:  # a list has no frame size to give an empty batch
            raise ValueError("video: an empty list of clips; give a (0, T, 3, H, W) tensor")
        for i, clip in enumerate(clips):
            if clip.dim() != 4 or len(clip) == 0:
                raise ValueError(f"video: clip {i} has shape {tuple(clip.shape)}, not (T, 3, H, W)")
        sizes = {tuple(c.shape[1:]) for c in clips}
        if len(sizes) > 1:  # shortcut: one frame size per batch; resize first when sizes mix
            raise ValueError(f"video: the clips of a batch have different frame sizes {sizes}")
        return {"video": torch.stack([sample_or_pad(c, self.num_frames) for c in clips])}


@register_node("video.VideoMAEProcessor@1")
class VideoMAEProcessor(Node):
    """`transformers.VideoMAEImageProcessorPil` on every frame: resize the shortest edge to `size`
    (bilinear), center crop `crop` x `crop`, rescale to [0, 1], normalize. The defaults are those
    of the VideoMAE Kinetics checkpoints (`MCG-NJU/videomae-base-finetuned-kinetics`).

    The PIL backend (`VideoMAEImageProcessorPil`, the processor of transformers 4 and of the
    published checkpoints) is used for every resize factor; it runs on the CPU and the result is
    moved to the device of the input. The torchvision backend differs by one uint8 level when
    the factor is not an integer."""

    inputs: ClassVar[dict[str, Port]] = {"video": _CLIPS}
    outputs: ClassVar[dict[str, Port]] = {
        "pixels": Tensor("B", "T", "C", "S", "S", dtype="float32", semantic="video")
    }
    sizes: ClassVar[dict[str, str]] = {"S": "crop"}
    rowwise: ClassVar[bool] = True

    def __init__(
        self,
        size: int = 224,
        crop: int = 224,
        mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: tuple[float, float, float] = (0.229, 0.224, 0.225),
    ) -> None:
        super().__init__()
        self.crop = crop
        try:
            from transformers import VideoMAEImageProcessorPil
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("this node needs transformers: pip install 'tysirai[video]'") from exc
        self.processor = VideoMAEImageProcessorPil(
            size={"shortest_edge": size},
            resample=2,  # bilinear, as in the preprocessor_config.json of the checkpoints
            crop_size={"height": crop, "width": crop},
            image_mean=list(mean),
            image_std=list(std),
        )

    def forward(self, **inputs: Any) -> dict[str, Any]:
        video = inputs["video"]
        if video.dim() != 5 or video.shape[2] != 3:
            raise ValueError(f"video: expected (B, T, 3, H, W), got {tuple(video.shape)}")
        if len(video) == 0:
            empty = (0, video.shape[1], 3, self.crop, self.crop)
            return {"pixels": video.new_zeros(empty, dtype=torch.float32)}
        frames = [clip.cpu().numpy() for clip in video]  # (T, 3, H, W)
        # stated, not inferred: a frame of 3 rows would pass for channels
        out = self.processor(frames, return_tensors="pt", input_data_format="channels_first")
        return {"pixels": out["pixel_values"].to(video.device)}
