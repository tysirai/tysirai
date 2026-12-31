"""Video preprocessing nodes: clips of a dataset made ready for a video backbone.

    video.SampleOrPad@1             clips (B, T, 3, H, W) uint8, or a list  ->  (B, N, 3, H, W)
    video.VideoMAEProcessor@1       (B, T, 3, H, W) uint8  ->  (B, T, 3, 224, 224) float32
    video.VideoMAE@1                pixels  ->  tokens (B, T' * S, D), T' = T / tubelet_size
    video.TemporalTokens@1          tokens  ->  (B, T', D), the mean over the S patches
    video.VideoMAEClassifierHead@1  tokens  ->  logits: the head of VideoMAEForVideoClassification
    video.R3D18@1                   pixels  ->  logits: torchvision R3D-18

The caller supplies the decoded clips (`tysirai.data.video.decode_video`). The processor
upsamples small clips (the 32 x 32 eye crops of the blink datasets) to 224 x 224, the input
size of VideoMAE. The models are built from their architecture only; their weights come from
a checkpoint.

Built on: numpy, torch, torchvision, transformers (`VideoMAEImageProcessorPil`, `VideoMAEModel`),
pillow.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import torch
from torch import nn

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, register_tag
from tysirai.data.video import kept_frames

__all__ = [
    "R3D18",
    "SampleOrPad",
    "TemporalTokens",
    "VideoMAE",
    "VideoMAEClassifierHead",
    "VideoMAEProcessor",
    "sample_or_pad",
]

TOKENS = register_tag("video.tokens")
_PIXELS = Tensor("B", "T", 3, "H", "W", dtype="float32", semantic="video")  # C: classes
_LOGITS: dict[str, Port] = {
    "logits": Tensor("B", "C", semantic="cls.logits"),
    "probs": Tensor("B", "C", semantic="cls.probs", optional=True),
    "label": Tensor("B", dtype="int64", semantic="cls.label", optional=True),
}

_CLIPS = Tensor("B", "T", "C", "H", "W", dtype="uint8", semantic="video")


def sample_or_pad(clip: torch.Tensor, num_frames: int) -> torch.Tensor:
    """`num_frames` frames of a clip `(T, 3, H, W)`: the frames at `linspace(0, T - 1, N)`
    rounded down when it is longer, the last frame repeated when it is shorter."""
    count = len(clip)
    if count == 0:
        raise ValueError("an empty clip has no frame to sample or repeat")
    if count >= num_frames:
        return clip[torch.from_numpy(kept_frames(count, num_frames))]
    return torch.cat([clip, clip[-1:].expand(num_frames - count, *clip.shape[1:])])


@register_node("video.SampleOrPad@1")
class SampleOrPad(Node):
    """Every clip to `num_frames` frames (`sample_or_pad`). The clips of a list may differ in
    length; with `size` (height, width) every frame is resized to it (bilinear, antialiased),
    so they may differ in frame size too. An empty clip is refused."""

    inputs: ClassVar[dict[str, Port]] = {"video": _CLIPS}
    outputs: ClassVar[dict[str, Port]] = {
        "video": Tensor("B", "N", "C", "H", "W", dtype="uint8", semantic="video")
    }
    sizes: ClassVar[dict[str, str]] = {"N": "num_frames"}
    ragged: ClassVar[frozenset[str]] = frozenset({"video"})
    keeps_frames: ClassVar[dict[str, str]] = {"video": "num_frames"}

    def __init__(self, num_frames: int = 16, size: list[int] | None = None) -> None:
        super().__init__()
        if num_frames < 1:
            raise ValueError("num_frames must be at least 1")
        if size is not None and (len(size) != 2 or min(size) < 1):
            raise ValueError(f"size: expected [height, width], got {size}")
        self.num_frames, self.size = num_frames, size

    def forward(self, **inputs: Any) -> dict[str, Any]:
        video = inputs["video"]
        if isinstance(video, torch.Tensor) and len(video) == 0:  # no clip: no row
            shape = (*video.shape[2:3], *(self.size or video.shape[3:]))
            return {"video": video.new_zeros((0, self.num_frames, *shape))}
        clips = list(video)
        if not clips:  # a list has no frame size to give an empty batch
            raise ValueError("video: an empty list of clips; give a (0, T, 3, H, W) tensor")
        for i, clip in enumerate(clips):
            if clip.dim() != 4 or len(clip) == 0:
                raise ValueError(f"video: clip {i} has shape {tuple(clip.shape)}, not (T, 3, H, W)")
        # frames are picked before they are resized: the same output, N resizes per clip
        clips = [sample_or_pad(c, self.num_frames) for c in clips]
        if self.size is not None:
            from torchvision.transforms.v2.functional import resize

            clips = [resize(c, list(self.size), antialias=True) for c in clips]
        sizes = {tuple(c.shape[1:]) for c in clips}
        if len(sizes) > 1:  # the output is one tensor: the frames must have one size
            raise ValueError(
                f"video: the clips of a batch have different frame sizes {sizes}; set size"
            )
        return {"video": torch.stack(clips)}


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


def _classes(node: Node, logits: torch.Tensor) -> dict[str, Any]:
    """The outputs of a classifier, as `cls.LinearHead@1` gives them."""
    out: dict[str, Any] = {"logits": logits}
    if "probs" in node.wanted:
        out["probs"] = torch.softmax(logits, dim=-1)
    if "label" in node.wanted:
        out["label"] = logits.argmax(dim=-1)
    return out


@register_node("video.VideoMAE@1", roles={"backbone": "videomae"}, method="videomae")
class VideoMAE(Node):
    """`transformers.VideoMAEModel`: the tokens of the last layer, `(B, T' * S, D)`.

    `config` holds the fields of the `config.json` of a checkpoint (the defaults are those of
    VideoMAE-Base); `num_frames` overrides its clip length, and the fixed sin-cos position
    table is made for it. With `use_mean_pooling` (the Kinetics checkpoints) the model has no
    final LayerNorm, so the tokens are not normalized."""

    inputs: ClassVar[dict[str, Port]] = {"pixels": _PIXELS}
    outputs: ClassVar[dict[str, Port]] = {"tokens": Tensor("B", "N", "D", semantic=TOKENS)}

    def __init__(self, num_frames: int = 16, config: Mapping[str, Any] | None = None) -> None:
        super().__init__()
        from transformers import VideoMAEConfig, VideoMAEModel

        settings = VideoMAEConfig.from_dict({**dict(config or {}), "num_frames": num_frames})
        self.net = VideoMAEModel(settings)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        pixels = inputs["pixels"]
        if len(pixels) == 0:  # the attention of transformers cannot reshape zero rows
            # the patch embedding alone gives the token shape, whatever form patch_size has
            return {"tokens": self.net.embeddings.patch_embeddings(pixels)}
        return {"tokens": self.net(pixel_values=pixels).last_hidden_state}


@register_node("video.TemporalTokens@1", roles={"pooling": "mean"})
class TemporalTokens(Node):
    """One token per tubelet: the tokens `(B, T' * S, D)` as `(B, T', S, D)`, averaged over the
    `S` patches, with `T' = num_frames / tubelet_size`. A token count that `T'` does not divide
    is refused."""

    inputs: ClassVar[dict[str, Port]] = {"tokens": Tensor("B", "N", "D", semantic=TOKENS)}
    outputs: ClassVar[dict[str, Port]] = {"tokens": Tensor("B", "T", "D", semantic=TOKENS)}

    def __init__(self, num_frames: int = 16, tubelet_size: int = 2) -> None:
        super().__init__()
        if num_frames < tubelet_size or num_frames % tubelet_size:
            raise ValueError(f"num_frames {num_frames} is not a multiple of {tubelet_size}")
        self.steps = num_frames // tubelet_size

    def forward(self, **inputs: Any) -> dict[str, Any]:
        tokens = inputs["tokens"]
        batch, count, dim = tokens.shape
        if count % self.steps:
            raise ValueError(f"tokens: {count} tokens are not {self.steps} steps of equal size")
        return {"tokens": tokens.view(batch, self.steps, count // self.steps, dim).mean(dim=2)}


@register_node("video.VideoMAEClassifierHead@1", roles={"head": "linear"})
class VideoMAEClassifierHead(Node):
    """The head of `VideoMAEForVideoClassification` with mean pooling: the mean of all tokens,
    `fc_norm` (a LayerNorm, loaded from the checkpoint) and a linear layer."""

    inputs: ClassVar[dict[str, Port]] = {"tokens": Tensor("B", "N", "D", semantic=TOKENS)}
    outputs: ClassVar[dict[str, Port]] = _LOGITS
    sizes: ClassVar[dict[str, str]] = {"D": "dim", "C": "num_classes"}

    def __init__(self, dim: int = 768, num_classes: int = 2, eps: float = 1e-5) -> None:
        super().__init__()
        self.fc_norm = nn.LayerNorm(dim, eps=eps)
        self.classifier = nn.Linear(dim, num_classes)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return _classes(self, self.classifier(self.fc_norm(inputs["tokens"].mean(dim=1))))


@register_node("video.R3D18@1", roles={"backbone": "r3d", "head": "linear"}, method="r3d")
class R3D18(Node):
    """torchvision R3D-18 with a new `fc` of `num_classes` outputs. The clips `(B, T, C, H, W)`
    are given to it as `(B, C, T, H, W)`."""

    inputs: ClassVar[dict[str, Port]] = {"pixels": _PIXELS}
    outputs: ClassVar[dict[str, Port]] = _LOGITS
    sizes: ClassVar[dict[str, str]] = {"C": "num_classes"}

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        from torchvision.models.video import r3d_18

        self.net = r3d_18(weights=None)
        self.net.fc = nn.Linear(self.net.fc.in_features, num_classes)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return _classes(self, self.net(inputs["pixels"].permute(0, 2, 1, 3, 4)))
