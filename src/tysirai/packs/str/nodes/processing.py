"""Image processing node of the DTR STR pipelines.

Source: DTR (DeepTextRecognition), `processors/base_processor.py`, Apache-2.0.

Built on: torch, torchvision (`to_pil_image`, `to_tensor`), Pillow.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor

RESIZE_METHODS = ("bilinear", "nearest", "bicubic", "lanczos")
"""Pillow resampling filters accepted by `resize_method`, as in DTR."""


def _vision() -> tuple[Any, Any]:
    """Pillow's `Image` and `torchvision.transforms.functional`, imported on first use."""
    try:
        from PIL import Image
        from torchvision.transforms import functional
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "str.ImageProcessor needs Pillow and torchvision: pip install 'tysirai[vision]'"
        ) from exc
    return Image, functional


def _statistic(value: Any, channels: int) -> bool:
    """A number, or a list of one number per channel."""
    if isinstance(value, int | float) and not isinstance(value, bool):
        return True
    return (
        isinstance(value, list | tuple)
        and len(value) == channels
        and all(isinstance(v, int | float) and not isinstance(v, bool) for v in value)
    )


def _as_statistic(value: Any) -> float | torch.Tensor:
    if isinstance(value, int | float):
        return float(value)
    return torch.tensor([float(v) for v in value]).view(-1, 1, 1)


@register_node("str.ImageProcessor@1")
class ImageProcessor(Node):
    """Converts a batch of images to the input of an STR model, as DTR did for a tensor.

    For each image of the batch (`C, H, W`): convert to float32, divide by 255 if its
    maximum is above 1, convert to a Pillow image (`to_pil_image`), then to mode `L`
    (`channels_size=1`) or `RGB` (`channels_size=3`), resize to `image_size` (height, width)
    with the Pillow filter `resize_method`, convert back with `to_tensor` and, if `normalize`
    is `(mean, std)`, compute `(x - mean) / std`. `mean` and `std` are numbers, or lists of
    one number per channel (for example the CLIP statistics). The output is on the device of
    the input.

    Differences from DTR: DTR given a 4D batch tensor processed only its first image; this
    node processes every image of the batch. DTR's `padding` argument was never applied and
    is not accepted. The options `keep_ratio`, `channel_order` and
    `resize_method="bilinear_cv2"` are not ported (no STR model of this pack uses them).

    Source: DTR `ImageProcessor`, Apache-2.0.
    """

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C_in", "H_in", "W_in")}
    outputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", "C", "H", "W", semantic="image")}
    sizes: ClassVar[dict[str, str]] = {"C": "channels_size"}

    def __init__(
        self,
        image_size: Sequence[int],
        channels_size: int,
        normalize: Sequence[float | Sequence[float]] | None = None,
        resize_method: str = "bilinear",
    ) -> None:
        super().__init__()
        if len(image_size) != 2:
            raise ValueError(f"image_size must be (height, width), got {image_size!r}")
        if channels_size not in (1, 3):
            raise ValueError(f"channels_size must be 1 or 3, got {channels_size!r}")
        if normalize is not None and (
            len(normalize) != 2 or not all(_statistic(v, channels_size) for v in normalize)
        ):
            raise ValueError(
                "normalize must be (mean, std), each a number or one number per channel, or "
                f"None; got {normalize!r}"
            )
        if resize_method not in RESIZE_METHODS:
            raise ValueError(
                f"resize_method must be one of {RESIZE_METHODS}, got {resize_method!r}"
            )
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.channels_size = channels_size
        self.normalize: tuple[Any, Any] | None = None
        if normalize is not None:
            self.normalize = (_as_statistic(normalize[0]), _as_statistic(normalize[1]))
        self.resize_method = resize_method

    def forward(self, **inputs: Any) -> dict[str, Any]:
        images: torch.Tensor = inputs["images"]
        if images.dim() != 4:
            raise ValueError(f"expected a batch of images (B, C, H, W), got {images.dim()}D")
        pil, functional = _vision()
        resample = getattr(pil.Resampling, self.resize_method.upper())
        height, width = self.image_size
        out = []
        for image in images.detach().cpu():
            if image.dtype != torch.float32:
                image = image.float()
            if image.max() > 1.0:
                image = image / 255.0
            picture = functional.to_pil_image(image)
            if self.channels_size == 1:
                picture = picture.convert("L")
            elif picture.mode != "RGB":
                picture = picture.convert("RGB")
            picture = picture.resize((width, height), resample)
            x = functional.to_tensor(picture)
            if self.normalize is not None:
                mean, std = self.normalize
                x = x.sub_(mean).div_(std)
            out.append(x)
        return {"pixels": torch.stack(out).to(images.device)}
