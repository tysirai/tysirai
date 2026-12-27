"""Image processing node of the DTR STR pipelines.

Source: DTR (DeepTextRecognition), `processors/base_processor.py`, Apache-2.0.

Built on: torch, torchvision (`to_pil_image`, `to_tensor`), Pillow.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor

RESIZE_METHODS = ("bilinear", "nearest", "bicubic", "lanczos", "bilinear_cv2")
"""Pillow resampling filters accepted by `resize_method`, as in DTR, and `bilinear_cv2`."""
CHANNEL_ORDERS = ("rgb", "bgr")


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


@register_node("str.ImageProcessor@1", roles={"processor": "resize"})
class ImageProcessor(Node):
    """Converts a batch of images to the input of an STR model, as DTR did for a tensor.

    For each image of the batch (`C, H, W`): convert to float32, divide by 255 if its maximum is
    above 1, convert to a Pillow image (`to_pil_image`), then to mode `L` (`channels_size=1`) or
    `RGB` (`channels_size=3`), resize to `image_size` (height, width) with the Pillow filter
    `resize_method`, convert back with `to_tensor`, reverse the channels if `channel_order` is
    `bgr` and, if `normalize` is `(mean, std)`, compute `(x - mean) / std`. The input is a batch
    tensor `(B, C, H, W)` or a list of images `(C, H, W)` of different sizes (`ragged`), so the
    evaluator can send a batch of mixed sizes in one call; each image is processed alone either
    way. With `keep_ratio`, the image is resized to the input height and the width `min(W,
    ceil(H * w0 / h0))` (at least 1), then padded on the right up to `W` by repeating its last
    column, as DTR's `keep_ratio`. `mean` and `std` are numbers, or lists of one number per
    channel (for example the CLIP statistics). `resize_method="bilinear_cv2"` resizes the 8-bit
    image as OpenCV's `INTER_LINEAR` does (half-pixel centres, no antialiasing; the pipelines of
    MMOCR), computed with torch and rounded to 8 bits; it can differ from OpenCV's fixed-point
    result by one grey level. The output is float32, on the device of the input; a model moved
    to half precision with `.to(dtype)` runs under `torch.autocast`, or with
    `str.ImageProcessor@2`.

    Differences from DTR: DTR given a 4D batch tensor processed only its first image; this
    node processes every image of the batch. DTR's `padding` argument was never applied and
    is not accepted. `channel_order` and `bilinear_cv2` are written here (DTR used OpenCV).

    Source: DTR `ImageProcessor`, Apache-2.0.
    """

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C_in", "H_in", "W_in")}
    outputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", "C", "H", "W", semantic="image")}
    sizes: ClassVar[dict[str, str]] = {"C": "channels_size"}
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def __init__(
        self,
        image_size: Sequence[int],
        channels_size: int,
        normalize: Sequence[float | Sequence[float]] | None = None,
        resize_method: str = "bilinear",
        channel_order: str = "rgb",
        keep_ratio: bool = False,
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
        if channel_order not in CHANNEL_ORDERS or (channel_order == "bgr" and channels_size != 3):
            raise ValueError(
                f"channel_order must be one of {CHANNEL_ORDERS} (bgr with 3 channels), got "
                f"{channel_order!r}"
            )
        if not isinstance(keep_ratio, bool):
            raise ValueError(f"keep_ratio must be true or false, got {keep_ratio!r}")
        self.keep_ratio = keep_ratio
        self.channel_order = channel_order
        self.image_size = (int(image_size[0]), int(image_size[1]))
        self.channels_size = channels_size
        self.normalize: tuple[Any, Any] | None = None
        if normalize is not None:
            self.normalize = (_as_statistic(normalize[0]), _as_statistic(normalize[1]))
        self.resize_method = resize_method

    def forward(self, **inputs: Any) -> dict[str, Any]:
        images = inputs["images"]
        if isinstance(images, list | tuple):
            if not images or any(not isinstance(i, torch.Tensor) or i.dim() != 3 for i in images):
                raise ValueError("expected a non-empty list of images (C, H, W)")
            device = images[0].device
        elif images.dim() != 4:
            raise ValueError(f"expected a batch of images (B, C, H, W), got {images.dim()}D")
        else:
            device = images.device
        pil, functional = _vision()
        cv2_like = self.resize_method == "bilinear_cv2"
        resample = None if cv2_like else getattr(pil.Resampling, self.resize_method.upper())
        height, width = self.image_size
        out = []
        for image in (i.detach().cpu() for i in images):
            if image.dtype != torch.float32:
                image = image.float()
            if image.max() > 1.0:
                image = image / 255.0
            picture = functional.to_pil_image(image)
            if self.channels_size == 1:
                picture = picture.convert("L")
            elif picture.mode != "RGB":
                picture = picture.convert("RGB")
            w = width
            if self.keep_ratio:
                w0, h0 = picture.size
                w = max(1, min(width, math.ceil(height * w0 / max(h0, 1))))
            if cv2_like:
                x = functional.pil_to_tensor(picture).float()[None]
                x = torch.nn.functional.interpolate(
                    x, size=(height, w), mode="bilinear", align_corners=False
                )
                x = x[0].round().clamp(0, 255) / 255.0
            else:
                x = functional.to_tensor(picture.resize((w, height), resample))
            if w < width:  # DTR pads by repeating the last column
                x = torch.cat([x, x[:, :, -1:].expand(-1, -1, width - w)], dim=2)
            if self.channel_order == "bgr":
                x = x.flip(0)
            if self.normalize is not None:
                mean, std = self.normalize
                x = x.sub_(mean).div_(std)
            out.append(x)
        return {"pixels": torch.stack(out).to(device)}


@register_node("str.ImageProcessor@2", roles={"processor": "resize"})
class ImageProcessorDtype(ImageProcessor):
    """`str.ImageProcessor@1` whose output follows the dtype of the model: after
    `model.to(torch.float16)` or `.to(torch.bfloat16)` the pixels are given in that dtype, so
    the next node reads the dtype of its weights. The images are processed in float32 as in
    version 1, then cast."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # moved by `.to(dtype)` with the weights; not saved, so the model files do not change
        self.register_buffer("dtype_of_model", torch.zeros(0), persistent=False)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        pixels = super().forward(**inputs)["pixels"]
        return {"pixels": pixels.to(self.dtype_of_model.dtype)}
