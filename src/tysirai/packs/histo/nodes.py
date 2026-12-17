"""Nodes of the histopathology pack: the encoders of H&E patches (#362).

1. `histo.Preprocess@1`: images `(B, 3, H, W)` uint8 to the input of an encoder, as the
   torchvision transforms of the model cards: `Resize(size)` (bilinear, on the PIL image),
   `CenterCrop(size)`, `ToTensor`, `Normalize(mean, std)`.
2. `histo.DINOv2@1`: a DINOv2 vision transformer of transformers (`Dinov2Model`), built from
   its configuration; the features are the class token of the last layer and the mean of its
   patch tokens, concatenated, `(B, 2 D)`, the embedding of Kaiko Midnight (Karasikov et al.,
   arXiv:2504.05186).

Built on: transformers (DINOv2), torchvision and PIL (resize), torch.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor

__all__ = ["DINOv2", "Preprocess"]


@register_node("histo.Preprocess@1")
class Preprocess(Node):
    """Images `(B, 3, H, W)` uint8 to normalized pixels `(B, 3, size, size)`."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "S", "S")}

    def __init__(
        self,
        size: int = 224,
        mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: tuple[float, float, float] = (0.5, 0.5, 0.5),
    ) -> None:
        super().__init__()
        self.size, self.mean, self.std = size, list(mean), list(std)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as F

        images = inputs["images"]
        out = []
        for image in images.detach().cpu():
            picture = F.resize(F.to_pil_image(image), self.size, InterpolationMode.BILINEAR)
            picture = F.center_crop(picture, [self.size, self.size])
            x = F.pil_to_tensor(picture).float().div(255)
            out.append(F.normalize(x, self.mean, self.std))
        return {"pixels": torch.stack(out).to(images.device)}


@register_node("histo.DINOv2@1", roles={"backbone": "vit"})
class DINOv2(Node):
    """`Dinov2Model` of transformers; `features` is `[class token, mean of patch tokens]`."""

    inputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "F", semantic="features")}

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        try:
            from transformers import Dinov2Config, Dinov2Model
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("histo.DINOv2@1 needs transformers: pip install transformers") from exc

        self.net = Dinov2Model(Dinov2Config(**config))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        tokens = self.net(pixel_values=inputs["pixels"]).last_hidden_state
        return {"features": torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], dim=-1)}
