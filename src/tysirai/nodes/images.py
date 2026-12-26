"""Nodes for image classification with any architecture of timm (#625).

1. `cls.ImagePreprocess@1`: images `(B, 3, H, W)` uint8 to the input of an encoder, as the
   torchvision transforms of most model cards: `Resize(resize)` (the shorter side, on the PIL
   image), `CenterCrop(crop)`, `ToTensor`, `Normalize(mean, std)`.
2. `cls.TimmBackbone@1`: a timm model without its classifier; the features are its pooled
   output, the input of a head such as `cls.LinearHead@1`.
3. `cls.TimmClassifier@1`: a timm model with a classifier of `num_classes` outputs.

The timm models are built from an architecture name, without weights: a graph cannot fetch a
file through them. The weights are trained, or given by the `init` of a recipe.

Built on: timm, torchvision (PIL for the resize), torch.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.nodes.heads import LinearHead

__all__ = ["ImagePreprocess", "TimmBackbone", "TimmClassifier"]


@register_node("cls.ImagePreprocess@1")
class ImagePreprocess(Node):
    """Images `(B, 3, H, W)` uint8 to normalized pixels `(B, 3, crop, crop)`: the shorter side
    is resized to `resize`, then the center is cropped. Images of different sizes come as a list."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "S", "S")}
    sizes: ClassVar[dict[str, str]] = {"S": "crop"}
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def __init__(
        self,
        resize: int = 224,
        crop: int = 224,
        mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: tuple[float, float, float] = (0.5, 0.5, 0.5),
        interpolation: str = "bilinear",
    ) -> None:
        super().__init__()
        if interpolation not in ("bilinear", "bicubic"):
            raise ValueError(
                f"interpolation must be 'bilinear' or 'bicubic', not {interpolation!r}"
            )
        if resize < crop:
            raise ValueError(f"resize must be at least crop, not {resize} < {crop}")
        self.resize_to, self.crop_to = resize, crop
        self.mean, self.std = list(mean), list(std)
        self.interpolation = interpolation

    def forward(self, **inputs: Any) -> dict[str, Any]:
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as F

        images = inputs["images"]  # a tensor, or a list of images of different sizes
        out = []
        for image in images.cpu() if isinstance(images, torch.Tensor) else images:
            mode = InterpolationMode(self.interpolation)
            picture = F.resize(F.to_pil_image(image.detach().cpu()), self.resize_to, mode)
            picture = F.center_crop(picture, [self.crop_to, self.crop_to])
            x = F.pil_to_tensor(picture).float().div(255)
            out.append(F.normalize(x, self.mean, self.std))
        return {"pixels": torch.stack(out).to(images[0].device)}


def _timm(model: str, num_classes: int) -> torch.nn.Module:
    try:
        import timm
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("the timm models need timm: tysirai[vision]") from exc

    # a name of timm only: hf-hub:, local-dir: and the like fetch a config or weights
    if not timm.is_model(model) or ":" in model or "/" in model:
        raise ValueError(f"model must be a timm architecture name, not {model!r}")
    net: torch.nn.Module = timm.create_model(model, pretrained=False, num_classes=num_classes)
    return net


def _family(args: Mapping[str, Any]) -> dict[str, str]:
    """The backbone family that the name of the model tells; the taxonomies of the tasks have
    no term for most other timm models. Without a name: resnet."""
    name = str(args.get("model", "resnet"))
    if name.startswith("resnet"):
        return {"backbone": "resnet"}
    return {"backbone": "vit"} if name.startswith(("vit", "deit")) else {}


@register_node("cls.TimmBackbone@1")
class TimmBackbone(Node):
    """A timm model without its classifier (`resnet18`, `convnext_tiny`, `vit_small_patch16_224`
    and others), without weights; `features` is its pooled output."""

    inputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "F", semantic="features")}

    @classmethod
    def roles_for(cls, args: Mapping[str, Any]) -> dict[str, str]:
        return _family(args)

    def __init__(self, model: str) -> None:
        super().__init__()
        self.net = _timm(model, 0)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"features": self.net(inputs["pixels"])}


@register_node("cls.TimmClassifier@1", roles={"head": "linear"})
class TimmClassifier(Node):
    """A timm model with a classifier of `num_classes` outputs, without weights. Outputs as
    `cls.LinearHead@1`."""

    inputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "H", "W")}
    outputs: ClassVar[dict[str, Port]] = LinearHead.outputs
    sizes: ClassVar[dict[str, str]] = {"C": "num_classes"}

    @classmethod
    def roles_for(cls, args: Mapping[str, Any]) -> dict[str, str]:
        return _family(args)

    def __init__(self, model: str, num_classes: int) -> None:
        super().__init__()
        if num_classes < 1:  # 0 gives the features in timm
            raise ValueError(f"num_classes must be at least 1, not {num_classes}")
        self.net = _timm(model, num_classes)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        logits = self.net(inputs["pixels"])
        out: dict[str, Any] = {"logits": logits}
        if "probs" in self.wanted:
            out["probs"] = torch.softmax(logits, dim=-1)
        if "label" in self.wanted:
            out["label"] = logits.argmax(dim=-1)
        return out
