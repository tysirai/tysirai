"""Nodes for image classification with any architecture of timm (#625).

1. `cls.ImagePreprocess@1`: images `(B, 3, H, W)` uint8 to the input of an encoder, as the
   torchvision transforms of most model cards: `Resize(resize)` (the shorter side, on the PIL
   image), `CenterCrop(crop)`, `ToTensor`, `Normalize(mean, std)`.
2. `cls.TimmBackbone@1`: a timm model without its classifier; the features are its pooled
   output, the input of a head such as `cls.LinearHead@1`.
3. `cls.TimmClassifier@1`: a timm model with a classifier of `num_classes` outputs.
4. `cls.HubTimmClassifier@1`: the same with the weights of one file of a Hub repository at a
   commit, checked against its SHA-256; the model folder holds no copy of them.

The timm models of 2 and 3 are built from an architecture name, without weights: a graph cannot
fetch a file through them. The weights are trained, or given by the `init` of a recipe.

Built on: timm, torchvision (PIL for the resize), huggingface_hub (through `HubEncoder`), torch.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.nodes.heads import LinearHead
from tysirai.nodes.hub import HubEncoder

__all__ = ["HubTimmClassifier", "ImagePreprocess", "TimmBackbone", "TimmClassifier"]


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


def _timm(model: str, num_classes: int, **kwargs: Any) -> torch.nn.Module:
    try:
        import timm
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("the timm models need timm: tysirai[vision]") from exc

    # a name of timm only: hf-hub:, local-dir: and the like fetch a config or weights
    if not timm.is_model(model) or ":" in model or "/" in model:
        raise ValueError(f"model must be a timm architecture name, not {model!r}")
    net: torch.nn.Module = timm.create_model(
        model, pretrained=False, num_classes=num_classes, **kwargs
    )
    return net


def _outputs(logits: torch.Tensor, wanted: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"logits": logits}
    if "probs" in wanted:
        out["probs"] = torch.softmax(logits, dim=-1)
    if "label" in wanted:
        out["label"] = logits.argmax(dim=-1)
    return out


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
    `cls.LinearHead@1`. `stem: cifar` gives a ResNet or DenseNet the first layers made for
    32 x 32 images, as `cls.HubTimmClassifier@1`."""

    inputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "H", "W")}
    outputs: ClassVar[dict[str, Port]] = LinearHead.outputs
    sizes: ClassVar[dict[str, str]] = {"C": "num_classes"}

    @classmethod
    def roles_for(cls, args: Mapping[str, Any]) -> dict[str, str]:
        return _family(args)

    def __init__(self, model: str, num_classes: int, stem: str = "default") -> None:
        super().__init__()
        if num_classes < 1:  # 0 gives the features in timm
            raise ValueError(f"num_classes must be at least 1, not {num_classes}")
        if stem not in ("default", "cifar"):
            raise ValueError(f"stem must be 'default' or 'cifar', not {stem!r}")
        self.net = _timm(model, num_classes)
        if stem == "cifar":
            _cifar_stem(self.net)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return _outputs(self.net(inputs["pixels"]), self.wanted)


def _cifar_stem(net: torch.nn.Module) -> None:
    """The first layers of a ResNet or DenseNet for 32 x 32 images: a 3 x 3 convolution with
    stride 1, no max pooling, and for a DenseNet no first norm."""
    from torch import nn

    layers: Any = getattr(net, "features", net)
    first, pool = ("conv0", "pool0") if hasattr(layers, "conv0") else ("conv1", "maxpool")
    if not (isinstance(getattr(layers, first, None), nn.Conv2d) and hasattr(layers, pool)):
        raise ValueError("stem 'cifar' is for a ResNet or a DenseNet of timm")
    setattr(layers, first, nn.Conv2d(3, getattr(layers, first).out_channels, 3, 1, 1, bias=False))
    setattr(layers, pool, nn.Identity())
    if first == "conv0":
        layers.norm0 = nn.Identity()


@register_node("cls.HubTimmClassifier@1", roles={"head": "linear"})
class HubTimmClassifier(HubEncoder):
    """`cls.TimmClassifier@1` (architecture `arch`, `num_classes` outputs) with the weights of
    `file` in the Hub repository `model` at `revision` (a full commit SHA) instead of the graph;
    `sha256` is the SHA-256 of the file. Every key of the file must match the network.

    `stem` is `cifar` for the first layers of a ResNet or DenseNet made for 32 x 32 images, or
    `default` for those of timm; `growth_rate` is the one of a DenseNet when it is not the one
    of timm. The outputs are float32 whatever the `dtype` of the autocast."""

    outputs: ClassVar[dict[str, Port]] = LinearHead.outputs
    sizes: ClassVar[dict[str, str]] = {"C": "num_classes"}

    @classmethod
    def roles_for(cls, args: Mapping[str, Any]) -> dict[str, str]:
        return _family({"model": args.get("arch", "resnet")})

    def __init__(
        self,
        model: str,
        revision: str,
        file: str,
        sha256: str,
        arch: str,
        num_classes: int,
        stem: str = "default",
        growth_rate: int | None = None,
        dtype: str = "float32",
    ) -> None:
        super().__init__(model, revision, file, sha256, dtype)
        if num_classes < 1:
            raise ValueError(f"num_classes must be at least 1, not {num_classes}")
        if stem not in ("default", "cifar"):
            raise ValueError(f"stem must be 'default' or 'cifar', not {stem!r}")
        self.arch, self.num_classes, self.stem = arch, num_classes, stem
        self.kwargs = {} if growth_rate is None else {"growth_rate": growth_rate}
        with torch.device("meta"):  # checks the arguments now, without memory for the weights
            self._network()

    def _network(self) -> torch.nn.Module:
        net = _timm(self.arch, self.num_classes, **self.kwargs)
        if self.stem == "cifar":
            _cifar_stem(net)
        return net

    def build(self, weights: Any) -> torch.nn.Module:
        net = self._network()
        net.load_state_dict(weights, strict=True)
        return net

    def forward(self, **inputs: Any) -> dict[str, Any]:
        net = self.load()
        with self.autocast():
            logits = net(inputs["pixels"].to(self.anchor.device))
        return _outputs(logits.float(), self.wanted)
