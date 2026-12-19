"""Nodes of the histopathology pack: the encoders of H&E patches (#362).

1. `histo.Preprocess@1`: images `(B, 3, H, W)` uint8 to the input of an encoder, as the
   torchvision transforms of the model cards: `Resize(size)` (bilinear, or bicubic for the CLIP
   models, on the PIL image), `CenterCrop(size)`, `ToTensor`, `Normalize(mean, std)`.
2. `histo.DINOv2@1`: a DINOv2 vision transformer of transformers (`Dinov2Model`), built from
   its configuration; the features are the class token of the last layer and the mean of its
   patch tokens, concatenated, `(B, 2 D)`, the embedding of Kaiko Midnight (Karasikov et al.,
   arXiv:2504.05186).
3. `histo.TimmViT@1`: a timm vision transformer built from its architecture name and model
   arguments (the timm Hub encoders: H-optimus-0, Virchow, Prov-GigaPath); the features are the
   class token, or the class token and the mean of the patch tokens. The layer arguments name
   one of a fixed set of layers, so a graph cannot import other code through them.
4. `histo.ResNetClassifier@1`: a torchvision ResNet whose global average pooling feeds a linear
   classifier, the `CNNModel` of TIAToolbox (Pocock et al., 2022); `order` lists the outputs of
   the classifier in the order of the classes of the graph, for a model trained with another
   order.
5. `histo.CLIPVision@1`: the image encoder of a CLIP model of transformers
   (`CLIPVisionModelWithProjection`), built from its configuration; normalized embeddings.
6. `histo.ZeroShot@1`: zero-shot classification of normalized image embeddings against one
   normalized text embedding per class, stored as weights; the prompts are recorded.

Built on: transformers (DINOv2, CLIPVision), timm (TimmViT), torchvision (ResNetClassifier; PIL
for the resize), torch.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor

__all__ = ["CLIPVision", "DINOv2", "Preprocess", "ResNetClassifier", "TimmViT", "ZeroShot"]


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
        interpolation: str = "bilinear",
    ) -> None:
        super().__init__()
        if interpolation not in ("bilinear", "bicubic"):
            raise ValueError(
                f"interpolation must be 'bilinear' or 'bicubic', not {interpolation!r}"
            )
        self.size, self.mean, self.std = size, list(mean), list(std)
        self.interpolation = interpolation

    def forward(self, **inputs: Any) -> dict[str, Any]:
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as F

        images = inputs["images"]
        out = []
        for image in images.detach().cpu():
            mode = InterpolationMode(self.interpolation)
            picture = F.resize(F.to_pil_image(image), self.size, mode)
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
            raise ImportError("histo.DINOv2@1 needs transformers: tysirai[vlm]") from exc

        self.net = Dinov2Model(Dinov2Config(**config))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        tokens = self.net(pixel_values=inputs["pixels"]).last_hidden_state
        return {"features": torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], dim=-1)}


def _layers() -> dict[str, Any]:
    from timm.layers import SwiGLUPacked

    return {"SwiGLUPacked": SwiGLUPacked, "SiLU": torch.nn.SiLU, "GELU": torch.nn.GELU}


@register_node("histo.TimmViT@1", roles={"backbone": "vit"})
class TimmViT(Node):
    """A timm vision transformer built from `model` and `args` (the `model_args` of a timm Hub
    config). `pool` is `token` (the class token) or `token+mean` (the class token, then the
    mean of the patch tokens; register tokens are left out of the mean). The layer arguments
    `mlp_layer` and `act_layer` name one of a fixed set of layers, never a module path. `args`
    takes only the arguments of a timm `VisionTransformer` and `model` only an architecture name,
    so the node never loads a file or fetches from the Hub: the weights come from the graph."""

    inputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "F", semantic="features")}

    def __init__(self, model: str, args: dict[str, Any] | None = None, pool: str = "token") -> None:
        super().__init__()
        if pool not in ("token", "token+mean"):
            raise ValueError(f"pool must be 'token' or 'token+mean', not {pool!r}")
        try:
            import timm
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("histo.TimmViT@1 needs timm: tysirai[vision]") from exc

        from inspect import signature

        from timm.models.vision_transformer import VisionTransformer

        if ":" in model:  # hf-hub:, local-dir: and the like fetch a config or weights
            raise ValueError(f"model must be a timm architecture name, not {model!r}")
        kwargs = dict(args or {})
        known = set(signature(VisionTransformer.__init__).parameters) - {"self"}
        if unknown := sorted(set(kwargs) - known):  # checkpoint_path and the like load files
            raise ValueError(f"args takes the arguments of a timm VisionTransformer, not {unknown}")
        layers = _layers()
        for key in ("mlp_layer", "act_layer"):
            if key in kwargs:
                if kwargs[key] not in layers:
                    raise ValueError(f"{key} must be one of {sorted(layers)}, not {kwargs[key]!r}")
                kwargs[key] = layers[kwargs[key]]
        self.pool = pool
        self.net: torch.nn.Module = timm.create_model(
            model, pretrained=False, num_classes=0, **kwargs
        )

    def forward(self, **inputs: Any) -> dict[str, Any]:
        tokens = self.net.forward_features(inputs["pixels"])  # type: ignore[operator]
        start = int(getattr(self.net, "num_prefix_tokens", 1))
        if self.pool == "token":
            return {"features": tokens[:, 0]}
        return {"features": torch.cat([tokens[:, 0], tokens[:, start:].mean(1)], dim=-1)}


RESNETS = ("resnet18", "resnet34", "resnet50", "resnet101", "resnet152")


@register_node("histo.ResNetClassifier@1", roles={"backbone": "resnet", "head": "linear"})
class ResNetClassifier(Node):
    """A torchvision ResNet (`arch`, one of `RESNETS`) with `num_classes` outputs; the logits
    are the outputs of its classifier taken in `order` (all of them, each once), or as they
    are when `order` is not given."""

    inputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {
        "logits": Tensor("B", "C", semantic="cls.logits"),
        "probs": Tensor("B", "C", semantic="cls.probs", optional=True),
        "label": Tensor("B", dtype="int64", semantic="cls.label", optional=True),
    }
    sizes: ClassVar[dict[str, str]] = {"C": "num_classes"}

    def __init__(self, arch: str, num_classes: int, order: list[int] | None = None) -> None:
        super().__init__()
        if arch not in RESNETS:
            raise ValueError(f"arch must be one of {list(RESNETS)}, not {arch!r}")
        if order is not None and sorted(order) != list(range(num_classes)):
            raise ValueError(f"order must list 0 to {num_classes - 1} once each, not {order}")
        import torchvision.models

        self.net = getattr(torchvision.models, arch)(weights=None, num_classes=num_classes)
        self.order = order

    def forward(self, **inputs: Any) -> dict[str, Any]:
        logits = self.net(inputs["pixels"])
        if self.order is not None:
            logits = logits[:, self.order]
        out: dict[str, Any] = {"logits": logits}
        if "probs" in self.wanted:
            out["probs"] = torch.softmax(logits, dim=-1)
        if "label" in self.wanted:
            out["label"] = logits.argmax(dim=-1)
        return out


@register_node("histo.CLIPVision@1", roles={"backbone": "vit"})
class CLIPVision(Node):
    """`CLIPVisionModelWithProjection` of transformers, built from the `vision_config` of a CLIP
    configuration and its `projection_dim`; `embeddings` are the normalized image embeddings."""

    inputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"embeddings": Tensor("B", "D")}
    sizes: ClassVar[dict[str, str]] = {"D": "projection_dim"}

    def __init__(self, config: dict[str, Any], projection_dim: int = 512) -> None:
        super().__init__()
        try:
            from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("histo.CLIPVision@1 needs transformers: tysirai[vlm]") from exc

        vision = CLIPVisionConfig(**{**config, "projection_dim": projection_dim})
        self.net = CLIPVisionModelWithProjection(vision)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        embeds = self.net(pixel_values=inputs["pixels"]).image_embeds
        return {"embeddings": torch.nn.functional.normalize(embeds, dim=-1)}


@register_node("histo.ZeroShot@1", roles={"head": "zero_shot"})
class ZeroShot(Node):
    """Logits `logit_scale * embeddings @ text.T` over `len(classes)` classes. `text` holds one
    normalized text embedding per class (the mean of the embeddings of its prompts, made when
    the model is staged); `classes` and `templates` record the prompts."""

    inputs: ClassVar[dict[str, Port]] = {"embeddings": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {
        "logits": Tensor("B", "C", semantic="cls.logits"),
        "probs": Tensor("B", "C", semantic="cls.probs", optional=True),
        "label": Tensor("B", dtype="int64", semantic="cls.label", optional=True),
    }
    text: torch.Tensor
    logit_scale: torch.Tensor

    def __init__(self, classes: list[str], templates: list[str], embed_dim: int = 512) -> None:
        super().__init__()
        if not classes or not templates or any("{c}" not in t for t in templates):
            raise ValueError("classes and templates must not be empty; each template has {c}")
        self.classes, self.templates = list(classes), list(templates)
        self.register_buffer("text", torch.zeros(len(classes), embed_dim))
        self.register_buffer("logit_scale", torch.ones(()))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        logits = self.logit_scale * inputs["embeddings"] @ self.text.T
        out: dict[str, Any] = {"logits": logits}
        if "probs" in self.wanted:
            out["probs"] = torch.softmax(logits, dim=-1)
        if "label" in self.wanted:
            out["label"] = logits.argmax(dim=-1)
        return out
