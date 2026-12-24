"""Nodes of the chest X-ray pack: the TorchXRayVision classifiers (Cohen et al.).

1. `cxr.XRVPreprocess@1`: the preprocessing of TorchXRayVision. Each image (uint8) is scaled to
   [-1024, 1024] (`2 * x / 255 - 1`, times 1024), its channels are averaged to one, it is
   cropped to the centred square and resized to `size` with `skimage.transform.resize` (the
   resizer of TorchXRayVision, with its defaults: bilinear, with anti-aliasing).
2. `cxr.DenseNet121@1`: torchvision DenseNet-121 with a first convolution of `in_channels`; the
   network of TorchXRayVision has the same modules and names (its `DenseNet` is a copy).
   `cxr.ResNet50@1`: torchvision ResNet-50 with a first convolution of `in_channels`, the
   network that the `ResNet` of TorchXRayVision wraps (its `model` attribute).
4. `cxr.TenCrop@1`, `cxr.DenseNet121Crops@1` and `cxr.CropMean@1`: the ten-crop test of
   CheXNet (Rajpurkar et al.) as its reimplementations use it. `TenCrop` resizes the shorter
   side of each image to `size` with PIL (bilinear, as torchvision `Resize` on a PIL image),
   takes the four corners and the centre of `crop` pixels and the same of the image flipped
   horizontally (torchvision `ten_crop`), scales them to [0, 1] and normalizes them by `mean`
   and `std` (ImageNet): `(B, 10, 3, crop, crop)`. `DenseNet121Crops` is `DenseNet121` (same
   modules and weight names) run on every crop: `(B, M, K)` logits. `CropMean` gives their
   sigmoid, averaged over the crops of each image.
5. `cxr.CLIPPreprocess@1`, `cxr.CLIPVision@1` and `cxr.PromptPairs@1`: zero-shot scoring with a
   CLIP model whose image encoder is a timm network (BiomedCLIP). `CLIPPreprocess` is the
   preprocessing of open_clip: resize the shorter side to `size` with PIL (bicubic), centre
   crop, [0, 1], normalization by `mean` and `std`. `CLIPVision` is the image encoder of
   open_clip for a timm trunk without pooling change and a linear projection (`trunk`, then
   `head.proj` without bias); it gives normalized embeddings. `PromptPairs` holds, for each
   class, the normalized text embeddings of a positive and a negative prompt (computed once by
   the original model) and the logit scale; the probability of a class is the softmax over its
   pair, and its logit is the scaled difference of the two similarities.
6. `cxr.CheXzeroPreprocess@1` and `cxr.CLIPPairsEnsemble@1`: CheXzero (Tiu et al.), an
   ensemble of OpenAI CLIP models, zero-shot. `CheXzeroPreprocess` is its preprocessing: the
   image is resized with PIL (Lanczos) so that its longer side is `fit`, pasted at the centre
   of a black `fit` square in grayscale, normalized by `mean` and `std` (on the 0 to 255
   scale), and resized to `size` (bicubic, on the tensor, without anti-aliasing, as torchvision
   before 0.17). `CLIPPairsEnsemble` holds `members` CLIP models (transformers `CLIPModel`) and
   the token ids of a positive and a negative prompt per class; each member scores a class by
   the softmax over the pair of the `scale` times the cosine similarities of the image with the
   two prompts, and the probabilities of the members are averaged. The prompt embeddings are
   computed from the weights of the text encoders, and kept while the node is in eval mode.
3. `cxr.Findings@1`: the logits of the classes of a protocol, picked from the outputs of the
   network by index (`select`), and their probabilities: the sigmoid, or with `thresholds`, the
   calibration of TorchXRayVision (`op_norm`): a probability below its threshold `t` becomes
   `p / (2 t)`, one above it `1 - (1 - p) / (2 (1 - t))`, so the threshold maps to 0.5. The
   calibration keeps the order of the probabilities of each class, so the AUROC is unchanged.
7. `cxr.DINOv2@1`: a DINOv2 vision transformer of transformers (`Dinov2Model`) built from
   `config`, the weights in the model folder; `features` is the class token after the last
   layer norm (`pooler_output`), the image embedding that RAD-DINO (Perez-Garcia et al.)
   recommends for a classifier. Its preprocessing is `cxr.CLIPPreprocess@1` (PIL bicubic
   resize of the shorter side, centre crop, normalization), as the image processor of RAD-DINO.

Built on: torchvision (DenseNet-121, ResNet-50, ten crops), scikit-image and PIL (resize),
transformers (CLIP, DINOv2), numpy, torch.
"""

from __future__ import annotations

from typing import Any, ClassVar

import numpy as np
import torch
from torch import nn

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor

__all__ = [
    "CLIPPairsEnsemble",
    "CLIPPreprocess",
    "CLIPVision",
    "CheXzeroPreprocess",
    "CropMean",
    "DINOv2",
    "DenseNet121",
    "DenseNet121Crops",
    "Findings",
    "PromptPairs",
    "ResNet50",
    "TenCrop",
    "XRVPreprocess",
    "op_norm",
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
CHEXZERO_MEAN = 101.48761
CHEXZERO_STD = 83.43944
OPENAI_VIT_B32 = {
    "text_config": {
        "hidden_act": "quick_gelu", "vocab_size": 49408, "hidden_size": 512,
        "intermediate_size": 2048, "num_attention_heads": 8, "num_hidden_layers": 12,
        "max_position_embeddings": 77, "bos_token_id": 49406, "eos_token_id": 49407,
    },
    "vision_config": {
        "hidden_act": "quick_gelu", "hidden_size": 768, "intermediate_size": 3072,
        "num_attention_heads": 12, "num_hidden_layers": 12, "image_size": 224, "patch_size": 32,
    },
    "projection_dim": 512,
}  # fmt: skip
"""The configuration of OpenAI CLIP ViT-B/32 in transformers (QuickGELU)."""


@register_node("cxr.XRVPreprocess@1")
class XRVPreprocess(Node):
    """Images `(B, C, H, W)` uint8 to the input of TorchXRayVision, `(B, 1, size, size)`."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 1, "S", "S")}

    def __init__(self, size: int = 224) -> None:
        super().__init__()
        self.size = size

    def forward(self, **inputs: Any) -> dict[str, Any]:
        from skimage.transform import resize

        images = inputs["images"]
        out = []
        for image in images.detach().cpu().numpy():
            x = (2 * (image.astype(np.float32) / 255) - 1.0) * 1024
            x = x.mean(0)
            h, w = x.shape
            side = min(h, w)
            top, left = h // 2 - side // 2, w // 2 - side // 2
            x = x[top : top + side, left : left + side][None]
            x = resize(x, (1, self.size, self.size), mode="constant", preserve_range=True)
            out.append(torch.from_numpy(x.astype(np.float32)))
        return {"pixels": torch.stack(out).to(images.device)}


@register_node("cxr.DenseNet121@1", roles={"backbone": "densenet"})
class DenseNet121(Node):
    """torchvision DenseNet-121 with `in_channels` inputs and `num_classes` logits."""

    inputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", "C", "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", "K")}
    sizes: ClassVar[dict[str, str]] = {"K": "num_classes"}

    def __init__(self, in_channels: int = 1, num_classes: int = 18) -> None:
        super().__init__()
        from torchvision.models import densenet121

        self.net = densenet121(weights=None, num_classes=num_classes)
        self.net.features.conv0 = nn.Conv2d(
            in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"logits": self.net(inputs["pixels"])}


@register_node("cxr.ResNet50@1", roles={"backbone": "resnet"})
class ResNet50(Node):
    """torchvision ResNet-50 with `in_channels` inputs and `num_classes` logits."""

    inputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", "C", "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", "K")}
    sizes: ClassVar[dict[str, str]] = {"K": "num_classes"}

    def __init__(self, in_channels: int = 1, num_classes: int = 18) -> None:
        super().__init__()
        from torchvision.models import resnet50

        self.net = resnet50(weights=None, num_classes=num_classes)
        self.net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"logits": self.net(inputs["pixels"])}


def op_norm(probs: torch.Tensor, thresholds: torch.Tensor) -> torch.Tensor:
    """The calibration of TorchXRayVision: each threshold maps to 0.5, linearly on each side."""
    t = thresholds.to(probs.dtype)
    return torch.where(probs < t, probs / (2 * t), 1 - (1 - probs) / (2 * (1 - t)))


@register_node("cxr.Findings@1", roles={"head": "multilabel"})
class Findings(Node):
    """The logits of the classes `select` (indices of the network outputs, in protocol order)
    and their probabilities, calibrated by `thresholds` when given (one per selected class)."""

    inputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", "N")}
    outputs: ClassVar[dict[str, Port]] = {
        "logits": Tensor("B", "K", semantic="multilabel.logits"),
        "probs": Tensor("B", "K", semantic="multilabel.probs"),
    }

    def __init__(self, select: list[int], thresholds: list[float] | None = None) -> None:
        super().__init__()
        if not select or len(set(select)) != len(select) or min(select) < 0:
            raise ValueError("select: distinct output indices, one per class")
        if thresholds is not None and (
            len(thresholds) != len(select) or not all(0 < t < 1 for t in thresholds)
        ):
            raise ValueError("thresholds: one in (0, 1) per selected class")
        self.select = list(select)
        self.register_buffer("index", torch.tensor(select), persistent=False)
        self.thresholds = list(thresholds or [])  # not a buffer: MPS has no float64

    def forward(self, **inputs: Any) -> dict[str, Any]:
        logits = inputs["logits"].index_select(1, self.index)
        probs = torch.sigmoid(logits)
        if self.thresholds:  # in float64 on the CPU, as the check against the original
            t = torch.tensor(self.thresholds, dtype=torch.float64)
            probs = op_norm(probs.cpu().double(), t).to(probs.device, probs.dtype)
        return {"logits": logits, "probs": probs}


@register_node("cxr.TenCrop@1")
class TenCrop(Node):
    """Images `(B, 3, H, W)` uint8 to ten normalized crops of each, `(B, 10, 3, crop, crop)`
    (corners and centre, then the same of the flipped image)."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"crops": Tensor("B", 10, 3, "S", "S")}

    def __init__(
        self,
        size: int = 256,
        crop: int = 224,
        mean: tuple[float, float, float] = IMAGENET_MEAN,
        std: tuple[float, float, float] = IMAGENET_STD,
    ) -> None:
        super().__init__()
        if not 0 < crop <= size:
            raise ValueError("crop: at most size")
        self.size, self.crop, self.mean, self.std = size, crop, list(mean), list(std)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        from torchvision.transforms import functional as F

        images = inputs["images"]
        out = []
        for image in images.detach().cpu():
            picture = F.resize(F.to_pil_image(image), self.size)  # PIL bilinear, shorter side
            x = F.pil_to_tensor(picture).float().div(255)
            crops = [F.normalize(c, self.mean, self.std) for c in F.ten_crop(x, self.crop)]
            out.append(torch.stack(crops))
        return {"crops": torch.stack(out).to(images.device)}


@register_node("cxr.DenseNet121Crops@1", roles={"backbone": "densenet"})
class DenseNet121Crops(DenseNet121):
    """`DenseNet121` on `M` crops (or views) of each image: `(B, M, C, H, W)` to `(B, M, K)`."""

    inputs: ClassVar[dict[str, Port]] = {"crops": Tensor("B", "M", "C", "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", "M", "K")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        crops = inputs["crops"]
        logits = self.net(crops.flatten(0, 1))
        return {"logits": logits.unflatten(0, crops.shape[:2])}


@register_node("cxr.CropMean@1", roles={"head": "multilabel"})
class CropMean(Node):
    """The sigmoid of the logits of the crops of each image, `(B, M, K)`, averaged over the
    crops: `(B, K)` probabilities."""

    inputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", "M", "K")}
    outputs: ClassVar[dict[str, Port]] = {"probs": Tensor("B", "K", semantic="multilabel.probs")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"probs": torch.sigmoid(inputs["logits"]).mean(1)}


@register_node("cxr.CLIPPreprocess@1")
class CLIPPreprocess(Node):
    """Images `(B, 3, H, W)` uint8 to the input of a CLIP image encoder, `(B, 3, size, size)`."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "S", "S")}

    def __init__(
        self,
        size: int = 224,
        mean: tuple[float, float, float] = CLIP_MEAN,
        std: tuple[float, float, float] = CLIP_STD,
    ) -> None:
        super().__init__()
        self.size, self.mean, self.std = size, list(mean), list(std)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as F

        images = inputs["images"]
        out = []
        for image in images.detach().cpu():
            picture = F.resize(F.to_pil_image(image), self.size, InterpolationMode.BICUBIC)
            picture = F.center_crop(picture, [self.size, self.size])
            x = F.pil_to_tensor(picture).float().div(255)
            out.append(F.normalize(x, self.mean, self.std))
        return {"pixels": torch.stack(out).to(images.device)}


@register_node("cxr.CLIPVision@1", roles={"backbone": "vit"})
class CLIPVision(Node):
    """The image encoder of an open_clip model with a timm trunk: normalized `(B, D)`."""

    inputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "H", "W")}
    # tagged so that an encoder graph can publish the embedding as its `features` (brain pack)
    outputs: ClassVar[dict[str, Port]] = {"embeddings": Tensor("B", "D", semantic="features")}
    sizes: ClassVar[dict[str, str]] = {"D": "embed_dim"}

    def __init__(self, model: str = "vit_base_patch16_224", embed_dim: int = 512) -> None:
        super().__init__()
        import timm

        self.trunk: nn.Module = timm.create_model(model, pretrained=False, num_classes=0)
        features = int(self.trunk.num_features)  # type: ignore[arg-type]
        self.head = nn.ModuleDict({"proj": nn.Linear(features, embed_dim, bias=False)})

    def forward(self, **inputs: Any) -> dict[str, Any]:
        embeddings = self.head["proj"](self.trunk(inputs["pixels"]))
        return {"embeddings": torch.nn.functional.normalize(embeddings, dim=-1)}


@register_node("cxr.PromptPairs@1", roles={"head": "multilabel"})
class PromptPairs(Node):
    """Zero-shot scores of `K` classes from the normalized embeddings of their prompt pairs
    (positive, negative): the probability is the softmax over the pair."""

    inputs: ClassVar[dict[str, Port]] = {"embeddings": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {
        "logits": Tensor("B", "K", semantic="multilabel.logits"),
        "probs": Tensor("B", "K", semantic="multilabel.probs"),
    }
    text: torch.Tensor
    logit_scale: torch.Tensor

    def __init__(self, prompts: list[list[str]], embed_dim: int = 512) -> None:
        super().__init__()
        if not prompts or any(len(pair) != 2 for pair in prompts):
            raise ValueError("prompts: one pair (positive, negative) per class")
        self.prompts = [list(pair) for pair in prompts]  # recorded; the embeddings are weights
        self.register_buffer("text", torch.zeros(len(prompts), 2, embed_dim))
        self.register_buffer("logit_scale", torch.ones(()))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        similarity = torch.einsum("bd,kpd->bkp", inputs["embeddings"], self.text)
        scaled = self.logit_scale * similarity
        return {"logits": scaled[..., 0] - scaled[..., 1], "probs": scaled.softmax(-1)[..., 0]}


@register_node("cxr.CheXzeroPreprocess@1")
class CheXzeroPreprocess(Node):
    """Images `(B, 3, H, W)` uint8 to the input of CheXzero, `(B, 3, size, size)`."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "S", "S")}

    def __init__(
        self,
        fit: int = 320,
        size: int = 224,
        mean: float = CHEXZERO_MEAN,
        std: float = CHEXZERO_STD,
    ) -> None:
        super().__init__()
        if fit < 1 or size < 1 or std <= 0:
            raise ValueError("fit and size: positive; std: positive")
        self.fit, self.size, self.mean, self.std = fit, size, mean, std

    def forward(self, **inputs: Any) -> dict[str, Any]:
        from PIL import Image
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as F

        images = inputs["images"]
        out = []
        for image in images.detach().cpu():
            picture = Image.fromarray(image.permute(1, 2, 0).numpy())
            ratio = self.fit / max(picture.size)
            new = (max(1, int(picture.size[0] * ratio)), max(1, int(picture.size[1] * ratio)))
            picture = picture.resize(new, Image.Resampling.LANCZOS)
            square = Image.new("L", (self.fit, self.fit))
            square.paste(picture, ((self.fit - new[0]) // 2, (self.fit - new[1]) // 2))
            x = torch.from_numpy(np.asarray(square, dtype=np.float32).copy())
            x = (x.expand(3, -1, -1) - self.mean) / self.std
            x = F.resize(x, self.size, InterpolationMode.BICUBIC, antialias=False)
            out.append(x)
        return {"pixels": torch.stack(out).to(images.device)}


@register_node("cxr.CLIPPairsEnsemble@1", roles={"backbone": "vit", "head": "multilabel"})
class CLIPPairsEnsemble(Node):
    """Zero-shot scores of `K` classes by an ensemble of CLIP models: `tokens` holds the token
    ids of the positive then the negative prompt of each class (`2 K` lists, without padding);
    the probability of a class is the mean over the members of the softmax over its pair."""

    inputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {
        "probs": Tensor("B", "K", semantic="multilabel.probs"),
    }
    ids: torch.Tensor

    def __init__(
        self,
        tokens: list[list[int]],
        members: int = 10,
        scale: float = 1.0,
        config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        from transformers import CLIPConfig, CLIPModel

        clip_config = CLIPConfig(**(config or OPENAI_VIT_B32))
        context = int(clip_config.text_config.max_position_embeddings)  # type: ignore[union-attr]
        if not tokens or len(tokens) % 2 or any(not 0 < len(t) <= context for t in tokens):
            raise ValueError(f"tokens: a pair of prompts per class, each 1 to {context} ids")
        if members < 1:
            raise ValueError("members: at least 1")
        self.tokens, self.scale = [list(t) for t in tokens], scale
        ids = torch.zeros(len(tokens), context, dtype=torch.long)  # padded with 0, as CLIP
        for row, t in zip(ids, tokens, strict=True):
            row[: len(t)] = torch.tensor(t)
        self.register_buffer("ids", ids, persistent=False)
        self.members = nn.ModuleList(CLIPModel(clip_config) for _ in range(members))
        self._text: list[torch.Tensor] | None = None

    def _apply(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        self._text = None  # a move or a cast changes the text encoders
        return super()._apply(fn, *args, **kwargs)

    def train(self, mode: bool = True) -> CLIPPairsEnsemble:
        self._text = None
        return super().train(mode)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self._text = None
        super()._load_from_state_dict(*args, **kwargs)

    def _prompts(self) -> list[torch.Tensor]:
        """The normalized prompt embeddings of each member, `(K, 2, D)`."""
        # cache only plain inference: autograd graphs and autocast dtypes must not be reused
        cache = not (
            self.training
            or torch.is_grad_enabled()
            or torch.is_autocast_enabled(self.ids.device.type)
        )
        if cache and self._text is not None:
            return self._text
        found = []
        clips: list[Any] = list(self.members)  # transformers CLIPModel
        for member in clips:
            pooled = member.text_model(input_ids=self.ids).pooler_output
            text = nn.functional.normalize(member.text_projection(pooled), dim=-1)
            found.append(text.view(-1, 2, text.shape[-1]))
        if cache:
            self._text = found
        return found

    def forward(self, **inputs: Any) -> dict[str, Any]:
        pixels = inputs["pixels"]
        probs = []
        clips: list[Any] = list(self.members)  # transformers CLIPModel
        for member, text in zip(clips, self._prompts(), strict=True):
            pooled = member.vision_model(pixel_values=pixels).pooler_output
            image = nn.functional.normalize(member.visual_projection(pooled), dim=-1)
            similarity = torch.einsum("bd,kpd->bkp", image, text)
            probs.append((self.scale * similarity).softmax(-1)[..., 0])
        return {"probs": torch.stack(probs).mean(0)}


@register_node("cxr.DINOv2@1", roles={"backbone": "vit"})
class DINOv2(Node):
    """`Dinov2Model` of transformers; `features` is the class token after the last layer norm."""

    inputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "F", semantic="features")}

    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        try:
            from transformers import Dinov2Config, Dinov2Model
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("cxr.DINOv2@1 needs transformers: tysirai[vlm]") from exc

        self.net = Dinov2Model(Dinov2Config(**config))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"features": self.net(pixel_values=inputs["pixels"]).pooler_output}
