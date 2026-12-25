"""Nodes of the histopathology pack: the encoders of H&E patches (#362).

1. `histo.Preprocess@1`: images `(B, 3, H, W)` uint8 to the input of an encoder, as the
   torchvision transforms of the model cards: `Resize(size)` (bilinear, or bicubic for the CLIP
   models, on the PIL image), `CenterCrop(size)`, `ToTensor`, `Normalize(mean, std)`.
   `histo.Preprocess@2` resizes and crops to two sizes (`Resize(256)`, `CenterCrop(224)`).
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
7. `histo.HubTimmViT@1` and `histo.HubDINOv2@1`: `histo.TimmViT@1`, and a DINOv2 with register
   tokens of transformers, with the weights of a file of a Hub repository at a commit, checked
   against its SHA-256 and kept out of the graph. They serve the gated encoders (H-optimus-0,
   Virchow, Prov-GigaPath, Hibou-B, Hibou-L): TysirAI never hosts a copy of their weights, and
   each user accepts the terms of the repository on the Hub. `histo.HubTimmViT@1` also loads
   public timm checkpoints, such as the retina baselines, with no gate to accept.

Built on: transformers (DINOv2, CLIPVision, HubDINOv2), timm (TimmViT, HubTimmViT), torchvision
(ResNetClassifier; PIL for the resize), safetensors, huggingface_hub (through
`tysirai.hosts.pinned`), torch.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.nodes.hub import HubEncoder, check_pool, pooled, timm_kwargs, timm_vit

__all__ = [
    "CLIPVision",
    "DINOv2",
    "HubDINOv2",
    "HubTimmViT",
    "Preprocess",
    "PreprocessCrop",
    "ResNetClassifier",
    "TimmViT",
    "ZeroShot",
]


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
        self.resize_to, self.crop_to = size, size

    def forward(self, **inputs: Any) -> dict[str, Any]:
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms import functional as F

        images = inputs["images"]
        out = []
        for image in images.detach().cpu():
            mode = InterpolationMode(self.interpolation)
            picture = F.resize(F.to_pil_image(image), self.resize_to, mode)
            picture = F.center_crop(picture, [self.crop_to, self.crop_to])
            x = F.pil_to_tensor(picture).float().div(255)
            out.append(F.normalize(x, self.mean, self.std))
        return {"pixels": torch.stack(out).to(images.device)}


@register_node("histo.Preprocess@2")
class PreprocessCrop(Preprocess):
    """`histo.Preprocess@1` with the resize and the crop apart: `Resize(resize)` (the shorter
    side), then `CenterCrop(crop)`, as Prov-GigaPath (`Resize(256)`, `CenterCrop(224)`)."""

    def __init__(
        self,
        resize: int = 224,
        crop: int = 224,
        mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: tuple[float, float, float] = (0.5, 0.5, 0.5),
        interpolation: str = "bilinear",
    ) -> None:
        super().__init__(crop, mean, std, interpolation)
        if resize < crop:
            raise ValueError(f"resize must be at least crop, not {resize} < {crop}")
        self.resize_to = resize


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
        self.pool = check_pool(pool)
        self.net: torch.nn.Module = timm_vit(model, args)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"features": pooled(self.net, inputs["pixels"], self.pool)}


@register_node("histo.HubTimmViT@1", roles={"backbone": "vit"})
class HubTimmViT(HubEncoder):
    """`histo.TimmViT@1` (architecture `arch`, arguments `args`) with the weights of `file`
    in the Hub repository `model` at `revision` (a full commit SHA) instead of the graph;
    `sha256` is the SHA-256 of the file. The features are float32 whatever the `dtype` of the
    autocast. `drop_head` leaves out the classifier of the file (the keys `head.*`, as for an
    ImageNet classifier used as an encoder); every other key must match the network."""

    def __init__(
        self,
        model: str,
        revision: str,
        file: str,
        sha256: str,
        arch: str,
        args: dict[str, Any] | None = None,
        pool: str = "token",
        dtype: str = "float32",
        drop_head: bool = False,
    ) -> None:
        super().__init__(model, revision, file, sha256, dtype)
        self.pool = check_pool(pool)
        self.arch, self.args = arch, dict(args or {})
        self.drop_head = drop_head
        timm_kwargs(arch, self.args)  # checks the arguments now; the network is built by load

    def build(self, weights: Any) -> torch.nn.Module:
        net = timm_vit(self.arch, self.args)
        if self.drop_head:
            weights = {k: v for k, v in weights.items() if not k.startswith("head.")}
        net.load_state_dict(weights, strict=True)
        return net

    def forward(self, **inputs: Any) -> dict[str, Any]:
        net = self.load()
        with self.autocast():
            features = pooled(net, inputs["pixels"].to(self.anchor.device), self.pool)
        return {"features": features.float()}


@register_node("histo.HubDINOv2@1", roles={"backbone": "vit"})
class HubDINOv2(HubEncoder):
    """A DINOv2 vision transformer with register tokens of transformers
    (`Dinov2WithRegistersModel`, built from `config`), with the weights of `file` in the Hub
    repository `model` at `revision`; the keys of older transformers releases are converted by
    transformers when the file is loaded. `features` is the class token after the last layer
    norm (`pooler_output`). The features are float32 whatever the `dtype` of the autocast."""

    def __init__(
        self,
        model: str,
        revision: str,
        file: str,
        sha256: str,
        config: dict[str, Any],
        dtype: str = "float32",
    ) -> None:
        super().__init__(model, revision, file, sha256, dtype)
        if not file.endswith(".safetensors"):
            raise ValueError(f"file must be a .safetensors file, not {file!r}")
        self.config = dict(config)

    def weights(self) -> Any:
        """The path of the checked file: transformers reads it."""
        from tysirai.hosts.pinned import fetch_hub

        return fetch_hub(self.model_id, self.revision, self.file, self.sha256)

    def build(self, weights: Any) -> torch.nn.Module:
        try:
            from transformers import Dinov2WithRegistersConfig, Dinov2WithRegistersModel
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("histo.HubDINOv2@1 needs transformers: tysirai[vlm]") from exc
        import tempfile
        from pathlib import Path

        # a folder that holds only the checked file, so nothing else of the repository is read;
        # next to the file, so that the link stays on one drive
        source = Path(weights).resolve()  # the Hub cache links the file to a blob
        with tempfile.TemporaryDirectory(dir=source.parent) as folder:
            target = Path(folder) / "model.safetensors"
            try:
                target.hardlink_to(source)
            except OSError:
                import shutil

                shutil.copyfile(source, target)
            loaded: Any = Dinov2WithRegistersModel.from_pretrained(
                folder, config=Dinov2WithRegistersConfig(**self.config), output_loading_info=True
            )
        net, info = loaded
        if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys")):
            raise ValueError(f"{self.model_id}: the weights do not match the config: {info}")
        model: torch.nn.Module = net
        return model

    def forward(self, **inputs: Any) -> dict[str, Any]:
        net = self.load()
        with self.autocast():
            features = net(pixel_values=inputs["pixels"].to(self.anchor.device)).pooler_output
        return {"features": features.float()}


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
