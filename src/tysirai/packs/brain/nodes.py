"""Nodes of the brain pack (#586).

1. `brain.ResNetEncoder@1`: a torchvision ResNet without its classifier; the features are the
   output of its global average pooling, `(B, 2048)` for a ResNet-50. It serves the RadImageNet
   ResNet-50 (Mei et al., Radiology: Artificial Intelligence 2022), whose PyTorch checkpoint is
   this network up to the pooling. The weights are in the graph.
2. `brain.HubSigLIPVision@1`: the vision tower of a SigLIP model of transformers
   (`SiglipVisionModel`, built from `config`), with the weights of one file of a Hub repository
   at a commit, checked against its SHA-256 and kept out of the graph (MedSigLIP, Sellergren et
   al., arXiv:2507.05201, under the Health AI Developer Foundations terms: each user accepts them
   on the Hub). The file holds the whole SigLIP model; its text tower is not read. The features
   are `pooler_output`, the image embedding of SigLIP before normalization.

Built on: torchvision, transformers (SigLIP), huggingface_hub (through `tysirai.hosts.pinned`),
torch.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.nodes.hub import HubEncoder

__all__ = ["RESNETS", "HubSigLIPVision", "ResNetEncoder"]

RESNETS = ("resnet18", "resnet34", "resnet50", "resnet101", "resnet152")


@register_node("brain.ResNetEncoder@1", roles={"backbone": "resnet"})
class ResNetEncoder(Node):
    """A torchvision ResNet (`arch`, one of `RESNETS`) without weights and without its
    classifier: pixels `(B, 3, H, W)` to the pooled features `(B, F)`."""

    inputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "F", semantic="features")}

    def __init__(self, arch: str = "resnet50") -> None:
        super().__init__()
        if arch not in RESNETS:
            raise ValueError(f"arch must be one of {list(RESNETS)}, not {arch!r}")
        import torchvision.models

        self.net = getattr(torchvision.models, arch)(weights=None)
        self.net.fc = torch.nn.Identity()  # the features of the pooling

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"features": self.net(inputs["pixels"])}


@register_node("brain.HubSigLIPVision@1", roles={"backbone": "vit"})
class HubSigLIPVision(HubEncoder):
    """The vision tower of SigLIP (`SiglipVisionModel` of transformers, built from the vision
    `config`) with the weights of `file` in the Hub repository `model` at `revision`; the keys of
    the text tower and the logit scale and bias of the file are left out, and every key of the
    vision tower must be in the file. `features` is `pooler_output` (float32), L2 normalized when
    `normalize` (the image embedding of a zero-shot score)."""

    def __init__(
        self,
        model: str,
        revision: str,
        file: str,
        sha256: str,
        config: dict[str, Any],
        dtype: str = "float32",
        normalize: bool = False,
    ) -> None:
        super().__init__(model, revision, file, sha256, dtype)
        if not file.endswith(".safetensors"):
            raise ValueError(f"file must be a .safetensors file, not {file!r}")
        self.config, self.normalize = dict(config), normalize

    def weights(self) -> Any:
        """The vision keys of the checked file, without their prefix `vision_model.`."""
        from safetensors import safe_open

        from tysirai.hosts.pinned import fetch_hub

        path = fetch_hub(self.model_id, self.revision, self.file, self.sha256)
        out = {}
        with safe_open(str(path), framework="pt") as f:
            for key in f.keys():  # noqa: SIM118  (safe_open has no iterator)
                if key.startswith("vision_model."):
                    out[key.removeprefix("vision_model.")] = f.get_tensor(key)
                elif not key.startswith("text_model.") and key not in ("logit_scale", "logit_bias"):
                    raise ValueError(f"{self.model_id}: unexpected key {key}")
        return out

    def build(self, weights: Any) -> torch.nn.Module:
        try:
            from transformers import SiglipVisionConfig, SiglipVisionModel
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError("brain.HubSigLIPVision@1 needs transformers: tysirai[vlm]") from exc

        net = SiglipVisionModel(SiglipVisionConfig(**self.config))
        # transformers 5 holds the tower in the model itself, older releases in `vision_model`
        getattr(net, "vision_model", net).load_state_dict(weights, strict=True)
        model: torch.nn.Module = net
        return model

    def forward(self, **inputs: Any) -> dict[str, Any]:
        net = self.load()
        with self.autocast():
            features = net(pixel_values=inputs["pixels"].to(self.anchor.device)).pooler_output
        features = features.float()
        if self.normalize:
            features = torch.nn.functional.normalize(features, dim=-1)
        return {"features": features}
