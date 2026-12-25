"""Nodes of the brain pack (#586).

1. `brain.ResNetEncoder@1`: a torchvision ResNet without its classifier; the features are the
   output of its global average pooling, `(B, 2048)` for a ResNet-50. It serves the RadImageNet
   ResNet-50 (Mei et al., Radiology: Artificial Intelligence 2022), whose PyTorch checkpoint is
   this network up to the pooling. The weights are in the graph.

Built on: torchvision, torch.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor

__all__ = ["RESNETS", "ResNetEncoder"]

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
