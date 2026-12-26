"""Heads: map features to task outputs.

Built on: torch.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import torch
from torch import nn

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor


@register_node("cls.LinearHead@1")
class LinearHead(Node):
    """Linear classification head.

    Outputs the logits; the class probabilities and the predicted label are optional and are
    computed only when something consumes them.
    """

    inputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {
        "logits": Tensor("B", "C", semantic="cls.logits"),
        "probs": Tensor("B", "C", semantic="cls.probs", optional=True),
        "label": Tensor("B", dtype="int64", semantic="cls.label", optional=True),
    }
    sizes: ClassVar[dict[str, str]] = {"D": "in_features", "C": "num_classes"}

    def __init__(self, in_features: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        logits = self.fc(inputs["features"])
        out: dict[str, Any] = {"logits": logits}
        if "probs" in self.wanted:
            out["probs"] = torch.softmax(logits, dim=-1)
        if "label" in self.wanted:
            out["label"] = logits.argmax(dim=-1)
        return out


@register_node("cls.MLPHead@1", roles={"head": "mlp"})
class MLPHead(Node):
    """Classification head: LayerNorm, Linear to `hidden`, GELU, Dropout, Linear to
    `num_classes`. Outputs as `cls.LinearHead@1`."""

    inputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = LinearHead.outputs
    sizes: ClassVar[dict[str, str]] = {"D": "in_features", "C": "num_classes"}

    def __init__(
        self, in_features: int, hidden: int, num_classes: int, dropout: float = 0.0
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Linear(in_features, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, **inputs: Any) -> dict[str, Any]:
        logits = self.net(inputs["features"])
        out: dict[str, Any] = {"logits": logits}
        if "probs" in self.wanted:
            out["probs"] = torch.softmax(logits, dim=-1)
        if "label" in self.wanted:
            out["label"] = logits.argmax(dim=-1)
        return out


@register_node("cls.MultiLabelHead@1", roles={"head": "multilabel"})
class MultiLabelHead(Node):
    """Linear multi-label head: one logit per class and its sigmoid, each class on its own
    (the head of multi-label linear probes)."""

    inputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {
        "logits": Tensor("B", "K", semantic="multilabel.logits"),
        "probs": Tensor("B", "K", semantic="multilabel.probs", optional=True),
    }
    sizes: ClassVar[dict[str, str]] = {"D": "in_features", "K": "num_classes"}

    def __init__(self, in_features: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        logits = self.fc(inputs["features"])
        out: dict[str, Any] = {"logits": logits}
        if "probs" in self.wanted:
            out["probs"] = torch.sigmoid(logits)
        return out


@register_node("reg.LinearSVR@1", roles={"head": "svm"})
class LinearSVR(Node):
    """Linear support vector regression: one number per sample, `w x + b`. The loss of the SVR is
    in the fit (`probe/1`), not here. `semantic` is the tag of the output (`age.real`)."""

    inputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"value": Tensor("B")}
    sizes: ClassVar[dict[str, str]] = {"D": "in_features"}

    def __init__(self, in_features: int, semantic: str) -> None:
        super().__init__()
        self.semantic = semantic
        self.fc = nn.Linear(in_features, 1)

    @classmethod
    def outputs_for(cls, args: Mapping[str, Any]) -> dict[str, Port]:
        if not isinstance(args.get("semantic"), str):
            raise ValueError("reg.LinearSVR@1 needs `semantic`, the tag of its output")
        return {"value": Tensor("B", semantic=args["semantic"])}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"value": self.fc(inputs["features"])[:, 0]}
