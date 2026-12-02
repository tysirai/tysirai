"""Glue nodes of the DTR STR pipelines: permute, squeeze and adaptive average pooling.

Source: DTR (DeepTextRecognition), `modules.py`, Apache-2.0.

Built on: torch.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

from torch import nn

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import ELLIPSIS, Port, Tensor


@register_node("str.PermuteModule@1")
class PermuteModule(Node):
    """`x.permute(*dims)`.

    A permutation may move the batch axis: CRNN permutes to sequence-first (`T, B, D`) and
    back. Ports in `graph/1` always start with the batch axis `B`, so the declared ports are
    exact only when `dims[0] == 0`; between the two permutations of CRNN, the axis labelled
    `B` is the sequence axis. The executor does not check port shapes, so the outputs are
    right; only the declared labels are approximate.

    Source: DTR `PermuteModule`, Apache-2.0.
    """

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", ELLIPSIS)}
    outputs: ClassVar[dict[str, Port]] = {"out": Tensor("B", ELLIPSIS)}

    def __init__(self, dims: Sequence[int]) -> None:
        super().__init__()
        self.dims = tuple(dims)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"out": inputs["x"].permute(*self.dims)}


@register_node("str.SqueezeModule@1")
class SqueezeModule(Node):
    """`x.squeeze(dim)`.

    Source: DTR `SqueezeModule`, Apache-2.0.
    """

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", ELLIPSIS)}
    outputs: ClassVar[dict[str, Port]] = {"out": Tensor("B", ELLIPSIS)}

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"out": inputs["x"].squeeze(self.dim)}


@register_node("str.AdaptiveAvgPoolModule@1")
class AdaptiveAvgPoolModule(Node):
    """`torch.nn.AdaptiveAvgPool2d(output_size)`; `None` in `output_size` keeps that size.

    Source: DTR `AdaptiveAvgPoolModule`, Apache-2.0.
    """

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", ELLIPSIS)}
    outputs: ClassVar[dict[str, Port]] = {"out": Tensor("B", ELLIPSIS)}

    def __init__(self, output_size: int | Sequence[int | None] | None) -> None:
        super().__init__()
        size = tuple(output_size) if isinstance(output_size, Sequence) else output_size
        self.pool = nn.AdaptiveAvgPool2d(size)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"out": self.pool(inputs["x"])}
