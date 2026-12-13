"""Glue nodes: `glue.Merge@1` gathers the rows of a split back per item; `glue.Mean@1`
averages a sequence `(B, T, D)` over its steps.

Built on: torch.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import ELLIPSIS, Port, Tensor


@register_node("glue.Merge@1")
class Merge(Node):
    """The rows of a split (for example one value per face) back in the padded layout of the
    items they came from: `valid` (`B, N`) marks the slots of each item, and the rows of
    `values` fill its `True` slots in row-major order, the order in which a split such as
    `face.EveryFace@2` gives them. The other slots get NaN (or 0 for integers and booleans).
    `semantic` is the tag of the output."""

    kind: ClassVar[str] = "merge"
    parent: ClassVar[str | None] = "valid"
    inputs: ClassVar[dict[str, Port]] = {
        "values": Tensor("B", ELLIPSIS),
        "valid": Tensor("B", "N", dtype="bool"),
    }
    outputs: ClassVar[dict[str, Port]] = {"values": Tensor("B", "N", ELLIPSIS)}

    def __init__(self, semantic: str) -> None:
        super().__init__()
        self.semantic = semantic

    @classmethod
    def outputs_for(cls, args: Mapping[str, Any]) -> dict[str, Port]:
        if not isinstance(args.get("semantic"), str):
            raise ValueError("glue.Merge@1 needs `semantic`, the tag of its output")
        return {"values": Tensor("B", "N", ELLIPSIS, semantic=args["semantic"])}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        values, valid = inputs["values"], inputs["valid"]
        if len(values) != int(valid.sum()):
            raise ValueError(
                f"{len(values)} rows for {int(valid.sum())} valid slots: the values must come "
                "from the split of these slots"
            )
        fill = float("nan") if values.is_floating_point() else 0
        out = torch.full(
            (*valid.shape, *values.shape[1:]), fill, dtype=values.dtype, device=values.device
        )
        out[valid.to(values.device)] = values
        return {"values": out}


@register_node("glue.Mean@1")
class Mean(Node):
    """The mean of a sequence `(B, T, D)` over its `T` steps: `(B, D)`."""

    inputs: ClassVar[dict[str, Port]] = {"values": Tensor("B", "T", "D")}
    outputs: ClassVar[dict[str, Port]] = {"values": Tensor("B", "D", semantic="features")}
    rowwise: ClassVar[bool] = True

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"values": inputs["values"].mean(dim=1)}
