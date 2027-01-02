"""Numeric arrays (depth maps, spectrograms, signals) made ready for a network (#932).

`array.Prepare@1` fills the missing cells and scales the values. The card of a dataset says which
value means "missing" (`samples.arrays.<medium>.missing`), and the reader keeps it as it is; this
node is where a graph handles it, so the same is done in training, evaluation and a pipeline.

Built on: torch.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np
import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.schema.graph import GraphDocument
from tysirai.core.types import ELLIPSIS, Port, Tensor

__all__ = ["Prepare", "unhandled_missing"]


@register_node("array.Prepare@1")
class Prepare(Node):
    """Arrays `(B, C, ...)`, for example `(B, C, H, W)` or `(B, C, T)`, to scaled values without
    missing cells. In this order:

    1. a cell equal to `missing` (a number, or `"nan"`) is missing;
    2. the other values are limited to `clip`, the lowest and the highest value;
    3. they are scaled, `(value - mean) / std`, with one `mean` and `std` per channel;
    4. a missing cell gets `fill`: a number in the unit of the card, scaled like the others, or
       `"mean"`, which is 0 after the scaling;
    5. with `mask`, one channel per input channel is added, 1 where the cell is missing.

    The output `mask` is True where a cell is missing. Arrays of different sizes are given as a
    list, and the outputs are lists then; a list of equal sizes is stacked."""

    inputs: ClassVar[dict[str, Port]] = {"values": Tensor("B", "C", ELLIPSIS, dtype="float32")}
    outputs: ClassVar[dict[str, Port]] = {
        "values": Tensor("B", "D", ELLIPSIS, dtype="float32", ragged="maybe"),
        "mask": Tensor("B", "C", ELLIPSIS, dtype="bool", ragged="maybe"),
    }
    ragged: ClassVar[frozenset[str]] = frozenset({"values"})

    def __init__(
        self,
        missing: float | str | None = None,
        fill: float | str = "mean",
        mean: list[float] | None = None,
        std: list[float] | None = None,
        clip: list[float] | None = None,
        mask: bool = False,
    ) -> None:
        super().__init__()
        if isinstance(missing, str) and missing != "nan":
            raise ValueError(f"missing: a number or 'nan', not {missing!r}")
        if isinstance(fill, str) and fill != "mean":
            raise ValueError(f"fill: a number or 'mean', not {fill!r}")
        if missing is not None and fill == "mean" and mean is None:
            raise ValueError("fill: 'mean' needs the mean of each channel in `mean`")
        if (mean is None) != (std is None) or len(mean or []) != len(std or []) or mean == []:
            raise ValueError(f"mean and std: one value per channel in both, not {mean} and {std}")
        numbers = [*(mean or []), *(std or []), *(clip or [])]
        numbers += [v for v in (missing, fill) if not isinstance(v, str) and v is not None]
        if not all(math.isfinite(n) for n in numbers) or min(std or [1]) <= 0:
            raise ValueError("the numbers must be finite, and std above 0")
        if clip is not None and (len(clip) != 2 or clip[0] >= clip[1]):
            raise ValueError(f"clip: the lowest and the highest value, not {clip}")
        # the reader gives float32, so 0.1 in the card is this value in the array
        self.missing = float(np.float32(missing)) if isinstance(missing, int | float) else missing
        self.fill, self.mean, self.std, self.clip, self.mask = fill, mean, std, clip, mask

    @classmethod
    def resolve_sizes(cls, args: Mapping[str, Any]) -> dict[str, int]:
        channels = len(args.get("mean") or [])
        return {"C": channels, "D": channels * (1 + bool(args.get("mask")))} if channels else {}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        values = inputs["values"]
        if isinstance(values, torch.Tensor):
            ready, gone = self._prepare(values)
            return {"values": ready, "mask": gone}
        if len({v.shape for v in values}) == 1:  # an evaluation gives a list of equal sizes too
            return self.forward(values=torch.stack(list(values)))
        pairs = [self._prepare(v[None]) for v in values]
        return {"values": [ready[0] for ready, _ in pairs], "mask": [gone[0] for _, gone in pairs]}

    def _prepare(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.mean is not None and x.shape[1] != len(self.mean):
            raise ValueError(f"values: {x.shape[1]} channels, mean and std have {len(self.mean)}")
        if self.missing is None:
            gone = torch.zeros_like(x, dtype=torch.bool)
        elif isinstance(self.missing, str):
            gone = x.isnan()
        else:
            gone = x.eq(self.missing)
        ready = x if self.clip is None else x.clamp(self.clip[0], self.clip[1])
        if self.missing is not None:  # before the scaling, with the same result as after it
            fill = self.mean if self.fill == "mean" else [float(self.fill)]
            ready = torch.where(gone, self._per_channel(fill or [0.0], x), ready)
        if self.mean is not None and self.std is not None:
            ready = (ready - self._per_channel(self.mean, x)) / self._per_channel(self.std, x)
        if self.mask:
            ready = torch.cat([ready, gone.to(ready.dtype)], dim=1)
        return ready, gone

    @staticmethod
    def _per_channel(numbers: list[float], x: torch.Tensor) -> torch.Tensor:
        return x.new_tensor(numbers).view(1, -1, *[1] * (x.dim() - 2))


def unhandled_missing(
    document: GraphDocument, missing: float | str | None, media: str
) -> str | None:
    """A warning when the card of the array `media` names a value that means "missing" and no
    `array.Prepare` of the graph has the same one."""
    if missing is None:
        return None
    nodes = {
        name: node.args.get("missing")
        for name, node in document.nodes.items()
        if node.type.partition("@")[0] == "array.Prepare"
    }

    def stored(value: Any) -> Any:
        return np.float32(value) if isinstance(value, int | float) else value

    if any(stored(value) == stored(missing) for value in nodes.values()):
        return None
    said = ", ".join(f"nodes.{n} has missing: {v}" for n, v in nodes.items())
    return (
        f"the card says that {missing} means a missing value in {media!r}, and "
        f"{said or 'the graph has no array.Prepare node'}; without a node that fills them, the "
        "model reads these cells as measurements"
    )
