"""Joint transforms on images, boxes, masks and keypoints (TYSIR.md, decision 17; step 1.1c).

The transforms are those of `torchvision.transforms.v2`: wrap each field in its `tv_tensors`
type (`Image`, `BoundingBoxes`, `Mask`, `KeyPoints`) and pass them together, so one random draw
moves all of them:

    from torchvision import tv_tensors
    from torchvision.transforms import v2

    augment = v2.Compose([HorizontalFlipSwap(FIVE_POINT_PAIRS), v2.RandomResizedCrop(224)])
    image, boxes, landmarks = augment(
        tv_tensors.Image(image),
        tv_tensors.BoundingBoxes(boxes, format="XYXY", canvas_size=(h, w)),
        tv_tensors.KeyPoints(landmarks, canvas_size=(h, w)),
    )

The one addition is `HorizontalFlipSwap`: a horizontal flip mirrors the keypoints, but the left
eye then lies where the right eye was, so its index must be swapped with its pair.

Built on: torchvision.transforms.v2.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from torchvision import tv_tensors
from torchvision.transforms import v2

__all__ = ["FIVE_POINT_PAIRS", "HorizontalFlipSwap"]

FIVE_POINT_PAIRS = ((0, 1), (3, 4))
"""Left and right points of the 5-point face landmarks of YuNet and `face.Align5` (eyes, nose,
mouth corners)."""


class HorizontalFlipSwap(v2.RandomHorizontalFlip):
    """`RandomHorizontalFlip` that also swaps the left and right keypoints of each pair, along
    the point axis (`[..., N, 2]`)."""

    def __init__(self, pairs: Sequence[tuple[int, int]], p: float = 0.5) -> None:
        if not hasattr(tv_tensors, "KeyPoints"):  # the extras allow torchvision 0.19
            raise ImportError("HorizontalFlipSwap needs torchvision 0.23 or later (KeyPoints)")
        super().__init__(p=p)
        self.pairs = tuple((int(a), int(b)) for a, b in pairs)

    def transform(self, inpt: Any, params: dict[str, Any]) -> Any:
        out = super().transform(inpt, params)
        if not isinstance(out, tv_tensors.KeyPoints) or not self.pairs:
            return out
        order = list(range(out.shape[-2]))
        for a, b in self.pairs:
            order[a], order[b] = order[b], order[a]
        return tv_tensors.wrap(out[..., order, :], like=out)
