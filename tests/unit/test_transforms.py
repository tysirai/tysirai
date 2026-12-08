"""Conformance of the joint transforms: one draw moves the image, boxes, mask and landmarks."""

from __future__ import annotations

import pytest
import torch

pytest.importorskip("torchvision")
from torchvision import tv_tensors
from torchvision.transforms import v2

from tysirai.data.transforms import FIVE_POINT_PAIRS, HorizontalFlipSwap

H, W = 10, 20
# eyes, nose, mouth corners of one face: left points have the smaller x
POINTS = torch.tensor([[[5.0, 3.0], [9.0, 3.0], [7.0, 5.0], [5.0, 7.0], [9.0, 7.0]]])


def sample() -> tuple[
    tv_tensors.Image, tv_tensors.BoundingBoxes, tv_tensors.Mask, tv_tensors.KeyPoints
]:
    image = torch.zeros(3, H, W, dtype=torch.uint8)
    image[:, 2:8, 4:11] = 255  # the face
    mask = torch.zeros(H, W, dtype=torch.uint8)
    mask[2:8, 4:11] = 1
    return (
        tv_tensors.Image(image),
        tv_tensors.BoundingBoxes(
            torch.tensor([[4.0, 2.0, 11.0, 8.0]]), format="XYXY", canvas_size=(H, W)
        ),
        tv_tensors.Mask(mask),
        tv_tensors.KeyPoints(POINTS.clone(), canvas_size=(H, W)),
    )


def test_a_flip_moves_every_field_and_swaps_the_pairs() -> None:
    image, boxes, mask, points = HorizontalFlipSwap(FIVE_POINT_PAIRS, p=1.0)(*sample())
    assert torch.equal(image[0], sample()[0][0].flip(-1))
    assert torch.equal(mask, sample()[2].flip(-1))
    assert boxes.tolist() == [[W - 11.0, 2.0, W - 4.0, 8.0]]
    # the left eye (index 0) is still the point with the smaller x after the flip
    assert points[0, 0, 0] < points[0, 1, 0] and points[0, 3, 0] < points[0, 4, 0]
    assert isinstance(points, tv_tensors.KeyPoints) and points.canvas_size == (H, W)
    # every landmark stays inside the flipped box
    x0, y0, x1, y1 = boxes[0].tolist()
    assert all(x0 <= x <= x1 and y0 <= y <= y1 for x, y in points[0].tolist())


def test_two_flips_give_the_input_back() -> None:
    flip = HorizontalFlipSwap(FIVE_POINT_PAIRS, p=1.0)
    for before, after in zip(sample(), flip(*flip(*sample())), strict=True):
        assert torch.equal(before.as_subclass(torch.Tensor), after.as_subclass(torch.Tensor))


def test_no_flip_changes_nothing() -> None:
    for before, after in zip(
        sample(), HorizontalFlipSwap(FIVE_POINT_PAIRS, p=0.0)(*sample()), strict=True
    ):
        assert torch.equal(before.as_subclass(torch.Tensor), after.as_subclass(torch.Tensor))


def test_a_crop_moves_boxes_and_landmarks_with_the_image() -> None:
    image, boxes, mask, points = (
        v2.functional.crop(x, top=1, left=3, height=8, width=10) for x in sample()
    )
    assert image.shape[-2:] == (8, 10) and mask.shape == (8, 10)
    assert boxes.tolist() == [[1.0, 1.0, 8.0, 7.0]]
    assert torch.equal(points, POINTS - torch.tensor([3.0, 1.0]))


def test_a_random_draw_is_shared_by_all_fields() -> None:
    """After random flips and crops, the mask, the box and the corner points still describe
    the same rectangle, and the left corner stays the left point."""
    h, w = 20, 40
    image = torch.zeros(3, h, w, dtype=torch.uint8)
    image[:, 8:14, 10:13] = 255  # the left edge of the rectangle, to see the flips
    mask = torch.zeros(h, w, dtype=torch.uint8)
    mask[8:14, 10:30] = 1
    fields = (
        tv_tensors.Image(image),
        tv_tensors.Mask(mask),
        tv_tensors.BoundingBoxes(
            torch.tensor([[10.0, 8.0, 30.0, 14.0]]), format="XYXY", canvas_size=(h, w)
        ),
        tv_tensors.KeyPoints(torch.tensor([[[10.0, 8.0], [30.0, 14.0]]]), canvas_size=(h, w)),
    )
    augment = v2.Compose(
        [
            HorizontalFlipSwap([(0, 1)]),
            v2.RandomResizedCrop((40, 80), scale=(0.6, 1.0), antialias=True),
        ]
    )
    flips = set()
    for seed in range(20):
        torch.manual_seed(seed)
        img, m, box, points = augment(*fields)
        ys, xs = torch.nonzero(m, as_tuple=True)
        if not len(xs):
            continue  # the crop missed the rectangle
        from_mask = [xs.min().item(), ys.min().item(), xs.max().item() + 1, ys.max().item() + 1]
        assert box[0].tolist() == pytest.approx(from_mask, abs=2.5)
        left, right = points[0].tolist()
        assert left[0] <= right[0]  # swapped back after a flip
        edge = torch.nonzero(img[0] > 127)[:, 1].float().mean()
        flips.add(bool(edge > xs.float().mean()))  # the marked edge is on the right: flipped
    assert len(flips) == 2  # both flip outcomes were drawn
