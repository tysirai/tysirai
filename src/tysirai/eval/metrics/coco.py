"""The COCO metrics of detection, for boxes of one class: `coco_ap`, `coco_ap50`, `coco_ap75` and
`coco_ar100`.

The rules are those of `pycocotools.cocoeval` (2.0.11), for boxes `x, y, w, h` without a crowd:

1. An image keeps its 100 predictions of highest score.
2. In that order, a prediction takes the box it overlaps most among those not taken yet, with an
   IoU of at least the threshold (of two equal ones, the last). The sizes have no `+ 1` pixel.
   The matches are made again at each of the 10 thresholds 0.50, 0.55, ..., 0.95.
3. The predictions of all images are sorted by score. AP is the mean, over 101 recall levels, of
   the highest precision at that recall or a higher one; AR is the recall of all predictions.
4. Every image counts: a prediction on an image without a box is a false positive. Only the
   order of the scores counts, never their values.
5. Equal scores keep the order of the images, then the order within the image.

Not `pycocotools` itself: a board scores thousands of resamples of the images, and it can only
match and sort them all again each time. Here `match` runs once, and `resampled` counts each
image as many times as it is drawn. The tests compare the values with `pycocotools`.

Built on: numpy.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np

__all__ = ["METRICS", "Matches", "match", "resampled"]

THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALLS = np.linspace(0.0, 1.0, 101)
MOST = 100
"""Predictions kept per image."""

METRICS = MappingProxyType(
    {
        "coco_ap": slice(None),
        "coco_ap50": slice(0, 1),
        "coco_ap75": slice(5, 6),
        "coco_ar100": slice(None),
    }
)
"""Each metric to its IoU thresholds, whose values are averaged."""


@dataclass(frozen=True)
class Matches:
    """The predictions of a set, from the highest score to the lowest."""

    counts: np.ndarray
    """Boxes of the ground truth of each image."""
    image: np.ndarray
    """The image of each prediction."""
    hits: np.ndarray
    """`(thresholds, predictions)`: whether the prediction found a box."""

    def moved(self, place: np.ndarray) -> Matches:
        """The same predictions in the same order, with image `i` at `place[i]`."""
        counts = np.empty_like(self.counts)
        counts[place] = self.counts
        return replace(self, counts=counts, image=place[self.image])


def _overlaps(found: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of the `x, y, w, h` boxes `(P, 4)` and `(G, 4)`: `(P, G)`."""
    ends = np.minimum((found[:, :2] + found[:, 2:])[:, None], (boxes[:, :2] + boxes[:, 2:])[None])
    sides = ends - np.maximum(found[:, None, :2], boxes[None, :, :2])
    inter = np.where((sides > 0).all(axis=2), sides[..., 0] * sides[..., 1], 0.0)
    union = (found[:, 2] * found[:, 3])[:, None] + (boxes[:, 2] * boxes[:, 3])[None] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=inter > 0)


def _hits(found: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """`(thresholds, P)`: which predictions, in the order of `found`, take a box."""
    hits = np.zeros((len(THRESHOLDS), len(found)), dtype=bool)
    if not len(boxes):
        return hits
    iou = _overlaps(found, boxes)[:, ::-1]  # reversed: argmax then gives the last of equal ones
    free = np.ones((len(THRESHOLDS), len(boxes)), dtype=bool)
    rows = np.arange(len(THRESHOLDS))
    for p in np.flatnonzero(iou.max(axis=1) >= THRESHOLDS[0]):
        left = np.where(free, iou[p], -1.0)
        best = left.argmax(axis=1)
        hit = left[rows, best] >= THRESHOLDS
        hits[hit, p] = True
        free[rows[hit], best[hit]] = False
    return hits


def match(
    predictions: Sequence[Sequence[Sequence[float]] | np.ndarray],
    boxes: Sequence[Sequence[Sequence[float]] | np.ndarray],
) -> Matches:
    """Match the predictions `x, y, w, h, score` of each image with its boxes `x, y, w, h`."""
    scores, images = [np.zeros(0)], [np.zeros(0, dtype=np.int64)]
    hits = [np.zeros((len(THRESHOLDS), 0), dtype=bool)]
    counts = np.zeros(len(boxes), dtype=np.int64)
    for i, (given, own) in enumerate(zip(predictions, boxes, strict=True)):
        found = np.asarray(given, dtype=np.float64).reshape(-1, 5)
        found = found[np.argsort(-found[:, 4], kind="stable")[:MOST]]
        truth = np.asarray(own, dtype=np.float64).reshape(-1, 4)
        counts[i] = len(truth)
        scores.append(found[:, 4])
        images.append(np.full(len(found), i))
        hits.append(_hits(found[:, :4], truth))
    order = np.argsort(-np.concatenate(scores), kind="stable")
    return Matches(counts, np.concatenate(images)[order], np.concatenate(hits, axis=1)[:, order])


def resampled(matches: Matches, metric: str, weights: np.ndarray) -> np.ndarray:
    """The metric on each resample of the images: `weights` `(resamples, images)` counts how
    often each image is drawn, and the copies of a prediction are ranked next to each other.
    NaN for a resample without a box.

    shortcut: copies of an image with equal scores in it would be ranked image after image as
    images of their own. The order of equal scores is arbitrary, and with scores of two decimals
    the values differ by less than 0.001."""
    # precision is highest just after a box is found, so the other predictions only count in it
    found = [np.flatnonzero(row) for row in matches.hits[METRICS[metric]]]
    recall_only = metric == "coco_ar100"
    out = np.full(len(weights), np.nan)
    for r, drawn in enumerate(np.asarray(weights, dtype=np.float64)):
        total = drawn @ matches.counts
        if total == 0:
            continue
        each = drawn[matches.image]
        ranked = np.cumsum(each)
        values = []
        for at in found:
            hits = np.cumsum(each[at])
            if recall_only:
                values.append(hits[-1] / total if len(hits) else 0.0)
                continue
            precision = np.divide(hits, ranked[at], out=np.zeros(len(at)), where=ranked[at] > 0)
            best = np.append(np.maximum.accumulate(precision[::-1])[::-1], 0.0)
            values.append(best[np.searchsorted(hits / total, RECALLS)].mean())
        out[r] = np.mean(values)
    return out
