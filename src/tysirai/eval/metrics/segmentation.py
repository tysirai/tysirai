"""Metrics of binary segmentation masks, for example skin lesions: Dice, IoU, HD95 and the
pixel metrics.

Each image is reduced to its pixel counts (`tp`, `fp`, `fn`, `tn`) and its HD95, computed on
the binary prediction and the binary label at the size of the label. The run stores these
numbers, not the masks, and every metric is computed from them:

- Per image, then averaged over the images: `dice` = (2 TP + s) / (2 TP + FP + FN + s),
  `iou` = (TP + s) / (TP + FP + FN + s), `accuracy`, `precision` = TP / (TP + FP),
  `recall` = TP / (TP + FN) and `specificity` = TN / (TN + FP), each with `s = 1e-7` in the
  numerator and the denominator, so an image where both masks are empty has a Dice of 1.
  `precision` is 0 for an empty prediction on a label that is not empty (version 2 of its card).
- Pooled over the images: `pooled_dice` and `pooled_iou`, from the sums of the counts.
- `hd95`: the 95th percentile Hausdorff distance in pixels, 0 when both masks are empty and
  the diagonal of the image when only one is, then averaged. The border of a mask is the
  pixels that a 4-connected erosion removes; the distances from each border to the other one
  are pooled, and the value is their 95th percentile. This is the definition of
  `medpy.metric.binary.hd95`, which the reference code of the ISIC models uses, and the test
  holds values computed with it. MONAI and surface-distance take the larger of the two
  directed percentiles instead, which gives other numbers, so the two scipy calls are used
  directly.

Built on: numpy, scipy.
"""

from __future__ import annotations

import math
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["SEGMENTATION_METRICS", "SegmentationScores", "image_counts", "score_images"]

SMOOTH = 1e-7
PER_IMAGE = ("dice", "iou", "accuracy", "precision", "recall", "specificity")
SEGMENTATION_METRICS = (*PER_IMAGE, "pooled_dice", "pooled_iou", "hd95")


def hd95(prediction: np.ndarray, label: np.ndarray) -> float:
    """HD95 in pixels; 0 when both masks are empty, the image diagonal when one is."""
    if not prediction.any() and not label.any():
        return 0.0
    if not prediction.any() or not label.any():
        return math.hypot(*label.shape)
    try:
        from scipy.ndimage import binary_erosion, distance_transform_edt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("HD95 needs scipy: pip install 'tysirai[seg]'") from exc
    masks = [np.asarray(mask, dtype=bool) for mask in (prediction, label)]  # 0/255 too
    borders = [mask & ~binary_erosion(mask) for mask in masks]
    distances = [  # from each pixel of one border to the nearest pixel of the other border
        distance_transform_edt(~other)[border] for border, other in (borders, reversed(borders))
    ]
    return float(np.percentile(np.concatenate(distances), 95))


def image_counts(prediction: np.ndarray, label: np.ndarray) -> dict[str, Any]:
    """The record of one image: its pixel counts and its HD95. Both masks are boolean arrays
    of the same shape."""
    if prediction.shape != label.shape:
        raise ValueError(f"the mask is {prediction.shape}, the label {label.shape}")
    tp = int(np.count_nonzero(prediction & label))
    fp = int(np.count_nonzero(prediction & ~label))
    fn = int(np.count_nonzero(~prediction & label))
    tn = int(prediction.size - tp - fp - fn)
    return {"counts": [tp, fp, fn, tn], "hd95": hd95(prediction, label)}


def _per_image(tp: np.ndarray, fp: np.ndarray, fn: np.ndarray, tn: np.ndarray) -> dict[str, Any]:
    s = SMOOTH
    return {
        "dice": (2 * tp + s) / (2 * tp + fp + fn + s),
        "iou": (tp + s) / (tp + fp + fn + s),
        "accuracy": (tp + tn + s) / (tp + tn + fp + fn + s),
        "precision": np.where((tp + fp == 0) & (fn > 0), 0.0, (tp + s) / (tp + fp + s)),
        "recall": (tp + s) / (tp + fn + s),
        "specificity": (tn + s) / (tn + fp + s),
    }


@dataclass(frozen=True)
class SegmentationScores:
    n: int
    values: dict[str, float]

    def get(self, metric: str) -> float | None:
        return self.values.get(metric)

    def as_dict(self) -> dict[str, Any]:
        return {"n": self.n, **self.values}

    def per_image(self, records: list[dict[str, Any]], metric: str) -> np.ndarray:
        """The value of a per-image metric for each record, for the board statistics."""
        if metric == "hd95":
            return np.array([float(r["hd95"]) for r in records])
        counts = np.array([r["counts"] for r in records], dtype=float).reshape(-1, 4)
        return np.asarray(_per_image(*counts.T)[metric], dtype=float)


def score_images(records: Collection[dict[str, Any]], metrics: list[str]) -> SegmentationScores:
    """The metrics over the records of `image_counts`; NaN for every metric without an image."""
    counts = np.array([r["counts"] for r in records], dtype=float).reshape(-1, 4)
    tp, fp, fn, tn = counts.T
    values: dict[str, float] = {}
    if len(records):
        per = _per_image(tp, fp, fn, tn)
        sums = counts.sum(axis=0)
        pooled = _per_image(*(np.array([v]) for v in sums))
        for metric in metrics:
            if metric in per:
                values[metric] = float(per[metric].mean())
            elif metric in ("pooled_dice", "pooled_iou"):
                values[metric] = float(pooled[metric.removeprefix("pooled_")][0])
            elif metric == "hd95":
                values[metric] = float(np.mean([float(r["hd95"]) for r in records]))
    else:
        values = {metric: float("nan") for metric in metrics}
    return SegmentationScores(len(records), values)
