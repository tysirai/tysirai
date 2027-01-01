"""Average precision of face detection, as the evaluation of WIDER FACE.

Ported from the Python port of the WIDER FACE evaluation, `evaluation.py` and
`box_overlaps.pyx` of wondervictor/WiderFace-Evaluation at commit
53474e0d35ecdd019052d4fff0813ea4037bd0cd (MIT, Copyright (c) 2018 Vic Chan; the overlaps from
Fast R-CNN, MIT, Copyright (c) 2015 Microsoft). The port follows it step by step:

1. The scores of all predictions of the set are normalized to `[0, 1]` with the minimum and
   the maximum over the set (`norm_score`; the minimum starts at 1 and the maximum at 0).
2. Boxes are `x, y, w, h`; the corners are `x, y, x + w, y + h` and the overlap counts pixels
   inclusively (`+ 1`), as Fast R-CNN.
3. In each image, each prediction in turn takes the face it overlaps most. With an IoU of at
   least 0.5, a face outside the subset (`ignore`) marks the prediction as not a proposal; a
   face of the subset not yet found is found. Faces of the subset are counted over the set,
   also in images without a prediction.
4. For 1,000 score thresholds `1 - (t + 1) / 1000`, the proposals and the faces found up to the
   last prediction above the threshold are summed over the images; precision is found faces
   over proposals, recall found faces over the faces of the subset.
5. AP is the area under the precision envelope (VOC, all points).

Difference: the predictions of an image are scored in decreasing score order (a stable sort),
the order that the original code assumes when it takes the last prediction above a threshold.
A set whose scores are all equal keeps its scores (the original divides by zero).

AP is a sum over images, so `image_curves` keeps the counts of each image and `resampled_ap`
gives AP for resamples of the images (weights per image): the bootstrap of a board.

Two limits come from the original code: an image without a face is skipped, so the predictions
on it are not false positives (`DetectionScores.predictions_without_face` counts them), and the
1,000 thresholds are steps of the score, so AP depends on how the scores are spread. The COCO
metrics (`tysirai.eval.metrics.coco`) have neither.

Built on: numpy.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from tysirai.eval.metrics import coco

__all__ = [
    "DetectionScores",
    "average_precision",
    "image_curves",
    "overlaps",
    "resampled_ap",
    "score_detections",
]

THRESHOLDS = 1000
IOU = 0.5


def overlaps(boxes: np.ndarray, query: np.ndarray) -> np.ndarray:
    """IoU of corner boxes `(N, 4)` and `(K, 4)`, pixels counted inclusively: `(N, K)`."""
    iw = (
        np.minimum(boxes[:, None, 2], query[None, :, 2])
        - np.maximum(boxes[:, None, 0], query[None, :, 0])
        + 1
    )
    ih = (
        np.minimum(boxes[:, None, 3], query[None, :, 3])
        - np.maximum(boxes[:, None, 1], query[None, :, 1])
        + 1
    )
    area_b = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
    area_q = (query[:, 2] - query[:, 0] + 1) * (query[:, 3] - query[:, 1] + 1)
    inter = np.where((iw > 0) & (ih > 0), iw * ih, 0.0)
    union = area_b[:, None] + area_q[None, :] - inter
    return np.where(inter > 0, inter / np.where(union == 0, 1, union), 0.0)


def _corners(xywh: np.ndarray) -> np.ndarray:
    out = xywh[:, :4].astype(float).copy()
    out[:, 2] += out[:, 0]
    out[:, 3] += out[:, 1]
    return out


def _image_eval(
    pred: np.ndarray, gt: np.ndarray, ignore: np.ndarray, iou: float
) -> tuple[np.ndarray, np.ndarray]:
    """`image_eval`: faces found after each prediction, and which predictions are proposals."""
    pred_recall = np.zeros(len(pred))
    recall = np.zeros(len(gt))
    proposal = np.ones(len(pred))
    table = overlaps(_corners(pred), _corners(gt))
    for h in range(len(pred)):
        best = int(table[h].argmax())
        if table[h, best] >= iou:
            if ignore[best] == 0:
                recall[best] = -1
                proposal[h] = -1
            elif recall[best] == 0:
                recall[best] = 1
        pred_recall[h] = np.count_nonzero(recall == 1)
    return pred_recall, proposal


def _pr_info(scores: np.ndarray, proposal: np.ndarray, pred_recall: np.ndarray) -> np.ndarray:
    """`img_pr_info` for scores in decreasing order: `(THRESHOLDS, 2)` proposals, found."""
    thresholds = 1 - (np.arange(THRESHOLDS) + 1) / THRESHOLDS
    count = np.searchsorted(-scores, -thresholds, side="right")  # scores >= threshold
    out = np.zeros((THRESHOLDS, 2))
    hit = count > 0
    last = count[hit] - 1
    out[hit, 0] = np.cumsum(proposal == 1)[last]
    out[hit, 1] = pred_recall[last]
    return out


def _voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1]))


def normalized(predictions: Sequence[np.ndarray]) -> list[np.ndarray]:
    """`norm_score` over the set, each image sorted by decreasing normalized score."""
    lo, hi = 1.0, 0.0
    for p in predictions:
        if len(p):
            lo, hi = min(lo, float(p[:, 4].min())), max(hi, float(p[:, 4].max()))
    out = []
    for p in predictions:
        p = np.asarray(p, dtype=float).reshape(-1, 5).copy()
        if len(p) and hi > lo:
            p[:, 4] = (p[:, 4] - lo) / (hi - lo)
        out.append(p[np.argsort(-p[:, 4], kind="stable")])
    return out


def image_curves(
    predictions: Sequence[np.ndarray],
    faces: Sequence[np.ndarray],
    keep: Sequence[Sequence[int]] | None,
    *,
    iou: float = IOU,
) -> tuple[np.ndarray, np.ndarray]:
    """Per image, the proposals and faces found at each threshold, `(images, THRESHOLDS, 2)`,
    and the number of faces of the subset, `(images,)`. Arguments as `average_precision`."""
    curves = np.zeros((len(faces), THRESHOLDS, 2))
    counts = np.zeros(len(faces))
    for i, (curve, count) in enumerate(_curves(predictions, faces, keep, iou)):
        curves[i], counts[i] = curve, count
    return curves, counts


def _curves(
    predictions: Sequence[np.ndarray],
    faces: Sequence[np.ndarray],
    keep: Sequence[Sequence[int]] | None,
    iou: float,
) -> Iterator[tuple[np.ndarray, int]]:
    """The curve and face count of each image, one image at a time."""
    for i, (pred, gt) in enumerate(zip(predictions, faces, strict=True)):
        gt = np.asarray(gt, dtype=float).reshape(-1, 4)
        kept = np.arange(len(gt)) if keep is None else np.asarray(keep[i], dtype=int)
        curve = np.zeros((THRESHOLDS, 2))
        if len(gt) and len(pred):
            ignore = np.zeros(len(gt))
            ignore[kept] = 1
            pred_recall, proposal = _image_eval(pred, gt, ignore, iou)
            curve = _pr_info(pred[:, 4], proposal, pred_recall)
        yield curve, len(kept)


def _curve_ap(curve: np.ndarray, count: float) -> float | None:
    if count == 0:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = curve[:, 1] / curve[:, 0]
    return _voc_ap(curve[:, 1] / count, precision)


def average_precision(
    predictions: Sequence[np.ndarray],
    faces: Sequence[np.ndarray],
    keep: Sequence[Sequence[int]] | None,
    *,
    iou: float = IOU,
) -> float | None:
    """AP of one subset. `predictions`: per image `(P, 5)` `x, y, w, h, score`, already
    normalized (`normalized`); `faces`: per image `(F, 4)` `x, y, w, h`; `keep`: per image the
    0-based indices of the faces of the subset, or `None` for every face. `None` without a face
    in the subset."""
    total, found = np.zeros((THRESHOLDS, 2)), 0
    for curve, count in _curves(predictions, faces, keep, iou):  # summed: no curve per image
        total += curve
        found += count
    return _curve_ap(total, float(found))


def resampled_ap(curves: np.ndarray, counts: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """AP of each resample of the images: `weights` `(resamples, images)` counts how often each
    image is drawn (a multinomial draw for the bootstrap). A resample without a face of the
    subset gives NaN."""
    flat = curves.reshape(len(curves), THRESHOLDS * 2)  # explicit width: zero images work too
    totals = (weights @ flat).reshape(len(weights), THRESHOLDS, 2)
    found = weights @ counts
    values = [_curve_ap(c, float(n)) for c, n in zip(totals, found, strict=True)]
    return np.array([np.nan if v is None else v for v in values])


@dataclass
class DetectionScores:
    """Scores of one dataset of a detection protocol."""

    n: int
    """Images scored (every image of the dataset)."""
    total: int
    faces: int
    """Faces of the ground truth (all, before any subset)."""
    values: dict[str, float | None] = field(default_factory=dict)
    images_without_face: int = 0
    predictions_without_face: int = 0
    """Predictions on the images without a face: false alarms that `ap` does not count."""

    def get(self, metric: str) -> float | None:
        return self.values[metric]

    def as_dict(self) -> dict[str, object]:
        return {
            "n": self.n,
            "total": self.total,
            "faces": self.faces,
            "images_without_face": self.images_without_face,
            "predictions_without_face": self.predictions_without_face,
            **self.values,
        }


def score_detections(
    predictions: Sequence[Sequence[Sequence[float]]],
    faces: Sequence[Sequence[Sequence[float]]],
    subsets: Mapping[str, Sequence[Sequence[int]]],
    *,
    metrics: Sequence[str],
) -> DetectionScores:
    """`ap` (every face), `ap@<subset>` (the faces listed in `subsets[<subset>]`) and the COCO
    metrics (`tysirai.eval.metrics.coco`, every face)."""
    given = [np.asarray(p, dtype=float).reshape(-1, 5) for p in predictions]
    boxes = [np.asarray(f, dtype=float).reshape(-1, 4) for f in faces]
    values: dict[str, float | None] = {}
    if any(m in coco.METRICS for m in metrics):
        matches, once = coco.match(given, boxes), np.ones((1, len(boxes)))
    if any(m not in coco.METRICS for m in metrics):
        preds = normalized(given)
    for metric in metrics:
        if metric in coco.METRICS:
            value = float(coco.resampled(matches, metric, once)[0])
            values[metric] = None if np.isnan(value) else value
            continue
        _, _, subset = metric.partition("@")
        keep = subsets[subset] if subset else None
        values[metric] = average_precision(preds, boxes, keep)
    empty = [len(p) for p, b in zip(given, boxes, strict=True) if not len(b)]
    return DetectionScores(
        n=len(given),
        total=len(given),
        faces=sum(len(b) for b in boxes),
        images_without_face=len(empty),
        predictions_without_face=sum(empty),
        values=values,
    )
