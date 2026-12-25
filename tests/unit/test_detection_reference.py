"""WIDER FACE AP against a plain-loop reference: the steps of `evaluation.py` and
`box_overlaps.pyx` of the original evaluation (wondervictor/WiderFace-Evaluation), written as
loops, on random sets with tied scores and faces outside the subset. The vectorized code of
`tysirai.eval.metrics.detection` must give the same AP, also through the board path
(`image_curves` and `resampled_ap`)."""

from __future__ import annotations

import numpy as np
import pytest

from tysirai.eval.metrics.detection import (
    THRESHOLDS,
    average_precision,
    image_curves,
    normalized,
    resampled_ap,
)


def _overlap(a: list[float], b: list[float]) -> float:
    """`bbox_overlaps` of Fast R-CNN for one pair of corner boxes, pixels counted inclusively."""
    iw = min(a[2], b[2]) - max(a[0], b[0]) + 1
    ih = min(a[3], b[3]) - max(a[1], b[1]) + 1
    if iw <= 0 or ih <= 0:
        return 0.0
    ua = (a[2] - a[0] + 1) * (a[3] - a[1] + 1) + (b[2] - b[0] + 1) * (b[3] - b[1] + 1) - iw * ih
    return iw * ih / ua


def _corners(box: list[float]) -> list[float]:
    return [box[0], box[1], box[0] + box[2], box[1] + box[3]]


def _reference_ap(preds: list[np.ndarray], faces: list[np.ndarray], keep: list[list[int]]) -> float:
    """AP by the loops of the original code; `preds` normalized and sorted, as `normalized`."""
    total = np.zeros((THRESHOLDS, 2))
    count = 0
    for pred, gt, kept in zip(preds, faces, keep, strict=True):
        count += len(kept)
        if len(pred) == 0 or len(gt) == 0:
            continue
        ignore = [1 if j in kept else 0 for j in range(len(gt))]
        recall = [0] * len(gt)
        proposal = [1] * len(pred)
        pred_recall = [0] * len(pred)
        for h in range(len(pred)):  # image_eval
            ious = [_overlap(_corners(list(pred[h, :4])), _corners(list(g))) for g in gt]
            best = max(range(len(gt)), key=lambda j: (ious[j], -j))  # argmax: the first maximum
            if ious[best] >= 0.5:
                if ignore[best] == 0:
                    recall[best] = -1
                    proposal[h] = -1
                elif recall[best] == 0:
                    recall[best] = 1
            pred_recall[h] = sum(1 for r in recall if r == 1)
        for t in range(THRESHOLDS):  # img_pr_info
            above = [h for h in range(len(pred)) if pred[h, 4] >= 1 - (t + 1) / THRESHOLDS]
            if above:
                last = above[-1]
                total[t, 0] += sum(1 for p in proposal[: last + 1] if p == 1)
                total[t, 1] += pred_recall[last]
    with np.errstate(invalid="ignore", divide="ignore"):  # dataset_pr_info
        precision = total[:, 1] / total[:, 0]
    recall_curve = total[:, 1] / count
    mrec = np.concatenate(([0.0], recall_curve, [1.0]))  # voc_ap
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    return float(sum((mrec[i + 1] - mrec[i]) * mpre[i + 1] for i in range(len(mrec) - 1)
                     if mrec[i + 1] != mrec[i]))  # fmt: skip


def _boxes(rng: np.random.Generator, n: int) -> np.ndarray:
    return np.c_[rng.integers(0, 80, (n, 2)), rng.integers(4, 30, (n, 2))].astype(float)


def _random_set(
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], list[np.ndarray], list[list[int]]]:
    """Up to 6 images: faces, predictions near a face or anywhere, scores with ties, and a
    subset of the faces."""
    faces, preds, keep = [], [], []
    for _ in range(int(rng.integers(1, 7))):
        n = int(rng.integers(0, 5))
        gt = _boxes(rng, n)
        near = gt[rng.integers(0, n, int(rng.integers(0, 4)))] if n else np.zeros((0, 4))
        boxes = np.r_[near + rng.integers(-3, 4, near.shape), _boxes(rng, int(rng.integers(0, 3)))]
        scores = np.round(rng.random(len(boxes)), 1)  # one decimal: many ties
        preds.append(np.c_[boxes, scores])
        faces.append(gt)
        keep.append([int(j) for j in np.flatnonzero(rng.random(n) < 0.6)])
    return preds, faces, keep


@pytest.mark.parametrize("seed", range(40))
def test_ap_matches_the_loops_of_the_original_evaluation(seed: int) -> None:
    rng = np.random.default_rng(seed)
    raw, faces, keep = _random_set(rng)
    preds = normalized(raw)
    for subset in (keep, [list(range(len(f))) for f in faces]):  # a subset, then every face
        expected = _reference_ap(preds, faces, subset) if sum(map(len, subset)) else None
        got = average_precision(preds, faces, subset)
        assert (got is None) == (expected is None)
        if expected is not None:
            assert got == pytest.approx(expected, abs=1e-12)
        if expected is not None:  # the board path: images drawn by integer weights
            weights = rng.integers(0, 3, (3, len(faces)))
            curves, counts = image_curves(preds, faces, subset)
            board = resampled_ap(curves, counts, weights)
            for w, value in zip(weights, board, strict=True):
                drawn = [i for i, k in enumerate(w) for _ in range(k)]
                if not sum(len(subset[i]) for i in drawn):
                    assert np.isnan(value)
                    continue
                ref = _reference_ap([preds[i] for i in drawn], [faces[i] for i in drawn],
                                    [subset[i] for i in drawn])  # fmt: skip
                assert value == pytest.approx(ref, abs=1e-12)
