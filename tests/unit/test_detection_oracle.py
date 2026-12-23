"""WIDER FACE AP against an independent oracle: plain loops over images, boxes and thresholds,
written from the steps of the original evaluation (`evaluation.py` of WiderFace-Evaluation),
on random sets of boxes with three nested subsets, as the easy, medium and hard levels."""

from __future__ import annotations

import numpy as np
import pytest

from tysirai.eval.metrics.detection import image_curves, normalized, resampled_ap, score_detections

THRESHOLDS = 1000


def _iou(a: list[float], b: list[float]) -> float:
    """IoU of two `x, y, w, h` boxes, pixels counted inclusively (Fast R-CNN)."""
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = min(ax2, bx2) - max(a[0], b[0]) + 1
    ih = min(ay2, by2) - max(a[1], b[1]) + 1
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] + 1) * (a[3] + 1) + (b[2] + 1) * (b[3] + 1) - inter
    return inter / union


def _oracle(preds: list[list[list[float]]], faces: list[list[list[float]]], keep, weights=None):
    """AP of one subset; `weights` repeats images, as one bootstrap resample."""
    flat = [p[4] for image in preds for p in image]
    lo, hi = min([1.0, *flat]), max([0.0, *flat])
    total = [[0.0, 0.0] for _ in range(THRESHOLDS)]
    count = 0.0
    for i, (image, gt) in enumerate(zip(preds, faces, strict=True)):
        w = 1 if weights is None else weights[i]
        kept = set(range(len(gt)) if keep is None else keep[i])
        count += w * len(kept)
        if not image or not gt:
            continue
        scored = [[*p[:4], (p[4] - lo) / (hi - lo) if hi > lo else p[4]] for p in image]
        scored.sort(key=lambda p: -p[4])  # stable, as the port
        recall = [0] * len(gt)
        proposal, found = [], []
        for p in scored:
            ious = [_iou(p, g) for g in gt]
            best = max(range(len(gt)), key=lambda j: (ious[j], -j))  # first maximum, as argmax
            is_proposal = 1
            if ious[best] >= 0.5:
                if best not in kept:
                    recall[best] = -1
                    is_proposal = -1
                elif recall[best] == 0:
                    recall[best] = 1
            proposal.append(is_proposal)
            found.append(sum(1 for r in recall if r == 1))
        for t in range(THRESHOLDS):
            above = [k for k, p in enumerate(scored) if p[4] >= 1 - (t + 1) / THRESHOLDS]
            if above:
                last = above[-1]
                total[t][0] += w * sum(1 for x in proposal[: last + 1] if x == 1)
                total[t][1] += w * found[last]
    if count == 0:
        return None
    rec = [f / count for _, f in total]
    with np.errstate(invalid="ignore", divide="ignore"):
        pre = [float(np.float64(f) / np.float64(n)) for n, f in total]
    mrec, mpre = [0.0, *rec, 1.0], [0.0, *pre, 0.0]
    for k in range(len(mpre) - 2, -1, -1):
        mpre[k] = float(np.maximum(mpre[k], mpre[k + 1]))  # NaN propagates, as np.maximum
    return sum(
        (mrec[k + 1] - mrec[k]) * mpre[k + 1]
        for k in range(len(mrec) - 1)
        if mrec[k + 1] != mrec[k]
    )


def _random_set(rng: np.random.Generator):
    """Images with faces, predictions near some faces (ties included), and nested subsets."""
    preds, faces, easy, medium, hard = [], [], [], [], []
    for _ in range(int(rng.integers(3, 9))):
        gt = [
            [float(v) for v in (*rng.integers(0, 200, 2), *rng.integers(4, 60, 2))]
            for _ in range(int(rng.integers(0, 7)))
        ]
        image = []
        for g in gt:
            if rng.random() < 0.7:  # a prediction close to the face
                image.append([g[0] + rng.integers(-3, 4), g[1] + rng.integers(-3, 4), g[2], g[3]])
        image += [
            [*map(float, rng.integers(0, 200, 2)), *map(float, rng.integers(4, 60, 2))]
            for _ in range(int(rng.integers(0, 4)))
        ]
        scores = (
            rng.choice([0.2, 0.5, 0.5, 0.9], size=len(image))
            if rng.random() < 0.3
            else rng.random(len(image))
        )
        preds.append([[*map(float, b), float(s)] for b, s in zip(image, scores, strict=True)])
        faces.append(gt)
        order = list(rng.permutation(len(gt)))
        hard.append(sorted(int(j) for j in order[: max(0, len(gt) - int(rng.integers(0, 2)))]))
        medium.append(sorted(hard[-1][: len(hard[-1]) * 2 // 3]))
        easy.append(sorted(medium[-1][: len(medium[-1]) // 2]))
    return preds, faces, {"easy": easy, "medium": medium, "hard": hard}


@pytest.mark.parametrize("seed", range(20))
def test_the_scorer_matches_the_oracle_on_every_level(seed: int) -> None:
    preds, faces, subsets = _random_set(np.random.default_rng(seed))
    metrics = ["ap", "ap@easy", "ap@medium", "ap@hard"]
    got = score_detections(preds, faces, subsets, metrics=metrics).values
    for metric in metrics:
        keep = subsets.get(metric.partition("@")[2])
        want = _oracle(preds, faces, keep)
        assert (got[metric] is None) == (want is None), metric
        if want is not None:
            assert got[metric] == pytest.approx(want, abs=1e-12), metric


@pytest.mark.parametrize("seed", range(5))
def test_a_bootstrap_resample_matches_the_oracle(seed: int) -> None:
    rng = np.random.default_rng(100 + seed)
    preds, faces, subsets = _random_set(rng)
    arrays = normalized([np.asarray(p, dtype=float).reshape(-1, 5) for p in preds])
    curves, counts = image_curves(
        arrays, [np.asarray(f, dtype=float).reshape(-1, 4) for f in faces], subsets["hard"]
    )
    weights = rng.multinomial(len(preds), [1 / len(preds)] * len(preds), size=3)
    got = resampled_ap(curves, counts, weights)
    for value, w in zip(got, weights, strict=True):
        want = _oracle(preds, faces, subsets["hard"], list(w))
        if want is None:
            assert np.isnan(value)
        else:
            assert value == pytest.approx(want, abs=1e-12)
