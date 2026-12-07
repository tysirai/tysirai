"""WIDER FACE average precision on hand-computed cases (`tysirai.eval.metrics.detection`)."""

from __future__ import annotations

import numpy as np
import pytest

from tysirai.eval.metrics.detection import (
    average_precision,
    normalized,
    overlaps,
    score_detections,
)


def ap(preds, faces, keep=None):
    return average_precision(
        normalized([np.asarray(p, float).reshape(-1, 5) for p in preds]),
        [np.asarray(f, float).reshape(-1, 4) for f in faces],
        keep,
    )


def test_overlap_counts_pixels_inclusively() -> None:
    a = np.array([[0.0, 0, 9, 9]])
    assert overlaps(a, a)[0, 0] == 1.0
    assert overlaps(a, np.array([[5.0, 0, 14, 9]]))[0, 0] == pytest.approx(50 / 150)
    assert overlaps(a, np.array([[20.0, 20, 30, 30]]))[0, 0] == 0.0


def test_a_perfect_detection() -> None:
    assert ap([[[0, 0, 10, 10, 0.9]]], [[[0, 0, 10, 10]]]) == pytest.approx(1.0)


def test_a_false_positive_above_the_true_one_halves_ap() -> None:
    # normalized scores: the false positive 1, the true one 0; only the lowest threshold
    # reaches the true one, with precision 1/2 at recall 1
    preds = [[[100, 100, 10, 10, 0.9], [0, 0, 10, 10, 0.5]]]
    assert ap(preds, [[[0, 0, 10, 10]]]) == pytest.approx(0.5)


def test_a_missed_face_halves_ap() -> None:
    faces = [[[0, 0, 10, 10], [50, 50, 10, 10]]]
    assert ap([[[0, 0, 10, 10, 0.9]]], faces) == pytest.approx(0.5)


def test_faces_of_images_without_predictions_count() -> None:
    preds = [[[0, 0, 10, 10, 0.9]], []]
    assert ap(preds, [[[0, 0, 10, 10]], [[0, 0, 10, 10]]]) == pytest.approx(0.5)


def test_a_face_outside_the_subset_is_ignored() -> None:
    # the first prediction matches a face outside the subset: not a proposal, not a miss
    preds = [[[50, 50, 10, 10, 0.9], [0, 0, 10, 10, 0.5]]]
    faces = [[[0, 0, 10, 10], [50, 50, 10, 10]]]
    assert ap(preds, faces, keep=[[0]]) == pytest.approx(1.0)
    assert ap(preds, faces) == pytest.approx(1.0)
    assert ap(preds, faces, keep=[[1]]) == pytest.approx(1.0)


def test_a_face_is_found_once() -> None:
    preds = [[[0, 0, 10, 10, 0.9], [0, 0, 10, 10, 0.5]]]  # the second is a duplicate
    assert ap(preds, [[[0, 0, 10, 10]]]) == pytest.approx(1.0)


def test_scores_are_sorted_and_normalized_over_the_set() -> None:
    out = normalized([np.array([[0, 0, 1, 1, 0.2], [0, 0, 1, 1, 0.6]]), np.zeros((0, 5))])
    assert out[0][:, 4].tolist() == [1.0, 0.0]


def test_no_face_in_the_subset_gives_none() -> None:
    assert ap([[[0, 0, 10, 10, 0.9]]], [[[0, 0, 10, 10]]], keep=[[]]) is None


def test_score_detections_names_the_subsets() -> None:
    scores = score_detections(
        [[[0, 0, 10, 10, 0.9]]],
        [[[0, 0, 10, 10], [50, 50, 10, 10]]],
        {"easy": [[0]], "hard": [[0, 1]]},
        metrics=["ap", "ap@easy", "ap@hard"],
    )
    assert scores.values == pytest.approx({"ap": 0.5, "ap@easy": 1.0, "ap@hard": 0.5})
    assert scores.as_dict()["faces"] == 2


def test_resampled_ap_counts_images_by_weight() -> None:
    import numpy as np

    from tysirai.eval.metrics.detection import average_precision, image_curves, resampled_ap

    preds = [np.array([[0, 0, 10, 10, 0.9]]), np.array([[50, 50, 10, 10, 0.8]]), np.zeros((0, 5))]
    faces = [np.array([[0, 0, 10, 10]]), np.array([[0, 0, 10, 10]]), np.array([[5, 5, 9, 9]])]
    curves, counts = image_curves(preds, faces, None)
    weights = np.array([[1.0, 1, 1], [2, 0, 1], [0, 0, 1]])
    got = resampled_ap(curves, counts, weights)
    assert got[0] == pytest.approx(average_precision(preds, faces, None))
    twice = [preds[0], preds[0], preds[2]], [faces[0], faces[0], faces[2]]
    assert got[1] == pytest.approx(average_precision(*twice, None))
    assert got[2] == 0.0  # one face, no prediction
    assert np.isnan(resampled_ap(curves, counts, np.zeros((1, 3))))[0]  # no face drawn


def test_resampled_ap_of_no_image_is_undefined() -> None:
    import numpy as np

    from tysirai.eval.metrics.detection import image_curves, resampled_ap

    curves, counts = image_curves([], [], None, iou=0.5)
    values = resampled_ap(curves, counts, np.zeros((1, 0)))
    assert values.shape == (1,) and np.isnan(values[0])
