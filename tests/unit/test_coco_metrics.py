"""The COCO metrics of detection (#964): the values of `pycocotools`, and what `ap` of WIDER FACE
leaves out."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tysirai.eval.metrics.coco import METRICS, match, resampled
from tysirai.eval.metrics.detection import DetectionScores, score_detections
from tysirai.eval.protocol import Protocol, ProtocolError
from tysirai.runs.leaderboard import build

Boxes = list[list[float]]
NAMES = ("coco_ap", "coco_ap50", "coco_ap75", "coco_ar100")


def scenes(
    seed: int, n: int = 40, empty: float = 0.3, extra: float = 2.0, ties: bool = False
) -> tuple[list[Boxes], list[Boxes]]:
    """Predictions and faces of `n` images: moved copies of the faces, some twice, and boxes
    beside them. `empty`: the share of images without a face."""
    rng = np.random.default_rng(seed)
    predictions: list[Boxes] = []
    faces: list[Boxes] = []
    for _ in range(n):
        count = 0 if rng.random() < empty else int(rng.integers(1, 8))
        own = np.column_stack([rng.uniform(0, 100, (count, 2)), rng.uniform(5, 60, (count, 2))])
        found = [b + rng.normal(0, 3, 4) for b in own for _ in range(rng.integers(0, 3))]
        found += [rng.uniform(5, 60, 4) for _ in range(rng.poisson(extra))]
        scores = rng.random(len(found))
        if ties:
            scores = np.round(scores, 1)
        rows = [[*np.maximum(b, 0.5), s] for b, s in zip(found, scores, strict=True)]
        predictions.append([[float(v) for v in r] for r in rows])
        faces.append([[float(v) for v in b] for b in own])
    return predictions, faces


def values(predictions: list[Boxes], faces: list[Boxes], *names: str) -> dict[str, float | None]:
    return score_detections(predictions, faces, {}, metrics=names or NAMES).values


def official(predictions: list[Boxes], faces: list[Boxes]) -> dict[str, float]:
    """The same metrics by `pycocotools`, one category."""
    pytest.importorskip("pycocotools")
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    def data(boxes: list[Boxes]) -> Any:
        own = [(i, b) for i, image in enumerate(boxes) for b in image]
        made = COCO()
        made.dataset = {
            "images": [{"id": i} for i in range(len(boxes))],
            "categories": [{"id": 1}],
            "annotations": [
                {"id": k, "image_id": i, "category_id": 1, "bbox": b[:4], "area": b[2] * b[3],
                 "iscrowd": 0, "score": b[4] if len(b) > 4 else 1.0}
                for k, (i, b) in enumerate(own, 1)
            ],
        }  # fmt: skip
        made.createIndex()
        return made

    scorer = COCOeval(data(faces), data(predictions), "bbox")
    scorer.evaluate()
    scorer.accumulate()
    scorer.summarize()
    return dict(zip(NAMES, (scorer.stats[i] for i in (0, 1, 2, 8)), strict=True))


@pytest.mark.parametrize(
    "case",
    [
        {}, {"ties": True}, {"empty": 0.8}, {"empty": 0.0, "extra": 0.0},
        {"n": 4, "extra": 150.0}, {"n": 4, "extra": 150.0, "ties": True},  # over 100 in an image
    ],
)  # fmt: skip
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_values_are_those_of_pycocotools(case: dict[str, Any], seed: int) -> None:
    made = scenes(seed, **case)
    if "n" in case:
        assert max(map(len, made[0])) > 100
    assert values(*made) == pytest.approx(official(*made), abs=1e-12)


def test_a_box_exactly_at_the_limit_is_found() -> None:
    faces = [[[0.0, 0.0, 10.0, 10.0]]]
    half = [[[0.0, 0.0, 10.0, 5.0, 0.9]]]  # IoU 0.5; the pixels counted inclusively give 0.545
    found = values(half, faces)
    assert found == pytest.approx(official(half, faces))
    assert found["coco_ap50"] == 1.0 and found["coco_ap75"] == 0.0


def test_of_two_equal_overlaps_the_last_face_is_taken() -> None:
    faces = [[[0.0, 0.0, 10.0, 10.0], [4.0, 0.0, 10.0, 10.0]]]
    # the first prediction is as near to both; the second one finds the first face only
    predictions = [[[2.0, 0.0, 10.0, 10.0, 0.9], [0.0, 0.0, 10.0, 10.0, 0.8]]]
    found = values(predictions, faces)
    assert found == pytest.approx(official(predictions, faces))
    assert found["coco_ap50"] == 1.0
    turned = [faces[0][::-1]]
    assert values(predictions, turned) == pytest.approx(official(predictions, turned))
    assert values(predictions, turned)["coco_ap50"] != 1.0


def test_false_alarms_on_images_without_a_face_count() -> None:
    predictions, faces = scenes(0, empty=0.0)
    best = max(p[4] for image in predictions for p in image)  # the range of the scores stays
    alarms: list[Boxes] = [[[10.0 * k, 5.0, 50.0, 50.0, best] for k in range(50)]] * 40
    before = values(predictions, faces, "ap", "coco_ap50")
    after = values(predictions + alarms, faces + [[]] * 40, "ap", "coco_ap50")
    assert after["ap"] == before["ap"]  # as the evaluation of WIDER FACE
    assert before["coco_ap50"] is not None and after["coco_ap50"] is not None
    assert after["coco_ap50"] < before["coco_ap50"] / 5


def test_only_the_order_of_the_scores_counts() -> None:
    predictions, faces = scenes(1)
    want = values(predictions, faces)
    for change in (lambda s: s**100, lambda s: np.log(s / (1 - s)), lambda s: 500 * s - 3):
        moved = [[[*p[:4], float(change(p[4]))] for p in image] for image in predictions]
        assert values(moved, faces) == want


def test_sets_with_nothing_to_find_or_nothing_found() -> None:
    box = [[1.0, 1.0, 5.0, 5.0]]
    assert values([[[*box[0], 0.5]]], [[]]) == dict.fromkeys(NAMES)  # no face: undefined
    assert values([[]], [box]) == dict.fromkeys(NAMES, 0.0)
    assert values([], []) == dict.fromkeys(NAMES)


@pytest.mark.parametrize("metric", NAMES)
def test_a_resample_is_the_score_of_its_images(metric: str) -> None:
    predictions, faces = scenes(3, n=25)
    for image in predictions:  # equal scores in different images, none within an image
        for k, p in enumerate(image):
            p[4] = round(0.9 - k / 20, 2)
    rng = np.random.default_rng(0)
    weights = np.array([np.ones(25), *rng.multinomial(25, [1 / 25] * 25, size=20)])
    found = resampled(match(predictions, faces), metric, weights)
    for w, value in zip(weights.astype(int), found, strict=True):
        drawn = [i for i, k in enumerate(w) for _ in range(k)]
        copies = [predictions[i] for i in drawn], [faces[i] for i in drawn]
        assert value == pytest.approx(values(*copies)[metric], abs=1e-12)
    assert np.isnan(resampled(match(predictions, faces), metric, np.zeros((1, 25))))[0]


def test_equal_scores_in_an_image_hardly_change_a_resample() -> None:
    """The copies of a prediction are ranked next to each other, and not image after image."""
    predictions, faces = scenes(5, n=60)
    for image in predictions:
        for p in image:
            p[4] = round(p[4], 2)
    weights = np.random.default_rng(0).multinomial(60, [1 / 60] * 60, size=40)
    found = resampled(match(predictions, faces), "coco_ap", weights)
    drawn = [np.repeat(np.arange(60), w) for w in weights]
    whole = [values([predictions[i] for i in d], [faces[i] for i in d])["coco_ap"] for d in drawn]
    assert found == pytest.approx(np.array(whole, dtype=float), abs=1e-3)


def test_a_board_scores_a_run_again_whatever_its_order() -> None:
    """Equal scores are ranked in the order of the run; a board sorts the samples by their id."""
    predictions, faces = scenes(4, ties=True)
    ids = [f"{i:02d}" for i in np.random.default_rng(1).permutation(len(faces))]
    records = [
        {"sample_id": s, "prediction": p, "label": f}
        for s, p, f in zip(ids, predictions, faces, strict=True)
    ]
    by_id = sorted(records, key=lambda r: str(r["sample_id"]))
    other = values([r["prediction"] for r in by_id], [r["label"] for r in by_id])
    run: Any = SimpleNamespace(id="r", predictions=lambda name: records)
    want = values(predictions, faces)
    assert other != want  # the order matters here
    weights = np.random.default_rng(2).multinomial(40, [1 / 40] * 40, size=5)
    place = [ids.index(str(r["sample_id"])) for r in by_id]
    for name in NAMES:
        spec: Any = None
        found, (part,) = build._detection_curves("m", run, spec, ["A"], name, want[name])  # type: ignore[arg-type]
        assert found == [sorted(ids)]
        assert len(part[0]) == 40  # one row per image, which the bootstrap counts
        own = np.empty_like(weights)
        own[:, place] = weights  # the same images, in the order of the run
        assert build._resampled_ap(part, weights) == pytest.approx(
            resampled(match(predictions, faces), name, own)
        )


def test_scores_are_still_made_from_their_first_fields() -> None:
    scores = DetectionScores(3, 3, 1, {"ap": 1.0})  # as before the counts of false alarms
    assert scores.get("ap") == 1.0 and scores.images_without_face == 0


def test_the_run_says_what_ap_leaves_out() -> None:
    from tysirai.eval.scorers import SCORERS

    box = [1.0, 1.0, 5.0, 5.0]
    given = [[[*box, 0.5]], [[*box, 0.5], [*box, 0.4]], []], [[box], [], []]
    line = SCORERS["detection"].counted
    scores = score_detections(*given, {}, metrics=["ap"])
    assert scores.as_dict() == {
        "n": 3, "total": 3, "faces": 1, "images_without_face": 2, "predictions_without_face": 2,
        "ap": 1.0,
    }  # fmt: skip
    said = "3 images; 2 predictions on 2 images without a face are not in ap"
    assert line(scores, []) == said  # type: ignore[arg-type]
    only = score_detections(*given, {}, metrics=["coco_ap50"])
    assert line(only, []) == "3 images"  # type: ignore[arg-type]
    none = score_detections([[[*box, 0.5]], []], [[box], []], {}, metrics=["ap"])
    assert line(none, []) == "2 images"  # type: ignore[arg-type]


def test_a_protocol_takes_them_next_to_ap() -> None:
    spec = {
        "protocol": "protocol/2", "name": "toy/faces", "version": "v1", "title": "Toy faces",
        "task": "toy/detection", "inputs": {"images": "image"}, "target": "faces",
        "prediction": "boxes", "detection": {"scores": "scores", "valid": "valid"},
        "preprocessing": "none", "metrics": ["ap", "ap@big", *NAMES], "primary": "coco_ap",
        "groups": {"all": {"title": "All"}},
        "datasets": [{"name": "faces", "dataset": "lab/Faces@v1", "split": "test",
                      "group": "all"}],
    }  # fmt: skip
    protocol = Protocol.parse(spec)
    assert protocol.is_detection and protocol.subsets == ["big"]
    assert tuple(METRICS) == NAMES
    with pytest.raises(ProtocolError, match="coco_ap@big"):
        Protocol.parse({**spec, "metrics": ["coco_ap", "coco_ap@big"]})
