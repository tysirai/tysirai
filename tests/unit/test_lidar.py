"""Lidar scans to range images and back (#1006), on simulated scans: the description of the sensor
in a card, both nodes, the values that a sample gives, and a training and an evaluation."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pytest
import torch

from tysirai.catalog.cards import ArraySpec, LidarSensor
from tysirai.core.model import GraphModel
from tysirai.core.schema.graph import load_document
from tysirai.data.arrays import array_meaning, compare_meanings
from tysirai.nodes.lidar import check_sensors, from_range_image, model_meaning, to_range_image

FIELDS = ["x", "y", "z", "intensity", "ring"]
UNITS = {"x": "m", "y": "m", "z": "m", "intensity": None, "ring": None}
# uneven angles in the order of the lasers of an HDL-32E: a low one, then a high one
BEAMS = [-30.67, -9.33, -29.33, -8.0, -28.0, -6.66, -26.66, -5.33]
HEIGHTS = [0.0, 0.09, 0.0, 0.09, 0.0, 0.09, 0.0, 0.09]


def turned(yaw: float, pitch: float, move: tuple[float, float, float]) -> list[list[float]]:
    a, b = math.radians(yaw), math.radians(pitch)
    about_z = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    about_y = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    return np.column_stack([about_z @ about_y, move]).tolist()


def sensor(**change: Any) -> LidarSensor:
    given: dict[str, Any] = {
        "beams": BEAMS, "rows": {"field": "ring"}, "columns": 90, "azimuth": [180, -180],
        "range": [1, 70], "pose": turned(100, 5, (1.2, -0.3, 1.8)),
    }  # fmt: skip
    return LidarSensor.model_validate(given | change)


def random_image(rows: int, columns: int, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Two images with distances of 1 to 70 m and an intensity, and masks with empty pixels."""
    draw = torch.Generator().manual_seed(seed)
    mask = torch.rand(2, 1, rows, columns, generator=draw) < 0.7
    values = torch.rand(2, 2, rows, columns, generator=draw)
    values[:, 0] = 1 + 69 * values[:, 0]
    return values * mask, mask


SENSORS = {
    "ring": sensor(),
    "ring and heights": sensor(heights=HEIGHTS),
    "nearest": sensor(rows="nearest"),
    "nearest and heights": sensor(rows="nearest", heights=HEIGHTS),
    "even steps": sensor(rows="nearest", beams={"min": -25, "max": 3, "count": 64}),
    "counter-clockwise": sensor(azimuth=[-90, 270]),
    "in front": sensor(azimuth=[45, -45], rows="nearest"),
    "same frame": sensor(pose=None),
}


@pytest.mark.parametrize("name", SENSORS)
def test_an_image_comes_back_from_its_points(name: str) -> None:
    about = SENSORS[name]
    if name == "nearest and heights":  # near points of two blocks can lie on the same line
        about = about.model_copy(update={"range": [5, 70]})
    image, mask = random_image(len(about.angles()), about.columns)
    mask &= image[:, :1] >= about.range[0]  # type: ignore[index]
    image = image * mask
    back = from_range_image(image, mask, about, FIELDS[:4] + ["ring"] * (about.rows != "nearest"),
                            ["intensity"])  # fmt: skip
    fields = FIELDS if about.rows != "nearest" else FIELDS[:4]
    draw = torch.Generator().manual_seed(1)
    mixed = [s[torch.randperm(len(s), generator=draw)] for s in back["scans"]]
    again = to_range_image(mixed, about, fields, ["intensity"])
    assert torch.equal(again["mask"], mask)
    assert torch.allclose(again["image"], image, atol=2e-5)
    assert back["left_out"].tolist() == again["left_out"].tolist() == [0, 0]
    # the pixel of each point is the one it was made from
    straight = to_range_image(back["scans"], about, fields)
    assert all(map(torch.equal, straight["pixels"], back["pixels"]))


@pytest.mark.parametrize("name", SENSORS)
def test_a_point_moves_by_less_than_half_a_pixel(name: str) -> None:
    about = SENSORS[name].model_copy(update={"pose": None})
    draw = np.random.default_rng(0)
    angles, heights = np.array(about.angles()), about.heights or [0.0] * len(about.angles())
    ring = draw.integers(len(angles), size=3000)
    left, right = about.azimuth  # type: ignore[misc]
    azimuth = np.radians(draw.uniform(min(left, right), max(left, right), len(ring)))
    distance = draw.uniform(5, 69, len(ring))
    up = np.radians(angles[ring])
    flat = distance * np.cos(up)
    xyz = [flat * np.cos(azimuth), flat * np.sin(azimuth),
           distance * np.sin(up) + np.array(heights)[ring]]  # fmt: skip
    scan = torch.tensor(np.column_stack([*xyz, ring * 0.5, ring]), dtype=torch.float32)
    found = to_range_image([scan], about, FIELDS, ["intensity", "ring"])
    assert found["left_out"].tolist() == [0]
    kept = found["index"][0][found["mask"][0, 0]]
    back = from_range_image(found["image"], found["mask"], about, FIELDS, ["intensity", "ring"])
    points = back["scans"][0]
    assert torch.equal(points[:, 3:], scan[kept][:, 3:])  # the fields and the beam of the point
    half = math.radians(abs(right - left) / about.columns / 2)
    moved = (points[:, :3] - scan[kept][:, :3]).norm(dim=1)
    assert (moved <= torch.tensor(distance)[kept] * half + 1e-4).all()


def test_the_nearest_point_wins_whatever_the_order() -> None:
    about = sensor(pose=None, beams=[0, -10], azimuth=[180, -180], columns=4)
    # column 1 is the direction from +90 to 0 degrees: far, near, near again, near with less
    scan = torch.tensor(
        [[9, 9, 0, 1, 0], [3, 3, 0, 5, 0], [3, 3, 0, 2, 0], [3, 3, 0, 7, 0]], dtype=torch.float32
    )
    for order in ([0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]):
        found = to_range_image([scan[order]], about, FIELDS, ["intensity"])
        assert found["mask"][0, 0].tolist() == [[False, True, False, False], [False] * 4]
        assert found["image"][0, :, 0, 1].tolist() == pytest.approx([18**0.5, 2])
        assert found["image"][0, :, 0, 0].tolist() == [0, 0]
        assert found["index"][0, 0].tolist() == [-1, order.index(2), -1, -1]
        assert found["pixels"][0].tolist() == [1, 1, 1, 1]  # all four get the label of the pixel


def test_the_seam_and_the_direction() -> None:
    about = sensor(pose=None, beams=[0, -10], columns=4)
    around = [[-5, 0.01], [-5, 0.0], [-5, -0.0], [-5, -0.01], [5, 0.01], [5, -0.01]]
    scan = torch.tensor([[x, y, 0, 0, 0] for x, y in around], dtype=torch.float32)
    clockwise = to_range_image([scan], about, FIELDS)["pixels"][0].tolist()
    assert clockwise[0] == 0 and clockwise[3:] == [3, 1, 2]  # left of the car is on the left
    assert set(clockwise[1:3]) <= {0, 3}
    other = about.model_copy(update={"azimuth": [-180, 180]})
    assert to_range_image([scan], other, FIELDS)["pixels"][0].tolist()[3:] == [0, 2, 1]
    front = about.model_copy(update={"azimuth": [45, -45]})
    found = to_range_image([scan], front, FIELDS)
    assert found["pixels"][0].tolist() == [-1, -1, -1, -1, 1, 2]
    assert found["left_out"].tolist() == [4]


def test_points_outside_are_left_out_and_counted() -> None:
    about = sensor(pose=None, beams=[10, 0, -20], rows="nearest", columns=4)

    def at(angle: float, distance: float) -> list[float]:
        a = math.radians(angle)
        return [distance * math.cos(a), 1e-3, distance * math.sin(a), 0]

    # half a step above the highest beam is 15 degrees, below the lowest one -30 degrees
    given = [at(14.9, 5), at(15.1, 5), at(-29.9, 5), at(-30.1, 5), at(4.9, 5), at(5.1, 5),
             at(0, 0.5), at(0, 71), [0, 0, 0, 0], [math.nan, 0, 0, 0]]  # fmt: skip
    found = to_range_image([torch.tensor(given)], about, FIELDS[:4])
    rows = [int(p) // 4 if p >= 0 else -1 for p in found["pixels"][0]]
    assert rows == [0, -1, 2, -1, 1, 0, -1, -1, -1, -1]
    assert found["left_out"].tolist() == [6]


def test_a_generated_image_with_wrong_distances() -> None:
    about = sensor(pose=None, beams=[0, -10], columns=4)
    image = torch.tensor([[[[5, 0.2, 100, math.nan], [6, 7, 0, -3]]]], requires_grad=True)
    mask = torch.tensor([[[[True] * 4, [True, False, True, True]]]])
    found = from_range_image(image, mask, about, FIELDS[:3])
    assert [len(s) for s in found["scans"]] == [2] and found["left_out"].tolist() == [5]
    found["scans"][0].sum().backward()  # a loss on the points reaches the image
    assert image.grad is not None and image.grad[0, 0, 0, 0] != 0


def test_half_precision_gives_float32_points() -> None:
    about = sensor(pose=None)
    image, mask = random_image(8, 90)
    found = from_range_image(image.half(), mask, about, FIELDS, ["intensity"])
    assert found["scans"][0].dtype == torch.float32


def test_a_batch_gives_the_same_as_single_scans() -> None:
    about = SENSORS["nearest and heights"]
    scans = [
        torch.randn(n, 4, generator=torch.Generator().manual_seed(n)) * 20 for n in (500, 0, 9)
    ]
    batch = to_range_image(scans, about, FIELDS[:4], ["intensity"], columns=33)
    assert batch["image"].shape == (3, 2, 8, 33)
    for i, scan in enumerate(scans):
        one = to_range_image([scan], about, FIELDS[:4], ["intensity"], columns=33)
        assert torch.equal(one["image"][0], batch["image"][i])
        assert torch.equal(one["pixels"][0], batch["pixels"][i])
    none = to_range_image([], about, FIELDS[:4], ["intensity"])
    assert none["image"].shape == (0, 2, 8, 90)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("name", SENSORS)
def test_the_gpu_gives_the_same(name: str) -> None:
    about = SENSORS[name]
    draw = torch.Generator().manual_seed(0)
    scan = torch.randn(20000, 5, generator=draw) * torch.tensor([20.0, 20, 3, 1, 1])
    scan[:, 4] = torch.randint(len(about.angles()), (len(scan),), generator=draw)
    cpu = to_range_image([scan], about, FIELDS, ["intensity"])
    gpu = to_range_image([scan.cuda()], about, FIELDS, ["intensity"])
    assert torch.equal(gpu["index"].cpu(), cpu["index"])
    assert torch.allclose(gpu["image"].cpu(), cpu["image"])
    fields = FIELDS if about.rows != "nearest" else FIELDS[:4]
    back = [from_range_image(f["image"], f["mask"], about, fields, ["intensity"])
            for f in (cpu, gpu)]  # fmt: skip
    assert torch.allclose(back[1]["scans"][0].cpu(), back[0]["scans"][0], atol=1e-5)


@pytest.mark.parametrize(
    ("change", "words"),
    [
        ({"beams": None}, "beams: needed here or in per_sample"),
        ({"beams": [1, 1]}, "same angle"),
        ({"beams": [100]}, "beams"),
        ({"beams": {"min": 3, "max": -3, "count": 4}}, "min must be below max"),
        ({"beams": [1], "rows": "nearest"}, "nearest needs two beams"),
        ({"heights": [0.1]}, "1 values for 8 beams"),
        ({"azimuth": [0, 0]}, "azimuth"),
        ({"azimuth": [180, -181]}, "at most 360"),
        ({"range": [5, 2]}, "range"),
        ({"range": [-1, 2]}, "range"),
        ({"columns": 0}, "columns"),
        ({"pose": [[1, 0, 0, 0], [0, 1, 0, 0]]}, "pose"),
        ({"pose": [[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]}, "pose"),
        ({"pose": [[-1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]}, "pose"),  # a mirror
        ({"per_sample": {"beams": "b"}}, "given here and in per_sample"),
        ({"per_sample": {"columns": "b"}}, "per_sample"),
        ({"beam": [1]}, "beam"),
    ],
)
def test_a_wrong_description_is_refused(change: dict[str, Any], words: str) -> None:
    with pytest.raises(ValueError, match=words):
        sensor(**change)


POINTS = {"shape": [None, 5], "stored": "float32", "fields": UNITS}
WAYMO = {
    "shape": [2, 8, None, 2],
    "stored": "float32",
    "fields": {"range": "m", "intensity": None},
}


def test_the_sensor_in_a_card() -> None:
    about = sensor().model_dump()
    assert "sensor" not in ArraySpec.model_validate(POINTS).model_dump(mode="json")
    kept = ArraySpec.model_validate({**POINTS, "sensor": about}).model_dump(mode="json")
    assert kept["sensor"] == about and "heights" not in kept["sensor"]
    image = {k: v for k, v in about.items() if k != "rows"}
    assert ArraySpec.model_validate({**WAYMO, "sensor": image}).sensor is not None
    for spec, given, words in (
        (POINTS, image, "rows: needed"),
        (POINTS, about | {"rows": {"field": "line"}}, "'line' is not one"),
        (POINTS, about | {"rows": {"field": "x"}}, "'x' is not one"),
        ({**POINTS, "fields": UNITS | {"y": "cm"}}, about, "y must be in m, not 'cm'"),
        ({"shape": [None, 1], "stored": "float32", "fields": {"range": "m"}}, image, "a scan has"),
        ({"shape": [None], "stored": "float32"}, about, "a scan has"),
        (WAYMO, about, "has its rows already"),
        ({**WAYMO, "shape": [2, 9, 90, 2]}, image, "beams: 8, but the shape has 9"),
        ({**WAYMO, "shape": [2, 8, 91, 2]}, image, "columns: 90, but the shape has 91"),
    ):
        with pytest.raises(ValueError, match=words):
            ArraySpec.model_validate({**spec, "sensor": given})


def test_the_values_that_a_sample_gives() -> None:
    about = sensor(beams=None, azimuth=None, pose=None, rows="nearest",
                   per_sample={"beams": "b", "azimuth": "a", "pose": "p"})  # fmt: skip
    whole = [
        {"beams": [5, 0, -5], "azimuth": [180 - yaw, -180 - yaw], "pose": turned(yaw, 0, (1, 2, 3))}
        for yaw in (0.0, 148.0)
    ]
    image, mask = random_image(3, 90)
    args = {"sensor": about.model_dump(), "fields": FIELDS[:4], "channels": ["intensity"]}
    model = GraphModel({
        "schema": "graph/1",
        "nodes": {
            "back": {"type": "lidar.FromRangeImage@1", "args": args,
                     "inputs": {"image": "image", "mask": "mask",
                                "sensors": "sensors"}},
            "to": {"type": "lidar.ToRangeImage@1", "args": args,
                   "inputs": {"scans": "back:scans", "sensors": "sensors"}},
        },
        "inputs": {"image": "tensor", "mask": "tensor", "sensors": "text"},
        "outputs": {"image": "to:image", "scans": "back:scans"},
    })  # fmt: skip
    texts = [json.dumps(v) for v in whole]
    found = model(image=image, mask=mask, sensors=texts)
    assert torch.allclose(found["image"], image, atol=2e-5)
    # the turn of the sensor in the car is taken from the azimuth: forward stays in the middle
    middle = [s[p % 90 == 45] for s, p in zip(found["scans"], from_range_image(
        image, mask, about, FIELDS[:3], ["intensity"], texts)["pixels"], strict=True)]  # fmt: skip
    assert all(len(s) and (s[:, 0] > 1).all() for s in middle)
    for wrong, words in (
        (None, "each of the 2 scans gives"),
        (whole[:1], "got 1"),
        ([{"beams": [1, 0, -1]}] * 2, "the sensor needs"),
        ([{**whole[0], "pose": None}] * 2, r"no value for \['pose'\]"),
        ([{**whole[0], "beams": [1, 1, 0]}] * 2, "same angle"),
    ):
        with pytest.raises(ValueError, match=words):
            from_range_image(image, mask, about, FIELDS[:3], ["intensity"], wrong)
    with pytest.raises(ValueError, match="no per_sample"):
        to_range_image([torch.zeros(1, 5)], sensor(), FIELDS, sensors=[whole[0]])


def test_the_formulas_of_the_waymo_paper() -> None:
    """A stored range image of Waymo, against the definitions of the paper (arXiv 1912.04838,
    Section 3): row 0 is the highest beam, the left edge is behind the car and the middle is its
    front, `azimuth = atan2(y, x)` in the frame of the lidar, whose pose is in the car."""
    pose = np.array(turned(148, 2, (1.4, 0.1, 2.2)))
    yaw = math.atan2(pose[1, 0], pose[0, 0])
    beams, columns = np.linspace(-17.6, 2.4, 64), 265
    about = LidarSensor(beams=beams.tolist(), columns=columns, range=[0, 75], pose=pose.tolist(),
                        azimuth=[180 - math.degrees(yaw), -180 - math.degrees(yaw)])  # fmt: skip
    image, mask = random_image(64, columns)
    found = from_range_image(image, mask, about, ["x", "y", "z"], ["intensity"])
    row, column = np.nonzero(mask[0, 0].numpy())
    distance = image[0, 0].double().numpy()[row, column]
    up = np.radians(beams[::-1][row])
    azimuth = math.pi - 2 * math.pi * (column + 0.5) / columns - yaw
    xyz = distance * [np.cos(up) * np.cos(azimuth), np.cos(up) * np.sin(azimuth), np.sin(up)]
    want = (pose[:, :3] @ xyz).T + pose[:, 3]
    assert np.abs(found["scans"][0].numpy() - want).max() < 1e-5


def test_a_rounded_pose_loses_no_point() -> None:
    """A published rotation is not exactly one; the way back takes its transpose."""
    exact = np.array(turned(100, 5, (1.2, -0.3, 1.8)))
    rough = np.column_stack([exact[:, :3] * 1.0003, exact[:, 3]]).tolist()
    about = sensor(pose=rough)
    image, mask = random_image(8, 90)
    image[:, 0] = 70.0 * mask[:, 0]  # at the end of the range
    scans = from_range_image(image, mask, about, FIELDS, ["intensity"])["scans"]
    again = to_range_image(scans, about, FIELDS, ["intensity"])
    assert torch.equal(again["mask"], mask) and again["left_out"].tolist() == [0, 0]
    assert torch.allclose(again["image"], image, atol=2e-5)


@pytest.mark.parametrize("kind", ["lidar.ToRangeImage@1", "lidar.ToRangeImage"])
def test_the_record_has_the_sensor_of_the_node(kind: str) -> None:
    args = {"sensor": sensor().model_dump(), "fields": FIELDS}
    document = load_document({
        "schema": "graph/1", "inputs": {"x": "tensor"}, "outputs": {"image": "to:image"},
        "nodes": {"to": {"type": kind, "args": args, "inputs": {"scans": "x"}}},
    })  # fmt: skip
    changed = {**POINTS, "sensor": sensor(beams=[*BEAMS[:-1], 3]).model_dump()}
    card = ArraySpec.model_validate(changed)  # the card was changed after the training
    assert model_meaning(document, card)["sensor"]["beams"] == BEAMS
    with pytest.raises(ValueError, match=r"nodes\.to\.args\.sensor: \['beams'\] differ"):
        check_sensors(document, card, "'lidar' of D")
    with pytest.raises(ValueError, match="the card does not describe the sensor of 'lidar' of D"):
        check_sensors(document, ArraySpec.model_validate(POINTS), "'lidar' of D")
    check_sensors(document, ArraySpec.model_validate({**POINTS, "sensor": args["sensor"]}), "D")


def test_wrong_input_of_the_functions() -> None:
    scan, about = torch.ones(3, 5), sensor()
    image, mask = random_image(8, 90)
    for call, words in (
        (lambda: to_range_image([scan], about, FIELDS[:4]), "no 'ring'"),
        (lambda: to_range_image([scan], about, FIELDS[1:]), r"\['x'\] are missing"),
        (lambda: to_range_image([scan], about, [*FIELDS, "x"]), "given twice"),
        (lambda: to_range_image([scan], about, FIELDS, ["speed"]), "speed"),
        (lambda: to_range_image([scan[:, :4]], about, FIELDS), r"scan 0 has shape \(3, 4\)"),
        (lambda: to_range_image([scan * 8], about, FIELDS), "scan 0: a ring number is not one"),
        (lambda: to_range_image([scan * 0.5], about, FIELDS), "a ring number is not one"),
        (lambda: to_range_image([scan], sensor(rows=None), FIELDS), "rows is needed"),
        (lambda: from_range_image(image, mask, about, FIELDS), "not channels of the image"),
        (lambda: from_range_image(image, mask, about, FIELDS[:3]), "image has shape"),
        (lambda: to_range_image([scan], about, FIELDS, ["x"]), "position of a point"),
        (lambda: from_range_image(image, mask, about, [*FIELDS, "t"], ["intensity"]), "'t'"),
        (lambda: from_range_image(image, mask.float(), about, FIELDS, ["intensity"]), "not bool"),
        (lambda: from_range_image(image[:, :, 1:], mask[:, :, 1:], about, FIELDS, ["intensity"]),
         "7 rows, the sensor 8 beams"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=words):
            call()


def test_another_sensor_than_that_of_the_training() -> None:
    spec = ArraySpec.model_validate({**POINTS, "sensor": sensor().model_dump()})
    trained = array_meaning(spec)

    def compared(**change: Any) -> tuple[list[str], list[str]]:
        given = {**POINTS, "sensor": sensor(**change).model_dump()}
        return compare_meanings(trained, array_meaning(ArraySpec.model_validate(given)))

    assert compared(columns=1000, range=[2, 50]) == ([], [])  # a choice of the image
    assert compared(beams=[*BEAMS[:-1], 3])[0] == ["beams of the sensor differ"]
    assert compared(pose=None)[0] == ["pose of the sensor differ"]
    without = array_meaning(ArraySpec.model_validate(POINTS))
    assert compare_meanings(trained, without)[0] == ["the card does not describe the sensor"]
    assert compared(heights=[0.0] * 8) == ([], [])  # the default
    assert compared(heights=HEIGHTS)[0] == ["heights of the sensor differ"]
    points = {"schema": "graph/1", "inputs": {"x": "tensor"}, "outputs": {"cls:logits": "h:logits"},
              "nodes": {"h": {"type": "cls.LinearHead@1", "inputs": {"features": "x"},
                              "args": {"in_features": 5, "num_classes": 2}}}}  # fmt: skip
    of_points = model_meaning(load_document(points), spec)  # a model that reads the points
    assert of_points == without and compare_meanings(of_points, trained) == ([], [])
