"""Lidar scans to range images and back (#1006).

A range image has one row per beam, the highest beam on top, and one column per direction. The
first channel is the distance in metres, the others are fields of the points.

1. `lidar.ToRangeImage@1`: scans `(N, F)` to images `(B, C, H, W)`, a mask of the pixels with a
   point, and the pixel of each point.
2. `lidar.FromRangeImage@1`: images and masks to scans.

Both read the description of the lidar that the dataset card gives (`samples.arrays.<medium>.
sensor`, `tysirai.catalog.cards.LidarSensor`), and both use the center of a pixel, so the way back
has no shift. `to_range_image` and `from_range_image` do the same without a graph.

The nearest point wins in a pixel. A point outside the field of view or the range is left out and
counted. Nothing is filled or scaled.

Built on: torch.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from tysirai.catalog.cards import ArraySpec, LidarSensor, RingField
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.schema.graph import GraphDocument
from tysirai.core.types import Port, Tensor, Text, register_tag
from tysirai.data.arrays import array_meaning, sensor_meaning

__all__ = [
    "FromRangeImage",
    "ToRangeImage",
    "check_sensors",
    "from_range_image",
    "lidar_sensors",
    "model_meaning",
    "to_range_image",
]

XYZ = ("x", "y", "z")
SCANS = register_tag("point-cloud")
ROUNDING = 1e-6
"""Relative tolerance at the limits, so that a point made from a pixel goes back into it."""


@dataclass
class _Lidar:
    """A sensor as tensors, with one entry per row of the image."""

    angles: torch.Tensor
    """In radians, from the highest beam down."""
    heights: torch.Tensor
    beam: torch.Tensor
    """The position in `beams` of each row."""
    row: torch.Tensor
    """The row of each position in `beams`."""
    left: float
    span: float
    """Signed: negative for a turn that is clockwise from above."""
    near: float
    far: float
    columns: int
    pose: torch.Tensor | None


def _lidar(sensor: LidarSensor, columns: int | None, device: torch.device) -> _Lidar:
    # float64, so that the pixel does not depend on the device; MPS has none
    real = torch.float32 if device.type == "mps" else torch.float64
    angles = sensor.angles()
    order = sorted(range(len(angles)), key=lambda i: -angles[i])
    row = torch.empty(len(order), dtype=torch.long)
    row[order] = torch.arange(len(order))
    heights = sensor.heights or [0.0] * len(angles)
    assert sensor.azimuth is not None and sensor.range is not None  # checked by LidarSensor
    left, right = sensor.azimuth
    return _Lidar(
        angles=torch.tensor([math.radians(angles[i]) for i in order], dtype=real, device=device),
        heights=torch.tensor([heights[i] for i in order], dtype=real, device=device),
        beam=torch.tensor(order, device=device),
        row=row.to(device),
        left=left,
        span=right - left,
        near=sensor.range[0],
        far=sensor.range[1],
        columns=columns or sensor.columns,
        pose=None if sensor.pose is None else _exact(sensor.pose).to(device, real),
    )


def _exact(pose: list[list[float]]) -> torch.Tensor:
    """The pose with the nearest true rotation: published poses are rounded, and the way back
    takes the transpose as the inverse."""
    found = torch.tensor(pose, dtype=torch.float64)
    left, _, right = torch.linalg.svd(found[:, :3])
    return torch.cat([left @ right, found[:, 3:]], dim=1)


def _in_range(distance: torch.Tensor, lidar: _Lidar) -> torch.Tensor:
    """False for a distance that is not a number, too."""
    near, far = lidar.near * (1 - ROUNDING), lidar.far * (1 + ROUNDING)
    return (distance > 0) & (distance >= near) & (distance <= far)


def _nearest_row(
    flat: torch.Tensor, z: torch.Tensor, lidar: _Lidar
) -> tuple[torch.Tensor, torch.Tensor]:
    """The row of the beam with the nearest angle, and whether the point is not above the first
    or below the last one by more than half a step.

    shortcut: one search per start height, so 64 heights cost 64 searches; look only at the
    neighbors of the row of the mean height when this is too slow."""
    row = torch.zeros_like(flat, dtype=torch.long)
    best = torch.full_like(flat, torch.inf)
    for height in lidar.heights.unique():
        rows = (lidar.heights == height).nonzero()[:, 0].flip(0)  # angles going up
        angles = lidar.angles[rows]
        angle = torch.atan2(z - height, flat)
        found = torch.searchsorted((angles[1:] + angles[:-1]) / 2, angle)
        gap = (angle - angles[found]).abs()
        row = torch.where(gap < best, rows[found], row)
        best = torch.minimum(gap, best)
    angle = torch.atan2(z - lidar.heights[row], flat)
    top, low = lidar.angles[0], lidar.angles[-1]
    above = top + (top - lidar.angles[1]) / 2 + ROUNDING
    below = low - (lidar.angles[-2] - low) / 2 - ROUNDING
    return row, (angle <= above) & (angle >= below)


def _pixels(
    points: torch.Tensor, ring: torch.Tensor | None, lidar: _Lidar
) -> tuple[torch.Tensor, torch.Tensor]:
    """The pixel of each point `(x, y, z)`, `row * columns + column` or -1, and its distance."""
    xyz = points.to(lidar.angles.dtype)
    if lidar.pose is not None:
        xyz = (xyz - lidar.pose[:, 3]) @ lidar.pose[:, :3]
    x, y, z = xyz.unbind(1)
    flat = torch.hypot(x, y)
    if ring is None:
        row, seen = _nearest_row(flat, z, lidar)
    else:
        beams = len(lidar.row)
        if not ((ring >= 0) & (ring < beams) & (ring == ring.round())).all():
            raise ValueError(f"a ring number is not one of the {beams} beams (0 to {beams - 1})")
        row = lidar.row[ring.long()]
        seen = torch.ones_like(row, dtype=torch.bool)
    distance = torch.hypot(flat, z - lidar.heights[row])
    turned = torch.rad2deg(torch.atan2(y, x)) - lidar.left
    turned = (turned if lidar.span > 0 else -turned) % 360
    width = abs(lidar.span)
    seen = seen & _in_range(distance, lidar) & ((turned < width) | (width == 360))
    column = (turned.nan_to_num() / width * lidar.columns).long()
    # rounding can give the number of columns: the seam of a full turn, else the last column
    column = torch.where(column < lidar.columns, column, 0 if width == 360 else lidar.columns - 1)
    return torch.where(seen, row * lidar.columns + column, -1), distance


def _winners(
    pixel: torch.Tensor, distance: torch.Tensor, points: torch.Tensor, size: int
) -> torch.Tensor:
    """The point of each pixel, -1 for none: the nearest one, and among equally near ones the one
    with the smallest values, so that the order of the points does not matter."""
    keep = (pixel >= 0).nonzero()[:, 0]
    for key in (distance, *points.unbind(1)):
        value, where = key[keep].nan_to_num(), pixel[keep]
        low = value.new_full((size,), torch.inf).scatter_reduce_(0, where, value, "amin")
        keep = keep[value == low[where]]
        if len(keep) == int((low < torch.inf).sum()):  # one point per pixel is left
            break
    winner = torch.full((size,), len(points), device=points.device)
    winner.scatter_reduce_(0, pixel[keep], keep, "amin")
    return torch.where(winner == len(points), -1, winner)


def _sensors(
    sensor: LidarSensor, given: Sequence[str | Mapping[str, Any]] | None, count: int
) -> list[LidarSensor]:
    """The sensor of each scan of a batch, with what the sample says of it."""
    if sensor.per_sample is None:
        if given is not None:
            raise ValueError("sensors: the description of the sensor has no per_sample")
        return [sensor] * count
    if given is None or len(given) != count:
        raise ValueError(
            f"sensors: each of the {count} scans gives {sorted(sensor.per_sample)}; "
            f"got {'none' if given is None else len(given)}"
        )
    return [sensor.filled(json.loads(v) if isinstance(v, str) else dict(v)) for v in given]


def to_range_image(
    scans: Sequence[torch.Tensor] | torch.Tensor,
    sensor: LidarSensor,
    fields: Sequence[str],
    channels: Sequence[str] = (),
    columns: int | None = None,
    sensors: Sequence[str | Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The range images of `scans`, tensors `(N, F)` with the values `fields`:

    - `image` `(B, 1 + len(channels), H, W)`: the distance in metres, then the fields `channels`;
      0 in an empty pixel;
    - `mask` `(B, 1, H, W)`: True where a pixel has a point;
    - `index` `(B, H, W)`: the point in each pixel, or -1, to bring labels of points to the image;
    - `pixels`, one `(N,)` per scan: the pixel of each point, `row * W + column`, or -1 for a
      point that is left out, to bring labels of pixels to the points;
    - `left_out` `(B,)`: the points outside the field of view or the range.

    `columns` replaces the width of the sensor. `sensors` has the values of `per_sample` of each
    scan, as a dict or as JSON."""
    _check_fields(fields, channels)
    if gone := [c for c in channels if c not in fields]:
        raise ValueError(f"channels: {gone} are not fields of the points")
    if sensor.rows is None:
        raise ValueError("sensor.rows is needed: it says how a point gets its row")
    ring = _ring(sensor)
    if ring is not None and ring not in fields:
        raise ValueError(f"fields: {list(fields)} has no {ring!r}, the row of a point")
    where, chosen = [fields.index(f) for f in XYZ], [fields.index(c) for c in channels]
    images, winners, pixels = [], [], []
    for i, (scan, one) in enumerate(zip(scans, _sensors(sensor, sensors, len(scans)), strict=True)):
        if scan.dim() != 2 or scan.shape[1] != len(fields):
            raise ValueError(f"scan {i} has shape {tuple(scan.shape)}, not (N, {len(fields)})")
        lidar = _lidar(one, columns, scan.device)
        rows = len(lidar.angles)
        try:
            pixel, distance = _pixels(
                scan[:, where], None if ring is None else scan[:, fields.index(ring)], lidar
            )
        except ValueError as exc:
            raise ValueError(f"scan {i}: {exc}") from exc
        winner = _winners(pixel, distance, scan, rows * lidar.columns)
        full = winner >= 0
        values = torch.cat([distance[:, None].to(scan.dtype), scan[:, chosen]], dim=1)
        image = values.new_zeros((len(winner), values.shape[1]))
        image[full] = values[winner[full]]
        images.append(image.T.reshape(-1, rows, lidar.columns))
        winners.append(winner.reshape(rows, lidar.columns))
        pixels.append(pixel)
    if len({image.shape for image in images}) > 1:
        raise ValueError("the sensors of a batch have different numbers of beams")
    if images:
        image, index = torch.stack(images), torch.stack(winners)
    else:
        size = (len(sensor.angles()), columns or sensor.columns)
        image = torch.zeros((0, 1 + len(channels), *size))
        index = torch.zeros((0, *size), dtype=torch.long)
    left_out = torch.tensor(
        [int((p < 0).sum()) for p in pixels], dtype=torch.long, device=image.device
    )
    return {
        "image": image,
        "mask": (index >= 0)[:, None],
        "index": index,
        "pixels": pixels,
        "left_out": left_out,
    }


def from_range_image(
    image: torch.Tensor,
    mask: torch.Tensor,
    sensor: LidarSensor,
    fields: Sequence[str],
    channels: Sequence[str] = (),
    sensors: Sequence[str | Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """The scans of range images `(B, 1 + len(channels), H, W)` with the masks `(B, 1, H, W)`:

    - `scans`, one `(N, len(fields))` per image: a point at the center of each pixel of the mask,
      row by row. A field is `x`, `y`, `z`, one of `channels`, or the ring number of the sensor;
    - `pixels`, one `(N,)` per image: the pixel of each point, `row * W + column`;
    - `left_out` `(B,)`: the pixels of the mask whose distance is outside the range or not a
      number, for example of a generated image.

    The distance and the channels keep their gradient. The width is that of the image."""
    _check_fields(fields, channels)
    ring = _ring(sensor)
    if gone := [f for f in fields if f not in (*XYZ, *channels, ring)]:
        raise ValueError(f"fields: {gone} are not channels of the image")
    if image.dim() != 4 or image.shape[1] != 1 + len(channels):
        raise ValueError(
            f"image has shape {tuple(image.shape)}, not (B, {1 + len(channels)}, H, W)"
        )
    if mask.dtype != torch.bool or mask.shape != (len(image), 1, *image.shape[2:]):
        raise ValueError(
            f"mask is {mask.dtype} {tuple(mask.shape)}, not bool "
            f"{(len(image), 1, *image.shape[2:])}"
        )
    kind = torch.promote_types(image.dtype, torch.float32)  # half precision is 3 cm at 60 m
    height, width = image.shape[2:]
    scans, pixels, left_out = [], [], []
    for one, full, about in zip(
        image, mask[:, 0], _sensors(sensor, sensors, len(image)), strict=True
    ):
        lidar = _lidar(about, width, image.device)
        if len(lidar.angles) != height:
            raise ValueError(f"the image has {height} rows, the sensor {len(lidar.angles)} beams")
        good = full & _in_range(one[0].to(lidar.angles.dtype), lidar)
        row, column = good.nonzero().unbind(1)
        values = one[:, row, column]
        distance = values[0].to(lidar.angles.dtype)
        center = column.to(distance.dtype) + 0.5
        azimuth = torch.deg2rad(lidar.left + center / width * lidar.span)
        flat = distance * lidar.angles[row].cos()
        xyz = torch.stack(
            [
                flat * azimuth.cos(),
                flat * azimuth.sin(),
                distance * lidar.angles[row].sin() + lidar.heights[row],
            ],
            dim=1,
        )
        if lidar.pose is not None:
            xyz = xyz @ lidar.pose[:, :3].T + lidar.pose[:, 3]
        known = {
            **dict(zip(XYZ, xyz.unbind(1), strict=True)),
            **dict(zip(channels, values[1:], strict=True)),
        }
        if ring is not None:
            known.setdefault(ring, lidar.beam[row])
        scans.append(torch.stack([known[f].to(kind) for f in fields], dim=1))
        pixels.append(row * width + column)
        left_out.append(full.sum() - good.sum())
    counts = torch.stack(left_out) if left_out else torch.zeros(0, dtype=torch.long)
    return {"scans": scans, "pixels": pixels, "left_out": counts}


def lidar_sensors(document: GraphDocument) -> dict[str, LidarSensor]:
    """The sensor of each lidar node of a graph, by the name of the node."""
    types = ("lidar.ToRangeImage", "lidar.FromRangeImage")
    return {
        name: LidarSensor.model_validate(node.args["sensor"])
        for name, node in document.nodes.items()
        if node.type.partition("@")[0] in types
    }


def check_sensors(document: GraphDocument, spec: ArraySpec, what: str) -> None:
    """Raise `ValueError` when a lidar node of a graph has another sensor than the card, whose
    `spec` describes the scans `what`, or when the card does not describe it."""
    for name, sensor in lidar_sensors(document).items():
        where = f"nodes.{name}.args.sensor"
        if spec.sensor is None:
            raise ValueError(f"{where}: the card does not describe the sensor of {what}")
        node, card = sensor_meaning(sensor), sensor_meaning(spec.sensor)
        if wrong := [key for key in card if card[key] != node[key]]:
            raise ValueError(f"{where}: {wrong} differ from the sensor of {what} in the card")


def model_meaning(document: GraphDocument, spec: ArraySpec) -> dict[str, Any]:
    """`array_meaning` of the training data of a graph, with the sensor of its lidar node. A graph
    without one has no sensor: a model of points can read those of any lidar."""
    found = array_meaning(spec.model_copy(update={"sensor": None}))
    sensors = list(lidar_sensors(document).values())
    return {**found, "sensor": sensor_meaning(sensors[0])} if sensors else found


def _ring(sensor: LidarSensor) -> str | None:
    return sensor.rows.field if isinstance(sensor.rows, RingField) else None


def _check_fields(fields: Sequence[str], channels: Sequence[str]) -> None:
    if gone := [f for f in XYZ if f not in fields]:
        raise ValueError(f"fields: {gone} are missing in {list(fields)}")
    for name, given in (("fields", fields), ("channels", channels)):
        if len(set(given)) != len(given):
            raise ValueError(f"{name}: a name is given twice in {list(given)}")
    if wrong := [c for c in channels if c in XYZ]:
        raise ValueError(f"channels: {wrong} are the position of a point, which the pixel gives")


def _size(args: Mapping[str, Any]) -> tuple[str | int, str | int]:
    """The rows and the columns of the image, as far as the arguments fix them."""
    sensor = LidarSensor.model_validate(args.get("sensor"))
    return len(sensor.angles()) or "H", args.get("columns") or sensor.columns


@register_node("lidar.ToRangeImage@1")
class ToRangeImage(Node):
    """Scans of points to range images (`to_range_image`). `sensor` is the description in the
    dataset card, `fields` the names of the values of a point, `channels` the fields that follow
    the distance in the image, and `columns` another width than that of the sensor. The input
    `sensors` has the values that each sample gives (`per_sample`), one JSON object per scan."""

    inputs: ClassVar[dict[str, Port]] = {
        "scans": Tensor("B", "N", "F", dtype="float32"),
        "sensors": Text("B", optional=True),
    }
    outputs: ClassVar[dict[str, Port]] = {
        "image": Tensor("B", "C", "H", "W", dtype="float32", semantic="image"),
        "mask": Tensor("B", 1, "H", "W", dtype="bool"),
        "index": Tensor("B", "H", "W", dtype="int64"),
        "pixels": Tensor("B", "N", dtype="int64", ragged=True),
        "left_out": Tensor("B", dtype="int64"),
    }
    ragged: ClassVar[frozenset[str]] = frozenset({"scans"})

    def __init__(
        self,
        sensor: dict[str, Any],
        fields: list[str],
        channels: list[str] | None = None,
        columns: int | None = None,
    ) -> None:
        super().__init__()
        self.sensor = LidarSensor.model_validate(sensor)
        self.fields, self.channels = list(fields), list(channels or [])
        if columns is not None and columns < 1:
            raise ValueError(f"columns must be at least 1, not {columns}")
        self.columns = columns
        self(scans=[])  # refuses wrong settings now, not at the first batch

    @classmethod
    def outputs_for(cls, args: Mapping[str, Any]) -> dict[str, Port]:
        height, width = _size(args)
        return {
            **cls.outputs,
            "image": Tensor(
                "B",
                1 + len(args.get("channels") or []),
                height,
                width,
                dtype="float32",
                semantic="image",
            ),
            "mask": Tensor("B", 1, height, width, dtype="bool"),
            "index": Tensor("B", height, width, dtype="int64"),
        }

    def forward(self, **inputs: Any) -> dict[str, Any]:
        scans, sensors = inputs["scans"], inputs.get("sensors")
        if len(scans) == 0 and self.sensor.per_sample is not None:
            sensors = []
        return to_range_image(scans, self.sensor, self.fields, self.channels, self.columns, sensors)


@register_node("lidar.FromRangeImage@1")
class FromRangeImage(Node):
    """Range images to scans of points (`from_range_image`), with the settings of
    `lidar.ToRangeImage@1`. `fields` are the values of a point in the output, `channels` the
    names of the channels after the distance."""

    inputs: ClassVar[dict[str, Port]] = {
        "image": Tensor("B", "C", "H", "W"),
        "mask": Tensor("B", 1, "H", "W", dtype="bool"),
        "sensors": Text("B", optional=True),
    }
    outputs: ClassVar[dict[str, Port]] = {
        "scans": Tensor("B", "N", "F", dtype="float32", semantic=SCANS, ragged=True),
        "pixels": Tensor("B", "N", dtype="int64", ragged=True),
        "left_out": Tensor("B", dtype="int64"),
    }

    def __init__(
        self, sensor: dict[str, Any], fields: list[str], channels: list[str] | None = None
    ) -> None:
        super().__init__()
        self.sensor = LidarSensor.model_validate(sensor)
        self.fields, self.channels = list(fields), list(channels or [])
        empty = torch.zeros((0, 1 + len(self.channels), 1, 1))
        self(image=empty, mask=empty[:, :1].bool())

    def forward(self, **inputs: Any) -> dict[str, Any]:
        image, sensors = inputs["image"], inputs.get("sensors")
        if len(image) == 0 and self.sensor.per_sample is not None:
            sensors = []
        return from_range_image(
            image, inputs["mask"], self.sensor, self.fields, self.channels, sensors
        )
