# Lidar scans

A lidar scan is stored as a list of points. Many models read a range image instead: one row per beam, one column per direction, and the distance in each pixel. Two nodes convert between the two forms, with a description of the sensor that the dataset card gives ([dataset cards](../reference/dataset-cards.md), section 13). A new sensor needs a description, not new code.

## 1. In Python

```python
from tysirai.data.arrays import read_array
from tysirai.data.loaders import load_dataset
from tysirai.catalog.tiers import find_card
from tysirai.nodes.lidar import from_range_image, to_range_image

spec = find_card("tysirai/nuScenes").card.samples.arrays["lidar_top"]
rows = load_dataset("tysirai/nuScenes", "val", needs=["lidar_top"])
scans = [read_array(row["lidar_top"], spec) for row in rows.select(range(4))]

fields = list(spec.fields)
found = to_range_image(scans, spec.sensor, fields, channels=["intensity"], columns=1024)
back = from_range_image(
    found["image"], found["mask"], spec.sensor, ["x", "y", "z", "intensity"], ["intensity"]
)
```

`to_range_image` gives:

| Output | Shape | Meaning |
|---|---|---|
| `image` | `(B, 1 + channels, H, W)` | The distance in metres, then the chosen fields; 0 in an empty pixel. |
| `mask` | `(B, 1, H, W)` | True where the pixel has a point. |
| `index` | `(B, H, W)` | The point in each pixel, or -1. `labels[index]` brings labels of points to the image, where the mask is True. |
| `pixels` | a list of `(N,)` | The pixel of each point, `row * W + column`, or -1. It brings a prediction per pixel to the points. |
| `left_out` | `(B,)` | The number of points outside the field of view or the range. |

`from_range_image` gives the `scans`, one point at the center of each pixel of the mask, their `pixels`, and `left_out`, the pixels of the mask whose distance is outside the range or not a number. The distance keeps its gradient, so a loss on the points reaches the image.

## 2. In a graph

`lidar.ToRangeImage@1` and `lidar.FromRangeImage@1` do the same. Copy `sensor` from the card into the arguments:

```json
{"type": "lidar.ToRangeImage@1",
 "args": {"sensor": {"beams": {"min": -25, "max": 3, "count": 64}, "rows": "nearest",
                     "columns": 2048, "azimuth": [180, -180], "range": [1, 120]},
          "fields": ["x", "y", "z", "reflectance"], "channels": ["reflectance"], "columns": 1024},
 "inputs": {"scans": "scans"}}
```

A training stops when the sensor of the node is not the one of the card.

## 3. Rules

1. The highest beam is row 0. Both ways use the center of a pixel: an image comes back the same from its points, and another point moves by at most half a column, and to the angle of its beam.
2. The nearest point wins in a pixel, whatever the order of the points.
3. A point outside the field of view or the range is left out and counted, not moved to the border. With `rows: nearest`, the field of view ends half a step above the highest and below the lowest beam.
4. The left and the right edge of a full turn are neighbors.
5. Nothing is filled or scaled: the values keep the units of the card.
6. A ring number that is not in the description stops the run.

## 4. Limits

1. A range image loses the points that share a pixel with a nearer one. Compare the number of points of a scan with the number of pixels in the mask before you choose `columns`.
2. With `rows: nearest` the result is as good as the angles in the card. Nominal angles of a manual can put points in the row of a neighboring beam; the notes of the card say where its angles come from.
3. The motion of the car during a turn is not corrected.
4. When a sample gives values of its sensor (`per_sample`), pass them as `sensors`, one dict or JSON text per scan. The training and the evaluation feed one input to a graph, so they do not pass them yet.
