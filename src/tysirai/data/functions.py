"""The functions of TysirAI for `apply` in a protocol file (`tysirai.catalog.derived`), and for
`read` in the `files.yaml` of a dataset, which take the bytes of a file.

Built on: Pillow, and scipy for a MATLAB file.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import re
from typing import Any

from tysirai.catalog.derived import register_function


@register_function("image.gray@1")
def gray(image: Any) -> Any:
    """An image without its colors, with three equal channels."""
    return image.convert("L").convert("RGB")


@register_function("image.resize@1")
def resize(image: Any, width: int, height: int) -> Any:
    """An image in another size, with bicubic interpolation; its shape is not kept."""
    from PIL import Image

    return image.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)


@register_function("image.crop_box@1")
def crop_box(image: Any, box: list[float], margin: float = 0.4, largest: int | None = None) -> Any:
    """The part of an image in `box` (`x1, y1, x2, y2` in pixels), with `margin` times the width
    or the height of the box added on each side. What is outside of the image is black. A result
    with a side over `largest` is made smaller and padded to a square of that side."""
    x1, y1, x2, y2 = box
    if not (x2 > x1 and y2 > y1):
        raise ValueError(f"not a box x1, y1, x2, y2: {box}")
    x, y = margin * (x2 - x1), margin * (y2 - y1)
    out = image.convert("RGB").crop((round(x1 - x), round(y1 - y), round(x2 + x), round(y2 + y)))
    if largest is None or max(out.size) <= largest:
        return out
    from PIL import ImageOps

    return ImageOps.pad(out, (largest, largest))


@register_function("points.pts@1")
def read_pts(data: bytes) -> list[list[float]]:
    """The points of a `.pts` file, `n_points: 68` and one `x y` per line between braces, as they
    are written: in pixels of the image."""
    head, _, rest = data.decode("latin-1").partition("{")
    points = [[float(v) for v in line.split()] for line in rest.partition("}")[0].split("\n")]
    points = [p for p in points if p]
    count = re.search(r"n_points:\s*(\d+)", head)
    if count is None or int(count[1]) != len(points) or any(len(p) != 2 for p in points):
        raise ValueError(f"not a .pts file with its number of points: {len(points)} found")
    return points


@register_function("points.xy@1")
def read_xy(data: bytes) -> list[list[float]]:
    """The points of a text file with one `x y` per line, as they are written."""
    points = [[float(v) for v in line.split()] for line in data.decode("latin-1").splitlines()]
    points = [p for p in points if p]
    if not points or any(len(p) != 2 for p in points):
        raise ValueError("not a file with one x y per line")
    return points


@register_function("boxes.wider@1")
def read_wider(data: bytes) -> dict[str, list[dict[str, str]]]:
    """The faces of a `wider_face_*_bbx_gt.txt`: for each image its name, the number of its faces,
    and a line `x y w h blur expression illumination invalid occlusion pose` for each. An image
    without a face has one line of zeros."""
    names = (
        "x", "y", "w", "h", "blur", "expression", "illumination", "invalid", "occlusion", "pose",
    )  # fmt: skip
    lines = iter(data.decode("utf-8").splitlines())
    out: dict[str, list[dict[str, str]]] = {}
    for image in lines:
        count = int(next(lines, "-1"))
        faces = [next(lines, "").split() for _ in range(max(count, 1))]
        if count < 0 or image in out or any(len(face) != len(names) for face in faces):
            raise ValueError(f"{image}: not {count} lines with {len(names)} numbers")
        out[image] = [dict(zip(names, face, strict=True)) for face in faces[:count]]
    return out


@register_function("boxes.wider_subset@1")
def read_wider_subset(data: bytes) -> dict[str, list[dict[str, str]]]:
    """The faces of one subset of the evaluation of WIDER FACE, `wider_easy_val.mat`: for each
    image, `event/name` without `.jpg`, the places of its faces in the list of faces, from 0."""
    from scipy.io import loadmat

    mat = loadmat(io.BytesIO(data))
    return {
        f"{event[0][0]}/{name[0][0]}": [{"index": str(int(i) - 1)} for i in found[0].ravel()]
        for event, names, lists in zip(
            mat["event_list"], mat["file_list"], mat["gt_list"], strict=True
        )
        for name, found in zip(names[0], lists[0], strict=True)
    }


_NIH14 = (
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
    "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening",
    "Hernia",
)  # fmt: skip


@register_function("findings.nih14@1")
def read_nih14(data: bytes) -> dict[str, list[dict[str, str]]]:
    """The findings of `Data_Entry_2017_v2020.csv` of NIH ChestX-ray14: for each image one row
    with a column per finding, `1` found and `0` not found. The file has the names in one cell,
    `Mass|Edema`, or `No Finding`, which is `0` for all 14."""
    out: dict[str, list[dict[str, str]]] = {}
    for row in csv.DictReader(io.StringIO(data.decode("utf-8-sig"), newline="")):
        image, names = row["Image Index"], {*row["Finding Labels"].split("|")}
        if names != {"No Finding"} and not names <= {*_NIH14}:
            raise ValueError(f"{image}: unexpected findings {sorted(names)}")
        found = [{name: str(int(name in names)) for name in _NIH14}]
        if out.setdefault(image, found) != found:
            raise ValueError(f"{image}: two rows with different findings")
    return out


@register_function("age.matlab_date@1")
def age_of_matlab_date(birth: float, year: int, largest: int = 100) -> int | None:
    """The age in whole years on 1 July of `year`, from a birth date as the day number of MATLAB,
    the rule of the authors of IMDB-WIKI. No value for an age that is negative or over `largest`,
    which a wrong date gives."""
    if not 366 < birth < 800000:
        return None
    born = dt.date.fromordinal(int(birth) - 366)  # MATLAB counts from the year 0
    age = int(year) - born.year - ((born.month, born.day) > (7, 1))
    return age if 0 <= age <= largest else None


@register_function("number.round@1")
def round_number(value: float, step: float = 1) -> float | int:
    """A number to the nearest multiple of `step`; a half goes to the even multiple."""
    found = round(value / step) * step
    return int(found) if float(found).is_integer() else found
