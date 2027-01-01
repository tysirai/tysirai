"""Dataset cards: `card.yaml`, the description of one dataset in a catalog.

A card states what a dataset is (name, version, tasks), where it comes from (lineage), under
which terms (license, governance), how to obtain it (acquire), what a sample is and which
labels it carries (samples, layers), its splits with their sizes, and the known copies of the
data (variants), each with the SHA-256 of every file. The project hosts no data: a card points
to the copies, and the data scanner recognizes a local copy from its variant.

A variant with many files (a folder of images) lists them in a manifest next to the card
(`manifests/<variant>.tsv`, schema `dataset-card/2`); the card holds the SHA-256 of the
manifest, and `DatasetCard.load` reads it into the files and splits of the variant.

Samples that are not independent (the patches of one slide) are grouped by `samples.cluster`
when the sample id names the group, else by the file `clusters.tsv` beside the card. The file is
not part of the card, so adding one does not change the hash of the card in the runs.

A card of the format `dataset-card/3` has a section `files` in place of the variants: one copy of
the official release, with its folder tree and a list that can hide the names
(`tysirai.catalog.listed`).

A catalog is a folder with one sub-folder per dataset, named after the dataset
(`<catalog>/<name>/card.yaml`); `load_catalog` reads and checks all of them.

Built on: pydantic, pyyaml.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import os
import re
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    ValidationError,
    model_serializer,
    model_validator,
)

from tysirai.catalog.listed import (
    TREE_FILE,
    Alternative,
    DatasetFiles,
    EarlierVersion,
    Listed,
    read_alternative,
    read_listed,
)
from tysirai.catalog.selection import whole_id
from tysirai.core.schema import load_yaml
from tysirai.hosts.integrity import IntegrityError, check_relative
from tysirai.hosts.names import RefError, check_version, parse_ref
from tysirai.models.cards import CITATION_NEEDED, CardError

__all__ = [
    "CARD_FILE",
    "CLUSTER_FILE",
    "DATASET_CARD_SCHEMA",
    "Acquire",
    "Cluster",
    "ClusterList",
    "DatasetCard",
    "DatasetLicense",
    "DatasetLineage",
    "Governance",
    "Layer",
    "LidarSensor",
    "Maker",
    "Manifest",
    "Samples",
    "Split",
    "Variant",
    "card_folder",
    "earlier_cards",
    "load_catalog",
]

CARD_FILE = "card.yaml"
CLUSTER_FILE = "clusters.tsv"
REMOVED_FILE = "removed.tsv"
OVERLAP_FOLDER = "overlaps"
DATASET_CARD_SCHEMA: Literal["dataset-card/2"] = "dataset-card/2"
"""`dataset-card/2` adds the manifest of a variant; a `dataset-card/1` card is read as `/2`."""
MANIFEST_HEADER = "split\tpath\tsha256"
_SHA256 = re.compile(r"[0-9a-f]{64}")
NonEmpty = Annotated[str, Field(min_length=1)]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Line = Annotated[str, Field(pattern=r"^[^\r\n]*\S[^\r\n]*$")]
"""One line of plain text, not blank."""
Terms = Literal["allowed", "forbidden", "unstated"]
"""What the terms of a dataset say about a use: `unstated` when they say nothing."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Problems(ValueError):
    """Several independent problems of one model, each `field: message`, reported apart."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("; ".join(problems))


class DatasetLicense(_Strict):
    """The terms of the data, as the official source states them, and when they were read."""

    name: NonEmpty
    """SPDX identifier, short name of the terms, or `unknown`."""
    url: NonEmpty | None = None
    """Page where the terms were read."""
    redistribution: Terms
    commercial: Terms
    checked: dt.date
    """Date the terms were last read at `url`."""


class DatasetLineage(_Strict):
    """Where the dataset comes from. Unknown references stay `[CITATION NEEDED]`."""

    paper: NonEmpty = CITATION_NEEDED
    source: NonEmpty = CITATION_NEEDED
    """Official page of the dataset."""
    images: NonEmpty | None = None
    """Origin of the images when another dataset or collection provides them."""


class Acquire(_Strict):
    """How a user obtains the data from its official source."""

    access: Literal["open", "request_form", "license_agreement", "credentialed", "unknown"]
    """`unknown` when no official way to obtain the data was found."""
    source: NonEmpty = CITATION_NEEDED
    """Official page to obtain the data from."""
    instructions: Line | None = None


class Governance(_Strict):
    """Status of the dataset and the uses its terms allow."""

    status: Literal["active", "deprecated", "withdrawn", "restricted"] = "active"
    access: Literal["public", "licensed", "credentialed", "local_only"]
    allowed_uses: list[NonEmpty] = Field(min_length=1)
    """For example `research`, `no_redistribution`, `no_commercial`."""
    personal_data: list[NonEmpty] = Field(default_factory=list)
    """Kinds of personal data in the samples: `faces`, `voice`, `location`, ..."""


class Cluster(_Strict):
    """The unit that groups samples that are not independent (several images of one patient)."""

    unit: NonEmpty
    """What a cluster is, for example `patient`, `subject`, `slide` or `image`."""
    pattern: NonEmpty
    """Regular expression searched in the `sample_id`; its first group (or the whole match
    without a group) is the cluster id, for example `([0-9]+)_[0-9]+\\.png$`."""

    @model_validator(mode="after")
    def _check(self) -> Cluster:
        try:
            re.compile(self.pattern)
        except re.error as exc:
            raise _Problems([f"cluster.pattern: {exc}"]) from None
        return self

    def of(self, sample_id: str) -> str:
        """The cluster id of a sample; `ValueError` when the pattern does not match it."""
        # an item of a list has the id of its sample and a number (`whole_id`)
        found = re.search(self.pattern, sample_id) or re.search(self.pattern, whole_id(sample_id))
        if found is None:
            raise ValueError(f"no {self.unit} in the sample id {sample_id!r}")
        value = found.group(1) if found.re.groups else found.group(0)
        if not value:  # an optional first group that took no part, or an empty match
            raise ValueError(f"an empty {self.unit} in the sample id {sample_id!r}")
        return str(value)


@dataclass(frozen=True)
class ClusterList:
    """The clusters of a dataset whose sample ids do not name them: `clusters.tsv`, a TSV with the
    header `sample_id, <unit>` and one row per sample."""

    unit: str
    ids: dict[str, str]
    """Sample id to its cluster id."""

    @classmethod
    def read(cls, text: str) -> ClusterList:
        head, *lines = text.splitlines() or [""]
        name, _, unit = head.partition("\t")
        if name != "sample_id" or not unit.strip() or "\t" in unit:
            raise ValueError("the first line must be 'sample_id', a tab and the unit")
        ids: dict[str, str] = {}
        for number, line in enumerate(lines, start=2):
            parts = line.split("\t")
            if len(parts) != 2 or not all(p.strip() for p in parts):
                raise ValueError(f"line {number}: expected a sample id and its {unit}")
            if parts[0] in ids:
                raise ValueError(f"line {number}: {parts[0]!r} is listed twice")
            ids[parts[0]] = parts[1]
        return cls(unit, ids)

    def of(self, sample_id: str) -> str:
        """The cluster id of a sample; `ValueError` when it is not listed."""
        sample_id = sample_id if sample_id in self.ids else whole_id(sample_id)
        if sample_id not in self.ids:
            raise ValueError(f"no {self.unit} for the sample id {sample_id!r} in {CLUSTER_FILE}")
        return self.ids[sample_id]


@dataclass(frozen=True)
class RemovedList:
    """The samples that are left out of every split since the card was published: `removed.tsv`, a
    TSV with the header `sample, reason, version` and one row per sample. It does not say who
    asked for it, or when."""

    samples: dict[str, str]
    """The code of the file (format 3) or the sample id, to the reason."""
    version: int
    """The last version of the list; each change of it adds rows with the next number."""

    @classmethod
    def read(cls, text: str) -> RemovedList:
        head, *lines = text.splitlines() or [""]
        if head.split("\t") != ["sample", "reason", "version"]:
            raise ValueError("the first line must be 'sample', 'reason' and 'version', with tabs")
        samples: dict[str, str] = {}
        versions = set()
        for number, line in enumerate(lines, start=2):
            parts = line.split("\t")
            if len(parts) != 3 or not parts[0].strip():
                raise ValueError(f"line {number}: expected a sample, a reason and a version")
            sample, reason, version = parts
            if reason not in ("withdrawn", "duplicate", "error"):
                raise ValueError(f"line {number}: the reason is withdrawn, duplicate or error")
            if not re.fullmatch("[1-9][0-9]*", version):
                raise ValueError(f"line {number}: the version is a number from 1")
            if sample in samples:
                raise ValueError(f"line {number}: a sample is listed twice")
            samples[sample] = reason
            versions.add(int(version))
        if not samples:
            raise ValueError("the list has no sample")
        return cls(samples, max(versions))


Angle = Annotated[float, Field(allow_inf_nan=False, ge=-90, le=90)]
Finite = Annotated[float, Field(allow_inf_nan=False)]


class EvenBeams(_Strict):
    """Beams with even steps: beam `i` is at `min + (i + 0.5) / count * (max - min)`."""

    min: Angle
    max: Angle
    """The outer borders of the lowest and of the highest row, in degrees."""
    count: Annotated[int, Field(gt=0)]


class RingField(_Strict):
    """The rows of the points are in the scan."""

    field: NonEmpty
    """The field whose value is the position of the beam in `beams`, from 0."""


class LidarSensor(_Strict):
    """How a lidar measured a scan, for the way to a range image and back
    (`tysirai.nodes.lidar`). Angles are in degrees and lengths in metres."""

    beams: Annotated[list[Angle], Field(min_length=1)] | EvenBeams | None = None
    """The angle of each beam above the horizontal plane of the sensor, in any order."""
    heights: list[Finite] | None = None
    """How far above the origin of the sensor each beam starts; 0 by default."""
    rows: Literal["nearest"] | RingField | None = None
    """How a point gets its beam; None for scans that are stored as range images."""
    columns: Annotated[int, Field(gt=0)]
    azimuth: Annotated[list[Finite], Field(min_length=2, max_length=2)] | None = None
    """The angle at the left and at the right edge of the image, from the x to the y axis."""
    range: Annotated[list[Finite], Field(min_length=2, max_length=2)] | None = None
    """The smallest and the largest distance."""
    pose: list[list[Finite]] | None = None
    """3 x 4, from the sensor to the frame of the points; None when they are the same."""
    per_sample: dict[Literal["beams", "heights", "azimuth", "range", "pose"], NonEmpty] | None = (
        Field(default=None, min_length=1)
    )
    """The keys that each sample gives itself, to the column of the variant that has them."""

    @model_serializer(mode="wrap")
    def _without_none(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        return {key: value for key, value in handler(self).items() if value is not None}

    @model_validator(mode="after")
    def _check(self) -> LidarSensor:
        own = self.per_sample or {}
        problems = [f"{k}: given here and in per_sample" for k in own if getattr(self, k)]
        for key in ("beams", "azimuth", "range"):
            if getattr(self, key) is None and key not in own:
                problems.append(f"{key}: needed here or in per_sample")
        if isinstance(self.beams, EvenBeams) and self.beams.min >= self.beams.max:
            problems.append("beams: min must be below max")
        angles = self.angles()
        if len(set(angles)) != len(angles):
            problems.append("beams: two beams have the same angle")
        if self.rows == "nearest" and len(angles) == 1:
            problems.append("rows: nearest needs two beams")
        if self.heights is not None and angles and len(self.heights) != len(angles):
            problems.append(f"heights: {len(self.heights)} values for {len(angles)} beams")
        if self.azimuth is not None and not 0 < abs(self.azimuth[1] - self.azimuth[0]) <= 360:
            problems.append("azimuth: must cover more than 0 and at most 360 degrees")
        if self.range is not None and not 0 <= self.range[0] < self.range[1]:
            problems.append("range: must go up and not start below 0")
        if self.pose is not None and not _is_rigid(self.pose):
            problems.append("pose: not a 3 x 4 matrix of a rotation and a translation")
        if problems:
            raise _Problems(problems)
        return self

    def angles(self) -> list[float]:
        """The angle of each beam; empty when each sample gives them."""
        if isinstance(self.beams, EvenBeams):
            low, high, n = self.beams.min, self.beams.max, self.beams.count
            return [low + (i + 0.5) / n * (high - low) for i in range(n)]
        return list(self.beams or [])

    def filled(self, values: dict[str, Any]) -> LidarSensor:
        """The sensor of one sample, with its `values` for exactly the keys of `per_sample`."""
        if set(values) != set(self.per_sample or {}):
            raise ValueError(
                f"the sample gives {sorted(values)}, "
                f"the sensor needs {sorted(self.per_sample or {})}"
            )
        if gone := sorted(key for key, value in values.items() if value is None):
            raise ValueError(f"the sample has no value for {gone}")
        return LidarSensor.model_validate({**self.model_dump(exclude={"per_sample"}), **values})


def _is_rigid(pose: list[list[float]]) -> bool:
    import numpy as np

    if len(pose) != 3 or any(len(row) != 4 for row in pose):
        return False
    turn = np.array(pose)[:, :3]
    # published poses are rounded: KITTI and nuScenes give them with 6 digits or more
    return np.allclose(turn @ turn.T, np.eye(3), atol=1e-3) and np.linalg.det(turn) > 0


class ArraySpec(_Strict):
    """What a medium of type `array` or `point-cloud` stores, one array per sample."""

    shape: list[Annotated[int, Field(gt=0)] | None] = Field(min_length=1)
    """The size of each axis, null for an axis whose size differs between samples."""
    stored: Literal[
        "uint8", "uint16", "uint32", "int8", "int16", "int32", "float16", "float32", "float64"
    ]
    """The type of the stored values."""
    scale: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 1.0
    """Factor from a stored value to `unit`."""
    unit: NonEmpty | None = None
    """Unit of the scaled values, for example `m`."""
    missing: Literal["nan"] | Annotated[float, Field(allow_inf_nan=False)] | None = None
    """The stored value that means "no value"; it is not scaled."""
    fields: dict[NonEmpty, NonEmpty | None] | None = Field(default=None, min_length=1)
    """Name of each entry of the last axis, in order, to its unit or null: `{x: m, y: m, z: m,
    reflectance: null}` for a lidar scan."""
    sensor: LidarSensor | None = None
    """The lidar of a scan of points (`x`, `y`, `z`) or of a stored range image (`range`)."""

    @model_serializer(mode="wrap")
    def _without_no_fields(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if self.fields is None:  # the hash of a card is in the id of every run
            data.pop("fields", None)
        else:  # also where the empty values of a card are left out: null is "no unit"
            data["fields"] = dict(self.fields)
        if self.sensor is None:
            data.pop("sensor", None)
        return data

    @model_validator(mode="after")
    def _check(self) -> ArraySpec:
        if self.fields is not None:
            if self.shape[-1] != len(self.fields):
                raise _Problems(
                    [f"fields: {len(self.fields)} names, the last axis has {self.shape[-1]}"]
                )
            if self.unit is not None:
                raise _Problems(["unit: each of the fields has its own"])
        if self.sensor is not None and (problems := self._sensor_problems(self.sensor)):
            raise _Problems([f"sensor.{p}" for p in problems])
        if self.missing is None:
            return self
        if self.stored.startswith("float"):
            import numpy as np

            for kind in (self.stored, "float32"):  # as stored, and as the reader gives it
                with np.errstate(over="ignore"):  # rounded, so -9999.9 is allowed
                    held = np.dtype(kind).type(self.missing)
                if np.isinf(held):  # it would match an infinity, or become one
                    raise _Problems([f"missing: {kind} cannot hold {self.missing}"])
            return self
        bits = int(self.stored.lstrip("uint"))
        low = 0 if self.stored[0] == "u" else -(2 ** (bits - 1))
        high = low + 2**bits - 1
        if self.missing == "nan" or not (
            self.missing.is_integer() and low <= self.missing <= high
        ):  # it would never match
            raise _Problems([f"missing: {self.stored} cannot hold {self.missing}"])
        return self

    def _sensor_problems(self, sensor: LidarSensor) -> list[str]:
        fields = self.fields or {}
        if points := {"x", "y", "z"} <= set(fields):
            wrong = [f for f in ("x", "y", "z") if fields[f] != "m"]
        elif "range" in fields and len(self.shape) >= 3:
            wrong = ["range"] * (fields["range"] != "m")
        else:
            return ["fields: a scan has x, y and z, or range in an image of rows and columns"]
        problems = [f"fields: {f} must be in m, not {fields[f]!r}" for f in wrong]
        if points:
            if sensor.rows is None:
                problems.append("rows: needed for a scan of points")
            elif isinstance(sensor.rows, RingField) and (
                sensor.rows.field not in fields or sensor.rows.field in ("x", "y", "z")
            ):
                problems.append(f"rows: {sensor.rows.field!r} is not one of the other fields")
            return problems
        if sensor.rows is not None:
            problems.append("rows: a stored range image has its rows already")
        for name, given, axis in (
            ("beams", len(sensor.angles()), self.shape[-3]),
            ("columns", sensor.columns, self.shape[-2]),
        ):
            if given and axis is not None and given != axis:
                problems.append(f"{name}: {given}, but the shape has {axis}")
        return problems


class Samples(_Strict):
    """What one sample is: its stable id and its media."""

    id: NonEmpty
    """Rule that gives the `sample_id`, for example `{split}/{row}`."""
    media: dict[str, NonEmpty] = Field(min_length=1)
    """Media name to its data type, for example `{"image": "image"}`."""
    cluster: Cluster | None = None
    """The unit whose samples are not independent; board intervals resample whole clusters."""
    arrays: dict[str, ArraySpec] = Field(default_factory=dict)
    """Medium name to its description, for each medium of type `array`, and for each
    `point-cloud` that a variant has."""

    @model_serializer(mode="wrap")
    def _without_no_arrays(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        if not data.get("arrays"):  # the hash of a card is in the id of every run
            data.pop("arrays", None)
        return data

    @model_validator(mode="after")
    def _check(self) -> Samples:
        kinds = {name for name, kind in self.media.items() if kind == "array"}
        problems = [f"arrays: no entry for {name!r}" for name in sorted(kinds - set(self.arrays))]
        for name, spec in sorted(self.arrays.items()):
            kind = self.media.get(name)
            if kind not in ("array", "point-cloud"):
                problems.append(f"arrays.{name}: not a medium of type array or point-cloud")
            elif kind == "point-cloud" and (
                len(spec.shape) != 2 or spec.shape[0] is not None or spec.fields is None
            ):
                problems.append(
                    f"arrays.{name}: a point-cloud has the shape [null, F] and F fields"
                )
        if problems:
            raise _Problems(problems)
        return self


_OF_A_PERSON = re.compile(
    r"(face|person|speaker)\.(id|(.*_)?(gender|sex|race|ethnicity|country|identity|name|birth)(_.*)?)"
)
"""The types of the labels that are sensitive also without the mark of the card."""


class Layer(_Strict):
    """One kind of label."""

    level: Literal[
        "sample", "instance", "frame", "segment", "track", "region",
        "point", "pixel", "voxel", "pair", "group",
    ] = "sample"  # fmt: skip
    type: NonEmpty
    """Semantic type, for example `text.labels`."""
    scheme: Line
    """What exactly was annotated and how."""
    coverage: float = Field(default=1.0, ge=0.0, le=1.0)
    """Share of the samples that carry the label."""
    sensitive: bool = False
    stored: Literal["uint8", "uint16", "uint32", "int8", "int16", "int32"] | None = None
    """For a label per point in a file beside the scan: the type of the stored labels, one per
    point, in the order of the points (`tysirai.data.arrays.read_point_labels`)."""
    bits: tuple[Annotated[int, Field(ge=0)], Annotated[int, Field(ge=0)]] | None = None
    """The first and the last bit of the label in the stored value, from the lowest bit 0, when
    one value holds several labels: SemanticKITTI has the class in `[0, 15]` and the instance in
    `[16, 31]`."""
    values: dict[str, NonEmpty] | None = None
    """Stored value to its meaning, for example `{"0": "male", "1": "female"}`."""
    range: tuple[float, float] | None = None
    """The smallest and the largest value of a number."""

    @property
    def is_sensitive(self) -> bool:
        """Whether a model may read the label only with a permission (`allow_sensitive`): the card
        marks it, or its type says who a person is, such as `face.gender`."""
        return self.sensitive or _OF_A_PERSON.fullmatch(self.type) is not None

    @model_serializer(mode="wrap")
    def _without_no_stored(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        # the hash of a card is in the id of every run
        for name in ("stored", "bits", "values", "range"):
            if getattr(self, name) is None:
                data.pop(name, None)
        return data

    @model_validator(mode="after")
    def _check(self) -> Layer:
        if self.range is not None and self.range[0] > self.range[1]:
            raise _Problems([f"range: {list(self.range)} is not a range"])
        if self.stored is not None and self.level != "point":
            raise _Problems(["stored: only for labels of the level point"])
        if self.bits is not None:
            if self.stored is None or not self.stored.startswith("uint"):
                raise _Problems(["bits: only with stored: uint8, uint16 or uint32"])
            size = int(self.stored.removeprefix("uint"))
            if not self.bits[0] <= self.bits[1] < size:
                raise _Problems([f"bits: {list(self.bits)} is not a range in 0 to {size - 1}"])
        return self


class Split(_Strict):
    """One split of the dataset and its number of samples."""

    size: int = Field(ge=1)
    official: bool = True
    """`True` if the authors of the dataset define the split."""
    note: Line | None = None


class Manifest(_Strict):
    """The file that lists the files of a variant: a path next to the card and its SHA-256."""

    path: NonEmpty
    """Relative to the folder of the card, for example `manifests/aligned.tsv`."""
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


def read_manifest(text: str) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Files and splits of a manifest: a TSV with the header `split, path, sha256` and one
    row per file, in reading order. A file of no split (an annotation file) has an empty
    split."""
    lines = text.splitlines()
    if not lines or lines[0] != MANIFEST_HEADER:
        raise ValueError(f"the first line must be {MANIFEST_HEADER!r}")
    files: dict[str, str] = {}
    splits: dict[str, list[str]] = {}
    for number, line in enumerate(lines[1:], start=2):
        parts = line.split("\t")
        if len(parts) != 3:
            raise ValueError(f"line {number}: expected 3 columns")
        split, path, sha = parts
        if path in files:
            raise ValueError(f"line {number}: {path!r} is listed twice")
        files[path] = sha
        if split:
            splits.setdefault(split, []).append(path)
    return files, splits


class Maker(_Strict):
    """How the files of a variant are written from the official release (`tysirai.data.makers`)."""

    name: NonEmpty
    """A maker registered by TysirAI or a pack (`tysirai.data.makers.register_maker`)."""
    settings: dict[str, bool | int | float | str | list[str]] = Field(default_factory=dict)
    """Keyword arguments of the maker."""
    sources: dict[str, Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]] = Field(min_length=1)
    """Files of the official release to their SHA-256, relative to the folder of the download."""

    @model_validator(mode="after")
    def _check(self) -> Maker:
        problems = []
        for rel in self.sources:
            try:
                check_relative(rel)
            except IntegrityError as exc:
                problems.append(f"sources: {exc}")
        if problems:
            raise _Problems(problems)
        return self


class Variant(_Strict):
    """One known copy of the data: its files, how they map to the card, and where it is.

    The location (`host`, `repo`, `revision`) is optional: a variant without one is known
    only by its files, so the scanner recognizes a local copy without the card naming a
    place to download it from.
    """

    host: NonEmpty | None = None
    """Kind of host backend: `huggingface`, `filesystem`, ..."""
    repo: NonEmpty | None = None
    """Repository or folder on that host, for example `org/name`."""
    revision: NonEmpty | None = None
    """Host revision of the files (a commit), when the host has one."""
    format: NonEmpty
    """File format, for example `parquet`, `image-folder` for one image per file, or `records`
    for rows given by a reader of a pack (several questions about one image)."""
    manifest: Manifest | None = None
    """The file that lists `files` and `splits`; they are then not written in the card."""
    labels: NonEmpty | None = None
    """For an `image-folder` copy: the label reader that gives the layers of each image, a
    name registered by a pack (`tysirai.data.loaders.register_labels`). For a `records` copy:
    the reader that gives the rows of a split (`tysirai.data.loaders.register_records`)."""
    columns: dict[str, NonEmpty] = Field(min_length=1)
    """Media or layer name of the card to its column in the files; one field per column. In
    an `image-folder` copy, the media column is `path` (the image file) and the layer columns
    are the fields of the label reader."""
    splits: dict[str, list[NonEmpty]] = Field(min_length=1)
    """Split name to its files, in reading order."""
    files: dict[str, str] = Field(min_length=1)
    """SHA-256 of every data file of the variant."""
    maker: Maker | None = None
    """How to write these files from the official release, when it needs a conversion."""
    without: list[NonEmpty] = Field(default_factory=list)
    """Media and layers of the card that this copy does not have, for example the cameras in a
    copy of the lidar scans only."""

    @model_serializer(mode="wrap")
    def _leave_out_unset(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        for name in ("maker", "without"):  # the hash of a card is in the id of every run
            if not data.get(name):
                data.pop(name, None)
        return data

    @model_validator(mode="after")
    def _check(self) -> Variant:
        problems = []
        if (self.host is None) != (self.repo is None):
            problems.append("host: host and repo are given together")
        if self.revision is not None and self.host is None:
            problems.append("revision: revision needs host and repo")
        bad = sorted(k for k, v in self.files.items() if not _SHA256.fullmatch(v))
        if bad:
            problems.append(f"files: not a SHA-256 for {bad}")
        for rel in self.files:
            try:
                check_relative(rel)
            except IntegrityError as exc:
                problems.append(f"files: {exc}")
        for split, names in self.splits.items():
            if not names:
                problems.append(f"splits.{split}: no file")
            missing = sorted(set(names) - set(self.files))
            if missing:
                problems.append(f"splits.{split}: {missing} are not in files")
        if problems:
            raise _Problems(problems)
        return self


class DatasetCard(_Strict):
    """The card of one dataset version."""

    card: Literal["dataset-card/2", "dataset-card/3"] = DATASET_CARD_SCHEMA
    name: NonEmpty
    """Logical name `org/name`."""
    version: NonEmpty
    """Frozen version `v1`, `v2`, ..."""
    title: Line
    """Name of the dataset as its authors write it."""
    tasks: list[NonEmpty] = Field(min_length=1)
    """Tasks the dataset serves, for example `str/recognition`."""
    lineage: DatasetLineage = Field(default_factory=DatasetLineage)
    license: DatasetLicense
    acquire: Acquire
    governance: Governance
    samples: Samples
    layers: dict[str, Layer] = Field(min_length=1)
    splits: dict[str, Split] = Field(min_length=1)
    variants: dict[str, Variant] = Field(default_factory=dict)
    """Known copies of the data; none when no copy can be described."""
    files: DatasetFiles | None = None
    """The copy of a card of the format 3, in place of `variants`."""
    sha256: dict[str, Sha256] = Field(default_factory=dict)
    """Of a card of the format 3: the files beside the card that belong to this version."""
    same_samples: dict[NonEmpty, EarlierVersion] = Field(default_factory=dict)
    """Of a card of the format 3: the earlier versions with the same sample ids, so the leak check
    compares a model trained on one of them. Not in the hash of the card, like `names.yaml`."""
    alternatives: dict[NonEmpty, Alternative] = Field(default_factory=dict)
    """Data from somebody other than the authors, by name. Not in the hash of the card, since
    such pages come and go."""
    notes: list[Line] = Field(default_factory=list)
    """Facts a user should know (fixes, quirks of a copy, terms), one line each."""
    _clusters: ClusterList | None = PrivateAttr(default=None)
    _removed: RemovedList | None = PrivateAttr(default=None)
    _overlap_reports: list[Path] = PrivateAttr(default_factory=list)
    _listed: Listed | None = PrivateAttr(default=None)
    _others: dict[str, Listed] = PrivateAttr(default_factory=dict)
    _media: dict[str, str] | None = PrivateAttr(default=None)

    @model_serializer(mode="wrap")
    def _without_no_files(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        data: dict[str, Any] = handler(self)
        for name in ("alternatives", "same_samples"):  # `to_yaml` writes them
            data.pop(name, None)
        for name in ("files", "sha256"):  # the hash of a card is in the id of every run
            if not data.get(name):
                data.pop(name, None)
        if self.files is not None:  # `with_copy` puts the names of the user's files there
            data.pop("variants", None)
        return data

    @model_validator(mode="after")
    def _check(self) -> DatasetCard:
        problems = []
        try:
            ref = parse_ref(self.name)
        except RefError as exc:
            problems.append(f"name: {exc}")
        else:
            if ref.kind != "logical" or ref.version is not None:
                problems.append(f"name: expected 'org/name' without a version, got {self.name!r}")
        try:
            check_version(self.version)
        except RefError as exc:
            problems.append(f"version: {exc}")
        clash = sorted(set(self.samples.media) & set(self.layers))
        if clash:
            problems.append(f"layers: {clash} are also media names")
        if (self.card == "dataset-card/3") != (self.files is not None):
            problems.append("files: a card of the format 3 has them, and no other card")
        if self.files is not None:
            if self.variants:  # shortcut: one copy per card, until a dataset has several
                problems.append("variants: the card has files")
            for rel in (TREE_FILE, self.files.list):
                if rel not in self.sha256:
                    problems.append(f"sha256: no entry for {rel}")
        elif self.sha256 or self.same_samples:
            problems.append("sha256 and same_samples: only in a card of the format 3")
        fields = set(self.samples.media) | set(self.layers)
        taken_names = [*fields, *(a.field for a in self.alternatives.values() if a.field)]
        if len(set(taken_names)) != len(taken_names):
            problems.append("alternatives: a field has the name of another one")
        if "files" in self.alternatives:
            problems.append("alternatives: files is the name of the official copy")
        if self.files is None and any(a.files for a in self.alternatives.values()):
            problems.append("alternatives: field and files need a card of the format 3")
        for key, variant in self.variants.items():
            unknown = sorted(set(variant.splits) - set(self.splits))
            if unknown:
                problems.append(f"variants.{key}.splits: {unknown} are not splits of the card")
            absent = set(variant.without)
            if wrong := sorted(absent - fields):
                problems.append(f"variants.{key}.without: {wrong} are not media or layers")
            if both := sorted(absent & set(variant.columns)):
                problems.append(f"variants.{key}.without: {both} have a column")
            if not set(variant.columns) & set(self.samples.media):
                problems.append(f"variants.{key}.columns: no media")
            unmapped = sorted(fields - set(variant.columns) - absent)
            if unmapped:
                problems.append(f"variants.{key}.columns: no column for {unmapped}")
            shared = sorted(
                column
                for column in set(variant.columns.values())
                if not self._separate([f for f, c in variant.columns.items() if c == column])
                or (
                    variant.format != "records" and list(variant.columns.values()).count(column) > 1
                )
            )
            if shared:
                problems.append(
                    f"variants.{key}.columns: {shared} are mapped to more than one field"
                )
            extra = sorted(set(variant.columns) - fields)
            if extra:
                problems.append(f"variants.{key}.columns: {extra} are not media or layers")
            for name in sorted(set(variant.columns) & fields):
                spec = self.samples.arrays.get(name)
                taken = fields | {"sample_id", *variant.columns.values()}
                if spec and spec.sensor and spec.sensor.per_sample:
                    if variant.format == "image-folder":
                        problems.append(f"variants.{key}: per_sample of {name!r} needs a column")
                    if twice := sorted(taken & set(spec.sensor.per_sample.values())):
                        problems.append(f"variants.{key}: per_sample of {name!r} uses {twice}")
                if (
                    self.samples.media.get(name) == "point-cloud"
                    and name not in self.samples.arrays
                ):
                    problems.append(f"variants.{key}.columns: samples.arrays has no {name!r}")
                per_point = name in self.layers and self.layers[name].stored is not None
                if per_point and variant.format == "image-folder":  # one file per sample
                    problems.append(f"variants.{key}: the label files of {name!r} need records")
        if problems:
            raise _Problems(problems)
        return self

    def _separate(self, names: list[str]) -> bool:
        """Whether the fields `names` can share a column: layers of one stored type whose `bits`
        do not overlap."""
        if len(names) < 2:
            return True
        layers = [self.layers[n] for n in names if n in self.layers]
        ranges = sorted(layer.bits for layer in layers if layer.bits is not None)
        return (
            len(ranges) == len(names)
            and len({layer.stored for layer in layers}) == 1
            and all(a[1] < b[0] for a, b in pairwise(ranges))
        )

    @property
    def cluster(self) -> Cluster | ClusterList | None:
        """The unit whose samples are not independent, from the card or `clusters.tsv`."""
        return self.samples.cluster or self._clusters

    @property
    def removed(self) -> RemovedList | None:
        """The samples that no split has any more, from `removed.tsv`."""
        return self._removed

    @property
    def listed(self) -> Listed | None:
        """The tree and the list of a card of the format 3, read by `load`."""
        return self._listed

    @property
    def in_rows(self) -> bool:
        """Whether a sample is a row of a parquet file, of a card of the format 3."""
        return self.files is not None and self.files.format == "parquet"

    @property
    def alternative_lists(self) -> dict[str, Listed]:
        """The tree and the list of each alternative with images, read by `load`."""
        return self._others

    @property
    def media(self) -> dict[str, str]:
        """The media that a copy gives: `samples.media`, or the field of an alternative."""
        return self.samples.media if self._media is None else self._media

    def with_copy(self, key: str, files: dict[str, str], splits: dict[str, list[str]]) -> Self:
        """This card of the format 3 with the files found on the disk (path to SHA-256) as its
        variant `key`, so they are read like those of any card. `key` can be an alternative,
        whose images are then in place of the media of the card."""
        assert self.files is not None
        media = dict(self.samples.media)
        if key in self.alternatives:
            media = {str(self.alternatives[key].field): "image"}
        fields = [*media, *self.layers]
        variant = Variant(
            format=self.files.format, columns={f: f for f in fields}, files=files, splits=splits
        )
        card = self.model_copy(update={"variants": {key: variant}})
        card._media = media
        return card

    def without_lists(self) -> Self:
        """This card without the lists that grow with its files: a few kB for a worker process."""
        short = {
            key: v.model_copy(update={"files": {}, "splits": {}})
            for key, v in self.variants.items()
        }
        card = self.model_copy(update={"variants": short})
        card._listed, card._others, card._clusters, card._removed = None, {}, None, None
        card._overlap_reports = []
        return card

    @property
    def overlap_reports(self) -> list[Path]:
        """The files of `overlaps` beside the card, read by the leak check of an evaluation."""
        return self._overlap_reports

    @property
    def short_name(self) -> str:
        """The name without its organization: `IIIT5K-STR` for `tysirai/IIIT5K-STR`."""
        return self.name.split("/", 1)[1]

    def to_yaml(self) -> str:
        """The card as YAML, in field order."""
        data = self.model_dump(mode="json", exclude_none=True)
        if not data["notes"]:
            del data["notes"]
        for section in ("same_samples", "alternatives"):
            if items := getattr(self, section):
                data[section] = {
                    name: item.model_dump(mode="json", exclude_defaults=True)
                    for name, item in items.items()
                }
        for variant in data.get("variants", {}).values():
            if "manifest" in variant:  # the manifest holds them
                del variant["files"], variant["splits"]
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100)

    def save(self, folder: str | Path) -> Path:
        """Write `card.yaml` into `folder` (created if needed), through a temporary file."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / CARD_FILE
        tmp = path.with_name(f".{CARD_FILE}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(self.to_yaml(), encoding="utf-8", newline="\n")
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return path

    @classmethod
    def load(cls, path: str | Path, *, lists: bool = True) -> DatasetCard:
        """Read a card file, or `card.yaml` of a folder, with its manifests, its
        `clusters.tsv` and its `removed.tsv`. Raises `CardError`. With `lists=False`, a list of
        files of the format 3 is read and checked only when something asks for it."""
        path = Path(path)
        if path.is_dir():
            path = path / CARD_FILE
        try:
            data = load_yaml(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            raise CardError([f"cannot read the card: {exc}"], str(path)) from None
        card = cls.parse(data, source=str(path), folder=path.parent)
        if card.files is not None:
            card._listed = _read_files(card, path)
            hidden = card.files.names == "hidden"
            for key, item in card.alternatives.items():
                if item.files is not None:
                    try:
                        card._others[key] = read_alternative(key, item, hidden, path)
                    except (OSError, EOFError, ValueError) as exc:
                        raise CardError([f"alternatives.{key}: {exc}"], str(path)) from None
            for each in (card._listed, *card._others.values()) if lists else ():
                _ = each.files  # an error now, not later
        card._overlap_reports = sorted((path.parent / OVERLAP_FOLDER).glob("*.json"))
        listed = path.with_name(CLUSTER_FILE)
        if listed.is_file():
            if card.samples.cluster is not None:
                raise CardError([f"samples.cluster: the card has a {CLUSTER_FILE} too"], str(path))
            try:
                card._clusters = ClusterList.read(listed.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise CardError([f"{CLUSTER_FILE}: {exc}"], str(path)) from None
        out = path.with_name(REMOVED_FILE)
        if out.is_file():
            try:
                card._removed = RemovedList.read(out.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise CardError([f"{REMOVED_FILE}: {exc}"], str(path)) from None
            if lists and card._listed is not None:
                known = card._listed.names.keys()
                if count := sum(code not in known for code in card._removed.samples):
                    problem = f"{REMOVED_FILE}: {count} samples are not codes of files of the list"
                    raise CardError([problem], str(path))
        return card

    @classmethod
    def parse(
        cls, data: Any, source: str | None = None, folder: str | Path | None = None
    ) -> DatasetCard:
        """Validate card data; every problem is listed with its field path.

        The manifests of the variants are read from `folder`, the folder of the card, and
        checked against their SHA-256.
        """
        if not isinstance(data, dict):
            raise CardError(["the card must be a mapping"], source)
        if data.get("card") == "dataset-card/1":
            data = {**data, "card": DATASET_CARD_SCHEMA}
        data = _with_manifests(data, source, None if folder is None else Path(folder))
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            errors: list[str] = []
            for e in exc.errors():
                where = ".".join(str(p) for p in e["loc"])
                found = e.get("ctx", {}).get("error")
                if isinstance(found, _Problems):  # semantic checks: one entry per problem
                    errors += [f"{where}.{p}" if where else p for p in found.problems]
                else:
                    errors.append(f"{where or '<root>'}: {e['msg']}")
            raise CardError(errors, source) from None


def _read_files(card: DatasetCard, path: Path) -> Listed:
    """The tree and the list of a card of the format 3; the files beside it are checked first."""
    assert card.files is not None
    problems = []
    for rel, sha in card.sha256.items():
        try:
            check_relative(rel)
            if hashlib.sha256((path.parent / rel).read_bytes()).hexdigest() != sha:
                problems.append(f"sha256: {rel} does not match its SHA-256")
        except (IntegrityError, OSError) as exc:
            problems.append(f"sha256: {exc}")
    if problems:
        raise CardError(problems, str(path))
    sizes = {name: split.size for name, split in card.splits.items()}
    words = [
        name for name, layer in card.layers.items()
        if layer.range is None and not all(v.isdigit() for v in layer.values or ["name"])
    ]  # fmt: skip
    words.append("split")  # a folder or a table for each split
    try:
        listed = read_listed(card.files, path, f"{card.name}@{card.version}", sizes, words)
        columns = {name for entry in listed.tree if entry.table for name in entry.table.columns}
        if unknown := sorted(columns - card.layers.keys()):
            raise ValueError(f"files.yaml: table: the card has no layers {unknown}")
        return listed
    except (OSError, EOFError, ValueError) as exc:  # EOFError: a cut gzip file
        raise CardError([f"files: {exc}"], str(path)) from None


def _with_manifests(data: dict[str, Any], source: str | None, folder: Path | None) -> Any:
    """Card data with the files and splits of every variant that has a manifest."""
    variants = data.get("variants")
    if not isinstance(variants, dict):
        return data
    problems = []
    filled = dict(variants)
    for key, variant in variants.items():
        if not isinstance(variant, dict) or not isinstance(variant.get("manifest"), dict):
            continue
        where = f"variants.{key}.manifest"
        manifest = variant["manifest"]
        if "files" in variant or "splits" in variant:
            problems.append(f"{where}: the files and splits are in the manifest, not the card")
            continue
        if folder is None:
            problems.append(f"{where}: a manifest is read from the folder of the card")
            continue
        try:
            rel = str(manifest.get("path"))
            check_relative(rel)
            raw = (folder / rel).read_bytes()
        except (IntegrityError, OSError) as exc:
            problems.append(f"{where}: {exc}")
            continue
        if hashlib.sha256(raw).hexdigest() != manifest.get("sha256"):
            problems.append(f"{where}: {rel} does not match its SHA-256")
            continue
        try:
            files, splits = read_manifest(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            problems.append(f"{where}: {rel}: {exc}")
            continue
        filled[key] = {**variant, "files": files, "splits": splits}
    if problems:
        raise CardError(problems, source)
    return {**data, "variants": filled}


def card_folder(folder: Path, version: str | None) -> Path:
    """The folder of one version of a card: `folder` has the latest version, and an earlier one
    is in a sub-folder with its name (`UTKFace/v1/card.yaml`)."""
    earlier = folder / (version or "")
    # an unreadable card is an error for the caller, not absent
    return earlier if version and os.path.lexists(earlier / CARD_FILE) else folder


def earlier_cards(folder: str | Path, latest: Mapping[str, DatasetCard]) -> list[DatasetCard]:
    """The earlier versions in a catalog folder, `<folder>/<name>/<version>/card.yaml`, beside its
    cards `latest` (`load_catalog`). Raises `CardError` listing the problems of every card."""
    cards: list[DatasetCard] = []
    problems: list[str] = []
    for path in sorted(Path(folder).glob(f"*/v[0-9]*/{CARD_FILE}")):
        try:
            card = DatasetCard.load(path, lists=False)
        except CardError as exc:
            problems += [f"{path}: {e}" for e in exc.errors]
            continue
        newer = latest.get(card.name)
        if (card.short_name, card.version) != (path.parents[1].name, path.parent.name):
            problems.append(f"{path}: the folder does not match {card.name}@{card.version}")
        elif newer is None or int(card.version[1:]) >= int(newer.version[1:]):
            problems.append(f"{path}: no later version of {card.name} is in the folder above")
        else:
            cards.append(card)
    if problems:
        raise CardError(problems, str(folder))
    return cards


def load_catalog(folder: str | Path) -> dict[str, DatasetCard]:
    """Read every card of a catalog folder: `<folder>/<name>/card.yaml`, keyed by full name.

    Each sub-folder must be named after its dataset, and names must be unique. The earlier
    versions of a card are read by `earlier_cards`. Raises
    `CardError` listing the problems of every card.
    """
    folder = Path(folder)
    cards: dict[str, DatasetCard] = {}
    problems: list[str] = []
    for path in sorted(folder.glob(f"*/{CARD_FILE}")):
        try:
            card = DatasetCard.load(path, lists=False)
        except CardError as exc:
            problems += [f"{path}: {e}" for e in exc.errors]
            continue
        if card.short_name != path.parent.name:
            problems.append(f"{path}: folder {path.parent.name!r} does not match {card.name!r}")
        elif card.name in cards:
            problems.append(f"{path}: {card.name!r} is defined twice")
        else:
            cards[card.name] = card
    if problems:
        raise CardError(problems, str(folder))
    return cards
