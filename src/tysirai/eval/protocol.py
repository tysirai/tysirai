"""Protocols: what a model is evaluated on, and how it is scored.

A protocol is a versioned file (`protocol/2`) of the core catalog,
`protocols/<pack>/<name>-<v>.yaml`, named `<pack>/<name>@<version>` (`str/benchmark@v1`). It
fixes every choice that changes a number:

- the datasets, each pinned to a card version, with its split (or several splits read as one,
  for example two folders of a cross-validation split), its group, and fixes of its labels
  (`label_map`);
- which media of the dataset feed which model input, which layer is the target, and which
  model output is the prediction;
- the preprocessing (for STR: the model's own processor node, on the images as stored), and a
  prefix graph run before every model (for age: face detection and alignment), the same for
  every model, so a comparison does not mix the method with the crops;
- the normalization of predictions and labels (text), or the clipping of predictions
  (numbers), and the metrics;
- the order of the table and the groups that are averaged.

Text metrics: `word_accuracy`, `one_minus_ned`. Numeric metrics (`tysirai.eval.metrics.
regression`): `mae`, `cs@k`, and MAE by age group when
`age_groups` is given (`epsilon_error`, which needs `target_std`, is a metric of the age
pack); for models that predict a class of age (`face/age/group`),
`class_accuracy` and `one_off`, with the labels put in the classes of `classes`. Detection
metrics (`tysirai.eval.metrics.detection`, the evaluation of WIDER FACE): `ap` over every face
and `ap@<subset>` over the faces of a subset, a layer of the card that lists them; the model
gives boxes, scores and a validity mask (`detection`). Verification metrics
(`tysirai.eval.metrics.verification`): `eer` (with its bootstrap interval), `eer_roc` and
`tar@far<x>` over trials, pairs of clips of the dataset listed in a file per dataset (`trials`),
scored by the cosine similarity of the model's embeddings (`verification`). Multi-label
metrics (`tysirai.eval.metrics.multilabel`): `auroc_mean` and `auroc_<class>`, with the classes
in the order of the model scores and of the target lists (`multilabel`). Single-label metrics
(`tysirai.eval.metrics.multiclass`): `accuracy`, `balanced_accuracy`, `f1_macro` and `auroc`,
from one probability per class (`multiclass`). Visual question
answering metrics (`tysirai.eval.metrics.vqa`): `exact_match` and `token_recall`, also over
the closed (`_closed`) and open (`_open`) questions (`vqa`); the protocol then feeds two model
inputs, the images and the questions (a `text` media of the card). A protocol uses one kind
of metrics.

A run records the protocol name and version; a change of any choice is a new version. A
`protocol/1` file (no prefix, text metrics) is read as `protocol/2`.

Built on: pydantic, pyyaml.
"""

from __future__ import annotations

import bisect
import difflib
import itertools
import json
import math
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import stdev
from typing import Annotated, Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, model_validator

from tysirai.catalog.derived import Derived, bases, closure, locate, sensitive_inputs
from tysirai.catalog.names import Names
from tysirai.catalog.protocols import (
    ProtocolFileError,
    ProtocolSource,
    dataset_entries,
    find_protocol,
    is_file_name,
    label_sources,
    needed_samples,
    own_protocol,
    test_sets,
)
from tysirai.catalog.selection import split_name
from tysirai.catalog.source import (
    CatalogUnavailableError,
    core_root,
    current,
    revision,
    status,
)
from tysirai.catalog.tiers import CatalogError, Found, find_card
from tysirai.core.schema import load_yaml
from tysirai.eval.corruptions import LEVELS, may_move
from tysirai.eval.corruptions import SET as CORRUPTION_SET
from tysirai.eval.metrics.card import MetricCard, card_for, in_family
from tysirai.eval.metrics.classification import BinaryScores
from tysirai.eval.metrics.detection import DetectionScores
from tysirai.eval.metrics.generation import SetScores
from tysirai.eval.metrics.multiclass import MulticlassScores
from tysirai.eval.metrics.multilabel import RESERVED, MultilabelScores, metric_name
from tysirai.eval.metrics.regression import NumberScores
from tysirai.eval.metrics.segmentation import SegmentationScores
from tysirai.eval.metrics.selective import SELECTIVE
from tysirai.eval.metrics.text import TextScores
from tysirai.eval.metrics.verification import VerificationScores
from tysirai.eval.metrics.vqa import VqaScores
from tysirai.hosts.names import LATEST, RefError, check_version, parse_ref

__all__ = [
    "PROTOCOL_SCHEMA",
    "Binary",
    "DatasetEntry",
    "Detection",
    "Group",
    "GroupsBy",
    "Multiclass",
    "Multilabel",
    "Normalization",
    "Prefix",
    "Protocol",
    "ProtocolError",
    "Trials",
    "Verification",
    "Vqa",
    "load_protocol",
]

PROTOCOL_SCHEMA: Literal["protocol/2"] = "protocol/2"
NonEmpty = Annotated[str, Field(min_length=1)]
Line = Annotated[str, Field(pattern=r"^[^\r\n]*\S[^\r\n]*$")]
CLASS_METRICS = ("class_accuracy", "one_off")
CORE_METRIC = re.compile(
    r"(word_accuracy|one_minus_ned|mae|cs@[1-9][0-9]?"
    r"|class_accuracy|one_off|ap(@[a-z][a-z0-9_]*)?|coco_ap(50|75)?|coco_ar100"
    r"|dice|iou|accuracy|precision|recall|specificity|pooled_dice|pooled_iou|hd95"
    r"|f1|f1_macro_by|balanced_accuracy|f1_macro|auroc|quadratic_kappa"
    r"|eer|eer_roc|tar@far([1-9][0-9]?|0\.1|0\.01|0\.001)|min_dcf@0\.0[15]"
    r"|auroc_[a-z0-9_]+|ece|brier|(ece|brier)_[a-z0-9_]+"
    r"|aurc|augrc|accuracy@cov([1-9][0-9]?|100)|coverage@err[1-9][0-9]?"
    r"|(exact_match|token_recall)(_closed|_open)?|frechet|mmd)"
)
"""The metrics that the scorers of the families compute; a protocol may add the metrics of a
pack, whose cards name their scorer (decision 62, item 12)."""
Metric = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*(@[a-z0-9_.]+)?$")]


def scores_missing(family: str, metric: str) -> bool:
    """Whether a sample without an answer is in the value of the metric, so that its weight in an
    average is the number of all samples (#717)."""
    from tysirai.eval.metrics.card import card_for

    return card_for(family, metric).missing in ("wrong", "worst", "lowest")


def pack_card(family: str, name: str) -> MetricCard | None:
    """The card of a pack metric `name` of `family`, if one names a scorer."""
    try:
        card = card_for(family, name)
    except KeyError:
        return None
    return card if card.scorer is not None else None


ADDED_FIELDS = (
    "target_std", "prefix", "clip", "age_groups", "classes", "detection", "verification",
    "binary", "multilabel", "vqa", "multiclass", "by_layers",
    "generation", "folds", "sensitive_inputs", "groups_by", "min_group", "corruptions",
)  # fmt: skip
"""Fields added after `protocol/1` (tysirai 0.0.5); a new field joins this list, so that the
identity of a protocol that does not use it does not change (`Protocol.identity`)."""
GROUPED = ("text", "number", "binary", "multiclass", "multilabel")
"""The families of metrics that take `groups_by`."""
UNKNOWN_GROUP = "unknown"
_NAME = re.compile(r"[a-z0-9_]+/[a-z0-9_-]+")
_DATASET_NAME = re.compile(r"[A-Za-z0-9][\w.-]*/[A-Za-z0-9][\w.-]*/[a-z0-9_-]+")
"""A protocol of the `protocols.yaml` of a dataset: `org/dataset/age`."""
MULTILABEL_METRIC = re.compile(r"^(auroc|ece|brier)_[a-z0-9_]+$")


class ProtocolError(ValueError):
    """A protocol is invalid or cannot be found; `errors` lists every problem."""

    def __init__(self, errors: list[str], source: str | None = None) -> None:
        self.errors = errors
        where = f"{source}: " if source else ""
        super().__init__(where + "; ".join(errors))


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Problems(ValueError):
    """Several independent problems, each `field: message`, reported apart."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("; ".join(problems))


class Normalization(_Strict):
    """Applied to predictions and labels before the metrics."""

    lowercase: bool = True
    keep: NonEmpty | None = "a-z0-9"
    """Characters kept, as the inside of a regular expression class; `None` keeps all."""

    @model_validator(mode="after")
    def _compiles(self) -> Normalization:
        if self.keep is not None:
            if "[" in self.keep or "]" in self.keep or self.keep.startswith("^"):
                raise ValueError("keep: one character class, without '[', ']' or a leading '^'")
            try:
                re.compile(f"[^{self.keep}]")
            except re.error as exc:
                raise ValueError(f"keep: not a character class: {exc}") from None
        return self


class Group(_Strict):
    """A group of datasets in the table."""

    title: Line
    average: bool = True
    """`False`: the datasets of the group are reported, but the group has no average."""


class Prefix(_Strict):
    """A graph run before every model: its input is the protocol input, one of its outputs
    feeds the model in place of the images."""

    graph: NonEmpty | None = None
    """File of the graph, relative to the folder of the protocols, for example
    `prefixes/yunet-align5-v1.json`."""
    model: NonEmpty | None = None
    """In place of `graph`, a published model with its version: `tysirai/YuNet-FaceCrop@v1`."""
    not_found: Literal["drop", "image"] = "drop"
    """A sample where `found` is false: not scored (`drop`), or the model gets the full image,
    scaled into the size of the output with black borders (`image`). A protocol of a
    `protocols.yaml` has `image`, unless its data says `missing: drop`."""
    output: NonEmpty
    """Output of the prefix that feeds the model input, for example `faces`."""
    found: NonEmpty | None = None
    """Boolean output marking the samples where the prefix found its object (a face); the
    others are counted and not scored."""
    valid: NonEmpty | None = None
    """Boolean output `(B, N)` of a prefix that gives all the faces of an image (`N` slots):
    the slots that hold a face. The model then gets, per sample, its valid crops first,
    padded with black to the most faces of the batch, with and without the prefix cache."""
    then: list[Derived] = Field(default_factory=list)
    """The functions that change the output, one image at a time, before the model gets it."""

    @model_validator(mode="after")
    def _check(self) -> Prefix:
        if (self.graph is None) == (self.model is None):
            raise ValueError("give either graph or model")
        if self.model is not None:
            ref = parse_ref(self.model)  # a RefError is a ValueError
            if ref.kind != "logical" or ref.version in (None, LATEST):
                raise ValueError(f"model: expected org/name@v1, got {self.model!r}")
        if self.not_found == "image" and (self.found is None or self.valid is not None):
            raise ValueError("not_found: image needs `found`, and an output of one image")
        if self.then and self.valid is not None:
            raise ValueError("then: needs an output of one image")
        return self


class Detection(_Strict):
    """The outputs of a detector besides its boxes (`prediction`), as `DETECTIONS` of the face
    pack: per image `N` slots of a box `x, y, w, h` and a score, with a validity mask."""

    scores: NonEmpty
    valid: NonEmpty


class Verification(_Strict):
    """How the trials of a verification protocol are scored. A trial names two clips, each
    `<key>/<role>`: the sample whose layer `key` has that value, and its media `clips[role]`
    (`P0001/parent`). Each clip is fed alone to the model input; the score of a trial is the
    cosine similarity of the two embeddings that the model gives as `prediction`."""

    key: NonEmpty
    """Layer of the card that names a sample in the trials files, unique per sample."""
    clips: dict[Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")], NonEmpty] = Field(min_length=1)
    """Role in a clip name to the media of the card, for example `{"parent": "parent_audio"}`."""
    scoring: Literal["cosine"] = "cosine"


class Binary(_Strict):
    """Binary classification metrics (`tysirai.eval.metrics.classification`): the prediction
    and the target are the classes 0 and 1, 1 the positive class. With `by`, the metrics are
    also given per value of that layer, under the names of `values` when given."""

    by: NonEmpty | None = None
    """Layer of the card, for example `eye`."""
    values: dict[str, NonEmpty] = Field(default_factory=dict)
    """Value of the layer to the name shown, for example `{"zuo": "left", "you": "right"}`."""


class Multilabel(_Strict):
    """Multi-label metrics (`tysirai.eval.metrics.multilabel`): the prediction is one score per
    class, `(B, K)`, and the target one label per class (1, 0; -1 or null not scored), both in
    the order of `classes`."""

    classes: list[NonEmpty] = Field(min_length=2)
    """The class names, for example the findings of a chest X-ray; `auroc_<class>` is the
    metric of one class, the name in lower case with `_` for other characters."""


class Multiclass(_Strict):
    """Single-label metrics (`tysirai.eval.metrics.multiclass`): the prediction is one
    probability per class, `(B, K)`, and the target the class number, 0 to K-1, in the order of
    `classes`."""

    classes: list[NonEmpty] = Field(min_length=2)
    """The class names, for example `[no_tumor, tumor]`."""


class Vqa(_Strict):
    """Visual question answering metrics (`tysirai.eval.metrics.vqa`): the prediction is one
    answer per question, the target the answer of the dataset. With `kind`, a layer of the card
    says which questions are closed; without, a question is closed when its answer is yes or
    no."""

    kind: NonEmpty | None = None
    """Layer of the card with the kind of each question, for example `answer_type`."""
    values: dict[str, Literal["closed", "open"]] = Field(default_factory=dict)
    """Value of the layer to the kind, for example `{"CLOSED": "closed", "OPEN": "open"}`."""


class GroupsBy(_Strict):
    """A layer whose values split the samples into groups, each with its own scores
    (`tysirai.eval.scorers`). A sample without a value is in the group `unknown`."""

    layer: NonEmpty | Annotated[list[NonEmpty], Field(min_length=2)]
    """Layer of the card, for example `hospital`, or several: `[hospital, sex]` gives a group for
    each pair of values, named `north, F`."""
    values: dict[str, NonEmpty] = Field(default_factory=dict)
    """Value of the layer to the name shown, for example `{"F": "women", "M": "men"}`; values
    with one name are one group."""
    edges: list[float] = Field(default_factory=list)
    """Edges of the groups of a layer of numbers, increasing: `[18, 65]` gives `<18`,
    `18 to <65` and `>=65`."""

    @model_validator(mode="after")
    def _one_way(self) -> GroupsBy:
        if len(set(self.layers)) != len(self.layers):
            raise ValueError("a layer is repeated")
        if self.values and self.edges:
            raise ValueError("give values or edges, not both")
        if len(self.layers) > 1 and (self.values or self.edges):
            raise ValueError("values and edges are for one layer")
        if self.edges != sorted(set(self.edges)) or not all(map(math.isfinite, self.edges)):
            raise ValueError("the edges must increase")
        return self

    @property
    def layers(self) -> list[str]:
        return [self.layer] if isinstance(self.layer, str) else self.layer

    @property
    def key(self) -> str:
        """Its name in the scores: `hospital`, or `hospital, sex`."""
        return ", ".join(self.layers)

    def group(self, values: Mapping[str, Any]) -> str:
        """The group of a sample, from its layers. `ValueError` for a value that names none."""
        names = [self._group(values.get(layer)) for layer in self.layers]
        if len(names) > 1:  # "Paris, North" of one layer is not "Paris" and "North" of two
            names = [
                json.dumps(n, ensure_ascii=False) if ", " in n or '"' in n else n for n in names
            ]
        return ", ".join(names)

    def _group(self, value: Any) -> str:
        if value is None or value == "" or value != value:  # NaN: no value in a table of numbers
            return UNKNOWN_GROUP
        if not isinstance(value, str | int | float):
            raise ValueError(f"a group is a text or a number, not {type(value).__name__}")
        if not self.edges:
            return self.values.get(str(value), str(value))
        if isinstance(value, str | bool):
            raise ValueError(f"edges need numbers, got {value!r}")
        return self._ranges[bisect.bisect_right(self.edges, value)]

    @property
    def _ranges(self) -> list[str]:
        shown = [str(int(e)) if e.is_integer() else str(e) for e in self.edges]
        between = [f"{a} to <{b}" for a, b in itertools.pairwise(shown)]
        return [f"<{shown[0]}", *between, f">={shown[-1]}"] if shown else []

    def in_order(self, groups: Iterable[str]) -> list[str]:
        """Each group once: by the edges, else in text order; `unknown` last."""
        ranges = self._ranges
        return sorted(
            set(groups),
            key=lambda g: (g == UNKNOWN_GROUP, ranges.index(g) if g in ranges else 0, g),
        )


class Features(_Strict):
    """The encoder whose output is compared, in place of the data."""

    model: NonEmpty
    """Pinned model, for example `lab/encoder@v1`."""
    output: NonEmpty
    """Its output with one row of features per sample, as `node:port`."""

    @model_validator(mode="after")
    def _pinned(self) -> Features:
        try:
            ref = parse_ref(self.model)
        except RefError as exc:
            raise ValueError(f"model: {exc}") from None
        if ref.kind == "package":
            raise ValueError(f"model: {self.model!r} is an address of your own host: nobody else "
                             "can load it")  # fmt: skip
        if ref.kind == "file" or ref.version in (None, LATEST):
            raise ValueError(f"model: pin a version, for example {self.model}@v1")
        return self


class Generation(_Strict):
    """How the samples of a generative model are drawn (`tysirai.sampling`) and compared, as a
    set, with each dataset of the protocol, the reference (`tysirai.eval.metrics.generation`)."""

    samples: int = Field(ge=2)
    """Samples per set. It has no default: the Fréchet distance depends on it."""
    sets: int = Field(default=1, ge=1)
    """Independent sets; the scores are their mean, with the standard deviation."""
    first_seed: int = Field(default=0, ge=0)
    solver: Literal["euler", "ancestral"]
    steps: int = Field(ge=1)
    precision: Literal["no", "fp16", "bf16"] = "no"
    """Precision of the network while it draws, as `tysirai sample --precision`."""
    features: Features | None = None
    """Without it, the values of the samples themselves are compared."""


class Corruptions(_Strict):
    """Changed copies of the test images that are scored next to the images as they are
    (`tysirai.eval.corruptions`)."""

    set: Annotated[str, Field(pattern=f"^{CORRUPTION_SET}$")]
    """A set of changes with its version, for example `corruptions/basic@v1`."""
    levels: list[Annotated[int, Field(ge=1, le=LEVELS)]] = Field(default=[1, 3, 5], min_length=1)

    @model_validator(mode="after")
    def _increase(self) -> Corruptions:
        if self.levels != sorted(set(self.levels)):
            raise ValueError("levels: the levels must increase")
        return self


_CORRUPTIBLE = (
    "text", "number", "binary", "multilabel", "multiclass", "detection", "segmentation",
)  # fmt: skip
"""The families whose test images can be changed. shortcut: not `vqa`, which also reads questions;
add it when somebody needs it."""


class Trials(_Strict):
    """The trials file of one dataset: a CSV with the header `left,right,label` (and optional
    columns), one trial per row, `label` 1 for a positive trial and 0 for a negative one."""

    file: NonEmpty
    """Relative to the folder of the protocols, for example `trials/pairs-test.csv`."""
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class DatasetEntry(_Strict):
    """One evaluated dataset split, in table order."""

    name: Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")]
    """Column name in the table, for example `IIIT5K`; also the name of its predictions file, so
    letters, digits, `.`, `_` and `-` only, starting with a letter or a digit."""
    dataset: NonEmpty
    """Pinned card, for example `tysirai/IIIT5K-STR@v1`."""
    split: NonEmpty | Annotated[list[NonEmpty], Field(min_length=1)]
    """A split of the card, or several splits read one after the other as one set."""
    group: NonEmpty
    benchmark: NonEmpty | None = None
    """The benchmark that defines the scored samples, for example
    `isic/isic2018-official@v1`: its `test` part of fold `fold` must be the official split
    `split` of `dataset`."""
    fold: int | None = Field(default=None, ge=0)
    """The fold of `benchmark` whose `test` part this split is; fold 0 when it is left out."""
    label_map: dict[str, str] = Field(default_factory=dict)
    """Text labels replaced before scoring, for example `{"10": "0"}` for SVHN; not allowed with
    numeric metrics."""
    trials: Trials | None = None
    """Verification metrics: the trials scored on this dataset."""
    missing: Literal["drop"] | None = None
    """`drop`: the samples without the images of an alternative of the card are left out; without
    it they are an error. In a `protocols.yaml` it also leaves out the samples where the model of
    a made field found nothing; without it they are scored on the full image."""
    fields: dict[str, Derived] = Field(default_factory=dict)
    """The fields made from others that the protocol reads (`tysirai.catalog.derived`)."""
    lacks: list[NonEmpty] = Field(default_factory=list)
    """The classes of a single-label protocol that this dataset does not have. The balanced
    accuracy is over the classes that it has."""

    @model_validator(mode="after")
    def _pinned(self) -> DatasetEntry:
        try:
            ref = parse_ref(self.dataset)
        except RefError as exc:
            raise ValueError(f"dataset: {exc}") from None
        if ref.kind != "logical" or ref.version in (None, LATEST):
            raise ValueError(f"dataset: pin a version, for example {self.dataset}@v1")
        if len(set(self.splits)) != len(self.splits):
            raise ValueError(f"split: {self.splits} repeats a split")
        if self.fold is not None and self.benchmark is None:
            raise ValueError("fold: needs a benchmark")
        return self

    @property
    def splits(self) -> list[str]:
        return [self.split] if isinstance(self.split, str) else list(self.split)


class Protocol(_Strict):
    """A versioned evaluation protocol."""

    _folder: Path | None = PrivateAttr(default=None)
    """The folder of the protocol file, where its prefix graph is; set by `load`."""
    _catalog: str | None = PrivateAttr(default=None)
    _catalog_revision: str | None = PrivateAttr(default=None)

    protocol: Literal["protocol/1", "protocol/2"] = PROTOCOL_SCHEMA
    name: NonEmpty
    """`<pack>/<name>`, for example `str/benchmark`."""
    version: NonEmpty
    title: Line
    task: NonEmpty
    inputs: dict[str, NonEmpty] = Field(min_length=1)
    """Model input to the media of the dataset that feeds it, for example `{"images": "image"}`."""
    target: str = ""
    """Layer of the dataset that holds the label; every protocol but a generation one has it."""
    target_std: NonEmpty | None = None
    """Layer with the standard deviation of the label (apparent age), for `epsilon_error` of the
    age pack, which reads it from the records (`label_std`)."""
    prediction: str = ""
    """Output of the model that is scored, for example `text:labels`; not of a generation
    protocol, which scores the samples."""
    preprocessing: Line
    prefix: Prefix | None = None
    normalization: Normalization = Field(default_factory=Normalization)
    """Text predictions and labels only."""
    clip: tuple[float, float] | None = None
    """Numeric predictions are bounded to `[low, high]` before scoring."""
    metrics: list[Metric] = Field(min_length=1)
    primary: Metric
    age_groups: list[int] = Field(default_factory=list)
    """Edges of the age groups of `mae_by_age_group`, increasing: `[0, 13, 20, 30]` gives
    0-12, 13-19, 20-29 and 30+."""
    by_layers: list[NonEmpty] = Field(default_factory=list)
    """Layers of the datasets whose values split the MAE (`mae_by_layer`), for example
    `[gender, race]`; a sample without a value is in no group. Numeric metrics only."""
    detection: Detection | None = None
    """Detection metrics: the score and validity outputs of the model."""
    classes: list[int] = Field(default_factory=list)
    """Lower edges of the classes of `class_accuracy` and `one_off`, increasing: `[0, 3, 10]`
    gives the classes 0-2, 3-9 and 10+, numbered 0, 1, 2; the prediction is the class number."""
    verification: Verification | None = None
    """Verification metrics: how a trial names its clips and is scored. The one model input
    (`inputs`) then maps to `clip`, each clip of the trials in turn."""
    binary: Binary | None = None
    """Binary classification metrics: `accuracy`, `precision`, `recall`, `f1`, `specificity`,
    `f1_macro_by` (the names of the first four are also segmentation metrics)."""
    multilabel: Multilabel | None = None
    """Multi-label metrics: `auroc_mean` and `auroc_<class>`."""
    multiclass: Multiclass | None = None
    """Single-label metrics: `accuracy`, `balanced_accuracy`, `f1_macro`, `auroc`,
    `quadratic_kappa` (`accuracy`
    is also a binary and a segmentation metric)."""
    vqa: Vqa | None = None
    """Visual question answering metrics: `exact_match` and `token_recall`; the only metrics
    with two model inputs, the images and the questions."""
    generation: Generation | None = None
    """Metrics of generated sets: `frechet` and `mmd`."""
    folds: Literal["pooled"] | None = None
    """Of a protocol whose datasets are the folds of one dataset: the average is the score of all
    predictions together, not the mean of the scores of the folds."""
    _several_folds: bool = PrivateAttr(default=False)
    sensitive_inputs: list[NonEmpty] = Field(default_factory=list)
    """The sensitive labels that the model reads, or that its inputs are made from: those that
    `allow_sensitive` permits in the `protocols.yaml` of a dataset."""
    groups_by: list[GroupsBy] = Field(default_factory=list)
    """Layers of the datasets whose values split the samples into groups (hospital, sex, age):
    every metric is also given per group, with the worst group, the gap and the mean over the
    groups of the primary metric. Text, numeric, binary, single-label and multi-label metrics."""
    min_group: int = Field(default=100, ge=1)
    """A group with fewer samples is reported, and left out of the worst group, the gap and the
    mean: its score is mostly chance."""
    corruptions: Corruptions | None = None
    """The scores on changed images, next to the usual ones; the primary metric and the ranking
    are those of the images as they are."""
    groups: dict[str, Group] = Field(min_length=1)
    datasets: list[DatasetEntry] = Field(min_length=1)
    notes: list[Line] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check(self) -> Protocol:
        problems = []
        if not (_NAME.fullmatch(self.name) or _DATASET_NAME.fullmatch(self.name)):
            problems.append(f"name: expected '<pack>/<name>', got {self.name!r}")
        try:
            check_version(self.version)
        except RefError as exc:
            problems.append(f"version: {exc}")
        for name in ("target", "prediction"):
            if self.generation is None and not getattr(self, name):
                what = "the output of the model, for example age:years"
                problems.append(f"{name}: Field required" + f": {what}" * (name == "prediction"))
            elif self.generation is not None and getattr(self, name):
                problems.append(f"{name}: a generation protocol has none")
        if self.primary not in self.metrics:
            problems.append(f"primary: {self.primary!r} is not in metrics")
        if not self.core_metrics:  # the family of a protocol is read from its core metrics
            problems.append("metrics: name at least one metric that the family scores itself")
            raise _Problems(problems)
        if len({in_family("text", m) for m in self.core_metrics}) > 1:
            problems.append("metrics: text and numeric metrics are not mixed")
        if self.protocol == "protocol/1" and (
            self.prefix or self.clip or self.age_groups or self.target_std or self.groups_by
            or not self.text
        ):  # fmt: skip
            problems.append("protocol: prefix, clip, groups_by, numeric metrics need protocol/2")
        if "epsilon_error" in self.metrics and self.target_std is None:
            problems.append("target_std: epsilon_error needs the layer of the label deviation")
        kinds = {in_family("detection", m) for m in self.core_metrics}
        if any(m.endswith("_weighted") for m in self.metrics):  # the name of the averages
            problems.append("metrics: a metric name does not end in `_weighted`")
        if len(kinds) > 1:
            problems.append("metrics: detection metrics are not mixed with other metrics")
        elif kinds == {True} and (
            self.detection is None or self.prefix or self.clip or self.age_groups
        ):
            problems.append("detection: detection metrics need `detection`, no prefix and no clip")
        elif kinds == {False} and self.detection is not None:
            problems.append("detection: only for the detection metrics (ap, coco_ap)")
        if self.corruptions is not None and self.family not in _CORRUPTIBLE:
            problems.append(f"corruptions: not for a {self.family} protocol")
        if self.text and self.prefix is not None:
            problems.append("prefix: text protocols do not run a prefix yet")
        if self.text and (self.clip or self.age_groups or self.target_std):
            problems.append("clip, age_groups and target_std are for numeric metrics")
        if self.clip is not None and self.clip[0] >= self.clip[1]:
            problems.append(f"clip: {list(self.clip)} is not an interval")
        if self.by_layers and (self.family != "number" or "mae" not in self.core_metrics):
            problems.append("by_layers: only for numeric metrics with mae")
        if len(set(self.by_layers)) != len(self.by_layers):
            problems.append("by_layers: a layer is repeated")
        if self.groups_by and self.family not in GROUPED:
            problems.append(f"groups_by: not for {self.family} metrics")
        keys = [g.key for g in self.groups_by]
        problems += [
            f"groups_by: {k!r} is repeated" for k in sorted(set(keys)) if keys.count(k) > 1
        ]
        # its default is fine: a protocol written with every field is read again
        if self.min_group != type(self).model_fields["min_group"].default and not self.groups_by:
            problems.append("min_group: needs groups_by")
        if self.age_groups != sorted(set(self.age_groups)):
            problems.append("age_groups: the edges must increase")
        if self.classes != sorted(set(self.classes)):
            problems.append("classes: the edges must increase")
        if self.binary is not None:
            other = sorted(m for m in set(self.core_metrics) if not in_family("binary", m))
            if other:
                problems.append(f"binary: {other} are not binary metrics")
            if self.prefix or self.clip or self.age_groups or self.target_std or self.classes:
                problems.append("binary: binary metrics take no prefix, clip or class edges")
            if "f1_macro_by" in self.core_metrics and self.binary.by is None:
                problems.append("binary: f1_macro_by needs `by`")
            if self.binary.values and self.binary.by is None:
                problems.append("binary: values name the values of `by`")
        elif set(self.core_metrics) & {"f1", "f1_macro_by"}:
            problems.append("binary: f1 and f1_macro_by need the `binary` section")
        if self.multiclass is not None:
            other = sorted(m for m in set(self.core_metrics) if not in_family("multiclass", m))
            if other:
                problems.append(f"multiclass: {other} are not single-label metrics")
            if self.clip or self.age_groups or self.target_std or self.classes:
                problems.append("multiclass: single-label metrics take no clip or edges")
            if self.binary is not None:
                problems.append("multiclass: a protocol has `binary` or `multiclass`, not both")
            if len(set(self.multiclass.classes)) != len(self.multiclass.classes):
                problems.append("multiclass: a class name is repeated")
        elif set(self.core_metrics) & {
            "balanced_accuracy", "f1_macro", "auroc", "quadratic_kappa", "ece", "brier"
        }:  # fmt: skip
            problems.append(
                "multiclass: balanced_accuracy, f1_macro, auroc, quadratic_kappa, ece and brier "
                "need the `multiclass` section"
            )
        elif confident := sorted(m for m in self.core_metrics if SELECTIVE.fullmatch(m)):
            problems.append(f"multiclass: {confident} need the `multiclass` section")
        # the binary and multiclass sections take the names they share with the segmentation metrics
        by_mask = (
            set()
            if self.binary or self.multiclass
            else {in_family("segmentation", m) for m in self.core_metrics}
        )
        if len(by_mask) > 1:
            problems.append("metrics: segmentation metrics are not mixed with other metrics")
        elif by_mask == {True} and (self.prefix or self.clip or self.age_groups or self.target_std):
            problems.append("metrics: segmentation metrics take no prefix, clip or age_groups")
        by_class = {m in CLASS_METRICS for m in self.core_metrics}
        if len(by_class) > 1:
            problems.append("metrics: class metrics are not mixed with other metrics")
        elif by_class == {True} and (len(self.classes) < 2 or self.clip or self.age_groups):
            problems.append(
                "classes: class metrics need 2 or more class edges, no clip and no age_groups"
            )
        elif by_class == {False} and self.classes:
            problems.append("classes: only for class_accuracy and one_off")
        by_trial = {in_family("verification", m) for m in self.core_metrics}
        if len(by_trial) > 1:
            problems.append("metrics: verification metrics are not mixed with other metrics")
        elif by_trial == {True}:
            if self.verification is None or self.prefix or self.clip or self.age_groups:
                problems.append(
                    "verification: verification metrics need `verification`, no prefix and no clip"
                )
            if list(self.inputs.values()) != ["clip"]:
                problems.append("inputs: a verification protocol feeds one model input, `clip`")
            if any(d.trials is None for d in self.datasets):
                problems.append("datasets: each dataset of a verification protocol has `trials`")
        elif self.verification is not None or any(d.trials for d in self.datasets):
            problems.append(
                "verification: only for the verification metrics (eer, tar@far, min_dcf)"
            )
        by_auroc = {bool(MULTILABEL_METRIC.match(m)) for m in self.core_metrics}
        if len(by_auroc) > 1:
            problems.append("metrics: multi-label metrics are not mixed with other metrics")
        elif by_auroc == {True}:
            if self.multilabel is None:
                problems.append("multilabel: auroc metrics need the `multilabel` section")
            else:
                per_class = {metric_name(c) for c in self.multilabel.classes}
                known = {
                    metric_name(c, m) for c in [*self.multilabel.classes, "mean"]
                    for m in ("auroc", "ece", "brier")
                }  # fmt: skip
                if len(per_class) != len(self.multilabel.classes) or RESERVED & per_class:
                    problems.append(
                        "multilabel: two classes give one metric name, or auroc_mean(_interval)"
                    )
                unknown = sorted(set(self.core_metrics) - known)
                if unknown:
                    problems.append(f"multilabel: {unknown} name no class")
            if self.prefix or self.clip or self.age_groups or self.target_std or self.classes:
                problems.append("multilabel: multi-label metrics take no prefix, clip or edges")
        elif self.multilabel is not None:
            problems.append("multilabel: only for the multi-label metrics (auroc)")
        if self.multiclass is None and any(d.lacks for d in self.datasets):
            problems.append("lacks: only for a label with one class per sample")
        by_answer = {in_family("vqa", m) for m in self.core_metrics}
        if len(by_answer) > 1:
            problems.append("metrics: VQA metrics are not mixed with other metrics")
        elif by_answer == {True}:
            if self.vqa is None:
                problems.append("vqa: exact_match and token_recall need the `vqa` section")
            elif bool(self.vqa.kind) != bool(self.vqa.values):
                problems.append("vqa: `kind` and `values` go together")
            if self.prefix or self.clip or self.age_groups or self.target_std or self.classes:
                problems.append("vqa: VQA metrics take no prefix, clip or edges")
            if len(self.inputs) != 2:
                problems.append(
                    "inputs: a VQA protocol feeds two model inputs, images and questions"
                )
        elif self.vqa is not None:
            problems.append("vqa: only for the VQA metrics (exact_match, token_recall)")
        by_set = {in_family("generation", m) for m in self.core_metrics}
        if by_set == {True, False}:
            problems.append("metrics: frechet and mmd are not mixed with other metrics")
        elif by_set == {True} and self.generation is None:
            problems.append("generation: frechet and mmd need the `generation` section")
        elif by_set == {False} and self.generation is not None:
            problems.append("generation: only for frechet and mmd")
        if self.generation is not None and (
            self.prefix or self.clip or self.age_groups or self.target_std or self.classes
        ):
            problems.append("generation: takes no prefix, clip or edges")
        if len(self.inputs) > 1 and by_answer != {True}:
            problems.append("inputs: only VQA protocols feed more than one model input")
        names = [d.name.casefold() for d in self.datasets]  # also file names: ignore case
        repeated = sorted({d.name for d in self.datasets if names.count(d.name.casefold()) > 1})
        if repeated:
            problems.append(f"datasets: names {repeated} are repeated")
        for i, entry in enumerate(self.datasets):
            if entry.group not in self.groups:
                problems.append(f"datasets.{i}.group: {entry.group!r} is not a group")
            if entry.label_map and not self.text:
                problems.append(f"datasets.{i}.label_map: replaces text labels only")
        empty = sorted(set(self.groups) - {d.group for d in self.datasets})
        if empty:
            problems.append(f"groups: {empty} have no dataset")
        for metric in self.pack_metrics:
            if pack_card(self.family, metric) is None:
                problems.append(
                    f"metrics: {metric!r} is no metric of the {self.family} family, nor a "
                    "card of a pack with a scorer"
                )
        if problems:
            raise _Problems(problems)
        return self

    @property
    def media(self) -> set[str]:
        """The media of the dataset that the model reads."""
        source = self.inputs if self.verification is None else self.verification.clips
        return set(source.values())

    def _unread(self, kind: str | None, made: Derived | None) -> str | None:
        """What an input is, when the evaluation cannot give it to the model; else None. `kind` is
        its type in the card, `made` how it is made from other fields. A verification decodes the
        audio of its clips, and a VQA protocol feeds images and texts of the card."""
        if self.is_verification:
            return None
        if made is not None:
            way = next(w for w in ("bins", "map", "join", "apply") if getattr(made, w) is not None)
            # only a function can give an image
            return f"made by {way}" if way != "apply" or self.is_vqa else None
        if self.is_vqa:
            return None if kind in (None, "image", "text") else kind
        return kind if kind in ("text", "audio") else None

    @property
    def layers(self) -> set[str]:
        """The layers of the dataset that the scores read."""
        key = None if self.verification is None else self.verification.key
        kind = None if self.vqa is None else self.vqa.kind
        by = None if self.binary is None else self.binary.by
        named = (self.target, self.target_std, *self.subsets, *self.by_layers, key, kind, by,
                 *self.group_layers)  # fmt: skip
        return {layer for layer in named if layer}

    @property
    def group_layers(self) -> list[str]:
        """The layers that name the groups of `groups_by`, each once."""
        return list(dict.fromkeys(layer for g in self.groups_by for layer in g.layers))

    @property
    def core_metrics(self) -> list[str]:
        """The metrics that the scorer of the family computes."""
        return [m for m in self.metrics if CORE_METRIC.fullmatch(m)]

    @property
    def pack_metrics(self) -> list[str]:
        """The metrics that the scorer of a pack card computes (decision 62, item 12)."""
        return [m for m in self.metrics if not CORE_METRIC.fullmatch(m)]

    @property
    def family(self) -> str:
        """The family of the metrics, one of `tysirai.eval.metrics.card.FAMILIES`: the scorer
        of the protocol (`tysirai.eval.scorers`)."""
        if self.is_verification:
            return "verification"
        if self.is_segmentation:
            return "segmentation"
        if self.is_detection:
            return "detection"
        for family in ("vqa", "multilabel", "multiclass", "binary", "generation"):
            if getattr(self, family) is not None:
                return family
        return "text" if self.text else "number"

    @property
    def text(self) -> bool:
        """Text metrics (else numeric)."""
        return in_family("text", self.core_metrics[0])

    @property
    def is_detection(self) -> bool:
        """Detection metrics (`ap`, `ap@<subset>`, `coco_ap`, ...)."""
        return in_family("detection", self.core_metrics[0])

    @property
    def is_segmentation(self) -> bool:
        """Segmentation metrics (`dice`, `iou`, `hd95`, ...)."""
        return (
            self.binary is None
            and self.multiclass is None
            and in_family("segmentation", self.core_metrics[0])
        )

    @property
    def is_binary(self) -> bool:
        """Binary classification metrics (the `binary` section)."""
        return self.binary is not None

    @property
    def is_multilabel(self) -> bool:
        """Multi-label metrics (the `multilabel` section)."""
        return self.multilabel is not None

    @property
    def is_multiclass(self) -> bool:
        """Single-label metrics (the `multiclass` section)."""
        return self.multiclass is not None

    @property
    def is_vqa(self) -> bool:
        """Visual question answering metrics (the `vqa` section)."""
        return self.vqa is not None

    @property
    def is_verification(self) -> bool:
        """Verification metrics (`eer`, `tar@far<x>`, `min_dcf@<p>`)."""
        return in_family("verification", self.core_metrics[0])

    @property
    def subsets(self) -> list[str]:
        """The layers of the subsets of the `ap@<subset>` metrics, in metric order."""
        return [m.split("@", 1)[1] for m in self.core_metrics if "@" in m and self.is_detection]

    @property
    def prefix_found(self) -> bool:
        """The prefix marks the samples where it found its object, and only these are scored."""
        prefix = self.prefix
        return prefix is not None and prefix.found is not None and prefix.not_found == "drop"

    @property
    def ref(self) -> str:
        """`<name>@<version>`, as runs record it."""
        return f"{self.name}@{self.version}"

    def identity(self) -> dict[str, Any]:
        """The content of the protocol that runs record (hashed as `protocol.sha256`): every
        field, except the fields added after `protocol/1` while they hold their default, so a
        protocol that does not use them keeps the identity of the earlier framework."""
        data = self.model_dump(mode="json")
        for name in ADDED_FIELDS:
            if data[name] == type(self).model_fields[name].get_default(call_default_factory=True):
                del data[name]
        if data.get("prefix") and data["prefix"]["valid"] is None:  # added after tysirai 0.1.1
            del data["prefix"]["valid"]
        if self.prefix is not None:  # `then` was added after tysirai 0.1.9
            del data["prefix"]["then"]
            if self.prefix.then:
                data["prefix"]["then"] = [spec.content() for spec in self.prefix.then]
        if data.get("prefix") and data["prefix"]["not_found"] == "drop":  # added after 0.1.9
            del data["prefix"]["not_found"]
        for name in ("graph", "model"):  # `model` was added after tysirai 0.1.9
            if data.get("prefix") and data["prefix"][name] is None:
                del data["prefix"][name]
        if data.get("generation") and data["generation"]["precision"] == "no":  # added in #974
            del data["generation"]["precision"]
        for entry, given in zip(data["datasets"], self.datasets, strict=True):
            del entry["fields"]
            if given.fields:  # added to the entries after tysirai 0.1.9
                entry["fields"] = {k: spec.content() for k, spec in given.fields.items()}
            if not entry["lacks"]:  # added to the entries after tysirai 0.1.9
                del entry["lacks"]
            if entry["benchmark"] is None:  # added to the entries in tysirai 0.1
                del entry["benchmark"]
            if entry["fold"] is None:  # added to the entries after tysirai 0.1.6
                del entry["fold"]
            if entry["missing"] is None:  # added to the entries after tysirai 0.1.9
                del entry["missing"]
            if entry["trials"] is None:  # added to the entries after tysirai 0.1.0
                del entry["trials"]
        return data

    def check_datasets(self, catalogs: list[Path] | None = None) -> list[str]:
        """Problems of the datasets against their cards: card, split, target and inputs. A set of
        changes that is not installed, or that may move the boxes or masks, is one too."""
        problems = []
        if self.corruptions is not None:
            name = self.corruptions.set
            try:
                if may_move(name) and self.family in ("detection", "segmentation"):
                    problems.append(
                        f"corruptions: {name} may move the content of an image, and the labels of "
                        f"a {self.family} protocol do not follow; a set that never does is "
                        "registered with moves=False"
                    )
            except LookupError as exc:
                problems.append(f"corruptions: {exc.args[0]}")
        for entry in self.datasets:
            try:
                card = find_card(entry.dataset, catalogs).card
            except CatalogError as exc:
                problems.append(f"{entry.name}: {exc}")
                continue
            for split in entry.splits:
                base = split.partition("?")[0]
                if card.files is None and base not in card.splits:  # else `_of_dataset` checked
                    problems.append(f"{entry.name}: {card.name} has no split {split!r}")
            if entry.benchmark is not None:
                problems.extend(f"{entry.name}: {p}" for p in _benchmark_problems(entry))
            for layer in sorted(self.layers - set(card.layers) - set(entry.fields)):
                problems.append(f"{entry.name}: {card.name} has no layer {layer!r}")
            if (made := entry.fields.get(self.target)) is not None:
                values = made.names or []
            else:
                stored = getattr(card.layers.get(self.target), "values", None) or {}
                values = list(stored.values())
            classes = self.multiclass.classes if self.multiclass is not None and values else []
            if wrong := [c for c in entry.lacks if c in values]:
                problems.append(f"{entry.name}: lacks: {self.target} has {wrong}")
            if unknown := [c for c in classes if c not in values and c not in entry.lacks]:
                problems.append(
                    f"{entry.name}: classes: {self.target} has no {unknown}; it has {values}"
                )
            others = {a.field for a in card.alternatives.values()} | set(entry.fields)
            missing = sorted(self.media - set(card.samples.media) - others)
            if missing:
                problems.append(f"{entry.name}: {card.name} has no media {missing}")
            if self.corruptions is not None:
                kinds = {m: card.samples.media.get(m, "image") for m in sorted(self.media - others)}
                problems.extend(
                    f"{entry.name}: corruptions: {m} of {card.name} is {kind!r}, and only images "
                    "are changed"
                    for m, kind in kinds.items()
                    if kind != "image"
                )
            for name, media in self.inputs.items():
                what = self._unread(card.samples.media.get(media), entry.fields.get(media))
                if what is not None:
                    reads = "images and texts" if self.is_vqa else "images, videos and arrays"
                    problems.append(
                        f"{entry.name}: the input {name!r} reads {media!r} of {card.name}, which "
                        f"is {what}; an evaluation with {self.primary} reads {reads}"
                    )
            read = sensitive_inputs(card, self.media, None, entry.fields, {})
            if refused := [n for n in read if n not in self.sensitive_inputs]:
                problems.append(
                    f"{entry.name}: the model would read the sensitive labels {refused} of "
                    f"{card.name}; to allow it, name them in sensitive_inputs of the protocol"
                )
        return problems

    def score(self, entry: DatasetEntry, predictions: list[str], labels: list[str]) -> TextScores:
        """Scores of one dataset: labels fixed by `label_map`, then normalized, then scored."""
        from tysirai.eval.metrics.text import score_texts

        fixed = [entry.label_map.get(t, t) for t in labels]
        norm = self.normalization
        return score_texts(predictions, fixed, lowercase=norm.lowercase, keep=norm.keep)

    def score_numbers(
        self,
        predictions: list[float | None],
        labels: list[float],
        *,
        found: list[bool] | None = None,
        layers: dict[str, list[Any]] | None = None,
    ) -> NumberScores:
        """Scores of one dataset with numeric metrics (see `score_numbers`)."""
        from tysirai.eval.metrics.regression import score_numbers

        return score_numbers(
            predictions, labels, metrics=self.core_metrics, found=found,
            groups=self.age_groups or None, clip=self.clip, classes=self.classes or None,
            layers=layers,
        )  # fmt: skip

    def score_detections(
        self,
        predictions: list[Any],
        labels: list[Any],
        subsets: dict[str, list[Any]],
    ) -> DetectionScores:
        """Scores of one dataset with detection metrics (see `score_detections`)."""
        from tysirai.eval.metrics.detection import score_detections

        return score_detections(predictions, labels, subsets, metrics=self.core_metrics)

    def score_binary(
        self,
        predictions: list[float | None],
        labels: list[float],
        by: list[str] | None = None,
        clusters: np.ndarray | None = None,
    ) -> BinaryScores:
        """Scores of one dataset with binary metrics; `by` are the values of the `by` layer, and
        `clusters` the cluster number of each sample, for the interval."""
        from tysirai.eval.metrics.classification import score_binary

        assert self.binary is not None
        return score_binary(
            predictions,
            labels,
            metrics=self.core_metrics,
            by=by,
            names=self.binary.values,
            clusters=clusters,
        )

    def score_multilabel(
        self,
        predictions: list[list[float] | None],
        labels: list[list[Any]],
        clusters: np.ndarray | None = None,
    ) -> MultilabelScores:
        """Scores of one dataset with multi-label metrics (see `score_multilabel`)."""
        from tysirai.eval.metrics.multilabel import score_multilabel

        assert self.multilabel is not None
        return score_multilabel(
            predictions,
            labels,
            names=self.multilabel.classes,
            metrics=self.core_metrics,
            clusters=clusters,
        )

    def class_numbers(self, labels: Sequence[Any]) -> list[Any]:
        """The labels of a single-label protocol as class numbers: a name is its place in
        `classes`, a number stays. Raises `ValueError` for a label that is no class."""
        assert self.multiclass is not None
        names = self.multiclass.classes
        places = {name: i for i, name in enumerate(names)}
        wrong = [y for y in labels if y is None or (isinstance(y, str) and y not in places)]
        if wrong:
            kinds = ", ".join(sorted({"no label" if y is None else repr(y) for y in wrong})[:5])
            raise ValueError(
                f"{len(wrong)} of the {len(labels)} samples have a {self.target!r} that is not in "
                f"classes ({kinds}). To leave them out, add to data: "
                f"where: {{{self.target}: [{', '.join(names)}]}}"
            )
        return [places[y] if isinstance(y, str) else y for y in labels]

    def score_multiclass(
        self,
        predictions: list[list[float] | None],
        labels: list[int],
        clusters: np.ndarray | None = None,
    ) -> MulticlassScores:
        """Scores of one dataset with single-label metrics (see `score_multiclass`)."""
        from tysirai.eval.metrics.multiclass import score_multiclass

        assert self.multiclass is not None
        return score_multiclass(
            predictions,
            labels,
            k=len(self.multiclass.classes),
            metrics=self.core_metrics,
            primary=self.primary,
            clusters=clusters,
            # a pack primary has no interval of the family: its scorer gives none
            **({} if self.primary in self.core_metrics else {"resamples": 0}),
        )

    def score_vqa(
        self, answers: list[str], labels: list[str], kinds: list[str] | None
    ) -> VqaScores:
        """Scores of one dataset with VQA metrics; `kinds` are the values of the `kind` layer."""
        from tysirai.eval.metrics.vqa import score_answers

        assert self.vqa is not None
        if kinds is not None:
            unknown = sorted(set(kinds) - set(self.vqa.values))
            if unknown:
                raise ProtocolError([f"vqa: the kinds {unknown} are not in values"], self.ref)
            kinds = [self.vqa.values[k] for k in kinds]
        return score_answers(answers, labels, metrics=self.core_metrics, kinds=kinds)

    def score_trials(
        self,
        scores: list[float | None],
        labels: list[int],
        clusters: np.ndarray | None = None,
    ) -> VerificationScores:
        """Scores of one dataset with verification metrics (see `score_trials`)."""
        from tysirai.eval.metrics.verification import score_trials

        return score_trials(
            scores, labels, metrics=self.core_metrics, clusters=clusters, primary=self.primary
        )

    def score_sets(self, records: Collection[dict[str, Any]]) -> SetScores:
        """Scores of one dataset with the metrics of generated sets, from the records of the
        sets (see `tysirai.eval.metrics.generation`)."""
        from tysirai.eval.metrics.generation import score_sets

        return score_sets(records, self.core_metrics)

    def score_images(self, records: Collection[dict[str, Any]]) -> SegmentationScores:
        """Scores of one dataset with segmentation metrics, from the records of the images
        (see `tysirai.eval.metrics.segmentation`)."""
        from tysirai.eval.metrics.segmentation import score_images

        return score_images(records, self.core_metrics)

    @property
    def catalog(self) -> str | None:
        """The catalog that gave the protocol (`load_protocol`), or `local file`, as runs record
        it; `None` for a protocol built in code."""
        return self._catalog

    @property
    def catalog_revision(self) -> str | None:
        """The host revision of `catalog` when the protocol was loaded: a refresh during a long
        run does not change what the run records."""
        return self._catalog_revision

    def trials_path(self, entry: DatasetEntry) -> Path:
        """The trials file of a dataset, in the folder of the protocols of the catalog."""
        assert entry.trials is not None
        folder = self._folder or core_root() / "protocols" / self.name.split("/", 1)[0]
        path = folder / entry.trials.file
        if not path.resolve().is_relative_to(folder.resolve()):
            raise ProtocolError([f"the trials file {entry.trials.file!r} is outside the folder "
                                 "of the protocol"], entry.name)  # fmt: skip
        return path

    def prefix_path(self) -> Path | None:
        """The file of the prefix graph, next to the protocol file in the catalog; None for a
        published model."""
        if self.prefix is None or self.prefix.graph is None:
            return None
        folder = self._folder or core_root() / "protocols" / self.name.split("/", 1)[0]
        return folder / self.prefix.graph

    def subset(self, names: Sequence[str]) -> Protocol:
        """The protocol with only the datasets `names`, in table order; groups left without a
        dataset are dropped. Its identity differs from the whole protocol's, so its runs are
        never taken for runs of the whole protocol."""
        known = [d.name for d in self.datasets]
        unknown = sorted(set(names) - set(known))
        if unknown or not names:
            raise ProtocolError(
                [f"datasets: {unknown or 'none chosen'}; the protocol has {known}"], self.ref
            )
        kept = [d for d in self.datasets if d.name in set(names)]
        groups = {k: g for k, g in self.groups.items() if any(d.group == k for d in kept)}
        return self.model_copy(update={"datasets": kept, "groups": groups})

    def corrupted(self, name: str) -> Protocol:
        """The protocol with the changes of the set `name` at the default levels; a protocol that
        names this set keeps its own levels. Its identity differs from that of the protocol, so
        its runs are never taken for runs of the protocol."""
        if self.corruptions is not None and self.corruptions.set == name:
            return self
        if self.family not in _CORRUPTIBLE:
            raise ProtocolError([f"corruptions: not for a {self.family} protocol"], self.ref)
        try:
            given = Corruptions(set=name)
        except ValidationError:
            raise ProtocolError(
                [f"corruptions: {name!r} is not a set, for example corruptions/basic@v1"], self.ref
            ) from None
        return self.model_copy(update={"corruptions": given})

    def averages(
        self,
        scores: (
            dict[str, TextScores]
            | dict[str, NumberScores]
            | dict[str, DetectionScores]
            | dict[str, SegmentationScores]
            | dict[str, VerificationScores]
            | dict[str, BinaryScores]
            | dict[str, MultilabelScores]
            | dict[str, MulticlassScores]
            | dict[str, VqaScores]
            | dict[str, SetScores]
        ),
        pooled: Any = None,
    ) -> dict[str, dict[str, float | None]]:
        """Per averaged group: the unweighted mean of each metric over its datasets, and the
        mean weighted by the number of samples (`<metric>_weighted`). Every dataset of the
        group must be scored. A metric whose card scores a missing answer (`wrong`, `worst`,
        `lowest`) is weighted by all the samples of each dataset, since they are all in its
        value; any other by the samples it scored (#717).

        Of the folds of a dataset, `<metric>_std` is the standard deviation over them (with
        `n - 1`). With `folds: pooled`, the values are `pooled`, the scores of `pooled_scores`."""

        def weight(score: Any, metric: str) -> int:
            if scores_missing(self.family, metric):
                return int(getattr(score, "total", score.n))
            return int(score.n)

        result: dict[str, dict[str, float | None]] = {}
        for key, group in self.groups.items():
            if not group.average:
                continue
            members = [d.name for d in self.datasets if d.group == key]
            missing = sorted(set(members) - set(scores))
            if missing:
                raise ProtocolError([f"group {key!r}: no scores for {missing}"], self.ref)
            values: dict[str, float | None] = {}
            for metric in self.metrics:
                if pooled is not None:
                    values[metric] = values[f"{metric}_weighted"] = _value(pooled, metric)
                    continue
                per = [(_value(scores[m], metric), weight(scores[m], metric)) for m in members]
                if any(v is None for v, _ in per):  # a dataset without a scored sample
                    values[metric] = values[f"{metric}_weighted"] = None
                    continue
                total = sum(n for _, n in per)
                values[metric] = sum(v for v, _ in per if v is not None) / len(per)
                values[f"{metric}_weighted"] = (
                    sum(v * n for v, n in per if v is not None) / total if total else None
                )
                if self._several_folds and len(per) > 1:
                    values[f"{metric}_std"] = stdev(v for v, _ in per if v is not None)
            result[key] = values
        return result

    @classmethod
    def parse(cls, data: Any, source: str | None = None) -> Protocol:
        """Validate protocol data; every problem is listed with its field path."""
        if not isinstance(data, dict):
            raise ProtocolError(["the protocol must be a mapping"], source)
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            errors: list[str] = []
            for e in exc.errors():
                where = ".".join(str(p) for p in e["loc"])
                found = e.get("ctx", {}).get("error")
                if isinstance(found, _Problems):
                    errors += [f"{where}.{p}" if where else p for p in found.problems]
                else:
                    errors.append(f"{where or '<root>'}: {e['msg']}")
            raise ProtocolError(errors, source) from None

    @classmethod
    def load(cls, path: str | Path) -> Protocol:
        """Read a protocol file."""
        path = Path(path)
        try:
            data = load_yaml(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            raise ProtocolError([f"cannot read the protocol: {exc}"], str(path)) from None
        if isinstance(data, dict) and data.get("protocol") == "protocol/3":
            from tysirai.eval.several import SeveralProtocol

            return SeveralProtocol(data, path).protocol
        protocol = cls.parse(data, source=str(path))
        protocol._folder = path.parent
        protocol._catalog = "local file"  # `load_protocol` replaces it with the catalog name
        return protocol


def _benchmark_problems(entry: DatasetEntry) -> list[str]:
    from tysirai.catalog.benchmarks import BenchmarkError, load_benchmark

    assert entry.benchmark is not None
    try:
        benchmark = load_benchmark(entry.benchmark)
        test = benchmark.part("test", entry.fold or 0)
    except BenchmarkError as exc:
        return [str(exc)]
    problems = []
    if benchmark.dataset != entry.dataset:
        problems.append(f"{benchmark.ref} is a benchmark of {benchmark.dataset}")
    if test.official is None or entry.splits != [test.official]:
        where = "" if not entry.fold else f" fold {entry.fold}"
        problems.append(
            f"the test part of {benchmark.ref}{where} is not the official split {entry.split}"
        )
    return problems


def _value(
    scores: (
        TextScores
        | NumberScores
        | DetectionScores
        | SegmentationScores
        | VerificationScores
        | BinaryScores
        | MultilabelScores
        | MulticlassScores
        | VqaScores
        | SetScores
    ),
    metric: str,
) -> float | None:
    if isinstance(scores, TextScores):
        return float(getattr(scores, metric))
    return scores.get(metric)


def protocol_path(name: str, root: Path | None = None) -> Path:
    """The file of `<pack>/<name>@<version>` in the core catalog (or the catalog `root`)."""
    return protocol_file(name, root or core_root())


def protocol_file(name: str, root: Path = Path()) -> Path:
    """The file of `<pack>/<name>@<version>` in the catalog `root`."""
    base, sep, version = name.partition("@")
    if not sep or not _NAME.fullmatch(base):
        raise ProtocolError([f"expected '<pack>/<name>@v1', got {name!r}"])
    try:
        check_version(version)
    except RefError as exc:
        raise ProtocolError([str(exc)]) from None
    pack, rest = base.split("/", 1)
    return root / "protocols" / pack / f"{rest}-{version}.yaml"


def dataset_protocols(protocols: Iterable[Protocol], names: Names) -> dict[str, list[Any]]:
    """The protocols of each dataset, by the name of its card: a card does not name them (#909).
    Each has its `name`, its `task`, the `label` and the `dataset` and `splits` that it scores."""
    found: dict[str, list[Any]] = {}
    for protocol in sorted(protocols, key=lambda p: p.ref):
        splits: dict[str, list[str]] = {}
        for entry in protocol.datasets:
            splits.setdefault(entry.dataset, []).extend(entry.splits)
        for dataset, used in splits.items():
            found.setdefault(names.current(dataset), []).append(
                {
                    "name": protocol.ref,
                    "task": protocol.task,
                    "label": protocol.target or None,
                    "dataset": dataset,
                    "splits": list(dict.fromkeys(used)),
                }
            )
    return found


def _is_several(path: Path) -> bool:
    """Whether the file is a `protocol/3`, over several datasets (`tysirai.eval.several`)."""
    try:
        data = load_yaml(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return False  # `Protocol.load` says what is wrong
    return isinstance(data, dict) and data.get("protocol") == "protocol/3"


def load_all(path: Path, catalogs: list[Path] | None = None) -> list[Protocol]:
    """The protocols of a file: one, or one for each label of a `protocol/3`."""
    if not _is_several(path):
        return [Protocol.load(path)]
    from tysirai.eval.several import read

    return read(path, catalogs).labels


def scored_by(dataset: str, split: str) -> list[str]:
    """The protocols that score the split `split` of `dataset` (`name` or `name@version`), so that
    nothing is chosen on it: those of the core catalog, and those of the card of the dataset."""
    from tysirai.catalog.names import load_names
    from tysirai.hosts.names import LATEST

    names = load_names()
    any_version = dataset.partition("@")[2] in ("", LATEST)
    found = []
    for path in sorted((core_root() / "protocols").glob("*/*.yaml")):
        for protocol in load_all(path):
            for entry in protocol.datasets:
                same = (names.same if any_version else names.same_version)(dataset, entry.dataset)
                if same and split in entry.splits:
                    found.append(protocol.ref)
                    break
    return found + _scored_by_card(dataset, split, names, any_version)


def _scored_by_card(dataset: str, split: str, names: Names, any_version: bool) -> list[str]:
    """The entries of the `protocols.yaml` of a dataset that score a split, or a fold
    (`age/utkface-5splits@v2#0`), or samples that are chosen of it (`all?parts=...`)."""

    def named(text: str) -> tuple[str, Any]:
        base, chosen = split_name(text)
        return (base.removesuffix("-test") if "#" in base else base), chosen

    def scores(other: str) -> bool:
        (base, chosen), (theirs, rule) = named(split), named(other)
        if base != theirs:
            return False
        if chosen is None or chosen.part is None:
            return chosen is None or not chosen.apart(rule)
        # the `val` of a divided split is for choosing, also when a protocol scores all of it
        return rule is not None and rule.part is not None and not chosen.apart(rule)

    cards: dict[str, Found] = {}
    for name in (dataset, dataset.partition("@")[0]):  # the latest can have the same samples
        try:
            card = find_card(name)
        except CatalogError:
            continue
        cards.setdefault(f"{card.card.name}@{card.card.version}", card)
    out = []
    for ref, card in cards.items():
        if not any_version and not names.same_version(dataset, ref):
            continue
        entries, fields = dataset_entries(card)
        for short, entry in entries.items():
            source = ProtocolSource(card, f"{card.card.name}/{short}", entry, fields)
            if any(scores(s) for splits in test_sets(source).values() for s in splits):
                out.append(source.name)
    return out


def find_source(name: str, catalogs: list[Path] | None = None) -> ProtocolSource | None:
    """The entry of a `protocols.yaml` with this name: `org/dataset/age@v2`, or `age@v2` when one
    dataset has it. Or the entry of a file of a person: `my.yaml`, `my.yaml#my-age@v1`."""
    if is_file_name(name):
        return own_protocol(name, catalogs)
    from tysirai.catalog.tiers import catalog_dirs, imported_catalogs, list_cards

    if name.count("/") == 2:  # the dataset is named, so only its card is read
        found = find_card(name.rpartition("/")[0], catalogs)
        return find_protocol(name, {found.card.name: found})
    return find_protocol(name, list_cards([*catalog_dirs(catalogs), *imported_catalogs()]))


def returned(source: ProtocolSource) -> list[str]:
    """The fields that a sample of a protocol of a dataset has: its inputs and its target, which
    can be a list of labels."""
    entry, target = source.entry, source.entry.get("target")
    labels = list(target) if isinstance(target, list | dict) else [target]
    fields = [*(entry.get("inputs") or {}).values(), *labels, entry.get("target_std")]
    if not (named := list(dict.fromkeys(str(f) for f in fields if f))):
        raise ProtocolError(["inputs: name the fields that a sample has"], source.name)
    return named


def _dataset_protocol(name: str, catalogs: list[Path] | None) -> Protocol:
    try:
        source = find_source(name, catalogs)
        if source is None:
            raise ProtocolError([f"protocol {name} not found"])
        return protocol_of(source)
    except (CatalogError, ProtocolFileError) as exc:
        raise ProtocolError([str(exc)]) from None


def protocol_of(source: ProtocolSource) -> Protocol:
    """The protocol of an evaluation from an entry of a dataset. Raises `ProtocolError`."""
    from tysirai.catalog.tiers import core_catalog

    try:
        protocol = _of_dataset(source)
    except (CatalogError, ProtocolFileError) as exc:
        raise ProtocolError([str(exc)]) from None
    core = source.found.catalog == core_catalog() and source.file is None
    protocol._catalog = current()[1] if core else "local folder"
    protocol._catalog_revision = revision(protocol._catalog)
    return protocol


_ENTRY_FIELDS = {
    "title", "task", "status", "old_names", "data", "inputs", "target", "target_std", "prediction",
    "preprocessing", "clip", "classes", "detection", "metrics", "primary", "score", "notes",
    "allow_sensitive", "groups_by", "min_group",
}  # fmt: skip


def entry_groups(entry: Mapping[str, Any]) -> list[str]:
    """The layers in `groups_by` of an entry, whose form is not checked yet."""
    named = entry.get("groups_by")
    found: list[Any] = []
    for group in named if isinstance(named, list) else []:
        layers = group.get("layer") if isinstance(group, dict) else None
        found += layers if isinstance(layers, list) else [layers]
    return [layer for layer in found if isinstance(layer, str)]


def _of_dataset(source: ProtocolSource) -> Protocol:
    """The protocol of an entry of the `protocols.yaml` of a dataset."""
    entry, card = dict(source.entry), source.found.card
    ref = source.name
    problems = [f"unknown field {key!r}" for key in sorted(set(entry) - _ENTRY_FIELDS)]
    sets = test_sets(source)
    missing = entry.pop("data").get("missing", "error")
    if missing not in ("error", "drop"):
        problems.append("data.missing: only error and drop are supported yet")
    score = dict(entry.pop("score", None) or {})
    folds = score.pop("folds", "mean")
    if folds not in ("mean", "pooled"):
        problems.append("score.folds: write mean or pooled")
    several = len(sets) > 1
    if folds == "pooled" and several:
        seen: set[str] = set()
        for codes in needed_samples(source).values():
            if seen & codes:
                problems.append("score.folds: a sample is in several folds, so they have no pool")
                break
            seen |= codes
    groups, by = score.pop("age_groups", None) or [], score.pop("by", None) or []
    problems += [f"score: unknown field {key!r}" for key in sorted(score)]
    inputs = dict(entry.pop("inputs", None) or {})
    models, derived = split_fields(source)
    then: list[Derived] = []
    made = {}
    for key, name in inputs.items():
        chain = closure([name], derived)
        first = bases([name], derived) & models.keys()
        if first and all(len(spec.source) == 1 for spec in chain.values()):
            made[key], then = *first, list(chain.values())  # the model, then its functions
        elif first:
            problems.append(f"inputs: {name}: a function of {sorted(first)} takes no other field")
    allowed = entry.pop("allow_sensitive", None) or []
    try:
        if not isinstance(allowed, list):
            raise ValueError("allow_sensitive: name the labels in a list, for example [gender]")
        found = sensitive_inputs(card, inputs.values(), map(str, allowed), derived, models)
    except ValueError as exc:
        problems.append(f"inputs: {exc}")
    else:
        if found:
            entry["sensitive_inputs"] = found
    labels = [entry.get("target"), entry.get("target_std"), *by, *entry_groups(entry)]
    used = [n for n in labels if isinstance(n, str)] + [
        n for k, n in inputs.items() if k not in made
    ]
    fields = closure([*used, *_where(source)], derived)
    if not isinstance(entry.get("target"), dict | list) and (
        late := sorted(bases([*used, *_where(source)], derived) & models.keys())
    ):
        problems.append(f"{late}: a model makes it, so it can only be an input of an evaluation")
    if len(made) > 1:
        problems.append("inputs: only one field made from another one is supported yet")
    if isinstance(entry.get("target"), dict):
        problems.append(
            f"target: an evaluation scores one label; the labels are the protocols "
            f"{label_names(ref.rpartition('/')[2], entry['target'])}"
        )
    elif isinstance(entry.get("target"), list):
        problems.append(
            f"target: an evaluation scores one label, not {entry['target']}; write the "
            f"prediction and the metrics of each label under target, or add one protocol per "
            f"label, with extends: {ref.rpartition('/')[2]}"
        )
    field = prefix = None
    for key, name in made.items():
        try:
            field = made_field(source.found, name, source.fields[name])
        except ProtocolError as exc:
            problems += exc.errors
        else:
            inputs[key], prefix = field.source, field.prefix
            fields = closure([*fields, field.source], derived)
            if field.prefix.found is not None and field.prefix.valid is None:
                rule = "drop" if missing == "drop" else "image"
                prefix = field.prefix.model_copy(update={"not_found": rule})
            prefix = prefix.model_copy(update={"then": then})
    if problems:
        raise ProtocolError(problems, ref)
    for key in ("status", "old_names"):
        entry.pop(key, None)
    name, _, version = ref.rpartition("@")
    entry.setdefault("title", ref.rpartition("/")[2])
    entry.setdefault("preprocessing", "the data as stored in the copy")
    if entry.get("metrics"):
        entry.setdefault("primary", entry["metrics"][0])
    classes = entry.get("classes")
    if classes and not any(isinstance(c, int | float) for c in classes):  # else edges of an age
        several = str(entry.get("prediction")).startswith("multilabel:")
        entry["multilabel" if several else "multiclass"] = {"classes": entry.pop("classes")}
    elif len(card.tasks) == 1:  # with classes, the target can be another label of the card
        entry.setdefault("task", card.tasks[0])
    protocol = Protocol.parse(
        {
            **entry,
            "protocol": PROTOCOL_SCHEMA,
            "name": name,
            "version": version,
            "inputs": inputs,
            "prefix": None if prefix is None else prefix.model_dump(),
            "age_groups": groups,
            "by_layers": by,
            "folds": "pooled" if folds == "pooled" and several else None,
            "groups": {"test": {"title": "Test sets"}},
            "datasets": [
                {"name": key, "dataset": f"{card.name}@{card.version}", "split": splits,
                 "group": "test", "missing": None if missing == "error" else missing,
                 "fields": fields}
                for key, splits in sets.items()
            ],
        },
        ref,
    )  # fmt: skip
    protocol._folder = source.found.folder if field is None else field.folder
    protocol._several_folds = several
    return protocol


@dataclass(frozen=True)
class MadeField:
    """A field of the `protocols.yaml` of a dataset that a graph or a model makes of another."""

    name: str
    source: str
    prefix: Prefix
    folder: Path
    """Where the file of `prefix.graph` is."""

    @property
    def path(self) -> Path | None:
        """The file of the graph; None for a published model."""
        return None if self.prefix.graph is None else self.folder / self.prefix.graph


def label_names(name: str, target: Mapping[str, Any]) -> list[str]:
    """The protocols of the labels of an entry `people@v1` whose target has several labels with
    their metrics: `people-age@v1`, `people-gender@v1`."""
    base, _, version = name.rpartition("@")
    return [f"{base}-{label}@{version}" for label in target]


def protocol_names(name: str) -> list[str]:
    """The protocols that `tysirai evaluate` runs for `name`: those of its labels, when its target
    has several with their metrics, or itself."""
    if not is_file_name(name) and name.count("/") != 2:
        try:
            # shortcut: a catalog that is not here yet is not fetched for this (`--check` promises
            # no download); `load_protocol` then says the names of the labels
            found = find_file(name, fetch=False)
        except (ProtocolError, CatalogUnavailableError):
            return [name]  # `load_protocol` says what is wrong
        if found is None or not _is_several(found[0]):
            return [name]
        from tysirai.eval.several import read

        several = read(found[0])
        return several.names if several.name == name else [name]
    source = find_source(name)
    target = None if source is None else source.entry.get("target")
    if source is None or not isinstance(target, dict):
        return [name]
    if source.file is None:
        return [s.name for s in label_sources(source)]
    return [f"{source.file}#{n}" for n in label_names(source.name.rpartition("/")[2], target)]


def _where(source: ProtocolSource) -> list[str]:
    return list((source.entry.get("data") or {}).get("where") or {})


def split_fields(source: ProtocolSource) -> tuple[dict[str, MadeField], dict[str, Derived]]:
    """The fields that a protocol can use: those that a model or a graph makes, and those that
    `tysirai.catalog.derived` makes from others."""
    return read_fields(source.found, source.fields, source.file)


def read_fields(
    found: Found, fields: Mapping[str, Any], file: Path | None = None
) -> tuple[dict[str, MadeField], dict[str, Derived]]:
    models, derived = {}, {}
    folder = found.folder if file is None else file.parent
    for name, about in fields.items():
        if not isinstance(about, dict):
            raise ProtocolError([f"fields.{name}: a mapping is needed"], found.card.name)
        if "graph" in about or "model" in about:
            models[name] = made_field(found, name, about)
            continue
        try:
            derived[name] = locate(Derived.model_validate(about), folder)
        except ValidationError as exc:
            problems = [f"fields.{name}: {e['msg']} {list(e['loc']) or ''}" for e in exc.errors()]
            raise ProtocolError(problems, found.card.name) from None
        except ValueError as exc:
            raise ProtocolError([f"fields.{name}: {exc}"], found.card.name) from None
    try:
        closure(derived, derived)
    except ValueError as exc:
        raise ProtocolError([str(exc)], found.card.name) from None
    for name, model in models.items():
        if after := sorted(bases([model.source], derived) & models.keys()):
            problem = f"fields.{name}: a model on the field of another one, {after}"
            raise ProtocolError([f"{problem}, is not supported yet"], found.card.name)
    return models, derived


def made_field(found: Found, name: str, about: Mapping[str, Any]) -> MadeField:
    """The field `name` as its `protocols.yaml` writes it."""
    where, about = f"fields.{name}", dict(about)
    source = about.pop("from", None)
    if not isinstance(source, str) or not source:
        raise ProtocolError([f"{where}: from: name the field it is made of"], found.card.name)
    if "not_found" in about:
        problem = f"{where}: not_found: write data: {{missing: drop}} in the protocol"
        raise ProtocolError([problem], found.card.name)
    if about.pop("when", "once") != "once":
        raise ProtocolError([f"{where}: when: only once is supported yet"], found.card.name)
    try:
        prefix = Prefix.model_validate(about)
    except ValidationError as exc:
        problems = [f"{where}: {e['msg']} {list(e['loc']) or ''}".rstrip() for e in exc.errors()]
        raise ProtocolError(problems, found.card.name) from None
    folder = found.folder
    if prefix.graph is not None and not (folder / prefix.graph).is_file():
        # the graph is shared by the protocols of several datasets, so it is in the core catalog
        shared = sorted((core_root() / "protocols").glob(f"*/{prefix.graph}"))
        if len(shared) != 1:
            raise ProtocolError([f"{len(shared)} files {prefix.graph} found"], found.card.name)
        folder = shared[0].parents[len(Path(prefix.graph).parts) - 1]
    return MadeField(name, source, prefix, folder)


def find_file(
    name: str, catalogs: list[Path] | None = None, *, fetch: bool = True
) -> tuple[Path, str] | None:
    """The file of `<pack>/<name>@<version>` and its catalog: in `catalogs`, the configured ones,
    the folder of the user, then the core catalog. The name of a label (`face/people-age@v1`) gives
    the `protocol/3` that has it (`face/people@v1`). Without `fetch`, a core catalog that is not on
    this computer is passed over."""
    from tysirai.catalog.tiers import catalog_dirs, own_root

    base, _, version = name.partition("@")
    protocol_file(name)  # the form of the name
    local = [(d, "local folder") for d in (*catalog_dirs(catalogs, core=False), own_root(name))]
    # the core catalog is fetched only for a name that no local folder has; `current` is one state,
    # so its name always matches its folder
    for places in (local, None):
        if places is None:
            if not fetch and status(latest=False)["in_use"] is None:
                return None
            places = [current()]
        for folder, where in places:
            if (path := protocol_file(name, folder)).is_file():
                return path, where
        pack, rest = base.split("/", 1)
        for at in (i for i, c in enumerate(rest) if c == "-" and i):
            for folder, where in places:
                path = protocol_file(f"{pack}/{rest[:at]}@{version}", folder)
                if path.is_file() and _is_several(path):
                    from tysirai.eval.several import read

                    if name in read(path, catalogs).names:
                        return path, where
    return None


def load_protocol(name: str, catalogs: list[Path] | None = None) -> Protocol:
    """Load `<pack>/<name>@<version>`, for example `str/benchmark@v1`.

    The protocol is searched like a dataset card: in `catalogs`, then in the catalogs of the
    configuration (`protocols/` of each), then in the core catalog. A protocol of one dataset,
    `org/dataset/age@v2` (or `age@v2` when one dataset has it), is in the `protocols.yaml` beside
    its card.
    """
    if is_file_name(name) or name.count("/") != 1:
        return _dataset_protocol(name, catalogs)
    found = find_file(name, catalogs)
    if found is None:
        root = current()[0]
        known = [
            f"{f.parent.name}/{f.stem.rsplit('-', 1)[0]}@{f.stem.rsplit('-', 1)[-1]}"
            for f in (root / "protocols").glob("*/*.yaml")
        ]
        close = difflib.get_close_matches(name, known, n=3)
        hint = f"; did you mean {', '.join(close)}?" if close else ""
        raise ProtocolError([f"protocol {name} not found{hint}"])
    path, catalog = found
    if _is_several(path):
        from tysirai.eval.several import read

        several = read(path, catalogs)
        if several.name == name:
            protocol = several.protocol  # says the names of its labels when it has several
        elif name in several.names:
            protocol = several.labels[several.names.index(name)]
        else:
            raise ProtocolError([f"{path.name} describes {several.name}, not {name}"], str(path))
    else:
        protocol = Protocol.load(path)
    if protocol.ref != name:
        raise ProtocolError([f"{path.name} describes {protocol.ref}, not {name}"], str(path))
    protocol._catalog, protocol._catalog_revision = catalog, revision(catalog)
    return protocol
