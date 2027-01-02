"""Recipes: what to train, on which data, with which loss, optimizer and schedule.

A recipe is a YAML or JSON file, schema `recipe/1`:

    recipe: recipe/1
    model: tysirai/CRNN-STR@v1          # a model name, a file:// folder, or a graph file (*)
    init: scratch                       # scratch: new random weights; loaded: keep the weights;
                                        # or {from: {hub | url, sha256}, map: weight-map/1}
    data:
      train: [{dataset: tysirai/MJSynth-STR@v1, split: train}]
      media: image                      # the column fed to the graph input
      target: text                      # the column the loss compares with
      resize: [32, 100]                 # optional: height and width of every image of a batch
    loss: {type: ctc, logits: pred:out} # the graph output (node:port) the loss reads
    optimizer: {name: adamw, lr: 0.001, weight_decay: 0.0}
    schedule: {name: cosine, warmup_steps: 1000}
    steps: 300000                       # or epochs: 5 (one of the two)
    batch_size: 192
    seed: 0
    precision: "no"                     # no, fp16 or bf16
    grad_clip: 5.0
    checkpoint_every: 10000
    checkpoint_keep: 2                  # the newest ones (and the best epoch); default null: all

Video clips, augmentation and a validation split with checkpoint selection (all optional):

    data:
      train: [{dataset: lab/Blinks@v1, split: train, ids: splits/13/train-sub.txt}]
      val: [{dataset: lab/Blinks@v1, split: train, ids: splits/13/val.txt}]
      id: path                          # the column matched against the ids files
      media: video                      # a clip column, decoded with tysirai.data.video
      target: label
      augment: {hflip: 0.5, brightness: [0.8, 1.2], contrast: [0.8, 1.2], redraw: per_run}
    epochs: 5
    select: {metric: f1, mode: max}     # the epoch whose model is kept
    seeds: [42, 43, 44]                 # one run per seed, in OUT/seed-<seed>/

A head on a frozen backbone (the outputs of the frozen nodes are cached when they are the first
part of the graph and the rows are not augmented):

    freeze: [backbone]

A generative model, whose `objective` replaces `loss` and `data.target`
(`tysirai.train.objectives`):

    objective: {type: flow_matching, input: images, time: t, output: "net:velocity",
                prepare: "prepare:x", restore: "restore:images",
                condition: {y: {field: label, classes: 10, empty: 10}}, drop_condition: 0.1}

(*) A relative `ids` file, or graph file, is read from the current folder as before; when it
is not there, from the folder of the recipe file (a recipe shipped in a pack with its graphs
and split files). For the graph `model`, only a name that starts with `./` or `../` is looked
up next to the recipe, so `owner/name.json` stays a hosted name.

Built on: pydantic, PyYAML.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ByteSize,
    ConfigDict,
    Field,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    ValidationInfo,
    field_validator,
    model_serializer,
    model_validator,
)

from tysirai.core.schema import load_yaml


def _has_bool(value: Any) -> bool:
    return isinstance(value, bool) or (
        isinstance(value, list | tuple) and any(_has_bool(v) for v in value)
    )


class _Strict(BaseModel):
    # no inf or nan for a number: a learning rate or a clip of inf is a typo, not a setting
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    @field_validator("*", mode="before")
    @classmethod
    def _no_bool_for_a_number(cls, value: Any, info: ValidationInfo) -> Any:
        """`true` is 1 to pydantic: refuse it where the field takes no bool."""
        if info.field_name is not None and _has_bool(value):
            kind = repr(cls.model_fields[info.field_name].annotation)
            if "bool" not in kind and "Any" not in kind:
                raise ValueError(f"expected a number, got {value!r}")
        return value


class TrainSplit(_Strict):
    dataset: str
    split: str
    ids: str | None = None
    """A file with one sample id per line: only these rows of the split are used. The ids are
    matched against the column `data.id`."""


def training_data(
    model: str,
    init: str,
    data: list[dict[str, Any]],
    selected_on: list[dict[str, Any]],
    arrays: dict[str, Any] | None = None,
    sensitive: list[str] | None = None,
) -> dict[str, Any]:
    """The record that a trainer writes into the model folder for the leak check of an evaluation
    (`tysirai.eval.evaluator.TRAINING_RECORD`): the splits of `data` gave the weights, those of
    `selected_on` chose the epoch or a value of the recipe. A split has `dataset`, `split` and
    `ids`, the hash of the file that names its samples (None: the whole split). `arrays` has what
    the values of a medium of numbers mean (`tysirai.data.arrays.array_meaning`), and `sensitive`
    the sensitive labels that the model read. A dataset with samples that its card leaves out
    (`removed.tsv`) has the version of this list in `removed`."""
    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.catalog.tiers import CatalogError, find_card

    def known(split: dict[str, Any]) -> dict[str, Any]:
        try:
            listed = find_card(split["dataset"]).card.removed
        except (CatalogError, CatalogUnavailableError):
            return split
        return split if listed is None else {**split, "removed": listed.version}

    return {
        "training": "training/2",
        "model": model,
        "init": init,
        "data": [known(s) for s in data],
        "selected_on": [known(s) for s in selected_on],
        **({"arrays": arrays} if arrays else {}),
        **({"sensitive_inputs": sensitive} if sensitive else {}),
    }


def sensitive_media(
    splits: list[TrainSplit],
    media: str,
    allowed: list[str] | None,
    catalogs: list[Path] | None = None,
    conditions: Sequence[str] = (),
) -> list[str]:
    """The sensitive labels that `media` of the datasets of `splits` is made from, and those that
    the columns `conditions` of a generative model are. Raises `ValueError` for one that
    `allowed` does not name, and when `media` is itself a label. With None as `allowed` nothing
    is refused. An unknown dataset fails when it is read."""
    from tysirai.catalog.derived import sensitive_inputs
    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.catalog.tiers import CatalogError, find_card

    found: set[str] = set()
    for name in dict.fromkeys(s.dataset for s in splits):
        try:
            each = find_card(name, catalogs)
        except (CatalogError, CatalogUnavailableError):
            continue
        card = each.card
        if allowed is not None and media in card.layers:
            raise ValueError(
                f"data.media: {media!r} is a label of {name}, not an image, a clip or an array"
            )
        if card.files is None and not conditions:
            continue
        from tysirai.data.fields import known_fields  # needs torch

        models, derived = ({}, {}) if card.files is None else known_fields(each)
        try:
            found.update(sensitive_inputs(card, [media, *conditions], allowed, derived, models))
        except ValueError as exc:
            where = "data.media, objective.condition" if conditions else "data.media"
            raise ValueError(f"{where}: {exc}") from None
    return sorted(found)


def val_on_test(val: list[TrainSplit], allowed: bool) -> str | None:
    """Why the validation splits `val` may not be used: one is the test part of a benchmark
    (#472), is scored by a protocol of the catalog (#876) or has the name of a test split. None:
    they may."""
    from tysirai.catalog.benchmarks import test_parts
    from tysirai.eval.protocol import scored_by

    for s in [] if allowed else val:
        if refs := test_parts(s.dataset, s.split):
            return (
                f"data.val {s.dataset} {s.split} is the test part of {', '.join(refs)}; "
                "set data.val_on_test: true to choose on it anyway"
            )
        if refs := scored_by(s.dataset, s.split):
            return (
                f"data.val {s.dataset} {s.split} is scored by {', '.join(refs)}; "
                "set data.val_on_test: true to choose on it anyway"
            )
        if s.split.lower().startswith("test"):  # most datasets have no benchmark file
            return (
                f"data.val {s.dataset} {s.split} is named as a test split; "
                "set data.val_on_test: true to choose on it anyway"
            )
    return None


class Transform(_Strict):
    """A transform of `torchvision.transforms.v2` (or `HorizontalFlipSwap` of
    `tysirai.data.transforms`), by its class name, with its arguments."""

    name: str
    args: dict[str, Any] = Field(default_factory=dict)


class Augment(_Strict):
    """Random changes of the training rows, one draw per row (a clip gets the same change on
    all its frames): a horizontal flip, then brightness, then contrast. The draw depends only
    on the seed, the row and, with `redraw: per_epoch`, the epoch. `mixup` and `cutmix` then mix
    the rows of a forward pass, with a new draw at every step."""

    hflip: float = Field(default=0.0, ge=0, le=1)
    """Probability of a horizontal flip."""
    brightness: tuple[float, float] | None = None
    """Range of the brightness factor, drawn uniformly (1 keeps the row)."""
    contrast: tuple[float, float] | None = None
    """Range of the contrast factor, drawn uniformly (1 keeps the row)."""
    transforms: list[Transform] = Field(default_factory=list)
    """Applied after the flip, brightness and contrast, in order, as one `v2.Compose`."""
    redraw: Literal["per_run", "per_epoch"] = "per_epoch"
    """`per_epoch`: a new draw every epoch; `per_run`: one draw per row for the whole run, to
    reproduce a training on images that were augmented once, before it (the default before
    v0.1.9)."""
    mixup: float | None = Field(default=None, gt=0)
    """Mixup with this alpha: each image and its target are averaged with those of another row,
    with a weight drawn from Beta(alpha, alpha). For the `cross_entropy` loss."""
    cutmix: float | None = Field(default=None, gt=0)
    """CutMix with this alpha: a box of each image comes from another row, and the target is
    weighted by its area. With `mixup` too, each forward pass takes one of them, evenly."""

    @model_validator(mode="after")
    def _check_ranges(self) -> Augment:
        for name in ("brightness", "contrast"):
            span = getattr(self, name)
            if span is not None and not 0 <= span[0] <= span[1]:
                raise ValueError(f"augment.{name}: expected 0 <= low <= high, got {span}")
        return self


class Select(_Strict):
    """The validation metric that chooses the epoch whose model is kept; a tie keeps the
    earlier epoch."""

    metric: Literal[
        "accuracy",
        "precision",
        "recall",
        "f1",
        "specificity",
        "f1_macro",
        "balanced_accuracy",
        "mae",
        "auroc_mean",
        "loss",
    ]
    mode: Literal["max", "min"] = "max"
    """`min` by default for `mae`, an error, and for `loss`, the score of an `objective`."""

    @model_validator(mode="before")
    @classmethod
    def _error_is_minimized(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("metric") in ("mae", "loss") and "mode" not in data:
            return {**data, "mode": "min"}
        return data


class StopEarly(_Strict):
    """When a run ends before its last step, by the metric and the mode of `select`: after
    `patience` validations in a row without an improvement, or at the first one whose score is
    `target` or better. An undefined score is no improvement."""

    patience: int | None = Field(default=None, gt=0)
    min_delta: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    """The smallest improvement that `patience` counts. `select` still keeps the best score."""
    target: float | None = Field(default=None, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_rule(self) -> StopEarly:
        if self.patience is None and self.target is None:
            raise ValueError("stop_early: give patience, target or both")
        if self.patience is None and self.min_delta:
            raise ValueError("stop_early: min_delta needs patience")
        return self


class Data(_Strict):
    train: list[TrainSplit] = Field(min_length=1)
    media: str = "image"
    target: str | None = "text"
    """None with an `objective`, which has no target."""
    allow_sensitive: list[str] = Field(default_factory=list)
    """The sensitive labels, such as `gender`, that `media` may be made from; without it they are
    refused (`tysirai.catalog.derived.sensitive_inputs`)."""
    resize: tuple[Annotated[int, Field(gt=0)], Annotated[int, Field(gt=0)]] | None = None
    val_on_test: bool = False
    """Allow a `val` split that is the test part of a benchmark of the catalog; the recipe,
    recorded with the model, marks the run."""
    val: list[TrainSplit] = Field(default_factory=list)
    """Validation splits, scored after every epoch, or as `validate_every` says: the argmax of
    the loss logits with the binary metrics (two classes) or `accuracy` and `f1_macro` (more),
    and with `balanced_accuracy`; the MAE of the values of an `l1` or `mse` loss."""
    val_limit: int | None = Field(default=None, gt=0)
    """The largest number of validation rows that are scored. The choice is random with a fixed
    seed, not the one of the run, so every seed and every recipe is scored on the same rows."""
    id: str | None = None
    """The column whose values are the sample ids of the `ids` files."""
    augment: Augment | None = None
    filter_targets: bool = False
    """Keep only the samples whose target the CTC decoder can read: every character in its
    alphabet (case folded as the loss does) and at most its `max_length` characters, as the
    training code of the clova STR models does."""
    sample: Literal["balanced"] | None = None
    """How an epoch reads the training rows: each row once (the default), or `balanced`: as many
    rows, drawn with replacement so that each class has the same share. For `cross_entropy`."""


class Loss(_Strict):
    type: Literal["ctc", "cross_entropy", "l1", "mse", "bce"]
    logits: str
    """The graph output that the loss reads, as `node:port` (an inner output is allowed)."""
    uncertain: Literal["ignore", "zeros", "ones"] | None = None
    """For `bce`: how an uncertain label (-1, as in CheXpert) counts: skipped (`ignore`, the
    default), as a negative (`zeros`) or as a positive (`ones`). A missing label is skipped."""
    label_smoothing: float = Field(default=0.0, ge=0, lt=1)
    """For `cross_entropy`: the part of each target that is spread evenly over the K classes,
    the right one included, as torch does. The validation scores the true labels."""
    class_weight: (
        Literal["balanced", "sqrt_balanced"]
        | Annotated[list[Annotated[float, Field(gt=0)]], Field(min_length=1)]
        | None
    ) = None
    """For `cross_entropy` and `bce`: the weight of each class, from the training rows
    (`balanced`: `n / (K * n_c)`, `sqrt_balanced`: its square root) or as given, one number per
    class. For `bce`, the weight of the positives of each class: `balanced` is the number of
    negatives over that of positives (`tysirai.train.balance`)."""


class Condition(_Strict):
    """What a graph input of a generative model takes beside the data and the time: the class of
    each row, a whole number."""

    field: str
    """The column of the dataset that holds it."""
    classes: Annotated[int, Field(ge=1)]
    """The classes are 0 to `classes - 1`."""
    empty: int | None = None
    """The number that stands for "none", with `drop_condition`; not one of the classes."""


class Objective(_Strict):
    """What a generative model is trained with instead of a `loss`: noise is added to the data,
    and the network is compared with what the objective wants (`tysirai.train.objectives`). The
    other fields are the settings of the `type`, for example `schedule` and `steps` of `ddpm`."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False)

    type: str
    input: str
    """The graph input that takes the data."""
    time: str
    """The graph input that takes the time of each row."""
    output: str
    """The output of the network, as `node:port`."""
    prepare: str | None = None
    """The `node:port` that holds the data in the space of the model (scaled to [-1, 1], for
    example): the noise is added to it. Without it, to the input. Its nodes are not trained."""
    restore: str | None = None
    """The `node:port` that gives the unit of the data back, from the value of `prepare`."""
    condition: dict[str, Condition] = Field(default_factory=dict)
    """What the network may also read: a graph input to its column."""
    drop_condition: Annotated[float, Field(gt=0, lt=1)] | None = None
    """The share of the training rows whose conditions are all replaced by their `empty`, for
    classifier-free guidance."""

    @property
    def settings(self) -> dict[str, Any]:
        return dict(self.model_extra or {})

    @property
    def clean(self) -> str:
        """The value that the noise is added to."""
        return self.prepare or self.input

    @model_validator(mode="after")
    def _check(self) -> Objective:
        from tysirai.train.objectives import OBJECTIVES, make_objective

        for name in ("output", "prepare", "restore"):
            ref = getattr(self, name)
            if ref is not None and ":" not in ref:
                raise ValueError(f"objective.{name}: expected 'node:port', got {ref!r}")
        if self.restore is not None and self.prepare is None:
            raise ValueError("objective.restore is the inverse of prepare, which is not given")
        if self.drop_condition is not None and not self.condition:
            raise ValueError("objective.drop_condition: there is no condition")
        for name, c in self.condition.items():
            for given, what in ((self.input, "data"), (self.time, "time")):
                if name == given:
                    raise ValueError(f"objective.condition: {name!r} takes the {what}")
            if self.drop_condition is not None and c.empty is None:
                raise ValueError(f"condition {name}: drop_condition needs `empty`, for none")
            if self.drop_condition is None and c.empty is not None:
                raise ValueError(f"condition {name}: `empty` is for drop_condition, not given")
            if c.empty in range(c.classes):
                raise ValueError(f"condition {name}: `empty` {c.empty} is a class")
        if self.type in OBJECTIVES:  # one of a package is made when the training starts
            make_objective(self.type, self.settings)
        return self


class ParamGroup(_Strict):
    """A learning rate of their own for the weights of the graph nodes `nodes`."""

    nodes: list[str] = Field(min_length=1)
    lr_scale: float = Field(default=1.0, gt=0)
    """Multiplies the learning rate, so the warmup and the schedule apply to every group."""
    layer_decay: float | None = Field(default=None, gt=0, le=1)
    """The rate shrinks by this factor from each layer to the one before it, for nodes that
    hold a timm model."""


_Beta = Annotated[float, Field(ge=0, lt=1)]

ADAM: dict[str, Any] = {"betas": (0.9, 0.999), "eps": 1e-8}
"""The defaults of torch for `adam` and `adamw`."""


class Optimizer(_Strict):
    name: Literal["adamw", "adam", "sgd", "adadelta"] = "adamw"
    lr: float = Field(gt=0)
    weight_decay: float = Field(default=0.0, ge=0)
    momentum: float = Field(default=0.9, ge=0, lt=1)
    """For `sgd` only."""
    rho: float = Field(default=0.9, gt=0, lt=1)
    """For `adadelta` only (torch's default; the clova STR models used 0.95)."""
    eps: float = Field(default=1e-6, gt=0)
    """For `adadelta` (torch's default; the clova STR models used 1e-8), and for `adam` and
    `adamw`, whose default is 1e-8."""
    betas: tuple[_Beta, _Beta] | None = None
    """For `adam` and `adamw` only, whose default is (0.9, 0.999)."""
    groups: list[ParamGroup] = Field(default_factory=list)
    """The weights of the other nodes have the rate `lr`."""
    no_decay: list[Literal["bias", "norm", "model"]] = Field(default_factory=list)
    """Weights without weight decay: `bias`; `norm`, the other weights with at most one
    dimension (the scales of the normalization layers); `model`, those that a module of the graph
    names in its method `no_weight_decay()` (the position embedding of a ViT). timm takes all
    three."""

    @model_validator(mode="before")
    @classmethod
    def _adam_defaults(cls, data: Any) -> Any:
        if not isinstance(data, Mapping) or data.get("name", "adamw") not in ("adam", "adamw"):
            return data
        given = {k: v for k, v in data.items() if k != "betas" or v is not None}
        # a run saved before `betas` has every other field, with the `eps` of Adadelta, which
        # its Adam did not use
        if "rho" in data and "betas" not in data:
            given.pop("eps", None)
        return {**ADAM, **given}

    @model_validator(mode="after")
    def _betas_of_adam(self) -> Optimizer:
        if self.betas is not None and self.name not in ("adam", "adamw"):
            raise ValueError(f"betas: {self.name} has none; they are for adam and adamw")
        return self

    @model_validator(mode="after")
    def _one_group(self) -> Optimizer:
        names = [n for g in self.groups for n in g.nodes]
        if twice := sorted({n for n in names if names.count(n) > 1}):
            raise ValueError(f"groups: {twice} are in more than one group")
        return self


class Schedule(_Strict):
    name: Literal["constant", "cosine", "linear", "step", "one_cycle"] = "constant"
    warmup_steps: int = Field(default=0, ge=0)
    milestones: list[Annotated[int, Field(ge=1)]] | None = Field(default=None, min_length=1)
    """For `step`: the steps of the run, warmup included, at which the rate is multiplied by
    `factor`."""
    factor: float | None = Field(default=None, gt=0)
    """For `step` only, whose default is 0.1, as in torch."""
    restarts: int | None = Field(default=None, ge=1)
    """For `cosine`: how many times it starts again at the full rate. All parts are equally long."""

    @model_validator(mode="after")
    def _fields_of_the_name(self) -> Schedule:
        for field, name in (("milestones", "step"), ("factor", "step"), ("restarts", "cosine")):
            if getattr(self, field) is not None and self.name != name:
                raise ValueError(f"schedule.{field}: only for {name}, not for {self.name}")
        if self.name == "step":
            if self.milestones is None:
                raise ValueError("schedule: step needs milestones, such as [3000, 6000]")
            if self.milestones != sorted(set(self.milestones)):
                raise ValueError("schedule.milestones: give them in order, each one once")
            if self.factor is None:
                self.factor = 0.1
        if self.name == "one_cycle" and self.warmup_steps:
            raise ValueError("schedule.warmup_steps: not with one_cycle, which has its own rise")
        return self

    @model_serializer(mode="wrap")
    def _without_unset(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        """The recipe of a schedule without the newer fields is written as before them."""
        return {k: v for k, v in handler(self).items() if v is not None}


class HubFile(_Strict):
    """A file of a Hugging Face model repository at a commit."""

    repo: Annotated[str, Field(min_length=1)]
    revision: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    file: Annotated[str, Field(min_length=1)]


class Source(_Strict):
    """Where pretrained weights come from: a Hub file (`hub`) or an `https` address (`url`),
    with the SHA-256 of the file. The address has no query, fragment or user part: the recipe
    is published with the model, so it must not carry an access token."""

    hub: HubFile | None = None
    url: Annotated[str, Field(pattern=r"^https://[^\s/?#@]+(/[^\s?#]*)?$")] | None = None
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]

    @model_validator(mode="after")
    def _one(self) -> Source:
        if (self.hub is None) == (self.url is None):
            raise ValueError("init.from: give hub or url, one of the two")
        return self


class Pretrained(_Strict):
    # read as `from` or `from_` (records written before the trainer dumped by alias); the
    # trainer writes `from` with `by_alias=True`, which every pydantic 2.7+ honours
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    """Start from a checkpoint: the graph is drawn from the seed, then the tensors that the
    weight map (`weight-map/1`, `tysirai.models.remap`) makes from the checkpoint replace those
    of the same name. Every tensor the map gives must be a weight of the graph, with its shape
    and dtype; the others keep the draw of the seed (a new head for each seed). The weights left
    to the seed are counted per node in `train.json` (`init_drawn`)."""

    from_: Source = Field(alias="from")
    map: dict[str, Any]
    """The weight map: `key` (optional) and `rules`, as in a `weight_map.yaml`."""
    cover: list[str] = Field(default_factory=list)
    """Nodes whose every weight must come from the map, for example `[backbone]`: a weight of
    these nodes that the map does not give is refused instead of being drawn from the seed."""

    @model_validator(mode="after")
    def _check_map(self) -> Pretrained:
        from tysirai.models.remap import RemapError, WeightMap

        try:
            WeightMap.parse(self.map, source="init.map")
        except RemapError as exc:
            raise ValueError("; ".join(exc.errors)) from None
        return self


class Adapter(_Strict):
    """LoRA adapters (from `peft`) on the layers `target_modules` of the graph nodes `nodes`.
    Only the adapter weights of these nodes are trained and written to the checkpoints; the
    saved model holds the merged weights, a plain graph model."""

    type: Literal["lora"] = "lora"
    nodes: list[str] = Field(min_length=1)
    target_modules: list[str] = Field(min_length=1)
    """Names or name endings of the layers (`qkv`, `fc1`, `linear`), as `peft` reads them."""
    train: list[str] = Field(default_factory=list)
    """Names or name endings of layers of these nodes trained in full, such as the head of a
    classifier node (`head`, `fc`)."""
    r: int = Field(default=8, gt=0)
    alpha: int = Field(default=16, gt=0)
    dropout: float = Field(default=0.0, ge=0, lt=1)


class Ema(_Strict):
    """An exponential moving average of the weights: after each step, `average = decay * average +
    (1 - decay) * weights`, from the weights of the first step on. The validation, `select`, the
    saved model and an evaluation of a checkpoint use the average; the training itself does not.
    The buffers, such as the statistics of a batch normalization, are copied."""

    decay: float = Field(gt=0, lt=1)


class Recipe(_Strict):
    _folder: Path | None = PrivateAttr(default=None)

    recipe: Literal["recipe/1"]
    model: str
    init: Literal["scratch", "loaded"] | Pretrained = "scratch"
    data: Data
    loss: Loss | None = None
    objective: Objective | None = None
    """In place of `loss` and `data.target`, for a generative model."""
    optimizer: Optimizer
    schedule: Schedule = Schedule()
    steps: int | None = Field(default=None, gt=0)
    epochs: int | None = Field(default=None, gt=0)
    """Passes over the training rows, instead of `steps`."""
    batch_size: int = Field(gt=0)
    """The global batch of a step, over every process; the learning rate goes with it, so it
    does not change with the number of processes."""
    device_batch_size: int | None = Field(default=None, gt=0)
    """The batch of one forward pass on one process; the gradients of `batch_size / (processes
    * device_batch_size)` such batches are accumulated per step. Default: `batch_size /
    processes`."""
    seed: int = Field(default=0, ge=0)
    seeds: list[Annotated[int, Field(ge=0)]] | None = Field(default=None, min_length=1)
    """One run per seed, each in its own folder `seed-<seed>`; `seed` is then not used."""
    order: Literal["seed+epoch", "pair"] = "seed+epoch"
    """How the order of the rows of an epoch is drawn. `seed+epoch` (the default, as before)
    seeds it with `seed + epoch`, so seed 42 at epoch 1 reads the order of seed 43 at epoch 0;
    `pair` seeds it from the pair (seed, epoch), so every seed and epoch get their own order."""
    select: Select | None = None
    stop_early: StopEarly | None = None
    precision: Literal["no", "fp16", "bf16"] = "no"
    grad_clip: float | None = Field(default=None, gt=0)
    validate_every: int | float | None = Field(default=None, gt=0)
    """When the validation splits are scored: a whole number is a number of steps, a number below
    1 a part of an epoch; null is the end of every epoch. The last step is always scored."""
    checkpoint_every: int = Field(default=1000, gt=0)
    checkpoint_minutes: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    """The longest time between two checkpoints, beside the other reasons to write one."""
    checkpoint_keep: int | None = Field(default=None, ge=2)
    """The number of newest checkpoints kept; null keeps all. With `select`, the one of the best
    epoch is kept as well. Two at least: a resume goes back one when the newest is damaged."""
    freeze: list[str] = Field(default_factory=list)
    """Graph nodes whose weights are not trained; they run in eval mode. When they are the
    first part of the graph (they read only the input and each other, and no other node reads
    the input) and the recipe has no augmentation, their outputs are computed once per
    training row and cached (`TYSIRAI_CACHE/features/`)."""
    freeze_cache: Literal["auto", "off"] | ByteSize = "auto"
    """If those outputs are cached: `auto` when the cache folder has the space for them, `off`
    never, and a size such as `20GB` when they also need no more than that. The size is a limit
    for new files: those of an earlier run are read, since they take no more space. The field
    changes the speed and not the steps, so a resume may give another value."""
    compile: list[str] = Field(default_factory=list)
    """Graph nodes that `torch.compile` compiles for the training. The checkpoints and the saved
    model are those of a run without it, so a resume may give another list; the last digits of the
    losses can differ."""
    recompute: list[str] = Field(default_factory=list)
    """Graph nodes whose activations are computed again in the backward pass and not kept: less
    memory, more time, the same gradients. So a resume may give another list."""
    sync_batchnorm: bool = False
    """On several GPUs, the batch normalizations use the rows of all processes. It changes the
    result, so a resume cannot change it."""
    find_unused_weights: bool = True
    """On several processes, look in every step for weights without a gradient. False leaves the
    search out, and stops the run when there is one; a resume may change it."""
    adapter: Adapter | None = None
    ema: Ema | None = None

    @model_validator(mode="before")
    @classmethod
    def _off_is_false(cls, data: Any) -> Any:
        """`off` without quotes is false in YAML."""
        if isinstance(data, Mapping) and data.get("freeze_cache") is False:
            return {**data, "freeze_cache": "off"}
        return data

    @property
    def kind(self) -> str:
        """The type of the loss, or `objective`."""
        return "objective" if self.loss is None else self.loss.type

    @property
    def mixes(self) -> dict[str, float]:
        """The transforms of torchvision that mix the rows of a forward pass, with their alpha."""
        a = self.data.augment
        given = {} if a is None else {"MixUp": a.mixup, "CutMix": a.cutmix}
        return {name: alpha for name, alpha in given.items() if alpha is not None}

    @property
    def scored(self) -> str:
        """The graph output (`node:port`) that the loss or the objective reads."""
        if self.loss is not None:
            return self.loss.logits
        assert self.objective is not None  # one of the two is given
        return self.objective.output

    @property
    def data_fields(self) -> list[str]:
        """The columns that the training reads of every split."""
        conditions = {} if self.objective is None else self.objective.condition
        fields = [self.data.media, self.data.target, *(c.field for c in conditions.values())]
        return list(dict.fromkeys(f for f in fields if f is not None))

    @property
    def read_outputs(self) -> list[str]:
        """Every graph output that the training reads."""
        o = self.objective
        refs = [self.scored] if o is None else [self.scored, o.prepare, o.restore]
        return [r for r in refs if r is not None]

    @model_validator(mode="after")
    def _one_goal(self) -> Recipe:
        if (self.loss is None) == (self.objective is None):
            raise ValueError("give loss or objective, one of the two")
        if self.objective is None:
            if self.data.target is None:
                raise ValueError("data.target: the loss needs a target column")
            return self
        if "target" in self.data.model_fields_set and self.data.target is not None:
            raise ValueError("data.target: an objective has no target")
        self.data.target = None
        for name, c in self.objective.condition.items():
            if c.field == self.data.media:  # the network would learn to copy it
                raise ValueError(f"condition {name}: {c.field!r} is the data itself")
        if self.data.filter_targets:
            raise ValueError("data.filter_targets: an objective has no target")
        if self.select is not None and self.select.metric != "loss":
            raise ValueError("select.metric: the validation of an objective gives its loss only")
        return self

    @model_validator(mode="after")
    def _check_logits(self) -> Recipe:
        if self.loss is not None and ":" not in self.loss.logits:
            raise ValueError(f"loss.logits: expected 'node:port', got {self.loss.logits!r}")
        if (self.steps is None) == (self.epochs is None):
            raise ValueError("give steps or epochs, not both")
        if self.select is not None and not self.data.val:
            raise ValueError("select needs validation splits (data.val)")
        if self.stop_early is not None and self.select is None:
            raise ValueError("stop_early needs select: it reads its metric and mode")
        if self.validate_every is not None and not self.data.val:
            raise ValueError("validate_every needs validation splits (data.val)")
        if isinstance(self.validate_every, float) and self.validate_every >= 1:
            raise ValueError(
                "validate_every: a whole number of steps, or a part of an epoch below 1"
            )
        if self.data.val_limit is not None and not self.data.val:
            raise ValueError("data.val_limit needs validation splits (data.val)")
        if self.data.val and self.kind == "ctc":
            raise ValueError("validation scores classes or values: not with a ctc loss")
        if self.loss is not None and self.loss.uncertain is not None and self.kind != "bce":
            raise ValueError("loss.uncertain is for the bce loss only")
        if self.loss is not None and self.loss.label_smoothing and self.kind != "cross_entropy":
            raise ValueError("loss.label_smoothing is for the cross_entropy loss only")
        weighted = self.loss is not None and self.loss.class_weight is not None
        if weighted and self.kind not in ("cross_entropy", "bce"):
            raise ValueError("loss.class_weight is for the cross_entropy and bce losses only")
        if self.data.sample is not None and self.kind != "cross_entropy":
            raise ValueError("data.sample is for the cross_entropy loss only")
        if self.data.sample is not None and weighted:
            raise ValueError(
                "give data.sample or loss.class_weight: both have the same effect twice"
            )
        if self.mixes and self.kind != "cross_entropy":
            raise ValueError("augment.mixup and cutmix are for the cross_entropy loss only")
        if self.select is not None and self.loss is not None:
            fits = {"mae": ("l1", "mse"), "auroc_mean": ("bce",)}
            if self.loss.type not in fits.get(self.select.metric, ("cross_entropy",)):
                raise ValueError(
                    f"select.metric {self.select.metric!r} does not fit a {self.loss.type} loss "
                    "(mae for l1 and mse, auroc_mean for bce, the class metrics for "
                    "cross_entropy)"
                )
        if self.data.id is None and any(s.ids for s in [*self.data.train, *self.data.val]):
            raise ValueError("ids files need data.id, the column of the sample ids")
        if self.adapter is not None and (
            both := sorted(set(self.adapter.nodes) & set(self.freeze))
        ):
            raise ValueError(f"adapter.nodes and freeze both name {both}")
        if both := sorted(set(self.recompute) & set(self.freeze)):
            raise ValueError(f"recompute and freeze both name {both}")
        if self.ema is not None and self.adapter is not None:
            # shortcut: the checkpoints of adapters hold them only; add it when a pack needs both
            raise ValueError("ema: not with adapter yet")
        grouped = {n for g in self.optimizer.groups for n in g.nodes}
        if both := sorted(grouped & set(self.freeze)):
            raise ValueError(f"optimizer.groups and freeze both name {both}")
        if self.seeds is not None and len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"seeds: each seed once, got {self.seeds}")
        return self

    def file(self, name: str) -> Path:
        """A file the recipe names (a graph `model`, an `ids` file): as given, relative to the
        current folder, when it is there (as before recipes read files next to them); else
        relative to the folder of the recipe file, so a recipe can ship with its files in a
        pack. For the `model`, only a name that starts with `./` or `../` is looked up next to
        the recipe: another name may be a hosted model."""
        path = Path(name)
        if "://" in name or "@" in name:  # an address or a hosted name, never a recipe file
            return path
        if name == self.model and not name.startswith(("./", "../")):
            return path
        if path.exists() or self._folder is None or path.is_absolute():
            return path
        if (self._folder / path).is_file():
            return self._folder / path
        return path

    @classmethod
    def load(cls, path: str | Path, overrides: Mapping[str, Any] | None = None) -> Recipe:
        """Read a recipe from a YAML or JSON file; `overrides` sets fields of it by their dotted
        names (`optimizer.lr`, `data.train.0.ids`), as `tysirai train --set` and sweeps do. The
        files it names are still read next to the file."""
        text = Path(path).read_text(encoding="utf-8-sig")
        try:
            data: Any = load_yaml(text)
        except (ValueError, yaml.YAMLError) as exc:  # ValueError: a key given twice (#807)
            raise ValueError(f"{path}: not a valid YAML or JSON recipe: {exc}") from None
        if overrides:
            data = set_fields(data, overrides)
        recipe = cls.model_validate(data)
        recipe._folder = Path(path).resolve().parent
        return recipe


def set_fields(data: Any, overrides: Mapping[str, Any]) -> Any:
    """A copy of the recipe `data` with each field of `overrides` set: a key is a dotted path
    (`optimizer.lr`), a number in it indexes a list (`data.train.0.ids`), and a missing mapping
    on the path is made."""
    if not isinstance(data, dict):
        raise ValueError("a recipe is a mapping")
    out = copy.deepcopy(data)
    for key, value in overrides.items():
        *path, last = key.split(".")
        node: Any = out
        for part in path:
            if isinstance(node, list):
                node = node[_index(node, part, key)]
            elif isinstance(node, dict):
                node = node.setdefault(part, {})
            else:
                raise ValueError(f"{key}: {part!r} is inside a value, not a mapping or a list")
        if isinstance(node, list):
            node[_index(node, last, key)] = value
        elif isinstance(node, dict):
            node[last] = value
        else:
            raise ValueError(f"{key}: {last!r} is inside a value, not a mapping or a list")
    return out


def _index(items: list[Any], part: str, key: str) -> int:
    if not part.isdigit() or int(part) >= len(items):
        raise ValueError(f"{key}: {part!r} is not an index of a list of {len(items)}")
    return int(part)
