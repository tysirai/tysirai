"""Recipes: what to train, on which data, with which loss, optimizer and schedule.

A recipe is a YAML or JSON file, schema `recipe/1`:

    recipe: recipe/1
    model: tysirai/CRNN-STR@v1          # a model name, a file:// folder, or a graph file
    init: scratch                       # scratch: new random weights; loaded: keep the weights
    data:
      train: [{dataset: tysirai/MJSynth-STR@v1, split: train}]
      media: image                      # the column fed to the graph input
      target: text                      # the column the loss compares with
      resize: [32, 100]                 # optional: height and width of every image of a batch
    loss: {type: ctc, logits: pred:out} # the graph output (node:port) the loss reads
    optimizer: {name: adamw, lr: 0.001, weight_decay: 0.0}
    schedule: {name: cosine, warmup_steps: 1000}
    steps: 300000
    batch_size: 192
    seed: 0
    precision: "no"                     # no, fp16 or bf16
    grad_clip: 5.0
    checkpoint_every: 10000

Built on: pydantic, PyYAML.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TrainSplit(_Strict):
    dataset: str
    split: str


class Data(_Strict):
    train: list[TrainSplit] = Field(min_length=1)
    media: str = "image"
    target: str = "text"
    resize: tuple[int, int] | None = None
    filter_targets: bool = False
    """Keep only the samples whose target the CTC decoder can read: every character in its
    alphabet (case folded as the loss does) and at most its `max_length` characters, as the
    training code of the clova STR models does."""


class Loss(_Strict):
    type: Literal["ctc", "cross_entropy"]
    logits: str
    """The graph output that the loss reads, as `node:port` (an inner output is allowed)."""


class Optimizer(_Strict):
    name: Literal["adamw", "adam", "sgd", "adadelta"] = "adamw"
    lr: float = Field(gt=0)
    weight_decay: float = 0.0
    momentum: float = 0.9
    """For `sgd` only."""
    rho: float = Field(default=0.9, gt=0, lt=1)
    """For `adadelta` only (torch's default; the clova STR models used 0.95)."""
    eps: float = Field(default=1e-6, gt=0)
    """For `adadelta` only (torch's default; the clova STR models used 1e-8)."""


class Schedule(_Strict):
    name: Literal["constant", "cosine", "linear"] = "constant"
    warmup_steps: int = Field(default=0, ge=0)


class Recipe(_Strict):
    recipe: Literal["recipe/1"]
    model: str
    init: Literal["scratch", "loaded"] = "scratch"
    data: Data
    loss: Loss
    optimizer: Optimizer
    schedule: Schedule = Schedule()
    steps: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    seed: int = 0
    precision: Literal["no", "fp16", "bf16"] = "no"
    grad_clip: float | None = Field(default=None, gt=0)
    checkpoint_every: int = Field(default=1000, gt=0)

    @model_validator(mode="after")
    def _check_logits(self) -> Recipe:
        if ":" not in self.loss.logits:
            raise ValueError(f"loss.logits: expected 'node:port', got {self.loss.logits!r}")
        return self

    @classmethod
    def load(cls, path: str | Path) -> Recipe:
        """Read a recipe from a YAML or JSON file."""
        text = Path(path).read_text(encoding="utf-8")
        try:
            data: Any = yaml.safe_load(text)
        except yaml.YAMLError as exc:
            raise ValueError(f"{path}: not a valid YAML or JSON recipe: {exc}") from None
        return cls.model_validate(data)
