"""Metric cards: what each metric of a protocol computes, apart from the code that computes it.

A card describes the computation only and is independent of the domain: `mae` is one card for
ages, depths or counts. The unit of a metric in the unit of the target comes from the dataset
card; clipping, grouping and normalization come from the protocol. A metric that needs the
data of one benchmark has its card in its pack (`packs/<pack>/metrics/`). Two computations
that differ have two cards, even under one protocol name: `accuracy` of a segmentation
protocol is the card `pixel_accuracy`.

A card names its families, the kinds of protocol that can ask for the metric, and the name it
has there (`protocol_name`, or a `pattern` for a name with a parameter such as `cs@5`).

`missing` records what a sample without a prediction scores today: `excluded` (left out and
counted next to the metrics) or `scored` (the family has no missing prediction: an empty
text, answer, mask or list of boxes is scored as it is).

Built on: pydantic, pyyaml.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from functools import cache
from importlib.resources import files
from types import MappingProxyType
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

__all__ = ["FAMILIES", "MetricCard", "card_for", "metric_cards"]

FAMILIES = (
    "text", "number", "binary", "multiclass", "multilabel",
    "detection", "verification", "segmentation", "vqa",
)  # fmt: skip
"""The kinds of protocol, each scored by one module of `tysirai.eval.metrics`."""

Line = Annotated[str, Field(min_length=1)]


class MetricCard(BaseModel):
    """One metric (schema `metric/1`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metric: Literal["metric/1"]
    name: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]*$")]
    version: Annotated[int, Field(ge=1)] = 1
    title: Line
    definition: Line
    """The computation, in one or two sentences."""
    families: Annotated[tuple[Literal[FAMILIES], ...], Field(min_length=1)]  # type: ignore[valid-type]
    protocol_name: Line | None = None
    """The name in a protocol, when it is not `name`."""
    pattern: Line | None = None
    """Regular expression of the protocol names, for a metric with a parameter."""
    direction: Literal["lower", "higher"]
    unit: Literal["target", "share", "pixels", "score"]
    """`target`: the unit of the target of the dataset card (years for an age)."""
    range: tuple[float | None, float | None]
    paper_scale: float | None = None
    """Factor from the value here to the value papers print (100: a share printed in percent);
    `None` when papers do not agree or it was not checked."""
    per_sample: Line | None = None
    """The per-sample value a board resamples, when the metric is their mean."""
    aggregate: Literal["mean", "pooled", "curve"]
    """`mean` of per-sample values, `pooled` counts over the samples, or a `curve` over them."""
    missing: Literal["excluded", "scored"]
    built_on: Line
    reference: Line | None = None
    aliases: tuple[Line, ...] = ()

    def matches(self, family: str, name: str) -> bool:
        """True if a protocol of `family` names this metric `name`."""
        if family not in self.families:
            return False
        if self.pattern is not None:
            return re.fullmatch(self.pattern, name) is not None
        return name == (self.protocol_name or self.name)


@cache
def metric_cards() -> Mapping[str, MetricCard]:
    """Every card of the package, by name: the core cards and those of the packs."""
    root = files("tysirai")
    folders = [root / "eval" / "metrics" / "cards"]
    # shortcut: pack cards are found by folder; an entry point comes with the registry (#485)
    folders += [pack / "metrics" for pack in (root / "packs").iterdir() if pack.is_dir()]
    cards: dict[str, MetricCard] = {}
    for folder in folders:
        if not folder.is_dir():
            continue
        for file in sorted(folder.iterdir(), key=lambda f: f.name):
            if not file.name.endswith(".yaml"):
                continue
            card = MetricCard.model_validate(yaml.safe_load(file.read_text(encoding="utf-8")))
            if card.name != file.name.removesuffix(".yaml") or card.name in cards:
                raise ValueError(f"{file}: the card is not named after its file, or twice")
            cards[card.name] = card
    return MappingProxyType(cards)


def card_for(family: str, name: str) -> MetricCard:
    """The card of the metric a protocol of `family` names `name`."""
    found = [c for c in metric_cards().values() if c.matches(family, name)]
    if len(found) != 1:
        raise KeyError(f"{family}: {len(found)} metric cards for {name!r}")
    return found[0]
