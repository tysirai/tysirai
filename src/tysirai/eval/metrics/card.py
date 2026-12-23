"""Metric cards: what each metric of a protocol computes, apart from the code that computes it.

A card describes the computation only and is independent of the domain: `mae` is one card for
ages, depths or counts. The unit of a metric in the unit of the target comes from the dataset
card; clipping, grouping and normalization come from the protocol. A metric that needs the
data of one benchmark has its card in its pack (`packs/<pack>/metrics/`). Two computations
that differ have two cards, even under one protocol name: `accuracy` of a segmentation
protocol is the card `pixel_accuracy`.

The registry is `metric_cards()`: the cards of this package, then those of every package
named in the entry-point group `tysirai.metrics` (a pack, or a package outside TysirAI), whose
value is the package that holds the YAML files. The protocol and the boards read the names,
the families, the direction and the per-sample value from it.

A card names its families, the kinds of protocol that can ask for the metric, and the name it
has there (`protocol_name`, or a `pattern` for a name with a parameter such as `cs@5`).

`missing` gives what a sample without a usable prediction scores (decision 64): `wrong` (an
error of the metric: a wrong class, an error above every bound), `lowest` (the lowest score of
all samples, for ranking metrics such as AUROC), `excluded` (left out, and counted next to the
metrics: MAE and other errors) or `scored` (the family has no missing prediction: an empty
text, answer, mask or list of boxes is scored as it is). Version 2 of a card is its value under
this rule; version 1 left every missing sample out.

Built on: pydantic, pyyaml.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from functools import cache
from importlib.metadata import entry_points
from importlib.util import find_spec
from pathlib import Path
from types import MappingProxyType
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "FAMILIES",
    "MetricCard",
    "card_for",
    "cards_named",
    "in_family",
    "metric_cards",
    "per_sample_of",
]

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
    missing: Literal["wrong", "lowest", "excluded", "scored"]
    same_when_answered: tuple[Annotated[int, Field(ge=1)], ...] = ()
    """Earlier versions whose value equals this one on a dataset where every sample has a usable
    answer: their change was the treatment of missing answers only (decision 62, item 13)."""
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


def _folder(package: str) -> Path:
    """The folder of `package`, found without importing it: reading the cards of a pack must
    not need the libraries of its models."""
    top, *rest = package.split(".")
    spec = find_spec(top)
    if spec is None or not spec.submodule_search_locations:
        raise ValueError(f"tysirai.metrics: the package {package!r} is not installed")
    # shortcut: a package on disk only; use importlib.resources if a zipped one registers cards
    return Path(spec.submodule_search_locations[0]).joinpath(*rest)


@cache
def metric_cards() -> Mapping[str, MetricCard]:
    """Every card, by name: the core cards and those of the group `tysirai.metrics`."""
    folders = [Path(__file__).parent / "cards"]
    folders += [_folder(point.value) for point in entry_points(group="tysirai.metrics")]
    cards: dict[str, MetricCard] = {}
    for folder in folders:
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


def in_family(family: str, name: str) -> bool:
    """True if a protocol of `family` can ask for the metric `name`."""
    return any(c.matches(family, name) for c in metric_cards().values())


def cards_named(name: str) -> list[MetricCard]:
    """The cards of the protocol name `name`, in any family: more than one for a name that
    two computations share (`accuracy` of a classification and of a segmentation protocol)."""
    return [c for c in metric_cards().values() if any(c.matches(f, name) for f in c.families)]


def per_sample_of(name: str) -> str | None:
    """The per-sample value of the metric `name`, `None` when it is not a mean of such values
    or when the cards of the name do not agree."""
    found = {c.per_sample for c in cards_named(name)}
    return found.pop() if len(found) == 1 else None
