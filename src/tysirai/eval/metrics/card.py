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
error of the metric: a wrong class, an error above every bound), `worst` (the worst answer for
that sample, when the errors of the metric are not equal: the class farthest from the label for
the quadratic kappa; for AUROC, a score below all others on a class where the sample is positive
and above all others on a class where it is negative; #839), `lowest` (the lowest score of
all samples, whatever the label: a verification system that cannot process a clip does not
accept it), `excluded` (left out, and counted next to the
metrics: MAE and other errors) or `scored` (the family has no missing prediction: an empty
text, answer, mask or list of boxes is scored as it is). Version 2 of a card is its value under
this rule; version 1 left every missing sample out. Version 3 of the kappa and AUROC cards is
the policy `worst`: with `wrong` (the class after the label) and `lowest`, a model could score
higher by not answering.

A card may name a scorer (`scorer: package.module:function`, decision 62, item 12): a metric of
an existing family that a pack adds and computes. The function takes the protocol and the
prediction records of one dataset, and gives one value per record, `None` for a record without
a usable answer; the metric is the mean of the values, a missing one scored by `missing`
(`excluded` or `wrong`, the worst bound of `range`). Only a module of the package that
registered the card is imported, never a module named elsewhere.

Built on: pydantic, pyyaml.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from functools import cache
from importlib import import_module
from importlib.metadata import entry_points
from importlib.util import find_spec
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tysirai.core.schema import load_yaml

if TYPE_CHECKING:
    from tysirai.eval.protocol import Protocol

__all__ = [
    "FAMILIES",
    "UNITS",
    "MetricCard",
    "card_for",
    "cards_named",
    "in_family",
    "metric_cards",
    "pack_values",
    "per_sample_of",
    "scorer_of",
    "unit_symbol",
]

FAMILIES = (
    "text", "number", "binary", "multiclass", "multilabel",
    "detection", "verification", "segmentation", "vqa", "generation",
)  # fmt: skip
"""The kinds of protocol, each scored by one module of `tysirai.eval.metrics`."""

UNITS = {"mm": "mm", "m": "m", "degrees": "°", "ms": "ms", "dB": "dB"}
"""The physical units of a card, and the symbol shown in the head of a column. The list is closed:
a package with a metric in another unit asks for it here."""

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
    formula: Line | None = None
    """The equation in LaTeX, without `$`; `definition` holds the edge cases."""
    symbols: Mapping[Line, Line] = Field(default_factory=dict)
    """Each symbol of `formula`, as written there, to its meaning."""
    families: Annotated[tuple[Literal[FAMILIES], ...], Field(min_length=1)]  # type: ignore[valid-type]
    protocol_name: Line | None = None
    """The name in a protocol, when it is not `name`."""
    pattern: Line | None = None
    """Regular expression of the protocol names, for a metric with a parameter."""
    direction: Literal["lower", "higher"]
    unit: Literal[("target", "share", "pixels", "score", *UNITS)]  # type: ignore[valid-type]
    """`target`: the unit of the target of the dataset card (years for an age). Or one of
    `UNITS`, a physical unit."""
    range: tuple[float | None, float | None]
    paper_scale: float | None = None
    """Factor from the value here to the value papers print (100: a share printed in percent);
    `None` when papers do not agree or it was not checked."""
    per_sample: Line | None = None
    """The per-sample value a board resamples, when the metric is their mean."""
    aggregate: Literal["mean", "pooled", "curve"]
    """`mean` of per-sample values, `pooled` counts over the samples, or a `curve` over them."""
    missing: Literal["wrong", "worst", "lowest", "excluded", "scored"]
    same_when_answered: tuple[Annotated[int, Field(ge=1)], ...] = ()
    """Earlier versions whose value equals this one on a dataset where every sample has a usable
    answer: their change was the treatment of missing answers only (decision 62, item 13)."""
    built_on: Line
    reference: Line | None = None
    aliases: tuple[Line, ...] = ()
    scorer: Annotated[str, Field(pattern=r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")] | None = None
    """`package.module:function` of a metric that a pack computes (decision 62, item 12)."""

    @model_validator(mode="after")
    def _check_scorer(self) -> MetricCard:
        if self.scorer is None:
            return self
        if self.aggregate != "mean" or self.missing not in ("excluded", "wrong"):
            raise ValueError("a card with a scorer is a mean, and its missing is excluded or wrong")
        worst = self.range[self.direction == "lower"]
        if self.missing == "wrong" and (worst is None or not math.isfinite(worst)):
            raise ValueError("missing: wrong needs a finite worst bound of the range")
        return self

    @model_validator(mode="after")
    def _check_formula(self) -> MetricCard:
        if (self.formula is None) != (not self.symbols):
            raise ValueError("formula and symbols come together")
        if unused := [s for s in self.symbols if s not in (self.formula or "")]:
            raise ValueError(f"symbols that are not in the formula: {unused}")
        return self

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
def _registry() -> tuple[Mapping[str, MetricCard], Mapping[str, str]]:
    """Every card by name, and the top package that registered it (`tysirai` for the core)."""
    folders = [("tysirai", Path(__file__).parent / "cards")]
    folders += [
        (point.value.split(".")[0], _folder(point.value))
        for point in entry_points(group="tysirai.metrics")
    ]
    cards: dict[str, MetricCard] = {}
    origins: dict[str, str] = {}
    for package, folder in folders:
        for file in sorted(folder.iterdir(), key=lambda f: f.name):
            if not file.name.endswith(".yaml"):
                continue
            card = MetricCard.model_validate(load_yaml(file.read_text(encoding="utf-8"), file.name))
            if card.name != file.name.removesuffix(".yaml") or card.name in cards:
                raise ValueError(f"{file}: the card is not named after its file, or twice")
            cards[card.name] = card
            origins[card.name] = package
    return MappingProxyType(cards), MappingProxyType(origins)


def metric_cards() -> Mapping[str, MetricCard]:
    """Every card, by name: the core cards and those of the group `tysirai.metrics`."""
    return _registry()[0]


def package_of(card: MetricCard) -> str:
    """The top package that registered the card (`tysirai` for the core)."""
    return _registry()[1][card.name]


def scorer_of(card: MetricCard) -> Callable[[Protocol, list[dict[str, Any]]], list[Any]]:
    """The scorer function of a card, imported only from the package that registered it."""
    if card.scorer is None:
        raise ValueError(f"{card.name}: the card names no scorer")
    package = _registry()[1].get(card.name)
    module, _, function = card.scorer.partition(":")
    if package is None or (module != package and not module.startswith(f"{package}.")):
        raise ValueError(
            f"{card.name}: the scorer {card.scorer!r} is not in the package {package!r} that "
            "registered the card"
        )
    found = getattr(import_module(module), function, None)
    if not callable(found):
        raise ValueError(f"{card.name}: {card.scorer!r} is not a function")
    return found


class PackValues(list[float]):
    """The values of a pack metric, one per record, and which records were answered: with
    `missing: wrong` a missing answer has a value (the worst bound) but no answer."""

    answered: list[bool]


def pack_values(card: MetricCard, protocol: Protocol, records: list[dict[str, Any]]) -> PackValues:
    """The value of each record under the scorer of `card`: NaN for a missing answer that
    `excluded` leaves out, the worst bound of the range for one that `wrong` scores."""
    found = scorer_of(card)(protocol, records)
    if len(found) != len(records):
        raise ValueError(f"{card.name}: {len(found)} values for {len(records)} records")
    worst = card.range[card.direction == "lower"]
    out = PackValues()
    out.answered = [value is not None and math.isfinite(value) for value in found]
    for value, ok in zip(found, out.answered, strict=True):
        if ok:
            out.append(float(value))
        else:
            out.append(math.nan if card.missing == "excluded" else float(worst))  # type: ignore[arg-type]
    return out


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


def unit_symbol(name: str) -> str | None:
    """The symbol of the physical unit of the metric `name` (`UNITS`): its values are shown as they
    are, with the symbol in the head. `None` for another unit, or when the cards do not agree."""
    found = {c.unit for c in cards_named(name)}
    return UNITS.get(found.pop()) if len(found) == 1 else None


def per_sample_of(name: str) -> str | None:
    """The per-sample value of the metric `name`, `None` when it is not a mean of such values
    or when the cards of the name do not agree."""
    found = {c.per_sample for c in cards_named(name)}
    return found.pop() if len(found) == 1 else None
