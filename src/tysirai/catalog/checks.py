"""Checks of a dataset against its original files: `check.yaml` (#1012).

A check compares one copy of a dataset with the files of the official release: the files, the
number of samples, what the loader gives for each medium, the labels of each layer, for several
media that the files of a sample are of one moment, and a look at random samples by a person.
The file is not part of the card, so it does not change the hash of the card. It is beside the
card, also beside the card of an earlier version:

    <catalog>/datasets/<name>/check.yaml
    <catalog>/datasets/<name>/v1/check.yaml

A copy is a variant of a card of the format 2; of a card of the format 3 it is `files`, the
release, or the name of an alternative with images.

The mark of a dataset is computed from the steps and never written. When something changes that
decides what the loader gives (`copy_hash`), the check is out of date and does not count.

Built on: pydantic, PyYAML.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import urllib.parse
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tysirai.catalog.cards import CARD_FILE, DatasetCard
from tysirai.core.schema import load_yaml

__all__ = ["CHECK_FILE", "Check", "CheckFile", "Mark", "copy_hash", "load_checks", "mark"]

CHECK_FILE = "check.yaml"
ALL_UP_TO = 100_000
"""The content of a medium is compared for every sample of a split up to this size, ..."""
AT_RANDOM = 10_000
"""... and at least this many random ones of a larger split."""

Mark = Literal["problem", "not checked", "checked by script", "checked by a person"]
_ORDER: tuple[Mark, ...] = (
    "problem", "not checked", "checked by script", "checked by a person"
)  # fmt: skip
_ROUNDING = 0.0051
"""The `coverage` of a layer in a card can have two decimals."""
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Issue = Annotated[int, Field(ge=1)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Original(_Strict):
    """One file as it was released: an archive or a label file."""

    name: Annotated[str, Field(min_length=1)]
    url: str | None = None
    """Its public address; None when it needs an account."""
    bytes: Annotated[int, Field(ge=1)]
    sha256: Sha256

    @model_validator(mode="after")
    def _is_public(self) -> Original:
        windows = PureWindowsPath(self.name)
        if PurePosixPath(self.name).is_absolute() or windows.drive or windows.root:
            raise ValueError(f"{self.name}: a local path is not published")
        if self.url is not None:
            parts = urllib.parse.urlsplit(self.url)
            if parts.scheme not in ("http", "https") or not parts.hostname or "@" in parts.netloc:
                raise ValueError("url: expected a public http or https address without a user")
        return self


class Step(_Strict):
    """The result of one step."""

    result: Literal["passed", "failed", "not_run", "not_needed"]
    """`not_needed` is only for `same_moment`: the media are not recorded at the same time, or one
    is made from another, such as a crop. `note` says which."""
    issue: Issue | None = None
    """The issue about the difference that was found."""
    note: str | None = None
    """For example why a medium was not checked, or a unit or an order of the classes that was
    mapped before the comparison."""

    @model_validator(mode="after")
    def _has_an_issue(self) -> Step:
        if (self.result == "failed") != (self.issue is not None):
            raise ValueError("a failed step names its `issue`, and only a failed one")
        if self.result == "not_needed" and not self.note:
            raise ValueError("not_needed: `note` says why")
        return self


class Count(Step):
    """The number of samples per split of the original."""

    found: dict[str, int] = Field(default_factory=dict)


class Compared(Step):
    """Samples compared one by one."""

    compared: Annotated[int, Field(ge=0)] = 0
    missing: Annotated[int, Field(ge=0)] = 0
    """Samples with nothing to compare, in the original and in the copy: no label, such as those of
    a test split whose labels are kept back, or no file of this medium. A sample that has it on
    one side only is compared, and differs."""
    differ: Annotated[int, Field(ge=0)] = 0
    seed: int | None = None
    """The seed of the random samples, when not all were compared."""

    @model_validator(mode="after")
    def _agrees(self) -> Compared:
        if self.differ > self.compared:
            raise ValueError("more samples differ than were compared")
        if self.result == "passed" and (self.differ or not self.compared):
            raise ValueError("a passed step compared samples, and none differs")
        return self


class Loader(Compared):
    """What the loader gives for one medium against a separate reader of the original."""

    max_difference: Annotated[float, Field(gt=0)] | None = None
    """The largest difference of a value, for images that were compressed again."""

    @model_validator(mode="after")
    def _differs(self) -> Loader:
        if self.max_difference is not None and not self.differ:
            raise ValueError("max_difference: no sample differs")
        return self


class ByEye(Step):
    """Random samples with their labels, seen by a person."""

    date: dt.date | None = None
    samples: Annotated[int, Field(ge=1)] | None = None
    seed: int | None = None

    @model_validator(mode="after")
    def _says_what_was_seen(self) -> ByEye:
        if self.result == "passed" and None in (self.date, self.samples, self.seed):
            raise ValueError("by_eye: `date`, `samples` and `seed` are missing")
        return self


class Steps(_Strict):
    files: Step
    count: Count
    loader: dict[str, Loader]
    """Per medium of the card."""
    labels: dict[str, Compared]
    """Per layer of the card."""
    same_moment: Compared | None = None
    """That the files of a sample belong together in time, for a copy with several media beside
    text: cameras, a camera and a lidar, a video and its sound."""
    calibration: Compared | None = None
    """That the calibration of the sensors is the one of the original, for a card that has it."""
    by_eye: ByEye

    @model_validator(mode="after")
    def _are_needed(self) -> Steps:
        others = [self.files, self.count, *self.loader.values(), *self.labels.values()]
        others += [self.by_eye] if self.calibration is None else [self.by_eye, self.calibration]
        if any(step.result == "not_needed" for step in others):
            raise ValueError("not_needed: only for `same_moment`")
        return self


class Check(_Strict):
    """The check of one copy."""

    variant: str
    """The variant, or for a card of the format 3 `files` or the name of an alternative."""
    copy_sha256: Sha256
    """`copy_hash` of the copy that was checked."""
    date: dt.date
    tysirai: str
    commit: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    compared_with: Literal["original", "copy", "parent"]
    """`copy`: the official files were not available; `parent`: the dataset is cut from another
    one. `note` says which."""
    originals: Annotated[list[Original], Field(min_length=1)]
    steps: Steps
    note: str | None = None

    @model_validator(mode="after")
    def _names_the_other_files(self) -> Check:
        if self.compared_with != "original" and not self.note:
            raise ValueError(f"compared_with: {self.compared_with}: `note` says what was used")
        return self

    @property
    def mark(self) -> Mark:
        """The mark of these steps, whatever the state of the card."""
        s = self.steps
        steps = [s.files, s.count, *s.loader.values(), *s.labels.values()]
        steps += [step for step in (s.same_moment, s.calibration) if step is not None]
        script = [step.result for step in steps if step.result != "not_needed"]
        if "failed" in (*script, s.by_eye.result):
            return "problem"
        if any(result != "passed" for result in script):
            return "not checked"
        return "checked by a person" if s.by_eye.result == "passed" else "checked by script"


class CheckFile(_Strict):
    """The content of `check.yaml`."""

    check: Literal["check/1"]
    card: Annotated[str, Field(pattern=r"^[\w.-]+/[\w.-]+@v[1-9][0-9]*$")]
    checks: Annotated[list[Check], Field(min_length=1)]

    @model_validator(mode="after")
    def _one_per_variant(self) -> CheckFile:
        if len({c.variant for c in self.checks}) != len(self.checks):
            raise ValueError("checks: a variant is given twice")
        return self


def copy_hash(card: DatasetCard, name: str) -> str:
    """The SHA-256 of what decides the samples that the loader gives for a copy (`Check.variant`):
    its files, their splits and order, the format, the columns, the label reader or the tree, and
    from the card the media, the arrays with their sensors, and how a stored label is read. Where
    the copy is stored, the type of a layer and the notes do not matter. Raises `ValueError` when
    the card has no such copy."""
    alternative = card.alternatives.get(name)
    parts: dict[str, Any]
    if name in card.variants and card.files is None:
        parts = card.variants[name].model_dump(
            mode="json", include={"format", "files", "splits", "columns", "labels", "without"}
        )
    elif card.files is not None and name == "files":
        parts = {"format": card.files.format, "sha256": card.sha256}
    elif card.files is not None and alternative is not None and alternative.files is not None:
        parts = {
            "format": card.files.format,
            "sha256": card.sha256,
            "field": alternative.field,
            "alternative": alternative.files.model_dump(mode="json"),
        }
    else:
        raise ValueError(f"{name}: the card has no such variant")
    parts["media"] = card.samples.media
    parts["arrays"] = {k: v.model_dump(mode="json") for k, v in card.samples.arrays.items()}
    parts["layers"] = {
        k: v.model_dump(mode="json", include={"stored", "bits", "values"}, exclude_none=True)
        for k, v in card.layers.items()
    }
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def mark(card: DatasetCard, file: CheckFile | None) -> Mark:
    """The mark of a dataset: the lowest of its variants, or for a card of the format 3 the one of
    `files`, since an alternative is not from the authors. A copy without a check, or with one that
    is out of date, is not checked."""
    checks = {c.variant: c for c in file.checks} if file is not None else {}
    marks: list[Mark] = [
        checks[name].mark
        if name in checks and checks[name].copy_sha256 == copy_hash(card, name)
        else "not checked"
        for name in (card.variants if card.files is None else ["files"])
    ]
    return min(marks, key=_ORDER.index, default="not checked")


def load_checks(catalog: str | Path) -> dict[Path, tuple[DatasetCard, CheckFile]]:
    """Every `check.yaml` of a catalog with its card, by its path; those of earlier versions too.
    Raises `ValueError` with the problems of all of them. A check that is out of date is not a
    problem: see `mark`."""
    found: dict[Path, tuple[DatasetCard, CheckFile]] = {}
    problems: list[str] = []
    root = Path(catalog)
    folder = root / "datasets"
    for path in sorted([*folder.glob(f"*/{CHECK_FILE}"), *folder.glob(f"*/v[0-9]*/{CHECK_FILE}")]):
        try:
            file = CheckFile.model_validate(load_yaml(path.read_text(encoding="utf-8")))
            card = DatasetCard.load(path.with_name(CARD_FILE), lists=False)
            if file.card != f"{card.name}@{card.version}":
                raise ValueError(f"{file.card}: the card is {card.name}@{card.version}")
            for check in file.checks:
                _check_sizes(card, check)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            problems.append(f"{path.relative_to(root).as_posix()}: {exc}")
        else:
            found[path] = card, file
    if problems:
        raise ValueError("\n".join(problems))
    return found


def _check_sizes(card: DatasetCard, check: Check) -> None:
    """The numbers of the steps that passed must fit the splits of the card."""
    name, steps, count = check.variant, check.steps, check.steps.count
    if check.copy_sha256 != copy_hash(card, name):
        return  # of an earlier state of the card
    variant = card.variants.get(name)
    media, without = card.samples.media, set(variant.without if variant else ())
    sizes = {k: card.splits[k].size for k in (variant.splits if variant else card.splits)}
    whole = sizes.keys() == card.splits.keys()
    if card.files is not None and name != "files":  # an alternative can lack samples
        media, whole = {str(card.alternatives[name].field): "image"}, False
        too_many = any(n > sizes.get(k, 0) for k, n in count.found.items())
        if count.result == "passed" and too_many:
            raise ValueError(f"{name}: count: found {count.found}, the card has {sizes}")
        sizes = count.found
    elif count.result == "passed" and count.found != sizes:
        raise ValueError(f"{name}: count: found {count.found}, the card has {sizes}")
    total = sum(sizes.values())
    for step_name, given, names in (
        ("loader", steps.loader, media.keys() - without),
        ("labels", steps.labels, card.layers.keys() - without),
    ):
        if given.keys() != names:
            raise ValueError(
                f"{name}: {step_name}: one line for each of {sorted(names)}, found {sorted(given)}"
            )
    if sum(media[k] != "text" for k in steps.loader) > 1 and steps.same_moment is None:
        raise ValueError(
            f"{name}: several media: `same_moment` is missing; when they do not belong to one "
            "moment, it is `not_needed` with a `note`"
        )
    some = sum(n if n <= ALL_UP_TO else AT_RANDOM for n in sizes.values())
    found: list[tuple[str, Compared | None, int]] = [
        *((f"loader.{k}", step, some) for k, step in steps.loader.items()),
        *((f"labels.{k}", step, total) for k, step in steps.labels.items()),
        ("same_moment", steps.same_moment, total),
        ("calibration", steps.calibration, total),
    ]
    for step_name, step, wanted in found:
        if step is None or step.result != "passed":
            continue
        seen = step.compared + step.missing
        if not wanted <= seen <= total:
            raise ValueError(
                f"{name}: {step_name}: {step.compared} samples compared and {step.missing} "
                f"missing, expected {wanted} to {total}"
            )
        if seen < total and step.seed is None:
            raise ValueError(f"{name}: {step_name}: not all samples: `seed` is missing")
    for key, step in steps.labels.items():
        coverage = card.layers[key].coverage
        off = abs(step.compared / total - coverage) if whole and total else 0.0
        if step.result == "passed" and off > _ROUNDING:
            raise ValueError(
                f"{name}: labels.{key}: {step.compared} of {total} samples have the label, the "
                f"card has the coverage {coverage}"
            )
