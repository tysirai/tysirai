"""Linear probe: a logistic regression, or a linear support vector regression (SVR) for numbers,
on the features of a frozen encoder, saved as a plain graph model (the encoder, then
`cls.LinearHead@1`).

    recipe: probe/1
    model: tysirai/Midnight-12k@v1     # the encoder: a model name, a file:// folder, a graph file
    features: encoder:features         # the node:port read as features, (B, D)
    data:
      train: [{dataset: tysirai/NCT-CRC-HE@v1, split: train}]
      val: []                          # empty: `holdout` of the training rows choose C
      media: image
      target: tissue
    classes: 9                         # the labels are the class numbers 0 to classes - 1
    labels: multiclass                 # or multilabel: each target is a list of classes 0/1
    C: [0.001, 0.01, 0.1, 1.0, 10.0]   # inverse regularization strengths tried
    select: balanced_accuracy          # or accuracy, f1_macro, quadratic_kappa, auroc;
                                       # auroc_mean for multilabel
    holdout: 0.1
    holdout_group: null                # or card: the patient or subject that the dataset card
                                       # names; or a regex on the sample id, one group per match
    folds: null                        # or 5: in place of `holdout`, every row is used to choose C
    max_iter: 1000
    seed: 0
    task: medical/classification/multiclass  # of the saved graph; default: the encoder's

1. The features of every split are computed once with the encoder frozen and cached
   (`tysirai.train.features`).
2. The features are standardized (mean and standard deviation of the training rows), then
   scikit-learn `LogisticRegression` (L-BFGS, multinomial) is fitted for each `C` on the
   training rows, without the validation rows (the `val` splits, or `holdout` of the training
   rows drawn with `seed`; with `holdout_group`, whole groups of rows are drawn, the group of a
   row being its cluster in the dataset card, or the first group of the regex in its sample id,
   for example the patient). The
   `C` with the best `select` on the validation rows is kept, the first on ties, and the head
   is fitted again with it on all training rows.
   With `folds`, the training rows are split into that many parts instead, with the classes
   spread evenly and the groups whole (scikit-learn `StratifiedKFold`, `StratifiedGroupKFold`);
   each part is held out once, the score of a `C` is the mean over the parts, and ties are
   decided by the log loss. A single holdout of a small dataset chooses mostly by chance.
3. The standardization is folded into the linear layer (`W / s`, `b - W m / s`), so the saved
   graph is the encoder and one `cls.LinearHead@1` reading the raw features; its outputs are
   `cls:logits`, `cls:probs` and `cls:label`. Its task is `task` when the recipe gives one
   (the encoder alone is usually an embedding task, the probe a classification task).
4. `labels: multilabel`: each target is a list of `classes` values 0 or 1. One binary
   `LogisticRegression` per class is fitted on the same standardized features, `C` is chosen
   by `auroc_mean` (the mean of the per-class AUROCs of the validation rows), and the head is
   `cls.MultiLabelHead@1`, with the outputs `multilabel:logits` and `multilabel:probs`.

5. `labels: number`: each target is a number (an age), and the head is a linear SVR (LIBLINEAR,
   squared epsilon-insensitive loss) saved as `reg.LinearSVR@1`:

       labels: number
       output: age:years      # the output of the saved graph
       semantic: age.real     # and its tag
       epsilon: 1.0           # errors below it cost nothing
       keep: 0.05             # share of the features kept, by their Fisher score; default: all
       interval: 5            # width of the classes of that score, in units of the target
       select: mae
       data: {prefix: age/utkface@v2, ...}  # run the prefix of this protocol (face crops) first

   The features kept are chosen and scaled to [0, 1] on the rows of the fit only; both steps are
   folded into the linear layer, so the model holds one weight per feature and no training row.
   A row where the prefix finds nothing is left out and counted.

`OUT/model` is the model folder; `OUT/probe.json` records the recipe, the score of each `C`
(with `folds`, also its spread and log loss), the `C` kept, the iterations of the fits and whether
they converged, the feature cache keys, the environment and the code (git commit and `dirty`).

Built on: scikit-learn, numpy, torch.
"""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import warnings
from inspect import signature
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tysirai.core.schema import load_yaml
from tysirai.files import replace
from tysirai.train.recipe import TrainSplit, sensitive_media, training_data, val_on_test

__all__ = ["HEAD", "ProbeData", "ProbeRecipe", "fit_probe", "is_probe_recipe", "load_probe_recipe"]

HEAD = "probe"
"""Graph node name of the fitted head."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProbeData(_Strict):
    train: list[TrainSplit] = Field(min_length=1)
    val: list[TrainSplit] = Field(default_factory=list)
    val_on_test: bool = False
    """Allow a `val` split that is the test part of a benchmark of the catalog; the recipe,
    recorded with the model, marks the run."""
    media: str = "image"
    target: str = "label"
    allow_sensitive: list[str] = Field(default_factory=list)
    """The sensitive labels, such as `gender`, that `media` may be made from; without it they are
    refused (`tysirai.catalog.derived.sensitive_inputs`)."""
    prefix: str | None = None
    """A protocol whose prefix graph runs on the images before the encoder."""


class ProbeRecipe(_Strict):
    recipe: Literal["probe/1"]
    model: str
    features: str
    """`node:port` of the encoder output read as features."""
    data: ProbeData
    classes: int | None = Field(default=None, ge=2)
    """Needed for classes, not allowed with `labels: number`."""
    labels: Literal["multiclass", "multilabel", "number"] = "multiclass"
    C: list[float] = Field(default=[1.0], min_length=1)
    select: Literal[
        "balanced_accuracy", "accuracy", "f1_macro", "quadratic_kappa", "auroc", "auroc_mean", "mae"
    ] = "balanced_accuracy"
    """`quadratic_kappa` for ordered grades; `auroc`, with two classes the AUROC of class 1, as
    the multiclass protocols score it."""
    holdout: float = Field(default=0.1, gt=0, lt=1)
    holdout_group: str | None = None
    """The holdout takes whole groups. `card`: the clusters of the dataset cards (patient,
    subject); a row of a dataset without them is a group of its own. Otherwise a regex on the
    sample id, whose first group names the group of the row."""
    folds: int | None = Field(default=None, ge=2)
    """Choose `C` with this many folds of the training rows, in place of `holdout`; a group of
    `holdout_group` is in one fold."""
    max_iter: int = Field(default=1000, gt=0)
    class_weight: (
        Literal["balanced", "sqrt_balanced"]
        | Annotated[list[Annotated[float, Field(gt=0, allow_inf_nan=False)]], Field(min_length=1)]
        | None
    ) = None
    """The weight of each class in the fit, as `loss.class_weight` of `recipe/1`: from the rows
    of the `train` splits, or one number per class (multi-label: that of its positives)."""
    seed: int = 0
    batch_size: int = Field(default=64, gt=0)
    output: str | None = None
    semantic: str | None = None
    epsilon: float = Field(default=1.0, ge=0)
    keep: float = Field(default=1.0, gt=0, le=1)
    interval: float = Field(default=5.0, gt=0)
    task: str | None = None
    """Task of the saved graph, for example `medical/classification/multiclass`; by default the
    task of the encoder graph."""

    @model_validator(mode="after")
    def _check(self) -> ProbeRecipe:
        if ":" not in self.features:
            raise ValueError(f"features: expected 'node:port', got {self.features!r}")
        if any(c <= 0 for c in self.C):
            raise ValueError("C: the values are positive")
        if any(s.ids for s in self.data.train + self.data.val):
            raise ValueError("data: ids lists are not read by probe recipes")
        if self.folds is not None and self.data.val:
            raise ValueError("folds: not together with data.val, which chooses C")
        if self.folds is not None and "holdout" in self.model_fields_set:
            raise ValueError("folds: takes the place of holdout, give one of them")
        if self.holdout_group is not None and self.holdout_group != "card":
            try:
                groups = re.compile(self.holdout_group).groups
            except re.error as exc:
                raise ValueError(f"holdout_group: {exc}") from exc
            if groups < 1:
                raise ValueError("holdout_group: the regex needs a group, for example '(\\d+)_'")
        if (self.labels == "multilabel") != (self.select == "auroc_mean"):
            raise ValueError("select: auroc_mean for multilabel labels, and only for them")
        number = self.labels == "number"
        if number != (self.select == "mae"):
            raise ValueError("select: mae for number labels, and only for them")
        if number != (self.classes is None):
            raise ValueError("classes: for multiclass and multilabel labels, and only for them")
        if number != (self.output is not None) or number != (self.semantic is not None):
            raise ValueError("output and semantic: for number labels, and only for them")
        if number and self.class_weight is not None:
            raise ValueError("class_weight: not for number labels")
        if isinstance(self.class_weight, list) and len(self.class_weight) != self.classes:
            raise ValueError(
                f"class_weight: {len(self.class_weight)} weights for {self.classes} classes"
            )
        if not number and self.model_fields_set & {"epsilon", "keep", "interval"}:
            raise ValueError("epsilon, keep and interval: only for number labels")
        return self


def is_probe_recipe(path: str | Path) -> bool:
    """Whether the recipe file at `path` is a `probe/1` recipe."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    return isinstance(data, dict) and data.get("recipe") == "probe/1"


def load_probe_recipe(path: str | Path) -> ProbeRecipe:
    """The recipe at `path`; a graph file is given relative to the recipe or to the current
    folder."""
    recipe = ProbeRecipe.model_validate(load_yaml(Path(path).read_text(encoding="utf-8"), path))
    beside = Path(path).parent / recipe.model
    if beside.is_file():
        recipe.model = str(beside)
    return recipe


def fit_probe(
    recipe: ProbeRecipe,
    out: str | Path,
    *,
    device: str = "cpu",
    trust_code: bool = False,
    catalogs: list[Path] | None = None,
) -> Path:
    """Fit the probe of `recipe`; return the folder of the saved model (`OUT/model`)."""
    from tysirai import __version__
    from tysirai.data.arrays import compare_meanings
    from tysirai.eval.evaluator import TRAINING_RECORD
    from tysirai.runs.provenance import code, environment
    from tysirai.train.features import split_features

    if (refused := val_on_test(recipe.data.val, recipe.data.val_on_test)) is not None:
        raise ValueError(refused)
    read_labels = sensitive_media(
        [*recipe.data.train, *recipe.data.val], recipe.data.media, recipe.data.allow_sensitive,
        catalogs,
    )  # fmt: skip
    target = Path(out)
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"{target} is not empty")
    encoder = _encoder(recipe.model, trust_code)
    unread = 0
    meanings: list[tuple[str, dict[str, Any]]] = []  # of the arrays of each split

    def read(
        splits: list[TrainSplit],
    ) -> tuple[np.ndarray, np.ndarray, list[str], list[tuple[str, str, str]], dict[str, Any]]:
        parts = [
            split_features(
                encoder,
                recipe.features,
                s.dataset,
                s.split,
                media=recipe.data.media,
                target=recipe.data.target,
                batch_size=recipe.batch_size,
                device=device,
                catalogs=catalogs,
                prefix=recipe.data.prefix,
            )
            for s in splits
        ]
        meanings.extend((p.source, p.meaning) for p in parts if p.meaning is not None)
        for source, meaning in meanings[1:]:
            if wrong := compare_meanings(meanings[0][1], meaning)[0]:
                raise ValueError(
                    f"{source}: {recipe.data.media!r} is not that of {meanings[0][0]}: "
                    f"{'; '.join(wrong)}"
                )
        x = np.concatenate([p.features for p in parts])
        targets = np.concatenate([p.targets for p in parts])
        if recipe.labels == "number":
            y = _numbers(targets)
        elif recipe.labels == "multilabel":
            y = _multilabels(targets, _classes(recipe))
        else:
            y = _labels(targets, _classes(recipe))
        rows = [(p.source, s.split, i) for s, p in zip(splits, parts, strict=True) for i in p.ids]
        twice = len(rows) - len(set(rows))  # by resolved card: `name` and `name@v1` are one
        if twice:
            raise ValueError(f"{twice} rows are read twice")
        if recipe.data.prefix is not None:  # NaN: the prefix found nothing
            nonlocal unread
            seen = ~np.isnan(x[:, 0])
            unread += int((~seen).sum())
            x, y, rows = x[seen], y[seen], [r for r, s in zip(rows, seen, strict=True) if s]
        return x, y, [p.key for p in parts], rows, {p.source: p.cluster for p in parts}

    x, y, keys, train_rows, clusters = read(recipe.data.train)
    drawn: dict[str, Any] = {}
    parts: list[tuple[Any, Any]]
    if recipe.data.val:
        vx, vy, val_keys, val_rows, _ = read(recipe.data.val)
        if both := set(train_rows) & set(val_rows):
            raise ValueError(f"{len(both)} validation rows are also training rows")
        parts = [(slice(None), slice(None))]  # a slice copies no feature
    else:
        row_ids = [r[2] for r in train_rows]
        groups: list[str] | None
        unit: str | dict[str, str]
        if recipe.holdout_group == "card":
            groups, unit = _card_groups(train_rows, clusters)
        else:
            groups, unit = _regex_groups(row_ids, recipe), "group"
            named = [f"{s} ({c.unit})" for s, c in clusters.items() if c is not None]
            if groups is None:
                unit = "row"
                if named:
                    warnings.warn(
                        f"{'the folds draw' if recipe.folds else 'the holdout draws'} single "
                        "rows, but the card names a cluster: "
                        f"{', '.join(named)}. The scores in probe.json are then too good; "
                        "`holdout_group: card` holds out whole clusters",
                        stacklevel=2,
                    )
        if recipe.folds is None:
            held, kept = _holdout(row_ids, recipe, groups)
            parts = [(kept, held)]
        else:
            parts = [*_folds(y, recipe, groups)]
            drawn["folds"] = recipe.folds
            if few := _fewer_than_folds(y, recipe, groups):
                drawn["fewer_than_folds"] = few
        rows_held = np.concatenate([held for _, held in parts])
        count = len(rows_held) if groups is None else len({groups[i] for i in rows_held})
        drawn |= {"unit": unit, "groups": count}
        vx, vy, val_keys = x, y, []
    balance = _balance(recipe, y)
    chosen, scored = _choose(recipe, x, y, vx, vy, parts)
    iterations: list[int] = []
    weights, bias = _fitter(recipe)(x, y, recipe, chosen, iterations)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    record = {
        # `folds` or `holdout`, the one that was used: the recipe is refused with both
        "recipe": {
            **recipe.model_dump(
                mode="json", exclude={"folds" if recipe.folds is None else "holdout"}
            ),
            "model": _named(recipe.model),
        },
        "select": {
            "metric": recipe.select,
            "rows": sum(len(vy[held]) for _, held in parts),
            **drawn,
            **scored,
        },
        "C": chosen,
        "iterations": iterations[0],
        "converged": iterations[0] < recipe.max_iter,
        **({"classes": balance} if balance else {}),
        "train_rows": len(x),
        **({"rows_without_prefix_output": unread} if recipe.data.prefix is not None else {}),
        "features": {"train": keys, "val": val_keys},
        "tysirai": __version__,
        "environment": environment(str(device)),
        "code": code(),
    }
    # the encoder is trained before, on data that this fit does not know
    splits = [[s.model_dump() for s in part] for part in (recipe.data.train, recipe.data.val)]
    arrays = {recipe.data.media: meanings[0][1]} if meanings else None
    trained = training_data(
        _named(recipe.model), "pretrained", splits[0], splits[1], arrays, read_labels
    )
    try:  # the model and its record appear together, or not at all
        _save(encoder, recipe, weights, bias, staging / "model")
        text = json.dumps(trained, indent=2) + "\n"
        (staging / "model" / TRAINING_RECORD).write_text(text, encoding="utf-8")
        (staging / "probe.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        if target.exists():
            target.rmdir()  # empty, checked above; fails if another fit wrote into it since
        replace(staging, target)  # fails if another fit created it since
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target / "model"


def _named(model: str) -> str:
    """The encoder as the record gives it: a graph file by its name, without a local folder."""
    return Path(model).name if Path(model).is_file() else model


def _card_groups(
    rows: list[tuple[str, str, str]], clusters: dict[str, Any]
) -> tuple[list[str], str | dict[str, str]]:
    """The group of each row (dataset, split, sample id) by the clusters of the dataset cards, and
    the unit: one name, or one per dataset. The dataset is part of the group, without its version:
    the patient 12 of two datasets is two groups, and of two versions of a dataset one."""
    if not any(clusters.values()):
        raise ValueError(f"holdout_group: card, but no card names a cluster: {sorted(clusters)}")
    groups = []
    for source, split, sid in rows:
        if (cluster := clusters[source]) is None:
            groups.append(f"row\n{source}\n{split}\n{sid}")
            continue
        try:
            groups.append(f"cluster\n{source.rpartition('@')[0]}\n{cluster.of(sid)}")
        except ValueError as exc:
            raise ValueError(f"holdout_group: card: {source}: {exc}") from None
    units = {source: "row" if c is None else c.unit for source, c in clusters.items()}
    return groups, units if len(set(units.values())) > 1 else next(iter(units.values()))


def _regex_groups(ids: list[str], recipe: ProbeRecipe) -> list[str] | None:
    """The group of each row by the regex `holdout_group`, None without one."""
    if recipe.holdout_group is None:
        return None
    pattern, groups = re.compile(recipe.holdout_group), []
    for sid in ids:
        match = pattern.search(sid)
        if match is None:
            raise ValueError(f"holdout_group {recipe.holdout_group!r} does not match {sid!r}")
        groups.append(match.group(1))
    return groups


def _holdout(
    ids: list[str], recipe: ProbeRecipe, groups: list[str] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the held-out rows and of the others: `holdout` of the rows drawn with `seed`,
    or with `groups` (by default those of a regex in `holdout_group`), whole groups drawn until
    they hold `holdout` of the rows."""
    if groups is None:
        groups = _regex_groups(ids, recipe)
    rng = np.random.default_rng(recipe.seed)
    cut = max(1, round(recipe.holdout * len(ids)))
    if groups is None:
        order = rng.permutation(len(ids))
        return order[:cut], order[cut:]
    names, index = np.unique(np.array(groups), return_inverse=True)
    if len(names) < 2:
        raise ValueError("holdout_group: the training rows form one group only")
    sizes, chosen, count = np.bincount(index), [], 0
    for g in rng.permutation(len(names)):
        if count >= cut:
            break
        chosen.append(g)
        count += int(sizes[g])
    held = np.isin(index, chosen)
    if held.all():
        raise ValueError("holdout_group: the holdout takes every row")
    return np.flatnonzero(held), np.flatnonzero(~held)


def _folds(
    y: np.ndarray, recipe: ProbeRecipe, groups: list[str] | None
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The training rows and the held-out rows of each fold, drawn with `seed`: every row is held
    out once, the classes are spread evenly (unless each has fewer rows than there are folds), and
    a group is in one fold."""
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    assert recipe.folds is not None
    if recipe.labels == "number":
        strata = np.zeros(len(y), dtype=np.int64)
    elif recipe.labels == "multilabel":  # a row counts for the rarest of its classes; 0: none
        rare = np.where(y == 1, y.sum(axis=0), len(y) + 1)
        strata = np.where(y.any(axis=1), rare.argmin(axis=1) + 1, 0)
    else:
        strata = y
    if len(y) < recipe.folds:
        raise ValueError(f"folds: {recipe.folds}, but there are {len(y)} rows")
    if max(np.bincount(strata).tolist()) < recipe.folds:  # scikit-learn refuses to spread these
        strata = np.zeros(len(y), dtype=np.int64)
    options: dict[str, Any] = {"shuffle": True, "random_state": recipe.seed}
    if groups is None:
        drawn = StratifiedKFold(recipe.folds, **options).split(strata, strata)
    else:
        names, index = np.unique(np.array(groups), return_inverse=True)
        if len(names) < recipe.folds:
            raise ValueError(
                f"folds: {recipe.folds}, but the training rows form {len(names)} groups only"
            )
        drawn = StratifiedGroupKFold(recipe.folds, **options).split(strata, strata, index)
    # with few groups of very different sizes a fold can stay empty: it has nothing to score
    return [(kept, held) for kept, held in drawn if len(held)]


def _fewer_than_folds(
    y: np.ndarray, recipe: ProbeRecipe, groups: list[str] | None
) -> dict[str, int]:
    """The classes that cannot be in every fold, with their rows (or their groups): the folds
    without them say nothing about them."""
    if recipe.labels == "number":
        return {}
    unit = np.array(groups) if groups is not None else np.arange(len(y))
    found = {}
    for k in range(_classes(recipe)):
        of = y[:, k] == 1 if recipe.labels == "multilabel" else y == k
        if (count := len(np.unique(unit[of]))) < (recipe.folds or 0):
            found[str(k)] = count
    return found


def _fitter(recipe: ProbeRecipe) -> Any:
    return {"multilabel": _fit_multilabel, "number": _fit_number}.get(recipe.labels, _fit)


def _choose(
    recipe: ProbeRecipe,
    x: np.ndarray,
    y: np.ndarray,
    vx: np.ndarray,
    vy: np.ndarray,
    parts: list[tuple[Any, Any]],
) -> tuple[float, dict[str, Any]]:
    """The `C` with the best `select`, and the record of the choice. For each of `parts`, every
    `C` is fitted on its first rows (of `x`, `y`) and scored on its second ones (of `vx`, `vy`);
    the score of a `C` is the mean over the parts."""
    if not any(_can_score(recipe, vy[held]) for _, held in parts):
        rows = sum(len(vy[held]) for _, held in parts)
        where = "val split" if recipe.data.val else "holdout" if recipe.folds is None else "folds"
        classes = ", ".join(map(str, range(_classes(recipe))))
        raise ValueError(
            f"select: {recipe.select}: no class can be scored on the {where} ({rows} "
            f"row{'s' if rows != 1 else ''}): the classes {classes} have one value only in it. "
            + ("`folds`, or a larger `holdout`, helps" if where == "holdout" else "Add rows to it")
        )
    fit, number = _fitter(recipe), recipe.labels == "number"
    scores = np.full((len(recipe.C), len(parts)), np.nan)
    losses = np.full_like(scores, np.nan)
    iterations: list[list[int]] = [[] for _ in recipe.C]
    for p, (kept, held) in enumerate(parts):
        fx, fy, hx, hy = x[kept], y[kept], vx[held], vy[held]
        if recipe.folds is not None and recipe.labels == "multiclass" and (fy == fy[0]).all():
            continue  # the fold holds every row of the other classes: nothing to fit
        for i, c in enumerate(recipe.C):
            weights, bias = fit(fx, fy, recipe, c, iterations[i])
            z = hx @ weights.T + bias
            scores[i, p], losses[i, p] = _score(z, hy, recipe), _log_loss(z, hy, recipe)
    means = [_mean(row) for row in scores]
    if np.isnan(means).all():
        raise ValueError(f"select: {recipe.select} is not defined on the rows that choose C")
    best = np.nanmin(means) if number else np.nanmax(means)
    ties = np.flatnonzero(np.isclose(means, best, rtol=1e-12, atol=1e-12))
    first = int(np.nanargmin(means) if number else np.nanargmax(means))
    if recipe.folds is not None and len(ties) > 1 and not number:
        first = int(ties[np.argmin([_mean(losses[i]) for i in ties])])
    chosen = recipe.C[first]
    # when every C has the same score, the scores say nothing about a longer list
    if len(ties) < len(means) and chosen in (min(recipe.C), max(recipe.C)):
        end = "smallest" if chosen == min(recipe.C) else "largest"
        warnings.warn(
            f"the best C, {chosen:g}, is the {end} of the list: a longer list may be better",
            stacklevel=3,
        )
    names = [str(c) for c in recipe.C]
    record: dict[str, Any] = {"scores": dict(zip(names, means, strict=True))}
    if recipe.folds is not None:
        record["spread"] = {n: _spread(row) for n, row in zip(names, scores, strict=True)}
        if not number:
            record["log_loss"] = {n: _mean(row) for n, row in zip(names, losses, strict=True)}
    record["iterations"] = dict(zip(names, iterations, strict=True))
    record["converged"] = all(n < recipe.max_iter for each in iterations for n in each)
    return chosen, record


def _can_score(recipe: ProbeRecipe, y: np.ndarray) -> bool:
    """Whether an AUROC of `y` exists: some class has rows with both values."""
    if recipe.select == "auroc_mean":
        return bool(((y == 1).any(axis=0) & (y == 0).any(axis=0)).any())
    return recipe.select != "auroc" or len(np.unique(y)) > 1


def _score(z: np.ndarray, y: np.ndarray, recipe: ProbeRecipe) -> float:
    """`select` of the outputs `z` of a head; NaN when it is not defined on these rows."""
    from tysirai.eval.metrics.multiclass import multiclass_scores
    from tysirai.eval.metrics.multilabel import class_aurocs

    if recipe.labels == "number":
        return float(np.abs(z[:, 0] - y).mean())
    if recipe.labels == "multilabel":
        return _mean(class_aurocs(1 / (1 + np.exp(-z)), y))
    return multiclass_scores(_softmax(z), y, [recipe.select])[recipe.select]


def _log_loss(z: np.ndarray, y: np.ndarray, recipe: ProbeRecipe) -> float:
    """The mean log loss of the outputs `z`, from the logits: a probability of 0 has one too."""
    if recipe.labels == "number":
        return float("nan")
    if recipe.labels == "multilabel":
        return float((np.logaddexp(0, z) - y * z).mean())
    top = z.max(axis=1, keepdims=True)
    total = top[:, 0] + np.log(np.exp(z - top).sum(axis=1))
    return float((total - z[np.arange(len(y)), y]).mean())


def _mean(values: np.ndarray) -> float:
    """The mean of the values that are defined, NaN without one."""
    found = values[~np.isnan(values)]
    return float(found.mean()) if found.size else float("nan")


def _spread(values: np.ndarray) -> float | None:
    """The standard deviation over the folds that are scored; it takes two."""
    found = values[~np.isnan(values)]
    return float(found.std(ddof=1)) if found.size > 1 else None


def _encoder(name: str, trust_code: bool) -> Any:
    from tysirai.core.model import GraphModel, UntrustedCodeError, untrusted_types
    from tysirai.core.schema.graph import load_document

    source = Path(name)
    if source.suffix in (".json", ".yaml", ".yml") and source.is_file():
        document = load_document(source)
        risky = [] if trust_code else untrusted_types(document)
        if risky:
            raise UntrustedCodeError(
                f"{source.name} names code that building it would run: {risky}"
            )
        return GraphModel(document).eval()
    from tysirai.api import load

    return load(name, trust_code=trust_code).eval()


def _labels(values: np.ndarray, classes: int) -> np.ndarray:
    y = np.asarray(values)
    if y.size and not np.array_equal(y, np.round(y.astype(np.float64))):
        raise ValueError("the targets are class numbers, not fractions")
    y = y.astype(np.int64)
    if y.size and (np.min(y) < 0 or np.max(y) >= classes):
        raise ValueError(f"the targets are class numbers 0 to {classes - 1}")
    return y


def _classes(recipe: ProbeRecipe) -> int:
    assert recipe.classes is not None  # checked by the recipe
    return recipe.classes


def _numbers(values: np.ndarray) -> np.ndarray:
    y = np.asarray(values, dtype=np.float64)
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("the targets are one finite number per row")
    return y


def _multilabels(values: np.ndarray, classes: int) -> np.ndarray:
    y = np.asarray(values)
    if y.ndim != 2 or y.shape[1] != classes:
        raise ValueError(f"the targets are lists of {classes} values 0 or 1, got shape {y.shape}")
    if y.size and not np.isin(y, (0, 1)).all():
        raise ValueError("the targets are lists of values 0 or 1")
    return y.astype(np.int64)


def _standardized(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # the numbers of v0.1.7, so that a published probe/1 fit is made again exactly (#784)
    mean, std = x.mean(axis=0), x.std(axis=0)
    # a scale of 1 for a constant feature, also when float32 gives it a std of 4e-6 (#815)
    same = (x == x[:1]).all(axis=0)
    return mean, np.where((std > 0) & ~same, std, 1.0)


def _balance(recipe: ProbeRecipe, y: np.ndarray) -> dict[str, Any]:
    """The rows of each class and its weight in the last fit, on all the training rows; empty
    without `class_weight`."""
    from tysirai.train.balance import class_weights, count_classes, empty_classes

    if recipe.class_weight is None:
        return {}
    kind = "bce" if recipe.labels == "multilabel" else "cross_entropy"
    counts = count_classes(kind, y.tolist(), _classes(recipe))
    if isinstance(recipe.class_weight, str) and (empty := empty_classes(counts)):
        raise ValueError(f"class_weight: {', '.join(empty)}, so it cannot be balanced")
    return {**counts, "weights": class_weights(recipe.class_weight, counts)}


def _weights(recipe: ProbeRecipe, y: np.ndarray, label: int | None = None) -> Any:
    """The weights of one fit, by class; for `label` of several labels, those of its negatives
    and positives. They come from the rows of the fit, so the rows that choose `C` have no part
    in them. A class without a row in the fit has none: a holdout can take them all."""
    from tysirai.train.balance import class_weights

    rule = recipe.class_weight
    if rule is None:
        return None
    present, rows = (v.tolist() for v in np.unique(y, return_counts=True))
    if label is not None:
        counts = {"negative": rows[:1], "positive": rows[1:]}
        return {
            0: 1.0,
            1: rule[label] if isinstance(rule, list) else class_weights(rule, counts)[0],
        }
    given = (
        [rule[k] for k in present]
        if isinstance(rule, list)
        else class_weights(rule, {"rows": rows})
    )
    return dict(zip(present, given, strict=True))


def _classifier(recipe: ProbeRecipe, c: float, weight: dict[int, float] | None = None) -> Any:
    from sklearn.linear_model import LogisticRegression

    # scikit-learn 1.10 replaces C by alpha = 1 / C (same fit); C is removed in 1.14
    strength = {"alpha": 1 / c} if "alpha" in signature(LogisticRegression).parameters else {"C": c}
    given: dict[str, Any] = {} if weight is None else {"class_weight": weight}
    return LogisticRegression(
        **strength, **given, max_iter=recipe.max_iter, random_state=recipe.seed
    )


def _fisher(x: np.ndarray, y: np.ndarray, interval: float) -> np.ndarray:
    """The Fisher score of each feature: the variance between the classes over the variance
    within them; a class is an interval of the target."""
    classes = np.floor(y / interval)
    mean, between, within = x.mean(axis=0), np.zeros(x.shape[1]), np.zeros(x.shape[1])
    for k in np.unique(classes):
        rows = x[classes == k]
        between += len(rows) * (rows.mean(axis=0) - mean) ** 2
        within += len(rows) * rows.var(axis=0)
    return between / np.where(within > 0, within, np.inf)


def _fit_number(
    x: np.ndarray, y: np.ndarray, recipe: ProbeRecipe, c: float, done: list[int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """A linear SVR: weights `(1, D)` and bias `(1,)` on the raw features, 0 for the features
    that `keep` drops, the scaling to [0, 1] folded in. `done` gets the iterations of the fit."""
    from sklearn.svm import LinearSVR

    kept = np.arange(x.shape[1])
    if recipe.keep < 1:
        order = np.argsort(-_fisher(x, y, recipe.interval), kind="stable")
        kept = np.sort(order[: max(1, round(recipe.keep * x.shape[1]))])
    z = x[:, kept].astype(np.float64)
    low = z.min(axis=0)
    span = np.where(z.max(axis=0) > low, z.max(axis=0) - low, 1.0)
    centre = y.mean()  # LIBLINEAR regularizes the bias: it is fitted on centered targets
    svr = LinearSVR(
        C=c, epsilon=recipe.epsilon, loss="squared_epsilon_insensitive", dual=False,
        max_iter=recipe.max_iter, random_state=recipe.seed,
    ).fit((z - low) / span, y - centre)  # fmt: skip
    if done is not None:
        done.append(int(svr.n_iter_))
    weights = np.zeros((1, x.shape[1]))
    weights[0, kept] = svr.coef_.ravel() / span
    bias = centre + np.ravel(svr.intercept_) - weights[:, kept] @ low
    return weights, bias


def _fit_multilabel(
    x: np.ndarray, y: np.ndarray, recipe: ProbeRecipe, c: float, done: list[int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """One binary logistic regression per class: weights `(K, D)` and bias `(K,)` on the raw
    features, the standardization folded in. A class with one value in the training rows gets
    the constant logit of that value. `done` gets the most iterations of a class."""
    mean, std = _standardized(x)
    z = (x - mean) / std
    classes = _classes(recipe)
    w, b = np.zeros((classes, x.shape[1])), np.zeros(classes)
    most = 0
    for k in range(classes):
        if len(np.unique(y[:, k])) < 2:
            b[k] = 1e4 if y[0, k] else -1e4
            continue
        clf = _classifier(recipe, c, _weights(recipe, y[:, k], k)).fit(z, y[:, k])
        w[k], b[k] = clf.coef_[0], clf.intercept_[0]
        most = max(most, int(np.max(clf.n_iter_)))
    if done is not None:
        done.append(most)
    weights = w / std
    return weights, b - weights @ mean


def _fit(
    x: np.ndarray, y: np.ndarray, recipe: ProbeRecipe, c: float, done: list[int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Weights `(K, D)` and bias `(K,)` on the raw features, the standardization folded in.
    `done` gets the iterations of the fit."""
    if len(np.unique(y)) < 2:
        raise ValueError("the training rows hold one class only")
    mean, std = _standardized(x)
    clf = _classifier(recipe, c, _weights(recipe, y))
    clf.fit((x - mean) / std, y)
    if done is not None:
        done.append(int(np.max(clf.n_iter_)))
    w, b = clf.coef_, clf.intercept_
    if len(clf.classes_) != recipe.classes or w.shape[0] == 1:
        w, b = _full(clf, _classes(recipe))
    weights = w / std
    return weights, b - weights @ mean


def _full(clf: Any, classes: int) -> tuple[np.ndarray, np.ndarray]:
    """One row per class 0 to `classes - 1`: scikit-learn gives one row for two classes, and
    none for a class absent from the training rows (its logit then stays far below)."""
    w = np.zeros((classes, clf.coef_.shape[1]))
    b = np.full(classes, -1e4)
    if clf.coef_.shape[0] == 1:  # two classes: p(class 1) = sigmoid(z), the softmax of [0, z]
        w[clf.classes_[1]], b[clf.classes_[1]] = clf.coef_[0], clf.intercept_[0]
        b[clf.classes_[0]] = 0.0
        return w, b
    for row, k in enumerate(clf.classes_):
        w[k], b[k] = clf.coef_[row], clf.intercept_[row]
    return w, b


def _softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def _save(
    encoder: Any, recipe: ProbeRecipe, weights: np.ndarray, bias: np.ndarray, folder: Path
) -> Path:
    import torch

    from tysirai.core.model import GraphModel
    from tysirai.core.node import copy_node
    from tysirai.core.schema.nodes import NodeSpec

    doc = encoder.document.model_copy(deep=True)
    if HEAD in doc.nodes:
        raise ValueError(f"the encoder graph already has a node {HEAD!r}")
    multilabel = recipe.labels == "multilabel"
    kind = "cls.LinearHead@1"
    args: dict[str, Any] = {"num_classes": recipe.classes}
    if multilabel:
        kind = "cls.MultiLabelHead@1"
    elif recipe.labels == "number":
        kind, args = "reg.LinearSVR@1", {"semantic": recipe.semantic}
    doc.nodes[HEAD] = NodeSpec(
        type=kind,
        args={"in_features": int(weights.shape[1]), **args},
        inputs={"features": recipe.features},
    )
    if recipe.output is not None:
        doc.outputs = {recipe.output: f"{HEAD}:value"}
    elif multilabel:
        doc.outputs = {f"multilabel:{p}": f"{HEAD}:{p}" for p in ("logits", "probs")}
    else:
        doc.outputs = {f"cls:{p}": f"{HEAD}:{p}" for p in ("logits", "probs", "label")}
    if recipe.task is not None:
        doc.task = recipe.task
    model = GraphModel(doc)
    model.keep_components(encoder)
    for name in model.executor.keys:
        if name in encoder.executor.keys:
            copy_node(encoder.executor.node(name), model.executor.node(name))
    head = model.executor.node(HEAD)
    state = {"fc.weight": torch.from_numpy(weights), "fc.bias": torch.from_numpy(bias)}
    head.load_state_dict({k: v.to(torch.float32) for k, v in state.items()})
    return model.save_pretrained(folder)
