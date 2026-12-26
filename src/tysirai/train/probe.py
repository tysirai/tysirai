"""Linear probe: a logistic regression on the features of a frozen encoder, saved as a plain
graph model (the encoder, then `cls.LinearHead@1`).

    recipe: probe/1
    model: tysirai/Midnight-12k@v1     # the encoder: a model name, a file:// folder, a graph file
    features: encoder:features         # the node:port read as features, (B, D)
    data:
      train: [{dataset: tysirai/NCT-CRC-HE-Cls@v1, split: train}]
      val: []                          # empty: `holdout` of the training rows choose C
      media: image
      target: tissue
    classes: 9                         # the labels are the class numbers 0 to classes - 1
    labels: multiclass                 # or multilabel: each target is a list of classes 0/1
    C: [0.001, 0.01, 0.1, 1.0, 10.0]   # inverse regularization strengths tried
    select: balanced_accuracy          # or accuracy, f1_macro, quadratic_kappa, auroc;
                                       # auroc_mean for multilabel
    holdout: 0.1
    holdout_group: null                # or a regex on the sample id: one group per match
    max_iter: 1000
    seed: 0
    task: medical/classification/multiclass  # of the saved graph; default: the encoder's

1. The features of every split are computed once with the encoder frozen and cached
   (`tysirai.train.features`).
2. The features are standardized (mean and standard deviation of the training rows), then
   scikit-learn `LogisticRegression` (L-BFGS, multinomial) is fitted for each `C` on the
   training rows, without the validation rows (the `val` splits, or `holdout` of the training
   rows drawn with `seed`; with `holdout_group`, whole groups of rows are drawn, the group of a
   row being the first group of the regex in its sample id, for example the patient). The
   `C` with the best `select` on the validation rows is kept, the first on ties, and the head
   is fitted again with it on all training rows.
3. The standardization is folded into the linear layer (`W / s`, `b - W m / s`), so the saved
   graph is the encoder and one `cls.LinearHead@1` reading the raw features; its outputs are
   `cls:logits`, `cls:probs` and `cls:label`. Its task is `task` when the recipe gives one
   (the encoder alone is usually an embedding task, the probe a classification task).
4. `labels: multilabel`: each target is a list of `classes` values 0 or 1. One binary
   `LogisticRegression` per class is fitted on the same standardized features, `C` is chosen
   by `auroc_mean` (the mean of the per-class AUROCs of the validation rows), and the head is
   `cls.MultiLabelHead@1`, with the outputs `multilabel:logits` and `multilabel:probs`.

`OUT/model` is the model folder; `OUT/probe.json` records the recipe, the score of each `C`,
the `C` kept, the feature cache keys, the environment and the code (git commit and `dirty`).

Built on: scikit-learn, numpy, torch.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from inspect import signature
from pathlib import Path
from typing import Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tysirai.train.recipe import TrainSplit, val_on_test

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


class ProbeRecipe(_Strict):
    recipe: Literal["probe/1"]
    model: str
    features: str
    """`node:port` of the encoder output read as features."""
    data: ProbeData
    classes: int = Field(ge=2)
    labels: Literal["multiclass", "multilabel"] = "multiclass"
    C: list[float] = Field(default=[1.0], min_length=1)
    select: Literal[
        "balanced_accuracy", "accuracy", "f1_macro", "quadratic_kappa", "auroc", "auroc_mean"
    ] = "balanced_accuracy"
    """`quadratic_kappa` for ordered grades; `auroc`, with two classes the AUROC of class 1, as
    the multiclass protocols score it."""
    holdout: float = Field(default=0.1, gt=0, lt=1)
    holdout_group: str | None = None
    """Regex on the sample id; its first group names the group of the row (for example the
    patient), and the holdout takes whole groups."""
    max_iter: int = Field(default=1000, gt=0)
    seed: int = 0
    batch_size: int = Field(default=64, gt=0)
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
        if self.holdout_group is not None:
            try:
                groups = re.compile(self.holdout_group).groups
            except re.error as exc:
                raise ValueError(f"holdout_group: {exc}") from exc
            if groups < 1:
                raise ValueError("holdout_group: the regex needs a group, for example '(\\d+)_'")
        if (self.labels == "multilabel") != (self.select == "auroc_mean"):
            raise ValueError("select: auroc_mean for multilabel labels, and only for them")
        return self


def is_probe_recipe(path: str | Path) -> bool:
    """Whether the recipe file at `path` is a `probe/1` recipe."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    return isinstance(data, dict) and data.get("recipe") == "probe/1"


def load_probe_recipe(path: str | Path) -> ProbeRecipe:
    return ProbeRecipe.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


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
    from tysirai.eval.metrics.multiclass import multiclass_scores
    from tysirai.eval.metrics.multilabel import class_aurocs
    from tysirai.runs.provenance import code, environment
    from tysirai.train.features import split_features

    if (refused := val_on_test(recipe.data.val, recipe.data.val_on_test)) is not None:
        raise ValueError(refused)
    target = Path(out)
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"{target} is not empty")
    encoder = _encoder(recipe.model, trust_code)

    def read(
        splits: list[TrainSplit],
    ) -> tuple[np.ndarray, np.ndarray, list[str], set[tuple[str, str, str]], list[str]]:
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
            )
            for s in splits
        ]
        x = np.concatenate([p.features for p in parts])
        targets = np.concatenate([p.targets for p in parts])
        if recipe.labels == "multilabel":
            y = _multilabels(targets, recipe.classes)
        else:
            y = _labels(targets, recipe.classes)
        rows = [(p.source, s.split, i) for s, p in zip(splits, parts, strict=True) for i in p.ids]
        ids = set(rows)  # by resolved card, so `name` and `name@v1` are one dataset
        if len(ids) != len(rows):
            raise ValueError(f"{len(rows) - len(ids)} rows are read twice")
        return x, y, [p.key for p in parts], ids, [r[2] for r in rows]

    x, y, keys, train_ids, train_rows = read(recipe.data.train)
    if recipe.data.val:
        vx, vy, val_keys, val_ids, _ = read(recipe.data.val)
        if train_ids & val_ids:
            raise ValueError(f"{len(train_ids & val_ids)} validation rows are also training rows")
        fx, fy = x, y
    else:
        held, kept = _holdout(train_rows, recipe)
        fx, fy, vx, vy, val_keys = x[kept], y[kept], x[held], y[held], []
    scores = []
    fit = _fit_multilabel if recipe.labels == "multilabel" else _fit
    for c in recipe.C:
        weights, bias = fit(fx, fy, recipe, c)
        z = vx @ weights.T + bias
        if recipe.labels == "multilabel":
            scores.append(float(np.nanmean(class_aurocs(1 / (1 + np.exp(-z)), vy))))
        else:
            scores.append(multiclass_scores(_softmax(z), vy, [recipe.select])[recipe.select])
    chosen = recipe.C[int(np.nanargmax(scores))]
    weights, bias = fit(x, y, recipe, chosen)
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    record = {
        "recipe": recipe.model_dump(mode="json"),
        "select": {
            "metric": recipe.select,
            "rows": len(vx),
            "scores": dict(zip(map(str, recipe.C), scores, strict=True)),
        },
        "C": chosen,
        "train_rows": len(x),
        "features": {"train": keys, "val": val_keys},
        "tysirai": __version__,
        "environment": environment(str(device)),
        "code": code(),
    }
    try:  # the model and its record appear together, or not at all
        _save(encoder, recipe, weights, bias, staging / "model")
        (staging / "probe.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        if target.exists():
            target.rmdir()  # empty, checked above; fails if another fit wrote into it since
        os.rename(staging, target)  # fails if another fit created it since
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target / "model"


def _holdout(ids: list[str], recipe: ProbeRecipe) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the held-out rows and of the others: `holdout` of the rows drawn with `seed`,
    or with `holdout_group`, whole groups drawn until they hold `holdout` of the rows."""
    rng = np.random.default_rng(recipe.seed)
    cut = max(1, round(recipe.holdout * len(ids)))
    if recipe.holdout_group is None:
        order = rng.permutation(len(ids))
        return order[:cut], order[cut:]
    pattern, groups = re.compile(recipe.holdout_group), []
    for sid in ids:
        match = pattern.search(sid)
        if match is None:
            raise ValueError(f"holdout_group {recipe.holdout_group!r} does not match {sid!r}")
        groups.append(match.group(1))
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


def _multilabels(values: np.ndarray, classes: int) -> np.ndarray:
    y = np.asarray(values)
    if y.ndim != 2 or y.shape[1] != classes:
        raise ValueError(f"the targets are lists of {classes} values 0 or 1, got shape {y.shape}")
    if y.size and not np.isin(y, (0, 1)).all():
        raise ValueError("the targets are lists of values 0 or 1")
    return y.astype(np.int64)


def _standardized(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean, std = x.mean(axis=0), x.std(axis=0)
    return mean, np.where(std > 0, std, 1.0)  # a constant feature stays 0 after centering


def _classifier(recipe: ProbeRecipe, c: float) -> Any:
    from sklearn.linear_model import LogisticRegression

    # scikit-learn 1.10 replaces C by alpha = 1 / C (same fit); C is removed in 1.14
    strength = {"alpha": 1 / c} if "alpha" in signature(LogisticRegression).parameters else {"C": c}
    return LogisticRegression(**strength, max_iter=recipe.max_iter, random_state=recipe.seed)


def _fit_multilabel(
    x: np.ndarray, y: np.ndarray, recipe: ProbeRecipe, c: float
) -> tuple[np.ndarray, np.ndarray]:
    """One binary logistic regression per class: weights `(K, D)` and bias `(K,)` on the raw
    features, the standardization folded in. A class with one value in the training rows gets
    the constant logit of that value."""
    mean, std = _standardized(x)
    z = (x - mean) / std
    w, b = np.zeros((recipe.classes, x.shape[1])), np.zeros(recipe.classes)
    for k in range(recipe.classes):
        if len(np.unique(y[:, k])) < 2:
            b[k] = 1e4 if y[0, k] else -1e4
            continue
        clf = _classifier(recipe, c).fit(z, y[:, k])
        w[k], b[k] = clf.coef_[0], clf.intercept_[0]
    weights = w / std
    return weights, b - weights @ mean


def _fit(
    x: np.ndarray, y: np.ndarray, recipe: ProbeRecipe, c: float
) -> tuple[np.ndarray, np.ndarray]:
    """Weights `(K, D)` and bias `(K,)` on the raw features, the standardization folded in."""
    if len(np.unique(y)) < 2:
        raise ValueError("the training rows hold one class only")
    mean, std = _standardized(x)
    clf = _classifier(recipe, c)
    clf.fit((x - mean) / std, y)
    w, b = clf.coef_, clf.intercept_
    if len(clf.classes_) != recipe.classes or w.shape[0] == 1:
        w, b = _full(clf, recipe.classes)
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
    from tysirai.core.schema.nodes import NodeSpec

    doc = encoder.document.model_copy(deep=True)
    if HEAD in doc.nodes:
        raise ValueError(f"the encoder graph already has a node {HEAD!r}")
    multilabel = recipe.labels == "multilabel"
    doc.nodes[HEAD] = NodeSpec(
        type="cls.MultiLabelHead@1" if multilabel else "cls.LinearHead@1",
        args={"in_features": int(weights.shape[1]), "num_classes": recipe.classes},
        inputs={"features": recipe.features},
    )
    if multilabel:
        doc.outputs = {f"multilabel:{p}": f"{HEAD}:{p}" for p in ("logits", "probs")}
    else:
        doc.outputs = {f"cls:{p}": f"{HEAD}:{p}" for p in ("logits", "probs", "label")}
    if recipe.task is not None:
        doc.task = recipe.task
    model = GraphModel(doc)
    for name in model.executor.keys:
        if name in encoder.executor.keys:
            model.executor.node(name).load_state_dict(encoder.executor.node(name).state_dict())
    head = model.executor.node(HEAD)
    state = {"fc.weight": torch.from_numpy(weights), "fc.bias": torch.from_numpy(bias)}
    head.load_state_dict({k: v.to(torch.float32) for k, v in state.items()})
    return model.save_pretrained(folder)
