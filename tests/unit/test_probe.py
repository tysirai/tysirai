"""Linear probe (#362): features cached once, a logistic regression fitted on them, and the
saved graph (encoder, then cls.LinearHead@1) giving the probabilities of scikit-learn."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch
from packaging.version import Version

from tysirai.catalog.cards import Cluster, ClusterList, DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.data.loaders import register_labels
from tysirai.hosts.integrity import sha256_file
from tysirai.train.features import split_features
from tysirai.train.probe import ProbeRecipe, fit_probe, is_probe_recipe

sklearn = pytest.importorskip("sklearn")
pytest.importorskip("datasets")


@register_node("probetest.Means@1")
class Means(Node):
    """Features: the mean of each colour channel, in [0, 1]."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", 3, semantic="features")}

    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0 / 255))  # a weight to copy

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"features": inputs["images"].float().mean(dim=(2, 3)) * self.scale}


def read_colours(root: Path, files: list[str]) -> dict[str, dict[str, Any]]:
    table = json.loads((root / "labels.json").read_text(encoding="utf-8"))
    return {rel: {"colour": table[rel]} for rel in files}


register_labels("probetest.labels", read_colours)


def dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    classes: int = 3,
    multilabel: bool = False,
    mixed: bool = False,
    cluster: dict[str, str] | None = None,
) -> Path:
    """60 patches per split; class k is brightest in channel k, with noise. `multilabel`: the
    label of a patch is the list of its channels made bright (one or two of them). `mixed`: every
    third patch is 8 x 12 instead of 8 x 8."""
    image = pytest.importorskip("PIL.Image")
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "data" / "Colours"
    rng = np.random.default_rng(0)
    labels, splits = {}, {}
    for split in ("train", "test"):
        (copy / split).mkdir(parents=True)
        splits[split] = []
        for i in range(60):
            k = i % classes
            colour = rng.integers(40, 120, 3)
            colour[k] += 100
            bright = [k]
            if multilabel and i % 2:
                bright.append((k + 1) % classes)
                colour[(k + 1) % classes] += 100
            rel = f"{split}/{i:03d}.png"
            size = (8, 12) if mixed and i % 3 == 0 else (8, 8)
            image.new("RGB", size, color=tuple(int(c) for c in colour)).save(copy / rel)
            label: Any = [int(c in bright) for c in range(classes)] if multilabel else k
            labels[rel], splits[split] = label, [*splits[split], rel]
    (copy / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    card = DatasetCard.parse(
        {
            "name": "lab/Colours",
            "version": "v1",
            "title": "Colours",
            "tasks": ["toy/colours"],
            "license": {
                "name": "unknown",
                "redistribution": "unstated",
                "commercial": "unstated",
                "checked": "2026-12-17",
            },
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {
                "id": "{path}",
                "media": {"image": "image"},
                **({"cluster": cluster} if cluster else {}),
            },
            "layers": {
                "colour": {
                    "type": "multilabel.labels" if multilabel else "cls.label",
                    "scheme": f"{classes} colours",
                }
            },
            "splits": {s: {"size": len(r)} for s, r in splits.items()},
            "variants": {
                "folder": {
                    "format": "image-folder",
                    "labels": "probetest.labels",
                    "columns": {"image": "path", "colour": "colour"},
                    "splits": splits,
                    "files": {r: sha256_file(copy / r) for rels in splits.values() for r in rels},
                }
            },
        }
    )
    catalog = tmp_path / "catalog"
    card.save(catalog / "Colours")
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    core = tmp_path / "core"
    core.mkdir()
    (core / "catalog.yaml").write_text("schema: catalog/1\n", encoding="utf-8")
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + core.as_posix())
    encoder = tmp_path / "encoder.json"
    encoder.write_text(
        json.dumps(
            {
                "schema": "graph/1",
                "inputs": {"images": "image"},
                "nodes": {"enc": {"type": "probetest.Means@1", "inputs": {"images": "images"}}},
                "outputs": {"features": "enc:features"},
            }
        ),
        encoding="utf-8",
    )
    return catalog


def recipe(tmp_path: Path, classes: int = 3, **extra: Any) -> ProbeRecipe:
    return ProbeRecipe.model_validate(
        {
            "recipe": "probe/1",
            "model": str(tmp_path / "encoder.json"),
            "features": "enc:features",
            "data": {
                "train": [{"dataset": "lab/Colours@v1", "split": "train"}],
                "target": "colour",
            },
            "classes": classes,
            "C": [0.01, 1.0, 100.0],
            "holdout": 0.25,
            **extra,
        }
    )


def test_the_probe_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sklearn.linear_model import LogisticRegression

    catalog = dataset(tmp_path, monkeypatch)
    spec = recipe(tmp_path)
    folder = fit_probe(spec, tmp_path / "out", catalogs=[catalog])
    record = json.loads((tmp_path / "out" / "probe.json").read_text(encoding="utf-8"))
    assert record["C"] in spec.C and record["train_rows"] == 60 and record["select"]["rows"] == 15
    model = GraphModel.from_pretrained(folder)
    assert set(model.document.outputs) == {"cls:logits", "cls:probs", "cls:label"}
    trained = json.loads((folder / "training.json").read_text(encoding="utf-8"))  # #767
    assert trained["data"] == [{"dataset": "lab/Colours@v1", "split": "train", "ids": None}]
    assert trained["selected_on"] == [] and trained["init"] == "pretrained"
    assert trained["model"] == "encoder.json"  # no local folder

    # the saved graph gives the probabilities of scikit-learn on standardized features
    from tysirai.train.probe import _encoder

    encoder = _encoder(spec.model, trust_code=False)
    found = split_features(encoder, "enc:features", "lab/Colours@v1", "test", target="colour",
                           catalogs=[catalog])  # fmt: skip
    train = split_features(encoder, "enc:features", "lab/Colours@v1", "train", target="colour",
                           catalogs=[catalog])  # fmt: skip
    assert train.cached and not found.cached  # the fit read the train split only
    mean, std = train.features.mean(axis=0), train.features.std(axis=0)
    clf = LogisticRegression(C=record["C"], max_iter=1000, random_state=0)
    clf.fit((train.features - mean) / std, train.targets)
    want = clf.predict_proba((found.features - mean) / std)
    from PIL import Image

    copy = tmp_path / "data" / "Colours"
    images = torch.stack(
        [
            torch.from_numpy(np.array(Image.open(copy / sid).convert("RGB"))).permute(2, 0, 1)
            for sid in found.ids
        ]
    )
    with torch.inference_mode():
        probs = model(images=images)["cls:probs"].numpy()
    assert np.abs(probs - want).max() < 1e-4
    assert (probs.argmax(axis=1) == found.targets).mean() > 0.9


def test_the_cache_and_two_classes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = dataset(tmp_path, monkeypatch, classes=2)
    spec = recipe(tmp_path, classes=2)
    first = fit_probe(spec, tmp_path / "a", catalogs=[catalog])
    cached = list((tmp_path / "cache" / "features").glob("*.npz"))
    assert len(cached) == 1  # one split read, once
    named = fit_probe(
        recipe(tmp_path, classes=2, task="toy/colours"), tmp_path / "b", catalogs=[catalog]
    )
    assert list((tmp_path / "cache" / "features").glob("*.npz")) == cached  # task: same features
    model = GraphModel.from_pretrained(first)
    assert GraphModel.from_pretrained(named).document.task == "toy/colours"
    assert model.document.task != "toy/colours"  # without task, the task of the encoder
    weight = model.executor.node("probe").fc.weight
    assert tuple(weight.shape) == (2, 3)  # one row per class, as cls.LinearHead@1 takes them
    with pytest.raises(FileExistsError):
        fit_probe(spec, tmp_path / "a", catalogs=[catalog])


def test_a_batch_of_images_of_two_sizes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """RFMiD has photographs of three sizes (#400): a batch runs once per size, in read order."""
    from tysirai.train.probe import _encoder

    catalog = dataset(tmp_path, monkeypatch, mixed=True)
    found = split_features(
        _encoder(str(tmp_path / "encoder.json"), trust_code=False), "enc:features",
        "lab/Colours@v1", "train", target="colour", batch_size=16, catalogs=[catalog],
    )  # fmt: skip
    image = pytest.importorskip("PIL.Image")
    copy = tmp_path / "data" / "Colours"
    want = [np.asarray(image.open(copy / i)).reshape(-1, 3).mean(0) / 255 for i in found.ids]
    assert np.allclose(found.features, np.array(want), atol=1e-6)


@pytest.mark.parametrize(("classes", "select"), [(2, "auroc"), (3, "quadratic_kappa")])
def test_the_protocol_primaries_select_c(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, classes: int, select: str
) -> None:
    """The retina protocols rank by AUROC (two classes) and quadratic kappa (grades) (#400)."""
    catalog = dataset(tmp_path, monkeypatch, classes=classes)
    spec = recipe(tmp_path, classes=classes, select=select)
    fit_probe(spec, tmp_path / "out", catalogs=[catalog])
    record = json.loads((tmp_path / "out" / "probe.json").read_text(encoding="utf-8"))
    scores = list(record["select"]["scores"].values())
    assert record["select"]["metric"] == select
    assert record["C"] == spec.C[int(np.nanargmax(scores))]
    assert max(scores) > 0.8  # the colours are separable: the metric is scored, not NaN


def test_a_multilabel_probe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from sklearn.linear_model import LogisticRegression

    catalog = dataset(tmp_path, monkeypatch, multilabel=True)
    spec = recipe(tmp_path, labels="multilabel", select="auroc_mean")
    folder = fit_probe(spec, tmp_path / "out", catalogs=[catalog])
    record = json.loads((tmp_path / "out" / "probe.json").read_text(encoding="utf-8"))
    assert record["select"]["metric"] == "auroc_mean" and record["C"] in spec.C
    model = GraphModel.from_pretrained(folder)
    assert set(model.document.outputs) == {"multilabel:logits", "multilabel:probs"}
    assert model.document.nodes["probe"].type == "cls.MultiLabelHead@1"

    # each class is the binary logistic regression of scikit-learn on standardized features
    from tysirai.train.probe import _encoder

    encoder = _encoder(spec.model, trust_code=False)
    train = split_features(encoder, "enc:features", "lab/Colours@v1", "train", target="colour",
                           catalogs=[catalog])  # fmt: skip
    found = split_features(encoder, "enc:features", "lab/Colours@v1", "test", target="colour",
                           catalogs=[catalog])  # fmt: skip
    mean, std = train.features.mean(axis=0), train.features.std(axis=0)
    want = np.stack(
        [
            LogisticRegression(C=record["C"], max_iter=1000, random_state=0)
            .fit((train.features - mean) / std, train.targets[:, k])
            .predict_proba((found.features - mean) / std)[:, 1]
            for k in range(3)
        ],
        axis=1,
    )
    from PIL import Image

    copy = tmp_path / "data" / "Colours"
    images = torch.stack(
        [
            torch.from_numpy(np.array(Image.open(copy / sid).convert("RGB"))).permute(2, 0, 1)
            for sid in found.ids
        ]
    )
    with torch.inference_mode():
        probs = model(images=images)["multilabel:probs"].numpy()
    assert np.abs(probs - want).max() < 1e-4
    assert ((probs > 0.5) == found.targets.astype(bool)).mean() > 0.9


def test_the_holdout_takes_whole_groups(tmp_path: Path) -> None:
    from tysirai.train.probe import _holdout

    ids = [f"images/{p:08d}_{k:03d}.png" for p in range(40) for k in range(p % 4 + 1)]
    spec = recipe(tmp_path, holdout_group=r"(\d{8})_")
    held, kept = _holdout(ids, spec)
    assert len(held) + len(kept) == len(ids) and not set(held) & set(kept)
    patient = [sid[7:15] for sid in ids]
    assert not {patient[i] for i in held} & {patient[i] for i in kept}  # no patient on both
    assert len(held) >= round(0.25 * len(ids))
    assert _holdout(ids, spec)[0].tolist() == held.tolist()  # the seed fixes the draw
    with pytest.raises(ValueError, match="does not match"):
        _holdout(["other.png"], spec)
    with pytest.raises(ValueError, match="one group"):
        _holdout([f"images/00000001_{k:03d}.png" for k in range(8)], spec)


def test_card_groups_of_several_datasets(tmp_path: Path) -> None:
    """#922: a pattern, a `clusters.tsv` and a dataset without clusters in one recipe."""
    from tysirai.train.probe import _card_groups, _holdout

    names = {
        "lab/A@v1": [f"p{p}_{k}.png" for p in range(20) for k in range(5)],
        "lab/A@v2": [f"new/p{p}_9.png" for p in range(20)],
        "lab/B@v1": [f"{i}.png" for i in range(100)],
        "lab/C@v1": [f"face_{i}.png" for i in range(100)],
    }
    rows = [(source, "train", sid) for source, ids in names.items() for sid in ids]
    pattern = Cluster(unit="patient", pattern=r"p(\d+)_")
    listed = ClusterList("patient", {f"{i}.png": str(i // 5) for i in range(100)})
    clusters = dict(zip(names, [pattern, pattern, listed, None], strict=True))
    groups, unit = _card_groups(rows, clusters)
    assert unit == dict(zip(names, ["patient", "patient", "patient", "row"], strict=True))
    # patient 3 of A is one group in both versions, and not the patient 3 of B
    assert len(set(groups)) == 20 + 20 + 100
    held, kept = _holdout([r[2] for r in rows], recipe(tmp_path, holdout_group="card"), groups)
    assert not {groups[i] for i in held} & {groups[i] for i in kept}
    assert 80 <= len(held) < 86 and len(held) + len(kept) == len(rows)  # a quarter of 320

    assert _card_groups(rows[:100], {"lab/A@v1": pattern})[1] == "patient"
    with pytest.raises(ValueError, match="no card names a cluster"):
        _card_groups(rows[-100:], {"lab/C@v1": None})
    with pytest.raises(ValueError, match=r"lab/A@v1: no patient in the sample id 'x\.png'"):
        _card_groups([("lab/A@v1", "train", "x.png")], {"lab/A@v1": pattern})


def test_the_holdout_by_the_card(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#922: ten images per patient, so the 15 rows asked for become two whole patients."""
    cluster = {"unit": "patient", "pattern": r"(\d\d)\d\.png"}
    catalog = dataset(tmp_path, monkeypatch, cluster=cluster)
    records = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no warning: the holdout uses the card, or a regex
        for name, group in {"card": "card", "regex": cluster["pattern"]}.items():
            spec = recipe(tmp_path, holdout_group=group)
            fit_probe(spec, tmp_path / name, catalogs=[catalog])
            records[name] = json.loads((tmp_path / name / "probe.json").read_text("utf-8"))
    chosen = {n: (r["select"]["unit"], r["select"]["groups"]) for n, r in records.items()}
    assert chosen == {"card": ("patient", 2), "regex": ("group", 2)}
    assert records["card"]["select"]["rows"] == 20
    assert records["card"]["select"]["scores"] == records["regex"]["select"]["scores"]
    with pytest.warns(UserWarning, match=r"lab/Colours@v1 \(patient\)"):
        fit_probe(recipe(tmp_path), tmp_path / "rows", catalogs=[catalog])
    record = json.loads((tmp_path / "rows" / "probe.json").read_text("utf-8"))
    assert (record["select"]["unit"], record["select"]["groups"]) == ("row", 15)


def test_one_cluster_cannot_be_held_out(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = dataset(tmp_path, monkeypatch, cluster={"unit": "patient", "pattern": "^train"})
    with pytest.raises(ValueError, match="one group"):
        fit_probe(recipe(tmp_path, holdout_group="card"), tmp_path / "out", catalogs=[catalog])


def test_recipes_are_checked(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="node:port"):
        recipe(tmp_path, features="enc")
    with pytest.raises(ValueError, match="positive"):
        recipe(tmp_path, C=[0.0])
    with pytest.raises(ValueError, match="auroc_mean"):
        recipe(tmp_path, labels="multilabel")  # select stays balanced_accuracy
    with pytest.raises(ValueError, match="auroc_mean"):
        recipe(tmp_path, select="auroc_mean")  # multiclass labels
    with pytest.raises(ValueError, match="needs a group"):
        recipe(tmp_path, holdout_group=r"\d+")
    with pytest.raises(ValueError, match="holdout_group"):
        recipe(tmp_path, holdout_group="(")
    path = tmp_path / "r.yaml"
    path.write_text("recipe: probe/1\n", encoding="utf-8")
    assert is_probe_recipe(path)
    path.write_text("recipe: recipe/1\n", encoding="utf-8")
    assert not is_probe_recipe(path)


def test_cached_features_take_the_labels_as_read_now(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.train.probe import _encoder

    catalog = dataset(tmp_path, monkeypatch)
    encoder = _encoder(str(tmp_path / "encoder.json"), trust_code=False)
    args = ("enc:features", "lab/Colours@v1", "test")
    first = split_features(encoder, *args, target="colour", catalogs=[catalog])
    table = tmp_path / "data" / "Colours" / "labels.json"
    labels = json.loads(table.read_text(encoding="utf-8"))
    table.write_text(json.dumps({k: 0 for k in labels}), encoding="utf-8")  # outside the files
    again = split_features(encoder, *args, target="colour", catalogs=[catalog])
    assert again.cached and np.array_equal(again.features, first.features)
    assert first.targets.any() and not again.targets.any()


def test_a_node_without_loaded_weights_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.train.probe import _encoder

    catalog = dataset(tmp_path, monkeypatch)
    path = tmp_path / "encoder.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    graph["nodes"]["latent"] = {"type": "probetest.Means@1", "inputs": {"images": "images"}}
    path.write_text(json.dumps(graph), encoding="utf-8")
    encoder = _encoder(str(path), trust_code=False)
    with pytest.raises(ValueError, match="does not run"):
        split_features(encoder, "latent:features", "lab/Colours@v1", "test", target="colour",
                       catalogs=[catalog])  # fmt: skip


def test_overlap_unreadable_cache_and_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = dataset(tmp_path, monkeypatch)
    split = [{"dataset": "lab/Colours@v1", "split": "train"}]
    data = {"train": split, "val": split, "target": "colour"}
    with pytest.raises(ValueError, match="also training rows"):
        fit_probe(recipe(tmp_path, data=data), tmp_path / "out", catalogs=[catalog])
    unversioned = {
        **data,
        "val": [{"dataset": "lab/Colours", "split": "train"}],
    }  # one card, two names
    with pytest.raises(ValueError, match="also training rows"), pytest.warns(match="no version"):
        fit_probe(recipe(tmp_path, data=unversioned), tmp_path / "out", catalogs=[catalog])
    twice = {"train": split + split, "target": "colour"}
    with pytest.raises(ValueError, match="read twice"):  # the holdout could split a sample
        fit_probe(recipe(tmp_path, data=twice), tmp_path / "out", catalogs=[catalog])
    assert not (tmp_path / "out").exists()
    (entry,) = (tmp_path / "cache" / "features").glob("*.npz")
    entry.write_bytes(b"")  # an empty file: np.load raises EOFError
    folder = fit_probe(recipe(tmp_path), tmp_path / "out", catalogs=[catalog])
    assert folder == tmp_path / "out" / "model" and (tmp_path / "out" / "probe.json").is_file()
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".out.")) == []


@pytest.mark.parametrize("new_api", [True, False])
def test_the_strength_is_given_as_alpha_when_scikit_learn_has_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, new_api: bool
) -> None:
    import sklearn.linear_model

    from tysirai.train import probe

    seen: dict[str, float] = {}

    class Stop(Exception):
        pass

    def new(alpha: float = 1.0, max_iter: int = 100, random_state: int | None = None) -> None:
        seen["alpha"] = alpha
        raise Stop

    def old(C: float = 1.0, max_iter: int = 100, random_state: int | None = None) -> None:
        seen["C"] = C
        raise Stop

    monkeypatch.setattr(sklearn.linear_model, "LogisticRegression", new if new_api else old)
    x, y = np.zeros((4, 2)), np.array([0, 1, 0, 1])
    with pytest.raises(Stop):
        probe._fit(x, y, recipe(tmp_path), 0.01)
    assert seen == ({"alpha": 100.0} if new_api else {"C": 0.01})


@pytest.mark.parametrize("multilabel", [False, True])
def test_the_classes_of_a_probe_are_weighted(tmp_path: Path, multilabel: bool) -> None:
    from sklearn.linear_model import LogisticRegression

    from tysirai.train.probe import _balance, _fit, _fit_multilabel

    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(60, 2)), np.repeat([0, 1, 2], [40, 15, 5])
    x[:, 0] += y
    z = (x - x.mean(0)) / x.std(0)
    if multilabel:
        spec = recipe(tmp_path, labels="multilabel", select="auroc_mean", class_weight="balanced")
        many = np.eye(3, dtype=int)[y]
        found = _balance(spec, many)
        assert found["positive"] == [40, 15, 5] and found["weights"] == [0.5, 3.0, 11.0]
        w, b = _fit_multilabel(x, many, spec, 1.0)
        want = LogisticRegression(class_weight={0: 1, 1: 11}, max_iter=1000).fit(z, many[:, 2])
        assert np.allclose(x @ w[2] + b[2], want.decision_function(z), atol=1e-3)
        # a fit on some of the rows, as in a fold, takes the weights of these rows
        x, many = x[20:], many[20:]
        z = (x - x.mean(0)) / x.std(0)
        w, b = _fit_multilabel(x, many, spec, 1.0)
        want = LogisticRegression(class_weight={0: 1, 1: 7}, max_iter=1000).fit(z, many[:, 2])
        assert np.allclose(x @ w[2] + b[2], want.decision_function(z), atol=1e-3)
    else:
        spec = recipe(tmp_path, class_weight="balanced")
        found = _balance(spec, y)
        assert found["rows"] == [40, 15, 5]
        w, b = _fit(x, y, spec, 1.0)
        want = LogisticRegression(class_weight="balanced", max_iter=1000).fit(z, y)
        assert np.allclose(x @ w.T + b, want.decision_function(z), atol=1e-3)
        # a fit on some of the rows, as in a fold, takes the weights of these rows
        z = (x[20:] - x[20:].mean(0)) / x[20:].std(0)
        w, b = _fit(x[20:], y[20:], spec, 1.0)
        want = LogisticRegression(class_weight="balanced", max_iter=1000).fit(z, y[20:])
        assert np.allclose(x[20:] @ w.T + b, want.decision_function(z), atol=1e-3)
        _fit(x[:55], y[:55], spec, 1.0)  # the holdout has all of class 2
        with pytest.raises(ValueError, match="class 2 has no training row"):
            _balance(spec, y[:55])
    assert _balance(recipe(tmp_path), y) == {}


def test_the_weights_of_a_probe_are_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = dataset(tmp_path, monkeypatch)
    heads = []
    for name, more in {"out": {"class_weight": [1, 2, 1]}, "plain": {}}.items():
        spec = folded(tmp_path, C=[1.0], **more)
        folder = fit_probe(spec, tmp_path / name, catalogs=[catalog])
        heads.append(GraphModel.from_pretrained(folder).state_dict())
    assert any(not torch.equal(heads[0][k], heads[1][k]) for k in heads[0])
    record = json.loads((tmp_path / "out" / "probe.json").read_text(encoding="utf-8"))
    assert record["classes"] == {"rows": [20, 20, 20], "weights": [1.0, 2.0, 1.0]}
    with pytest.raises(ValueError, match="2 weights for 3 classes"):
        recipe(tmp_path, class_weight=[1, 2])
    age = {"labels": "number", "classes": None, "select": "mae", "output": "a:b", "semantic": "a.b"}
    with pytest.raises(ValueError, match="not for number labels"):
        recipe(tmp_path, **{**age, "class_weight": "balanced"})


def test_a_constant_feature_gets_no_weight() -> None:
    from tysirai.train.probe import _fit, _fit_multilabel

    recipe = ProbeRecipe(
        recipe="probe/1", model="m", features="a:b", classes=2,
        data={"train": [{"dataset": "d", "split": "s"}]},
    )  # fmt: skip
    for seed in (2, 3, 5):  # seeds that gave it a weight near 200,000 (#815)
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(5000, 9)).astype(np.float32)
        y = (x[:, 0] + rng.normal(size=5000) > 1).astype(int)
        x[:, 8] = 0.1  # float32: its computed std is about 4e-6, not 0
        weights, _ = _fit(x, y, recipe, 1.0)
        assert abs(weights[1, 8]) < 1e-3
        weights, _ = _fit_multilabel(x, np.stack([y, 1 - y], axis=1), recipe, 1.0)
        assert np.abs(weights[:, 8]).max() < 1e-3


def test_the_scaling_of_the_features_is_that_of_v0_1_7() -> None:
    from tysirai.train.probe import _standardized

    x = np.random.default_rng(0).normal(size=(300, 7)).astype(np.float32) * 3 + 1
    x[:, 6] = 0.1  # constant: scale 1 (#815)
    mean, std = _standardized(x)
    assert np.array_equal(mean, x.mean(axis=0))  # the same bits as v0.1.7 (#784)
    assert np.array_equal(std[:6], x.std(axis=0)[:6]) and std[6] == 1.0


def folded(tmp_path: Path, classes: int = 3, **extra: Any) -> ProbeRecipe:
    """The recipe of these tests with folds in place of the holdout."""
    spec = recipe(tmp_path, classes, **extra).model_dump(exclude_unset=True)
    del spec["holdout"]
    return ProbeRecipe.model_validate({**spec, "folds": 5})


def fitted(spec: ProbeRecipe, out: Path, catalog: Path) -> dict[str, Any]:
    fit_probe(spec, out, catalogs=[catalog])
    record: dict[str, Any] = json.loads((out / "probe.json").read_text(encoding="utf-8"))
    return record


def test_folds_use_every_row_once_to_choose_c(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#949: the score of a C is the mean over the folds, and the head is fitted on all rows."""
    from sklearn.model_selection import StratifiedKFold

    from tysirai.eval.metrics.multiclass import multiclass_scores
    from tysirai.train.probe import _encoder, _fit, _softmax

    catalog = dataset(tmp_path, monkeypatch)
    spec = folded(tmp_path)
    record = fitted(spec, tmp_path / "a", catalog)
    assert len(list((tmp_path / "cache" / "features").glob("*.npz"))) == 1
    chosen = record["select"]
    assert (chosen["folds"], chosen["rows"], chosen["unit"], chosen["groups"]) == (5, 60, "row", 60)
    train = split_features(_encoder(spec.model, False), spec.features, "lab/Colours@v1", "train",
                           target="colour", catalogs=[catalog])  # fmt: skip
    x, y = train.features, train.targets.astype(int)
    for c in spec.C:
        found = []
        for kept, held in StratifiedKFold(5, shuffle=True, random_state=0).split(x, y):
            weights, bias = _fit(x[kept], y[kept], spec, c)
            z = _softmax(x[held] @ weights.T + bias)
            found.append(multiclass_scores(z, y[held], [spec.select])[spec.select])
        assert chosen["scores"][str(c)] == pytest.approx(np.mean(found))
        assert chosen["spread"][str(c)] == pytest.approx(np.std(found, ddof=1))
    weights, _ = _fit(x, y, spec, record["C"])
    saved = GraphModel.from_pretrained(tmp_path / "a" / "model").executor.node("probe").fc
    assert np.array_equal(saved.weight.detach().numpy(), weights.astype(np.float32))

    assert fitted(spec, tmp_path / "b", catalog)["select"] == chosen  # the seed fixes the folds
    again = GraphModel.from_pretrained(tmp_path / "b" / "model").executor.node("probe").fc
    assert torch.equal(saved.weight, again.weight) and torch.equal(saved.bias, again.bias)


def test_the_record_of_a_fit_is_a_valid_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = dataset(tmp_path, monkeypatch)
    today = fitted(recipe(tmp_path), tmp_path / "a", catalog)["recipe"]
    assert "folds" not in today and today["holdout"] == 0.25  # older versions read it too
    folds = fitted(folded(tmp_path), tmp_path / "b", catalog)["recipe"]
    assert "holdout" not in folds and ProbeRecipe.model_validate(written(folds)).folds == 5


def written(found: dict[str, Any]) -> dict[str, Any]:
    """Without the fields of number labels, which are refused for classes."""
    return {k: v for k, v in found.items() if k not in ("epsilon", "keep", "interval")}


def test_no_group_is_in_two_folds(tmp_path: Path) -> None:
    from tysirai.train.probe import _folds

    rng = np.random.default_rng(0)
    patients = np.repeat(np.arange(40), rng.integers(1, 9, 40))
    y = rng.integers(0, 3, 40)[patients]
    groups = [f"p{p}" for p in patients]
    folds = _folds(y, folded(tmp_path), groups)
    assert len(folds) == 5
    assert sorted(np.concatenate([held for _, held in folds])) == list(range(len(y)))
    for kept, held in folds:
        assert not set(patients[held]) & set(patients[kept])
        assert len(held) + len(kept) == len(y)
        # before 1.8 scikit-learn does not spread the classes when it shuffles the groups
        if Version(sklearn.__version__) >= Version("1.8"):
            assert set(y[held]) == {0, 1, 2}
    with pytest.raises(ValueError, match="4 groups only"):
        _folds(y[patients < 4], folded(tmp_path), [g for g in groups if int(g[1:]) < 4])


def test_the_labels_of_several_classes_are_spread_over_the_folds(tmp_path: Path) -> None:
    from tysirai.train.probe import _folds

    rng = np.random.default_rng(0)
    y = (rng.random((400, 3)) < [0.5, 0.3, 0.04]).astype(int)  # the last class has few rows
    y[:, 2] = 0
    y[rng.permutation(400)[:15], 2] = 1
    spec = folded(tmp_path, labels="multilabel", select="auroc_mean")
    folds = _folds(y, spec, None)
    assert [int(y[held, 2].sum()) for _, held in folds] == [3] * 5
    order = np.argsort(y.sum(axis=0))  # the rarest class of each row, or -1
    rarest = np.array([next((k for k in order if row[k]), -1) for row in y])
    for k in (-1, 0, 1, 2):
        counts = [int((rarest[held] == k).sum()) for _, held in folds]
        assert max(counts) - min(counts) <= 1 and min(counts) > 0


@pytest.mark.parametrize("grouped", [False, True])
def test_classes_that_all_have_fewer_rows_than_folds(tmp_path: Path, grouped: bool) -> None:
    from tysirai.train.probe import _folds

    y = np.repeat(np.arange(10), 4)
    groups = [f"p{i // 2}" for i in range(40)] if grouped else None
    folds = _folds(y, folded(tmp_path), groups)
    assert [len(held) for _, held in folds] == [8] * 5
    assert sorted(np.concatenate([held for _, held in folds])) == list(range(40))
    with pytest.raises(ValueError, match="4 rows"):
        _folds(y[:4], folded(tmp_path), None)


@pytest.mark.parametrize(
    ("scores", "end"),
    [([0.8, 0.9, 0.9], "largest"), ([0.9, 0.9, 0.8], "smallest"), ([0.9, 0.9, 0.9], None),
     ([0.8, 0.9, 0.8], None)],
)  # fmt: skip
def test_a_best_c_at_an_end_of_the_list_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scores: list[float], end: str | None
) -> None:
    from tysirai.train import probe

    spec = folded(tmp_path, C=[0.1, 1.0, 10.0])
    found = iter(scores * 2)  # for each of the two folds
    losses = iter(([1.0, 2.0, 3.0] if end == "smallest" else [3.0, 2.0, 1.0]) * 2)
    monkeypatch.setattr(probe, "_score", lambda *args: next(found))
    monkeypatch.setattr(probe, "_log_loss", lambda *args: next(losses))
    x = np.random.default_rng(0).normal(size=(12, 2))
    y = np.arange(12) % 3
    halves = [(np.arange(6), np.arange(6, 12)), (np.arange(6, 12), np.arange(6))]
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        probe._choose(spec, x, y, x, y, halves)
    said = [str(w.message) for w in seen if "of the list" in str(w.message)]
    assert len(said) == (end is not None) and all(f"the {end} of the list" in s for s in said)


def test_a_class_with_fewer_rows_than_folds_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.train import probe

    catalog = dataset(tmp_path, monkeypatch, classes=2)
    real = probe._labels

    def rare(values: np.ndarray, classes: int) -> np.ndarray:  # one row of class 1 is left
        y = real(values, classes)
        y[np.flatnonzero(y == 1)[1:]] = 0
        return y

    monkeypatch.setattr(probe, "_labels", rare)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = fitted(folded(tmp_path, 2), tmp_path / "out", catalog)
    # without the fold of that row the training rows are one class: that fold gives no score
    assert record["select"]["fewer_than_folds"] == {"1": 1}
    assert record["C"] in (0.01, 1.0, 100.0) and record["train_rows"] == 60


@pytest.mark.parametrize("labels", ["multilabel", "number"])
def test_folds_for_the_other_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, labels: str
) -> None:
    catalog = dataset(tmp_path, monkeypatch, multilabel=labels == "multilabel")
    extra: dict[str, Any] = {"labels": labels, "select": "auroc_mean"}
    if labels == "number":
        extra = {"labels": labels, "select": "mae", "output": "age:years", "semantic": "age.real",
                 "epsilon": 0.0, "classes": None}  # fmt: skip
    spec = recipe(tmp_path, **extra).model_dump(exclude_unset=True)
    del spec["holdout"]
    record = fitted(ProbeRecipe.model_validate({**spec, "folds": 4}), tmp_path / "out", catalog)
    scores = record["select"]["scores"]
    assert record["select"]["folds"] == 4 and record["select"]["rows"] == 60
    best = min(scores.values()) if labels == "number" else max(scores.values())
    assert scores[str(record["C"])] == pytest.approx(best)
    assert ("log_loss" in record["select"]) == (labels != "number")  # there it is the score


def test_equal_scores_of_folds_are_decided_by_the_log_loss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every C separates these colours; the first one of the list is too weak a fit."""
    from tysirai.train import probe

    catalog = dataset(tmp_path, monkeypatch)
    monkeypatch.setattr(
        probe, "_labels", lambda values, classes: (np.arange(len(values)) % 3).astype(np.int64)
    )
    spec = folded(tmp_path, C=[0.1, 1.0, 10.0], select="auroc")
    record = fitted(spec, tmp_path / "out", catalog)
    scores, losses = record["select"]["scores"], record["select"]["log_loss"]
    assert len(set(scores.values())) == 1
    assert str(record["C"]) == min(losses, key=losses.get) != "0.1"
    assert record["select"]["scores"].keys() == losses.keys()


def test_a_best_c_at_the_end_of_the_list_gives_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.train import probe

    rng = np.random.default_rng(0)
    y = np.arange(300) % 2
    x = np.stack([y + rng.normal(size=300), rng.normal(size=300)], axis=1)
    halves = [(np.arange(150), np.arange(150, 300))]
    best = 1.0

    def fit(x: Any, y: Any, recipe: Any, c: float, done: list[int]) -> Any:
        done.append(1)  # the further `c` is from `best`, the more noise in the output
        return np.array([[0, 0], [1, 5 * abs(np.log10(c / best))]]), np.array([0, -0.5])

    monkeypatch.setattr(probe, "_fit", fit)
    spec = recipe(tmp_path, 2, C=[0.01, 0.1, 1.0, 10.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert probe._choose(spec, x, y, x, y, halves)[0] == 1.0  # in the list: nothing to say
        one = recipe(tmp_path, 2, C=[10.0])
        assert probe._choose(one, x, y, x, y, halves)[0] == 10.0  # no choice to doubt
        same = recipe(tmp_path, 2, C=[1.0, 1.0])
        assert probe._choose(same, x, y, x, y, halves)[0] == 1.0
    for best, end in ((0.01, "smallest"), (10.0, "largest")):
        with pytest.warns(UserWarning, match=f"the best C, {best:g}, is the {end} of the list"):
            assert probe._choose(spec, x, y, x, y, halves)[0] == best


def test_a_fit_that_did_not_converge_is_in_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog = dataset(tmp_path, monkeypatch)
    record = fitted(recipe(tmp_path), tmp_path / "a", catalog)
    assert record["converged"] is True and 0 < record["iterations"] < 1000
    assert record["select"]["converged"] is True
    assert [len(n) for n in record["select"]["iterations"].values()] == [1, 1, 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        short = fitted(folded(tmp_path, max_iter=1), tmp_path / "b", catalog)
    assert short["converged"] is False and short["iterations"] == 1
    assert short["select"]["converged"] is False
    assert short["select"]["iterations"]["0.01"] == [1] * 5


@pytest.mark.parametrize(
    ("labels", "select"), [("multilabel", "auroc_mean"), ("multiclass", "auroc")]
)
def test_a_holdout_that_scores_no_class_is_refused_before_the_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, labels: str, select: str
) -> None:
    from tysirai.train import probe

    catalog = dataset(tmp_path, monkeypatch, multilabel=labels == "multilabel")
    spec = recipe(tmp_path, labels=labels, select=select, holdout=0.02)

    def never(*args: Any) -> Any:
        raise AssertionError("a fit was made")

    monkeypatch.setattr(probe, "_classifier", never)
    said = r"holdout \(1 row\).*0, 1, 2 have one value only.*`folds`.*larger `holdout`"
    with pytest.raises(ValueError, match=said):
        fit_probe(spec, tmp_path / "out", catalogs=[catalog])


def test_folds_take_the_place_of_the_holdout(tmp_path: Path) -> None:
    val = [{"dataset": "lab/Colours@v1", "split": "test"}]
    data = {**recipe(tmp_path).data.model_dump(), "val": val}
    with pytest.raises(ValueError, match=r"folds.*data\.val"):
        folded(tmp_path, data=data)
    with pytest.raises(ValueError, match=r"folds.*holdout"):
        recipe(tmp_path, folds=5)
    with pytest.raises(ValueError, match="folds"):
        ProbeRecipe.model_validate({**folded(tmp_path).model_dump(exclude_unset=True), "folds": 1})


def test_the_warning_about_single_rows_names_the_folds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cluster = {"unit": "patient", "pattern": r"(\d\d)\d\.png"}
    catalog = dataset(tmp_path, monkeypatch, cluster=cluster)
    with pytest.warns(UserWarning, match=r"the folds draw single rows.*\(patient\)"):
        fit_probe(folded(tmp_path), tmp_path / "a", catalogs=[catalog])
    record = fitted(folded(tmp_path, holdout_group="card"), tmp_path / "b", catalog)
    assert (record["select"]["unit"], record["select"]["groups"]) == ("patient", 6)
