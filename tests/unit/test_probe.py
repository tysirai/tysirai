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

pytest.importorskip("sklearn")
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
