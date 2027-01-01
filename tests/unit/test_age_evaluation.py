"""Numeric evaluation end to end: a folder of images with a label reader, a protocol prefix, two
splits read as one set, missing faces, and the run directory."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch
from torch import nn

import tysirai.packs.age  # noqa: F401  (the face and age tags)
from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.catalog.tiers import find_card
from tysirai.core.executor import ExecutionError
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.data.loaders import load_dataset, register_labels
from tysirai.eval.evaluator import evaluate
from tysirai.eval.protocol import Protocol
from tysirai.hosts.integrity import sha256_file
from tysirai.runs.store import RunStore

datasets = pytest.importorskip("datasets")
pytest.importorskip("torchvision")
PIL = pytest.importorskip("PIL.Image")


@register_node("agetest.Crop@1")
class Crop(Node):
    """A fake face prefix: every image resized to 8 x 8; a black image has no face."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {
        "faces": Tensor("B", 3, 8, 8, dtype="uint8", semantic="face"),
        "found": Tensor("B", dtype="bool", semantic="face.found"),
    }
    ragged: ClassVar[frozenset[str]] = frozenset({"images"})

    def forward(self, **inputs: Any) -> dict[str, Any]:
        images = inputs["images"]
        faces = torch.stack(
            [nn.functional.interpolate(i[None].float(), size=(8, 8))[0] for i in images]
        )
        found = torch.tensor([bool(i.float().mean() > 0) for i in images])
        return {"faces": faces.to(torch.uint8), "found": found}


@register_node("agetest.Age@1")
class Age(Node):
    """Predicts the age as half the mean pixel value of the face."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, 8, 8, dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"years": Tensor("B", semantic="age.real")}

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"years": inputs["images"].float().mean(dim=(1, 2, 3)) / 2 * self.scale}


def read_ages(root: Path, files: list[str]) -> dict[str, dict[str, Any]]:
    table = json.loads((root / "ages.json").read_text(encoding="utf-8"))
    return {
        rel: {"age": (age := table[Path(rel).name]), "gender": "female" if age < 30 else "male"}
        for rel in files
        if Path(rel).name in table
    }


register_labels("agetest.ages", read_ages)

# file, gray value (age predicted: value / 2), true age
IMAGES = {
    "f0": [("a.png", 40, 20), ("b.png", 60, 25), ("c.png", 0, 50)],  # c: no face
    "f1": [("d.png", 100, 50), ("e.png", 20, 14)],
}
PREFIX = {
    "schema": "graph/1",
    "inputs": {"images": "image"},
    "nodes": {"crop": {"type": "agetest.Crop@1", "inputs": {"images": "images"}}},
    "outputs": {"faces": "crop:faces", "found": "crop:found"},
}
MODEL = {
    "schema": "graph/1",
    "task": "toy/age",
    "inputs": {"images": "face"},
    "nodes": {"age": {"type": "agetest.Age@1", "inputs": {"images": "images"}}},
    "outputs": {"age:years": "age:years"},
}


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "data" / "Faces"
    ages = {}
    for split, items in IMAGES.items():
        for name, value, age in items:
            (copy / split).mkdir(parents=True, exist_ok=True)
            PIL.new("RGB", (12, 10), color=(value,) * 3).save(copy / split / name)
            ages[name] = age
    (copy / "ages.json").write_text(json.dumps(ages), encoding="utf-8")
    rels = {s: [f"{s}/{n}" for n, _, _ in items] for s, items in IMAGES.items()}
    files = {rel: sha256_file(copy / rel) for s in rels for rel in rels[s]}
    card = DatasetCard.parse(
        {
            "name": "lab/Faces-Age",
            "version": "v1",
            "title": "Faces",
            "tasks": ["toy/age"],
            "license": {
                "name": "unknown",
                "redistribution": "unstated",
                "commercial": "unstated",
                "checked": "2026-12-05",
            },
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{path}", "media": {"image": "image"}},
            "layers": {
                "age": {"type": "age.real", "scheme": "years"},
                "gender": {"type": "face.gender", "scheme": "female, male"},
            },
            "splits": {"f0": {"size": 3}, "f1": {"size": 2}},
            "variants": {
                "folder": {
                    "format": "image-folder",
                    "labels": "agetest.ages",
                    "columns": {"image": "path", "age": "age", "gender": "gender"},
                    "splits": rels,
                    "files": files,
                }
            },
        }
    )
    catalog = tmp_path / "catalog"
    card.save(catalog / "Faces-Age")
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    core = tmp_path / "core"  # a core catalog with the prefix graph of the toy protocol
    (core / "protocols" / "toy" / "prefixes").mkdir(parents=True)
    (core / "catalog.yaml").write_text("schema: catalog/1\n", encoding="utf-8")
    (core / "protocols" / "toy" / "prefixes" / "crop.json").write_text(json.dumps(PREFIX))
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + core.as_posix())
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))  # the prefix cache
    protocol = Protocol.parse(
        {
            "protocol": "protocol/2",
            "name": "toy/age",
            "version": "v1",
            "title": "Toy ages",
            "task": "toy/age",
            "inputs": {"images": "image"},
            "target": "age",
            "prediction": "age:years",
            "preprocessing": "none",
            "prefix": {"graph": "prefixes/crop.json", "output": "faces", "found": "found"},
            "clip": [0, 120],
            "metrics": ["mae", "cs@5"],
            "primary": "mae",
            "age_groups": [0, 18],
            "by_layers": ["gender"],
            "groups": {"all": {"title": "All"}},
            "datasets": [
                {
                    "name": "both",
                    "dataset": "lab/Faces-Age@v1",
                    "split": ["f0", "f1"],
                    "group": "all",
                },
                {"name": "second", "dataset": "lab/Faces-Age@v1", "split": "f1", "group": "all"},
            ],
        }
    )
    return {"protocol": protocol, "catalogs": [catalog], "store": RunStore(tmp_path / "runs")}


def test_a_folder_of_images_with_its_labels(env: dict[str, Any]) -> None:
    data = load_dataset("lab/Faces-Age@v1", "f0", catalogs=env["catalogs"])
    assert data["sample_id"] == ["f0/a.png", "f0/b.png", "f0/c.png"]
    assert data["age"] == [20, 25, 50]
    assert data[0]["image"].size == (12, 10)


def test_end_to_end(env: dict[str, Any]) -> None:
    run = evaluate(
        GraphModel(MODEL),
        env["protocol"],
        device="cpu",
        batch_size=2,
        catalogs=env["catalogs"],
        store=env["store"],
    )
    both = run.metrics["datasets"]["both"]
    # scored: a (20 vs 20), b (30 vs 25), d (50 vs 50), e (10 vs 14); c has no face
    assert (both["n"], both["total"], both["no_face"], both["failures"]) == (4, 5, 1, 0)
    assert both["mae"] == pytest.approx(9 / 4)
    assert both["cs@5"] == 0.8  # the image without a face counts as wrong (decision 64)
    assert both["mae_by_group"] == {"0-17": {"n": 1, "mae": 4.0}, "18+": {"n": 3, "mae": 5 / 3}}
    # female: a (0), b (5), e (4); male: d (0); c (male) has no face
    assert both["mae_by_layer"] == {
        "gender": {"female": {"n": 3, "mae": 3.0}, "male": {"n": 1, "mae": 0.0}}
    }
    second = run.metrics["datasets"]["second"]
    assert second["mae"] == pytest.approx(2.0)
    assert run.metrics["averages"]["all"]["mae"] == pytest.approx((9 / 4 + 2) / 2)
    lines = (run.path / "predictions" / "both.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines]
    assert [r["sample_id"] for r in records] == [
        "f0/a.png", "f0/b.png", "f0/c.png", "f1/d.png", "f1/e.png"
    ]  # fmt: skip
    assert [r["found"] for r in records] == [True, True, False, True, True]
    genders = [r["layers"]["gender"] for r in records]
    assert genders == ["female", "female", "male", "male", "female"]
    assert run.record["identity"]["protocol"]["prefix"]  # the prefix graph is in the identity
    assert run.record["identity"]["data"][0]["split"] == ["f0", "f1"]
    assert run.record["identity"]["data"][0]["variant"] == "folder"  # the copy that was read
    assert run.record["complexity"]["input_shape"] == [1, 3, 8, 8]  # measured on a face crop


def test_an_image_without_a_face_is_scored_on_the_full_image(env: dict[str, Any]) -> None:
    protocol = env["protocol"].model_copy(deep=True)
    protocol.prefix.not_found = "image"
    lines: list[str] = []
    args = {"device": "cpu", "catalogs": env["catalogs"], "store": env["store"]}
    run = evaluate(GraphModel(MODEL), protocol, progress=lines.append, **args)
    both = run.metrics["datasets"]["both"]
    assert (both["n"], both["total"], both["no_face"]) == (5, 5, 0)
    assert any("both: 1 samples scored on the full image" in line for line in lines)
    assert run.id != evaluate(GraphModel(MODEL), env["protocol"], **args).id


def test_a_run_is_scored_again_without_mae(
    env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The protocol has `by_layers`, the MAE per gender, which needs `mae`."""
    from tysirai import service

    core = tmp_path / "core"
    find_card("lab/Faces-Age@v1", env["catalogs"]).card.save(core / "datasets" / "Faces-Age")
    text = env["protocol"].model_dump_json(exclude_unset=True)
    (core / "protocols" / "toy" / "age-v1.yaml").write_text(text, encoding="utf-8")
    monkeypatch.setenv("TYSIRAI_RUNS", str(tmp_path / "runs"))
    run = evaluate(
        GraphModel(MODEL),
        env["protocol"],
        device="cpu",
        catalogs=env["catalogs"],
        store=env["store"],
    )
    again = service.runs_score(run.id, ["cs@4"])["datasets"]["both"]
    assert again["cs@4"] == 0.6 and "mae_by_layer" not in again  # a, d and e of 5 images
    assert "mae_by_layer" in service.runs_score(run.id, ["mae"])["datasets"]["both"]


def test_a_run_of_some_datasets_is_scored_again(
    env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run of `evaluate --datasets` has predictions of these datasets only."""
    from tysirai import service

    entry = env["protocol"].datasets[0]
    two = [entry, entry.model_copy(update={"name": "other"})]
    protocol = env["protocol"].model_copy(update={"datasets": two})
    core = tmp_path / "core"
    find_card("lab/Faces-Age@v1", env["catalogs"]).card.save(core / "datasets" / "Faces-Age")
    text = protocol.model_dump_json(exclude_unset=True)
    (core / "protocols" / "toy" / "age-v1.yaml").write_text(text, encoding="utf-8")
    monkeypatch.setenv("TYSIRAI_RUNS", str(tmp_path / "runs"))
    args = {"device": "cpu", "catalogs": env["catalogs"], "store": env["store"]}
    for names in (["other"], ["both", "other"]):
        run = evaluate(GraphModel(MODEL), protocol, datasets=names, **args)
        again = service.runs_score(run.id, ["mae"])["datasets"]
        assert list(again) == names
        assert again["other"]["mae"] == run.metrics["datasets"]["other"]["mae"]


def test_the_prefix_runs_once_per_dataset(
    env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []
    forward = Crop.forward

    def counted(self: Crop, **inputs: Any) -> dict[str, Any]:
        calls.append(len(inputs["images"]))
        return forward(self, **inputs)

    monkeypatch.setattr(Crop, "forward", counted)
    options = {"device": "cpu", "batch_size": 2, "catalogs": env["catalogs"]}
    first = evaluate(GraphModel(MODEL), env["protocol"], store=env["store"], **options)
    assert sum(calls) == 7  # both (5 images) and second (2), each once
    calls.clear()
    # a new run (another store) reads every crop from the cache, with the same results
    again = evaluate(GraphModel(MODEL), env["protocol"], store=RunStore(tmp_path / "b"), **options)
    assert calls == []
    assert again.metrics["datasets"] == first.metrics["datasets"]
    for name in ("both", "second"):
        a, b = (r.path / "predictions" / f"{name}.jsonl" for r in (first, again))
        assert a.read_text(encoding="utf-8") == b.read_text(encoding="utf-8")
    keys = again.record["prefix_cache"]
    assert set(keys) == {"both", "second"} and keys["both"] != keys["second"]
    assert keys == first.record["prefix_cache"]


def test_the_prefix_cache_key() -> None:
    from tysirai.eval.prefix_cache import prefix_key

    reads = {"output": "faces", "found": "found", "media": "image"}
    data = {"card": "c" * 64, "variant": "folder", "files": [["f0/a.png", "0" * 64]]}
    t = {"crop": "agetest.Crop@1"}
    base = prefix_key(PREFIX, t, reads, data, "cpu")
    assert prefix_key(PREFIX, t, reads, data, "cpu") == base
    changed = [
        prefix_key({**PREFIX, "outputs": {"faces": "crop:faces"}}, t, reads, data, "cpu"),
        prefix_key(PREFIX, {"crop": "agetest.Crop@2"}, reads, data, "cpu"),  # a new version
        prefix_key(PREFIX, t, {**reads, "found": None}, data, "cpu"),  # found read or not
        prefix_key(PREFIX, t, {**reads, "media": "profile"}, data, "cpu"),  # another column
        prefix_key(PREFIX, t, reads, {**data, "files": [["f0/a.png", "1" * 64]]}, "cpu"),
        prefix_key(PREFIX, t, reads, {**data, "variant": "crops"}, "cpu"),
        prefix_key(PREFIX, t, reads, {**data, "card": "d" * 64}, "cpu"),
        prefix_key(PREFIX, t, reads, data, "cuda"),
        prefix_key(PREFIX, t, reads, data, "cpu", weights="e" * 64),  # other initial weights
    ]
    assert base not in changed and len(set(changed)) == len(changed)


@register_node("agetest.Mean@1")
class Mean(Node):
    """A dense model of any image size: the age is half the mean pixel value."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"years": Tensor("B", semantic="age.real")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"years": inputs["images"].float().mean(dim=(1, 2, 3)) / 2}


def test_images_of_several_sizes_without_a_prefix(env: dict[str, Any]) -> None:
    from tysirai.eval.evaluator import _predict_numbers

    model = GraphModel(
        MODEL | {"nodes": {"age": {"type": "agetest.Mean@1", "inputs": {"images": "images"}}}}
    )
    protocol = env["protocol"].model_copy(update={"prefix": None})
    images = [
        PIL.new("RGB", size, color=(v,) * 3)
        for size, v in [((4, 4), 20), ((6, 3), 40), ((4, 4), 60)]
    ]
    values, found, sample = _predict_numbers(model, None, protocol, images, torch.device("cpu"))
    assert (values, found) == ([10.0, 20.0, 30.0], None)
    assert sample is not None and tuple(sample.shape[1:]) == (3, 4, 4)


def test_a_prefix_with_unregistered_code_is_refused(env: dict[str, Any]) -> None:
    from tysirai.catalog.source import core_root
    from tysirai.core.model import UntrustedCodeError

    prefix = core_root() / "protocols" / "toy" / "prefixes" / "crop.json"
    doc = PREFIX | {"nodes": {"crop": {"type": "os.system", "inputs": {"images": "images"}}}}
    prefix.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(UntrustedCodeError, match=r"os\.system"):
        evaluate(
            GraphModel(MODEL),
            env["protocol"],
            device="cpu",
            catalogs=env["catalogs"],
            store=env["store"],
        )


def test_cached_outputs_of_different_shapes_run_the_prefix_again() -> None:
    from types import SimpleNamespace

    from tysirai.eval.evaluator import _run_prefix

    class Held:
        def get(self, ids: list[str]) -> dict[str, Any]:
            return {"a": (torch.zeros(3, 4), True), "b": (torch.zeros(3, 5), True)}

    def prefix(**inputs: Any) -> dict[str, Any]:  # pads to the batch: one shape for all
        return {"faces": torch.ones(len(inputs["images"]), 3, 5)}

    protocol = SimpleNamespace(inputs={"images": "image"},
                               prefix=SimpleNamespace(output="faces", found=None))  # fmt: skip
    crops, found = _run_prefix(prefix, protocol, [torch.zeros(1)] * 2, ["a", "b"], Held())  # type: ignore[arg-type]
    assert crops.shape == (2, 3, 5) and float(crops.sum()) == 30 and found is None


def test_all_faces_give_the_same_crops_with_and_without_the_cache() -> None:
    from types import SimpleNamespace

    from tysirai.eval.evaluator import _run_prefix

    faces = {"a": 1, "b": 3, "c": 0}  # faces per image; the slots of a batch are padded

    calls: list[list[int]] = []

    def prefix(**inputs: Any) -> dict[str, Any]:  # an all-faces prefix: N slots per batch
        ids = [int(t.item()) for t in inputs["images"]]
        calls.append(ids)
        counts = [list(faces.values())[i] for i in ids]
        n = max(4, max(counts))  # more slots than faces, and a face not in the first slot
        crops = torch.zeros(len(ids), n, 3, 2, 2)
        valid = torch.zeros(len(ids), n, dtype=torch.bool)
        for b, (i, k) in enumerate(zip(ids, counts, strict=True)):
            valid[b, 1 : 1 + k] = True
            crops[b, 1 : 1 + k] = float(i + 1)
        return {"faces": crops, "valid": valid, "found": torch.tensor([k > 0 for k in counts])}

    class Store:
        def __init__(self) -> None:
            self.held: dict[str, Any] = {}

        def get(self, ids: list[str]) -> dict[str, Any]:
            return {i: self.held[i] for i in ids if i in self.held}

        def put(self, new: dict[str, Any]) -> None:
            self.held.update(new)

    spec = SimpleNamespace(output="faces", found="found", valid="valid")
    protocol = SimpleNamespace(inputs={"images": "image"}, prefix=spec)
    images = {k: torch.tensor(float(i)) for i, k in enumerate(faces)}
    store = Store()
    for batch in (["a", "b"], ["c"]):  # fill the cache from other batches (b has 3 faces)
        _run_prefix(prefix, protocol, [images[k] for k in batch], batch, store)  # type: ignore[arg-type]
    ids, runs = ["a", "c"], len(calls)
    cached, found = _run_prefix(prefix, protocol, [images[k] for k in ids], ids, store)  # type: ignore[arg-type]
    assert len(calls) == runs  # a complete cache hit runs no prefix
    plain, _ = _run_prefix(prefix, protocol, [images[k] for k in ids], ids, None)  # type: ignore[arg-type]
    assert torch.equal(cached, plain) and cached.shape == (2, 1, 3, 2, 2)  # one face at most
    assert float(cached[0, 0, 0, 0, 0]) == 1.0 and float(cached[1].abs().sum()) == 0
    assert found == [True, False]


def test_a_list_output_of_the_prefix_skips_the_cache() -> None:
    from types import SimpleNamespace

    from tysirai.eval.evaluator import _run_prefix

    class Empty:
        def get(self, ids: list[str]) -> dict[str, Any]:
            return {}

        def put(self, new: dict[str, Any]) -> None:
            raise AssertionError("nothing is stored")

    def prefix(**inputs: Any) -> dict[str, Any]:
        return {"faces": [torch.ones(3, 2, 2) for _ in inputs["images"]]}

    protocol = SimpleNamespace(inputs={"images": "image"},
                               prefix=SimpleNamespace(output="faces", found=None))  # fmt: skip
    crops, _ = _run_prefix(prefix, protocol, [torch.zeros(1)] * 2, ["a", "b"], Empty())  # type: ignore[arg-type]
    assert isinstance(crops, list) and len(crops) == 2


def test_a_board_on_two_protocols_ranks_the_lowest_error_first(
    env: dict[str, Any], tmp_path: Path
) -> None:
    """Two models on two protocols: the rows are ranked by the mean over the protocols of
    their MAE, lowest first; the sample without a face has no error and is left out."""
    from tysirai.models.cards import ModelCard
    from tysirai.runs.leaderboard import BoardSpec, PublishedModel, build_board

    other = env["protocol"].model_copy(
        update={
            "name": "toy/age-b",
            "datasets": [env["protocol"].datasets[0].model_copy(update={"name": "third"})],
        }
    )
    files = {"lab/half@v1": {"config.json": "a" * 64}, "lab/full@v1": {"config.json": "b" * 64}}
    options = {"device": "cpu", "batch_size": 2, "catalogs": env["catalogs"]}
    for name, scale in (("lab/half@v1", 0.5), ("lab/full@v1", 1.0)):
        for protocol in (env["protocol"], other):
            model = GraphModel(MODEL)
            with torch.no_grad():
                next(p for p in model.parameters()).fill_(scale)
            model.loaded_from = name
            model.provenance = {"name": name, "host": "fs", "revision": "r1", "files": files[name]}
            evaluate(model, protocol, store=env["store"], **options)
    card = {
        "name": "lab/toy",
        "version": "v1",
        "kind": "hosted",
        "task": "toy/age",
        "interface": {"inputs": {"images": "face"}},
        "licenses": {"code": "MIT", "weights": "MIT", "training_data": "unknown"},
    }
    spec = BoardSpec.parse(
        {
            "name": "toy-age",
            "title": "Toy ages",
            "protocols": [{"ref": "toy/age@v1"}, {"ref": "toy/age-b@v1"}],
            "primary": {"metric": "mae", "aggregate": "mean_over_protocols"},
            "models": ["lab/half@v1", "lab/full@v1"],
        }
    )
    report = build_board(
        spec,
        [env["store"]],
        tmp_path / "board",
        models=lambda name: PublishedModel(ModelCard.parse(card), files[name], "r1"),
        protocols={"toy/age@v1": env["protocol"], "toy/age-b@v1": other},
        cards=lambda ref: find_card(ref, env["catalogs"]).card,
    )
    rows = report.rows
    assert [r["model"] for r in rows] == ["lab/full", "lab/half"]  # lowest MAE first
    full = rows[0]
    first = (full["datasets"]["both"]["mae"] + full["datasets"]["second"]["mae"]) / 2
    assert full["primary"] == pytest.approx((first + full["datasets"]["third"]["mae"]) / 2)
    assert full["groups"]["toy/age"]["mae"] == pytest.approx(first)
    assert set(full["run"]) == {"toy/age@v1", "toy/age-b@v1"}
    assert full["ci"][0] <= full["primary"] <= full["ci"][1]
    assert rows[1]["primary"] > full["primary"]
    board = json.loads((tmp_path / "board" / "board.json").read_text(encoding="utf-8"))
    assert [p["ref"] for p in board["protocols"]] == ["toy/age@v1", "toy/age-b@v1"]
    assert board["averaged"] == ["both", "second", "third"]
    saved = tmp_path / "board" / "predictions" / "lab" / "full" / "v1" / "third.jsonl"
    assert len(saved.read_text(encoding="utf-8").splitlines()) == 5  # every sample, with c


@register_node("agetest.Gender@1")
class Gender(Node):
    """Female for a mean pixel value below 50."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, 8, 8, dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"probs": Tensor("B", 2, semantic="cls.probs")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        female = (inputs["images"].float().mean(dim=(1, 2, 3)) < 50).float() * 0.8 + 0.1
        return {"probs": torch.stack([female, 1 - female], dim=1)}


@pytest.mark.parametrize("metric", ["accuracy", "balanced_accuracy", "f1_macro", "brier"])
def test_a_board_does_not_count_the_images_without_a_face(
    env: dict[str, Any], tmp_path: Path, metric: str
) -> None:
    """One of the five images has no face: 4 of 4 are answered, so the model is ranked."""
    from tysirai.models.cards import ModelCard
    from tysirai.runs.leaderboard import BoardSpec, PublishedModel, build_board

    protocol = Protocol.parse(
        {
            "protocol": "protocol/2", "name": "toy/gender", "version": "v1", "title": "Toy",
            "task": "toy/age", "inputs": {"images": "image"}, "target": "gender",
            "prediction": "out:probs", "preprocessing": "none",
            "prefix": {"graph": "prefixes/crop.json", "output": "faces", "found": "found"},
            "metrics": [metric], "primary": metric,
            "multiclass": {"classes": ["female", "male"]},
            "groups": {"all": {"title": "All"}},
            "datasets": [
                {"name": "all", "dataset": "lab/Faces-Age@v1", "split": ["f0", "f1"],
                 "group": "all"}
            ],
        }
    )  # fmt: skip
    node = {"type": "agetest.Gender@1", "inputs": {"images": "images"}}
    model = GraphModel(MODEL | {"nodes": {"out": node}, "outputs": {"out:probs": "out:probs"}})
    files = {"config.json": "a" * 64}
    model.loaded_from = "lab/gender@v1"
    model.provenance = {"name": "lab/gender@v1", "host": "fs", "revision": "r1", "files": files}
    run = evaluate(
        model, protocol, device="cpu", store=env["store"], catalogs=env["catalogs"],
    )  # fmt: skip
    card = {
        "name": "lab/gender", "version": "v1", "kind": "hosted", "task": "toy/age",
        "interface": {"inputs": {"images": "face"}},
        "licenses": {"code": "MIT", "weights": "MIT", "training_data": "unknown"},
    }  # fmt: skip
    board = {
        "name": "toy-gender", "title": "Toy", "protocol": "toy/gender@v1",
        "primary": {"metric": metric}, "models": ["lab/gender@v1"],
        "statistics": {"resamples": 100},
    }  # fmt: skip
    (row,) = build_board(
        BoardSpec.parse(board),
        [env["store"]],
        tmp_path / "board",
        models=lambda name: PublishedModel(ModelCard.parse(card), files, "r1"),
        protocol=protocol,
        cards=lambda ref: find_card(ref, env["catalogs"]).card,
    ).rows
    assert row["primary"] == pytest.approx(run.metrics["datasets"]["all"][metric])
    assert row["coverage"] == {"all": [4, 4]} and row["ranked"] and row["rank"] == 1


def test_a_board_spec_names_protocol_or_protocols() -> None:
    from tysirai.runs.leaderboard import BoardError, BoardSpec

    base = {"name": "b", "title": "B", "primary": {"metric": "mae"}, "models": ["lab/a@v1"]}
    with pytest.raises(BoardError, match="either protocol or protocols"):
        BoardSpec.parse(base)
    with pytest.raises(BoardError, match="either protocol or protocols"):
        BoardSpec.parse({**base, "protocol": "a/b@v1", "protocols": [{"ref": "a/c@v1"}]})
    with pytest.raises(BoardError, match="no protocol is averaged"):
        BoardSpec.parse({**base, "protocols": [{"ref": "a/c@v1", "average": False}]})
    with pytest.raises(BoardError, match="pinned"):
        BoardSpec.parse({**base, "protocols": [{"ref": "a/c"}]})


def test_a_board_takes_only_runs_on_its_data_variant(env: dict[str, Any], tmp_path: Path) -> None:
    from tysirai.models.cards import ModelCard
    from tysirai.runs.leaderboard import BoardError, BoardSpec, PublishedModel, build_board

    files = {"config.json": "a" * 64}
    model = GraphModel(MODEL)
    model.loaded_from = "lab/toy@v1"
    model.provenance = {"name": "lab/toy@v1", "host": "fs", "revision": "r1", "files": files}
    evaluate(model, env["protocol"], device="cpu", catalogs=env["catalogs"], store=env["store"])
    card = {
        "name": "lab/toy",
        "version": "v1",
        "kind": "hosted",
        "task": "toy/age",
        "interface": {"inputs": {"images": "face"}},
        "licenses": {"code": "MIT", "weights": "MIT", "training_data": "unknown"},
    }
    base = {
        "name": "toy-age",
        "title": "Toy ages",
        "protocol": "toy/age@v1",
        "primary": {"metric": "mae"},
        "models": ["lab/toy@v1"],
    }
    options = {
        "models": lambda name: PublishedModel(ModelCard.parse(card), files, "r1"),
        "protocol": env["protocol"],
        "cards": lambda ref: find_card(ref, env["catalogs"]).card,
    }
    with pytest.raises(BoardError, match="variant release"):
        build_board(
            BoardSpec.parse({**base, "data_variant": "release"}),
            [env["store"]], tmp_path / "a", **options,
        )  # fmt: skip
    rows = build_board(
        BoardSpec.parse({**base, "data_variant": "folder"}),
        [env["store"]],
        tmp_path / "b",
        **options,
    ).rows
    assert len(rows) == 1


def test_splits_of_one_dataset_from_two_variants_are_refused(
    env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run records one variant per dataset, so its splits must all come from it."""
    import dataclasses

    import tysirai.eval.evaluator as evaluator_module
    from tysirai.eval.evaluator import EvaluationError

    resolve = evaluator_module.resolve_split

    def mixed(name: str, split: str, **kw: Any) -> Any:
        source = resolve(name, split, **kw)
        if split == "f1":  # f1 read from another copy of the card
            copy = dataclasses.replace(source.copy, variant="other")
            return dataclasses.replace(source, copy=copy)
        return source

    monkeypatch.setattr(evaluator_module, "resolve_split", mixed)
    with pytest.raises(EvaluationError, match="different variants"):
        evaluate(GraphModel(MODEL), env["protocol"], device="cpu", catalogs=env["catalogs"])


def _two_protocol_board(env: dict[str, Any], tmp_path: Path, entries: list[Any], other: Any) -> Any:
    from tysirai.models.cards import ModelCard
    from tysirai.runs.leaderboard import BoardSpec, PublishedModel, build_board

    files = {"config.json": "a" * 64}
    model = GraphModel(MODEL)
    model.loaded_from = "lab/toy@v1"
    model.provenance = {"name": "lab/toy@v1", "host": "fs", "revision": "r1", "files": files}
    for protocol in (env["protocol"], other):
        evaluate(model, protocol, device="cpu", catalogs=env["catalogs"], store=env["store"])
    card = {
        "name": "lab/toy",
        "version": "v1",
        "kind": "hosted",
        "task": "toy/age",
        "interface": {"inputs": {"images": "face"}},
        "licenses": {"code": "MIT", "weights": "MIT", "training_data": "unknown"},
    }
    spec = BoardSpec.parse(
        {
            "name": "toy-age",
            "title": "Toy ages",
            "protocols": entries,
            "primary": {"metric": "mae", "aggregate": "mean_over_protocols"},
            "models": ["lab/toy@v1"],
        }
    )
    return build_board(
        spec,
        [env["store"]],
        tmp_path / "board",
        models=lambda name: PublishedModel(ModelCard.parse(card), files, "r1"),
        protocols={env["protocol"].ref: env["protocol"], other.ref: other},
        cards=lambda ref: find_card(ref, env["catalogs"]).card,
    )


def test_a_shown_protocol_first_does_not_choose_the_metrics(
    env: dict[str, Any], tmp_path: Path
) -> None:
    """A display-only protocol without MAE and without averaged group, listed first."""
    first = env["protocol"].datasets[0].model_copy(update={"name": "shown"})
    shown = env["protocol"].model_copy(
        update={
            "name": "toy/shown",
            "metrics": ["cs@5"],
            "primary": "cs@5",
            "groups": {"all": env["protocol"].groups["all"].model_copy(update={"average": False})},
            "datasets": [first],
        }
    )
    report = _two_protocol_board(
        env, tmp_path, [{"ref": "toy/shown@v1", "average": False}, {"ref": "toy/age@v1"}], shown
    )
    row = report.rows[0]
    assert "mae" in row["average"] and "shown" in row["datasets"]
    assert set(row["groups"]) == {"toy/age"}  # no summary without an averaged group


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"version": "v2"}, "two versions of one protocol"),
        ({"name": "toy/age-b", "rename": "BOTH"}, "is in two protocols"),
    ],
)
def test_protocols_that_would_overwrite_each_other_are_refused(
    env: dict[str, Any], tmp_path: Path, change: dict[str, str], message: str
) -> None:
    from tysirai.runs.leaderboard import BoardError

    name = change.pop("rename", "third")
    other = env["protocol"].model_copy(
        update={
            **change,
            "datasets": [env["protocol"].datasets[0].model_copy(update={"name": name})],
        }
    )
    with pytest.raises(BoardError, match=message):
        _two_protocol_board(env, tmp_path, [{"ref": "toy/age@v1"}, {"ref": other.ref}], other)


@register_node("agetest.DarkNan@1")
class DarkNan(Age):
    """The age, NaN for a face darker than 30."""

    def forward(self, **inputs: Any) -> dict[str, Any]:
        years = super().forward(**inputs)["years"]
        return {"years": torch.where(years < 15, float("nan"), years)}


@register_node("agetest.Column@1")
class Column(Age):
    """The age as a column `(B, 1)`, while the port declares `(B)`."""

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"years": super().forward(**inputs)["years"][:, None]}


def test_a_nan_age_is_a_failure_and_not_a_score(env: dict[str, Any]) -> None:
    age = {**MODEL["nodes"]["age"], "type": "agetest.DarkNan@1"}
    run = evaluate(GraphModel(MODEL | {"nodes": {"age": age}}), env["protocol"], device="cpu",
                   catalogs=env["catalogs"], store=env["store"])  # fmt: skip
    both = run.metrics["datasets"]["both"]
    # e (predicted 10) is NaN: a failure, not a score; c has no face
    assert (both["n"], both["no_face"], both["failures"]) == (3, 1, 1)


def test_an_output_of_the_wrong_rank_stops_the_evaluation(env: dict[str, Any]) -> None:
    age = {**MODEL["nodes"]["age"], "type": "agetest.Column@1"}
    model = GraphModel(MODEL | {"nodes": {"age": age}})
    wrong = r"node 'age' \(agetest\.Column@1\): output 'years' is declared Tensor\(B\)"
    with pytest.raises(ExecutionError, match=wrong):
        evaluate(model, env["protocol"], device="cpu", catalogs=env["catalogs"], store=env["store"])
    assert not model.executor.check_ports  # turned on for the evaluation only
    model.eval()(images=torch.zeros(2, 3, 8, 8, dtype=torch.uint8))  # outside it, as before
