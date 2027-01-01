"""Results per group of samples (#948): `groups_by` of a protocol, for every kind of label."""

from __future__ import annotations

import json
from pathlib import Path
from statistics import NormalDist
from typing import Any, ClassVar

import numpy as np
import pytest

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.data.loaders import register_labels
from tysirai.eval.evaluator import EvaluationError, evaluate
from tysirai.eval.metrics.multiclass import score_multiclass
from tysirai.eval.metrics.multilabel import score_multilabel
from tysirai.eval.protocol import GroupsBy, Protocol, ProtocolError
from tysirai.eval.scorers import score_records
from tysirai.hosts.integrity import sha256_file
from tysirai.runs.store import RunStore

KINDS: dict[str, dict[str, Any]] = {
    "text": {"metrics": ["word_accuracy", "one_minus_ned"]},
    "number": {"metrics": ["mae", "cs@5"]},
    "binary": {"metrics": ["f1", "accuracy"], "binary": {}},
    "multiclass": {"metrics": ["auroc", "accuracy"], "multiclass": {"classes": ["no", "yes"]}},
    "multilabel": {
        "metrics": ["auroc_mean", "auroc_a", "auroc_b"], "multilabel": {"classes": ["a", "b"]},
    },
}  # fmt: skip


@pytest.fixture(autouse=True)
def _few_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    """An interval of 100 draws: the tests compare intervals, they do not judge them."""
    scorers: tuple[Any, ...] = (score_multiclass, score_multilabel)
    for score in scorers:
        monkeypatch.setitem(score.__kwdefaults__, "resamples", 100)


def protocol(kind: str = "multiclass", groups_by: Any = None, **extra: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "protocol": "protocol/2", "name": "toy/groups", "version": "v1", "title": "Toy",
        "task": "toy/groups", "inputs": {"images": "image"}, "target": "label",
        "prediction": "cls:probs", "preprocessing": "none",
        "groups": {"all": {"title": "All"}},
        "datasets": [{"name": "test", "dataset": "lab/Toy@v1", "split": "test", "group": "all"}],
        **KINDS[kind],
    }  # fmt: skip
    data["primary"] = data["metrics"][0]
    if groups_by is not None:
        data["groups_by"] = groups_by
    return {**data, **extra}


def records(kind: str, n: int, seed: int = 0) -> list[dict[str, Any]]:
    """Predictions that are right more often than not, from two hospitals."""
    rng, out = np.random.default_rng(seed), []
    for i in range(n):
        y = rng.integers(0, 2, 2)
        p = np.clip(0.3 + 0.4 * y + rng.normal(0, 0.3, 2), 0.01, 0.99)
        prediction: Any = [1 - p[1], p[1]]
        label: Any = int(y[1])
        if kind == "text":
            prediction, label = "ab"[int(p[1] > 0.5)], "ab"[y[1]]
        elif kind == "number":
            prediction, label = 20 * float(p[1]), 20 * int(y[1])
        elif kind == "binary":
            prediction = int(p[1] > 0.5)
        elif kind == "multilabel":
            prediction, label = p.tolist(), y.tolist()
        layers = {"hospital": ["north", "south"][int(rng.integers(0, 2))]}
        out.append({"sample_id": f"{i}", "prediction": prediction, "label": label,
                    "layers": layers})  # fmt: skip
    return out


def scored(spec: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    parsed = Protocol.parse(spec)
    scores, _ = score_records(parsed, parsed.datasets[0], rows, cluster=None)
    found: dict[str, Any] = scores.as_dict()
    return found


@pytest.mark.parametrize("kind", KINDS)
def test_a_group_has_the_scores_of_a_run_on_its_samples_alone(kind: str) -> None:
    rows = records(kind, 60)
    found = scored(protocol(kind, [{"layer": "hospital"}], min_group=10), rows)
    by = found.pop("groups_by")["hospital"]
    assert found == scored(protocol(kind), rows)  # the scores of the dataset do not change
    assert list(by["groups"]) == ["north", "south"]
    for name, group in by["groups"].items():
        alone = [r for r in rows if r["layers"]["hospital"] == name]
        assert group["samples"] == len(alone) and group["small"] is False
        assert scored(protocol(kind), alone).items() <= group.items()
    primary = KINDS[kind]["metrics"][0]
    values = {name: group[primary] for name, group in by["groups"].items()}
    worst = (max if kind == "number" else min)(values, key=lambda name: values[name])
    assert by["metric"] == primary
    assert by["worst"] == {"group": worst, "value": values[worst]}
    assert by["gap"] == pytest.approx(max(values.values()) - min(values.values()))
    assert by["mean"] == pytest.approx(np.mean(list(values.values())))
    assert by["left_out"] == []


def test_the_samples_of_each_label_are_counted() -> None:
    for kind, names in {"binary": ["0", "1"], "multiclass": ["no", "yes"]}.items():
        rows = records(kind, 40)
        found = scored(protocol(kind, [{"layer": "hospital"}]), rows)["groups_by"]["hospital"]
        for name, group in found["groups"].items():
            labels = [r["label"] for r in rows if r["layers"]["hospital"] == name]
            assert group["labels"] == {names[0]: labels.count(0), names[1]: labels.count(1)}
    rows = records("multilabel", 40)
    rows[0]["label"] = [None, -1]  # not scored
    found = scored(protocol("multilabel", [{"layer": "hospital"}]), rows)["groups_by"]["hospital"]
    total = {c: sum(g["labels"][c] for g in found["groups"].values()) for c in "ab"}
    assert total == {c: sum(r["label"][k] == 1 for r in rows) for k, c in enumerate("ab")}


@pytest.mark.parametrize("kind", ["multiclass", "number"])
def test_a_group_is_as_large_as_what_the_prefix_found(kind: str) -> None:
    """With `not_found: drop` only the samples that the prefix found are scored."""
    rows = [r | {"found": True} for r in records(kind, 200)]
    for i, row in enumerate(rows):
        row["layers"] = {"hospital": "seen" if i < 80 else "lost"}
        if i >= 85:  # 5 of the 120 samples of `lost` are left
            row |= {"found": False, "prediction": None}
    prefix = {"graph": "g.json", "output": "face", "found": "found", "not_found": "drop"}
    spec = protocol(kind, [{"layer": "hospital"}], min_group=50, prefix=prefix)
    by = scored(spec, rows)["groups_by"]["hospital"]
    lost = by["groups"]["lost"]
    assert (lost["samples"], lost["n"], lost["no_face"]) == (120, 5, 115)
    assert lost["small"] is True and by["groups"]["seen"]["small"] is False
    assert by["worst"]["group"] == "seen" and by["left_out"] == ["lost"]
    if kind == "multiclass":
        assert sum(lost["labels"].values()) == 5


def test_a_shortcut_is_seen_in_the_mean_over_the_groups() -> None:
    """The model reads the hospital, and the disease is common in one of them (model B of the
    issue). The noise is the quantiles of a normal law, so the AUROC has no sampling error."""
    rows: list[dict[str, Any]] = []
    for hospital, label, n in [(1, 1, 40), (1, 0, 760), (2, 1, 440), (2, 0, 360)]:
        for j in range(n):
            noise = NormalDist().inv_cdf((j + 0.5) / n)
            p = float(1 / (1 + np.exp(1 - 0.5 * label - 2.0 * (hospital - 1) - noise)))
            rows.append({"sample_id": str(len(rows)), "prediction": [1 - p, p], "label": label,
                         "layers": {"hospital": hospital}})  # fmt: skip
    found = scored(protocol(groups_by=[{"layer": "hospital"}]), rows)
    by = found["groups_by"]["hospital"]
    assert found["auroc"] == pytest.approx(0.83, abs=0.02)
    assert by["mean"] == pytest.approx(0.64, abs=0.01)
    assert all(len(g["auroc_interval"]) == 2 for g in by["groups"].values())


def test_groups_that_cannot_be_compared_are_visible() -> None:
    rows = records("multiclass", 60)
    for i, row in enumerate(rows):
        row["layers"]["hospital"] = "big" if i < 40 else "one class" if i < 52 else None
    for row in rows[40:52]:
        row["label"] = 0
    rows[59]["layers"]["hospital"] = float("nan")  # no value, in a table of numbers
    rows[58]["layers"]["hospital"] = ""
    found = scored(protocol(groups_by=[{"layer": "hospital"}], min_group=10), rows)
    by = found["groups_by"]["hospital"]
    assert list(by["groups"]) == ["big", "one class", "unknown"]
    assert by["groups"]["one class"]["auroc"] is None  # not 0
    assert by["groups"]["one class"]["accuracy"] is not None
    unknown = by["groups"]["unknown"]
    assert unknown["samples"] == 8 and unknown["small"] is True and unknown["auroc"] is not None
    assert by["left_out"] == ["one class", "unknown"]
    assert by["worst"] == {"group": "big", "value": by["groups"]["big"]["auroc"]}
    assert by["gap"] is None  # one group has no gap
    none = scored(protocol(groups_by=[{"layer": "hospital"}], min_group=50), rows)
    by = none["groups_by"]["hospital"]
    assert by["worst"] is None and by["mean"] is None and by["gap"] is None


def test_a_group_whose_labels_cannot_be_scored_does_not_stop_the_run() -> None:
    """The labels of one group are all in another script, which the normalization removes."""
    rows = records("text", 30)
    for row in rows[20:]:
        row["layers"]["hospital"], row["label"] = "west", "\u0645\u0631\u062d\u0628\u0627"
    found = scored(protocol("text", [{"layer": "hospital"}], min_group=2), rows)
    by = found["groups_by"]["hospital"]
    assert by["groups"]["west"]["word_accuracy"] is None
    problem = by["groups"]["west"]["problem"]  # published by a board: no label of the dataset
    assert "removes every character" in problem and rows[20]["label"] not in problem
    assert by["left_out"] == ["west"] and by["worst"]["group"] in ("north", "south")


def test_names_edges_and_layers_together() -> None:
    rows = records("binary", 12)
    ages = [-1, 0, 17, 17.5, 18, 39, 40, 64, 65, 90, None, 3]
    for i, (row, age) in enumerate(zip(rows, ages, strict=True)):
        row["layers"] = {"age": age, "sex": "FMX"[i % 3]}
    spec = protocol("binary", [
        {"layer": "sex", "values": {"F": "women", "M": "men"}},
        {"layer": "age", "edges": [0, 18, 40, 65]},
        {"layer": ["sex", "age"]},
    ])  # fmt: skip
    found = scored(spec, rows)["groups_by"]
    assert list(found) == ["sex", "age", "sex, age"]
    assert {k: g["samples"] for k, g in found["sex"]["groups"].items()} == {
        "X": 4, "men": 4, "women": 4,
    }  # fmt: skip
    assert {k: g["samples"] for k, g in found["age"]["groups"].items()} == {
        "<0": 1, "0 to <18": 4, "18 to <40": 2, "40 to <65": 2, ">=65": 2, "unknown": 1,
    }  # fmt: skip
    ages_shown = list(found["age"]["groups"])
    assert ages_shown == ["<0", "0 to <18", "18 to <40", "40 to <65", ">=65", "unknown"]
    assert "M, 0" in found["sex, age"]["groups"] and "M, unknown" in found["sex, age"]["groups"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"groups_by": [{"layer": "sex"}, {"layer": "sex"}]}, "'sex' is repeated"),
        ({"groups_by": [{"layer": ["sex", "sex"]}]}, "a layer is repeated"),
        ({"groups_by": [{"layer": "age", "edges": [18, 18]}]}, "edges must increase"),
        ({"groups_by": [{"layer": "age", "edges": [18], "values": {"1": "a"}}]}, "not both"),
        ({"groups_by": [{"layer": ["age", "sex"], "edges": [18]}]}, "one layer"),
        ({"min_group": 20}, "min_group: needs groups_by"),
        ({"groups_by": [{"layer": "sex"}], "min_group": 0}, "min_group"),
    ],
)
def test_wrong_fields_are_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(ProtocolError, match=message):
        Protocol.parse({**protocol(), **change})


def test_a_protocol_written_with_its_defaults_is_read_again() -> None:
    plain = Protocol.parse(protocol())
    assert Protocol.model_validate(plain.model_dump()).identity() == plain.identity()


def test_an_old_protocol_file_takes_no_groups() -> None:
    old = protocol("text", [{"layer": "hospital"}], protocol="protocol/1")
    with pytest.raises(ProtocolError, match=r"groups_by.* need protocol/2"):
        Protocol.parse(old)


def test_values_with_a_comma_do_not_join_two_groups() -> None:
    both = GroupsBy(layer=["city", "sex"])
    one = both.group({"city": "Paris, North", "sex": "F"})
    assert one == '"Paris, North", F' != both.group({"city": "Paris", "sex": "North, F"})
    assert GroupsBy(layer="city").group({"city": "Paris, North"}) == "Paris, North"
    quoted = both.group({"city": 'a, b", "c', "sex": "d, e"})
    assert quoted != both.group({"city": "a, b", "sex": 'c", "d, e'})


def test_a_group_name_stays_on_the_line_of_the_log() -> None:
    rows = [
        {**r, "layers": {"hospital": "north\nrun 1\x1b[2J saved"}} for r in records("binary", 20)
    ]
    spec = Protocol.parse(protocol("binary", [{"layer": "hospital"}], min_group=5))
    _, line = score_records(spec, spec.datasets[0], rows, cluster=None)
    assert "worst north run 1 [2J saved" in line and line.isprintable()


def test_only_the_kinds_with_one_label_per_sample_take_groups() -> None:
    data = protocol(groups_by=[{"layer": "sex"}])
    del data["multiclass"]
    data |= {"metrics": ["dice"], "primary": "dice"}
    with pytest.raises(ProtocolError, match="groups_by: not for segmentation"):
        Protocol.parse(data)


def test_a_protocol_without_groups_keeps_its_identity() -> None:
    plain = Protocol.parse(protocol()).identity()
    assert "groups_by" not in plain and "min_group" not in plain
    with_groups = Protocol.parse(protocol(groups_by=[{"layer": "sex"}]))
    assert with_groups.identity()["groups_by"][0]["layer"] == "sex"
    assert with_groups.layers == {"label", "sex"}


@register_node("groupsbytest.Red@1")
class Red(Node):
    """The probability of `yes` is the red channel."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"probs": Tensor("B", 2, semantic="cls.probs")}
    calls: ClassVar[list[int]] = []

    def forward(self, **inputs: Any) -> dict[str, Any]:
        import torch

        red = inputs["images"][:, 0].float().mean(dim=(1, 2)) / 255
        self.calls.append(len(red))
        return {"probs": torch.stack([1 - red, red], 1)}


TABLE = {  # file: red, label, hospital, age
    "a.png": (250, 1, "north", 30), "b.png": (10, 0, "north", 70), "c.png": (200, 1, "north", 71),
    "d.png": (20, 1, "south", 20), "e.png": (240, 0, "south", None), "f.png": (90, 0, "south", 5),
}  # fmt: skip


def _labels(root: Path, files: list[str]) -> dict[str, dict[str, Any]]:
    names = ("label", "hospital", "age")
    return {f: dict(zip(names, TABLE[Path(f).name][1:], strict=True)) for f in files}


register_labels("groupsbytest.labels", _labels)


@pytest.fixture
def catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    pytest.importorskip("datasets")
    image = pytest.importorskip("PIL.Image")
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "data" / "Toy"
    (copy / "test").mkdir(parents=True)
    for name, (red, *_) in TABLE.items():
        image.new("RGB", (4, 4), color=(red, 0, 0)).save(copy / "test" / name)
    rels = [f"test/{name}" for name in TABLE]
    unstated = {"redistribution": "unstated", "commercial": "unstated"}
    card = DatasetCard.parse({
        "name": "lab/Toy", "version": "v1", "title": "Toy", "tasks": ["toy/groups"],
        "license": {"name": "unknown", "checked": "2026-12-30", **unstated},
        "acquire": {"access": "open", "source": "https://example.org"},
        "governance": {"access": "public", "allowed_uses": ["research"]},
        "samples": {"id": "{path}", "media": {"image": "image"}},
        "layers": {"label": {"type": "cls.label", "scheme": "no or yes"},
                   "hospital": {"type": "cls.label", "scheme": "two hospitals"},
                   "age": {"type": "age.real", "scheme": "years"}},
        "splits": {"test": {"size": len(rels)}},
        "variants": {"folder": {
            "format": "image-folder", "labels": "groupsbytest.labels",
            "columns": {"image": "path", "label": "label", "hospital": "hospital", "age": "age"},
            "splits": {"test": rels}, "files": {rel: sha256_file(copy / rel) for rel in rels},
        }},
    })  # fmt: skip
    root = tmp_path / "catalog"
    card.save(root / "Toy")
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    return root


def model() -> GraphModel:
    return GraphModel({
        "schema": "graph/1", "task": "toy/groups", "inputs": {"images": "image"},
        "nodes": {"m": {"type": "groupsbytest.Red@1", "inputs": {"images": "images"}}},
        "outputs": {"cls:probs": "m:probs"},
    })  # fmt: skip


def test_a_run_and_a_file_of_predictions_give_the_groups(tmp_path: Path, catalog: Path) -> None:
    from tysirai.eval.from_file import score_file

    groups = [{"layer": "hospital"}, {"layer": "age", "edges": [18, 65]}]
    spec = Protocol.parse(protocol(groups_by=groups, min_group=2))
    said: list[str] = []
    run = evaluate(model(), spec, device="cpu", store=RunStore(tmp_path / "runs"),
                   catalogs=[catalog], progress=said.append)  # fmt: skip
    by = run.metrics["datasets"]["test"]["groups_by"]
    assert by["hospital"]["groups"]["north"]["auroc"] == 1.0
    assert by["hospital"]["worst"] == {"group": "south", "value": 0.0}
    assert {k: g["samples"] for k, g in by["age"]["groups"].items()} == {
        "<18": 1, "18 to <65": 2, ">=65": 2, "unknown": 1,
    }  # fmt: skip
    (line,) = [m for m in said if "by hospital" in m]
    assert "worst south 0.0000" in line and "gap 1.0000" in line
    text = (run.path / "predictions" / "test.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(row) for row in text.splitlines()]
    assert rows[0]["layers"] == {"hospital": "north", "age": 30}
    assert rows[4]["layers"] == {"hospital": "south", "age": None}

    file = tmp_path / "predictions.jsonl"
    kept = [{k: r[k] for k in ("sample_id", "prediction")} for r in rows]
    file.write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
    again = score_file(file, spec, store=RunStore(tmp_path / "files"), catalogs=[catalog])
    assert again.metrics["datasets"] == run.metrics["datasets"]


@pytest.mark.parametrize(
    ("groups", "message"),
    [
        ([{"layer": "sex"}], "test: .* has no layer 'sex'"),
        ([{"layer": "hospital", "edges": [1]}], "test: groups_by: .*edges need numbers"),
    ],
)
def test_wrong_layers_stop_the_run_before_the_first_batch(
    tmp_path: Path, catalog: Path, groups: Any, message: str
) -> None:
    from tysirai.eval.from_file import FileScoringError, score_file

    spec = Protocol.parse(protocol(groups_by=groups))
    Red.calls.clear()
    with pytest.raises(EvaluationError, match=message):
        evaluate(model(), spec, device="cpu", store=RunStore(tmp_path / "r"), catalogs=[catalog])
    assert not Red.calls
    file = tmp_path / "predictions.jsonl"
    file.write_text('{"sample_id": "test/a.png", "prediction": [0, 1]}\n', encoding="utf-8")
    with pytest.raises(FileScoringError, match=message):
        score_file(file, spec, store=RunStore(tmp_path / "f"), catalogs=[catalog])
