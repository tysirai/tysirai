"""`tysirai runs combine` (#961): the mean of the predictions of several runs, as a run."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.data.loaders import register_labels
from tysirai.eval.from_file import score_file
from tysirai.eval.protocol import load_protocol
from tysirai.hosts.integrity import sha256_file
from tysirai.runs.combine import CombineError, combine_runs, join_folds
from tysirai.runs.compare import CompareError, compare_runs
from tysirai.runs.store import Run, RunStore, canonical_hash, run_id, write_json

pytest.importorskip("scipy")
pytest.importorskip("sklearn")

N = 40
NAMES = [f"test/{i:02d}.png" for i in range(N)]
PREFIX = {"graph": "prefixes/crop.json", "output": "faces", "found": "found"}
KINDS: dict[str, dict[str, Any]] = {
    "single": {"metrics": ["accuracy", "auroc"], "multiclass": {"classes": ["a", "b", "c"]}},
    "many": {"metrics": ["auroc_mean"], "multilabel": {"classes": ["a", "b"]}},
    "number": {"metrics": ["mae"]},
    "classes": {"metrics": ["class_accuracy"], "classes": [0, 10]},
    "yesno": {"metrics": ["accuracy", "f1"], "binary": {}},
    "patients": {"metrics": ["accuracy"], "multiclass": {"classes": ["a", "b", "c"]}},
    "faces": {
        "metrics": ["accuracy"], "multiclass": {"classes": ["a", "b", "c"]}, "prefix": PREFIX,
    },
    "folds": {
        "metrics": ["mae"], "prefix": PREFIX,
        "datasets": [
            {"name": n, "dataset": "lab/Toy@v1", "split": "test", "group": "all"}
            for n in ("fold0", "fold1")
        ],
    },
}  # fmt: skip


def _labels(root: Path, files: list[str]) -> dict[str, dict[str, Any]]:
    return {f: {"label": int(Path(f).stem) % 3} for f in files}


register_labels("combinetest.labels", _labels)


@pytest.fixture(autouse=True)
def few_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    """An interval of 100 draws for multi-label scores: no test judges it."""
    from tysirai.eval.metrics import multilabel

    monkeypatch.setitem(multilabel.score_multilabel.__kwdefaults__, "resamples", 100)


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RunStore:
    """An empty run store, a dataset with a local copy, and one protocol per kind."""
    pytest.importorskip("datasets")
    image = pytest.importorskip("PIL.Image")
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "data" / "Toy"
    (copy / "test").mkdir(parents=True)
    for i, name in enumerate(NAMES):
        image.new("RGB", (2, 2), color=(i, 0, 0)).save(copy / name)
    unstated = {"redistribution": "unstated", "commercial": "unstated"}
    card = DatasetCard.parse({
        "name": "lab/Toy", "version": "v1", "title": "Toy", "tasks": ["toy/kinds"],
        "license": {"name": "unknown", "checked": "2026-12-30", **unstated},
        "acquire": {"access": "open", "source": "https://example.org"},
        "governance": {"access": "public", "allowed_uses": ["research"]},
        "samples": {"id": "{path}", "media": {"image": "image"}},
        "layers": {"label": {"type": "cls.label", "scheme": "three"}},
        "splits": {"test": {"size": N}},
        "variants": {"folder": {
            "format": "image-folder", "labels": "combinetest.labels",
            "columns": {"image": "path", "label": "label"},
            "splits": {"test": NAMES}, "files": {n: sha256_file(copy / n) for n in NAMES},
        }},
    })  # fmt: skip
    core = tmp_path / "core"
    (core / "protocols" / "toy").mkdir(parents=True)
    (core / "catalog.yaml").write_text("schema: catalog/1\n", encoding="utf-8")
    card.save(core / "datasets" / "Toy")
    for kind, fields in KINDS.items():
        data = {
            "protocol": "protocol/2", "name": f"toy/{kind}", "version": "v1", "title": "Toy",
            "task": "toy/kinds", "inputs": {"images": "image"}, "target": "label",
            "prediction": "out:y", "preprocessing": "none", "primary": fields["metrics"][0],
            "groups": {"all": {"title": "All"}},
            "datasets": [
                {"name": "T", "dataset": "lab/Toy@v1", "split": "test", "group": "all"}
            ],
            **fields,
        }  # fmt: skip
        (core / "protocols" / "toy" / f"{kind}-v1.yaml").write_text(
            yaml.safe_dump(data), encoding="utf-8"
        )
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + core.as_posix())
    monkeypatch.setenv("TYSIRAI_RUNS", str(tmp_path / "runs"))
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    return RunStore()


def _probs(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = np.exp(rng.normal(size=(N, 3)) + 1.2 * np.eye(3)[np.arange(N) % 3])
    return e / e.sum(1, keepdims=True)


@pytest.fixture
def scored(store: RunStore, tmp_path: Path) -> Callable[..., Run]:
    """A run of the single-label protocol, from its predictions (`None`: no answer)."""

    def make(name: str, probs: Any, kind: str = "single") -> Run:
        file = tmp_path / f"{name}.jsonl"
        rows = [
            {"sample_id": n, "prediction": None if p is None else [float(v) for v in p]}
            for n, p in zip(NAMES, probs, strict=True)
        ]
        file.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        return score_file(file, f"toy/{kind}@v1", name=name, store=store)

    return make


def _made(
    store: RunStore, kind: str, name: str, records: list[dict[str, Any]],
    prefix: str | None = None, on: str = "T", **more: Any,
) -> Run:  # fmt: skip
    """A run of any kind, written to the store as `evaluate` does; `on` is its dataset."""
    from tysirai.eval.scorers import score_records

    protocol = load_protocol(f"toy/{kind}@v1")
    protocol = protocol.subset([on]) if len(protocol.datasets) > 1 else protocol
    identity: dict[str, Any] = {
        "model": {"weights": name},
        "protocol": {"ref": protocol.ref, "sha256": canonical_hash(protocol.identity())},
        "data": [{"name": on, "dataset": "lab/Toy@v1", "card_sha256": "c"}],
        "limit": None, "tysirai": "0", **more,
    }  # fmt: skip
    if prefix is not None:
        identity["protocol"]["prefix"] = prefix
    rid = run_id(identity)
    work = store.partial(rid)
    text = "".join(json.dumps(r) + "\n" for r in records)
    (work / "predictions" / f"{on}.jsonl").write_text(text, encoding="utf-8")
    scores = {on: score_records(protocol, protocol.datasets[0], records)[0]}
    datasets = {n: s.as_dict() for n, s in scores.items()}
    averages = protocol.averages(scores)
    write_json(work / "metrics.json", {"datasets": datasets, "averages": averages})
    record = {"run": "run/1", "identity": identity, "protocol": protocol.ref,
              "model": {"name": name}}  # fmt: skip
    return store.complete(rid, record)


def _rows(predictions: Any, labels: Any, **fields: Any) -> list[dict[str, Any]]:
    return [
        {"sample_id": f"{i:02d}", "prediction": p, "label": y,
         **{k: v[i] for k, v in fields.items()}}
        for i, (p, y) in enumerate(zip(predictions, labels, strict=True))
    ]  # fmt: skip


def test_the_scores_are_those_of_a_file_with_the_means(scored: Any, store: RunStore) -> None:
    p, q = _probs(0), _probs(1)
    a, b = scored("a", p), scored("b", q)
    run = combine_runs([a, b], store=store, name="both")
    assert run.metrics == scored("mean", (p + q) / 2).metrics
    weighted = combine_runs([a, b], weights=[1, 3], store=store)
    want = scored("weighted", (p + 3 * q) / 4).metrics["datasets"]["T"]
    found = weighted.metrics["datasets"]["T"]
    assert found["auroc"] == pytest.approx(want["auroc"])
    assert np.array([r["prediction"] for r in weighted.predictions("T")]) == pytest.approx(
        (p + 3 * q) / 4
    )


def test_a_copy_of_the_same_predictions_changes_nothing(scored: Any, store: RunStore) -> None:
    a, copy = scored("a", _probs(0)), scored("copy", _probs(0))
    assert a.id != copy.id
    assert combine_runs([a, copy], store=store).metrics == a.metrics


def test_the_order_of_the_runs_does_not_count(scored: Any, store: RunStore) -> None:
    a, b, c = (scored(str(k), _probs(k)) for k in range(3))
    first = combine_runs([a, b, c], weights=[1, 2, 3], store=store)
    again = combine_runs([c, a, b], weights=[6, 2, 4], store=store)
    assert again.id == first.id and again.reused  # the same weights, times two
    assert combine_runs([a, b, c], store=store).id != first.id


def test_the_run_names_its_members(scored: Any, store: RunStore) -> None:
    a, b = scored("a", _probs(0)), scored("b", _probs(1))
    run = combine_runs([a, b], weights=[1, 2], store=store, name="both")
    assert store.get(run.id) is not None  # its files and its id are checked
    record = run.record
    assert record["model"] == {"name": "both"}
    assert record["identity"]["model"] is None
    members = {m["id"]: m for m in record["combined"]["members"]}
    assert members[a.id]["weight"] == 1 and members[b.id]["weight"] == 2
    assert members[a.id]["model"] == "a"
    assert record["combined"]["missing"] == "none"
    assert record["identity"]["data"] == a.record["identity"]["data"]


def test_a_missing_answer(scored: Any, store: RunStore) -> None:
    p, q = _probs(0), _probs(1)
    a = scored("a", [None, None, *p[2:]])
    b = scored("b", [None, *q[1:]])
    run = combine_runs([a, b], store=store)
    rows = run.predictions("T")
    assert [r["prediction"] for r in rows[:2]] == [None, None]
    assert run.metrics["datasets"]["T"]["failures"] == 2
    assert run.record["combined"]["datasets"]["T"] == {"samples": N, "incomplete": 2, "missing": 2}
    others = combine_runs([a, b], missing="others", weights=[5, 1], store=store)
    rows = others.predictions("T")
    assert rows[0]["prediction"] is None
    assert rows[1]["prediction"] == pytest.approx(q[1])
    assert rows[2]["prediction"] == pytest.approx((5 * p[2] + q[2]) / 6)
    assert others.record["combined"]["datasets"]["T"]["missing"] == 1
    assert others.id != run.id


def test_multilabel_and_number_runs(store: RunStore) -> None:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, (N, 2)).tolist()
    p, q = rng.uniform(size=(2, N, 2))
    runs = [_made(store, "many", str(k), _rows(v.tolist(), labels)) for k, v in enumerate((p, q))]
    rows = combine_runs(runs, store=store).predictions("T")
    assert np.array([r["prediction"] for r in rows]) == pytest.approx((p + q) / 2)
    assert rows[3]["label"] == labels[3]

    ages = [float(v) for v in range(N)]
    more = {"label_std": [2.0] * N, "layers": [{"sex": "F"}] * N}
    x = _made(store, "number", "x", _rows([v + 2 for v in ages], ages, **more))
    y = _made(store, "number", "y", _rows([v - 4 for v in ages], ages, **more))
    run = combine_runs([x, y], store=store)
    assert run.metrics["datasets"]["T"]["mae"] == pytest.approx(1)  # better than 2 and 4
    row = run.predictions("T")[0]
    assert row["label_std"] == 2.0 and row["layers"] == {"sex": "F"}


def test_a_label_that_is_not_scored_is_the_same_label(store: RunStore) -> None:
    labels: list[list[float]] = [[float(i % 2), float(i % 3 == 0)] for i in range(N)]
    labels[4] = [float("nan"), 1.0]
    rows = _rows([[0.4, 0.3]] * N, labels)
    runs = [_made(store, "many", name, rows) for name in "ab"]
    assert combine_runs(runs, store=store).record["combined"]["datasets"]["T"]["missing"] == 0


@pytest.mark.parametrize(
    ("missing", "found", "value"), [("none", False, None), ("others", True, 7)]
)
def test_a_face_that_one_run_did_not_find(
    store: RunStore, missing: Any, found: bool, value: float | None
) -> None:
    ages = [5.0] * N
    x = _made(
        store,
        "number",
        "x",
        _rows([None, *[5.0] * (N - 1)], ages, found=[False] + [True] * (N - 1)),
    )
    y = _made(store, "number", "y", _rows([7.0] * N, ages, found=[True] * N))
    row = combine_runs([x, y], missing=missing, store=store).predictions("T")[0]
    assert row["found"] is found and row["prediction"] == value


def test_runs_that_have_no_mean_are_refused(store: RunStore) -> None:
    labels = [i % 2 for i in range(N)]
    for kind, word in {"yesno": "binary", "classes": "class numbers"}.items():
        runs = [_made(store, kind, n, _rows(labels, labels)) for n in "ab"]
        with pytest.raises(CombineError, match=word):
            combine_runs(runs, store=store)
    many = [[1, 0], [0, 1]] * (N // 2)
    logits = _made(store, "many", "logits", _rows([[4.0, -3.0]] * N, many))
    fine = _made(store, "many", "fine", _rows([[0.4, 0.3]] * N, many))
    with pytest.raises(CombineError, match=f"run {logits.id} .*T.* not probabilities"):
        combine_runs([logits, fine], store=store)


def test_all_problems_are_in_one_message(scored: Any, store: RunStore) -> None:
    a = scored("a", _probs(0))
    labels = [i % 2 for i in range(N)]
    other = _made(store, "yesno", "o", _rows(labels, labels))
    data = _made(store, "patients", "d", _rows([[1, 0, 0]] * N, labels), data=[{"name": "T"}])
    with pytest.raises(CombineError) as caught:
        combine_runs([a, other, data], store=store)
    assert len(caught.value.errors) == 2
    base = _rows([[1.0, 0, 0]] * N, labels)
    # the first run given is the one that the others are compared with, whatever the ids are
    first = _made(store, "patients", "1", base)
    short = _made(store, "patients", "2", base[1:])
    changed = _made(store, "patients", "3", [{**base[0], "label": 2}, *base[1:]])
    with pytest.raises(CombineError) as caught:
        combine_runs([first, short, changed], store=store)
    text = str(caught.value)
    assert "other samples" in text and "other labels" in text and len(caught.value.errors) == 2


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"weights": [1]}, "2 runs and 1 weights"),
        ({"weights": [1, 0]}, "above 0"),
        ({"weights": [1, float("nan")]}, "above 0"),
        ({"weights": [1e-300, 1e300]}, "at most 1e\\+09 times"),
        ({"missing": "zero"}, "missing"),
    ],
)
def test_wrong_options(scored: Any, store: RunStore, change: Any, message: str) -> None:
    runs = [scored("a", _probs(0)), scored("b", _probs(1))]
    with pytest.raises(CombineError, match=message):
        combine_runs(runs, store=store, **change)
    with pytest.raises(CombineError, match="two or more"):
        combine_runs(runs[:1], store=store)
    with pytest.raises(CombineError, match="twice"):
        combine_runs([runs[0], runs[0]], store=store)


def test_a_board_does_not_take_it(scored: Any, store: RunStore) -> None:
    from tysirai.runs.leaderboard import build

    run = combine_runs([scored("a", _probs(0)), scored("b", _probs(1))], store=store, name="m")
    found, why = build._choose("m", None, [run], "toy/single@v1", [])  # type: ignore[arg-type]
    assert found is None and why is not None and "combines" in why


def test_scipy_is_named_when_it_is_missing(
    scored: Any, store: RunStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai import service

    runs = [scored("a", _probs(0)), scored("b", _probs(1))]
    monkeypatch.setitem(sys.modules, "scipy.stats", None)
    with pytest.raises(service.ServiceError, match="tysirai\\[report\\]"):
        service.runs_combine([r.id for r in runs])


def test_the_command(scored: Any, store: RunStore) -> None:
    from tysirai.cli.main import app

    a, b = scored("a", _probs(0)), scored("b", _probs(1))
    command = ["runs", "combine", a.id, b.id, "--name", "both"]
    done = CliRunner().invoke(app, [*command, "--json"])
    assert done.exit_code == 0, done.output
    found = json.loads(done.stdout)
    values = {m["id"]: m["value"] for m in found["members"]}
    assert values == {r.id: r.metrics["datasets"]["T"]["accuracy"] for r in (a, b)}
    assert found["metric"] == "accuracy" and found["best"] == max(values, key=lambda k: values[k])
    assert len(found["datasets"]["T"]["accuracy_interval"]) == 2
    assert found["interval"] == found["datasets"]["T"]["accuracy_interval"]
    assert all(len(m["interval"]) == 2 for m in found["members"])
    to_best = found["to_best"]
    assert to_best["difference"] == pytest.approx(found["value"] - max(values.values()))
    assert len(to_best["interval"]) == 2
    shown = CliRunner().invoke(app, command)
    assert shown.exit_code == 0 and "both" in shown.output and "best member" in shown.output
    wrong = CliRunner().invoke(app, ["runs", "combine", a.id, "0" * 16])
    assert wrong.exit_code != 0 and "no run" in wrong.output
    wrong = CliRunner().invoke(app, ["runs", "combine", a.id, b.id, "--weights", "1,x"])
    assert wrong.exit_code != 0 and "numbers" in wrong.output


def test_what_belongs_to_one_model_is_not_in_the_mean() -> None:
    from tysirai.runs.combine import _mean_records

    own = {"sample_id": "a", "label": 1, "cut": True, "mass": 0.9, "first": "A"}
    tables = [[{**own, "prediction": [0.2, 0.8]}], [{**own, "prediction": [0.4, 0.6]}]]
    (made,), _ = _mean_records(tables, [1, 1], "refuse")
    assert made == {"sample_id": "a", "label": 1, "prediction": pytest.approx([0.3, 0.7])}


def _prefix(run: Run) -> str | None:
    found: str | None = run.record["identity"]["protocol"].get("prefix")
    return found


def _fold(store: RunStore, k: int, prefix: str | None, off: float = 1.0) -> Run:
    rows = _rows([5.0 + off] * N, [5.0] * N, found=[True] * N)
    return _made(store, "folds", f"m{k}-{off}", rows, prefix=prefix, on=f"fold{k}")


def test_joined_folds_keep_the_prefix_of_their_runs(store: RunStore) -> None:
    joined = join_folds([_fold(store, 0, "p1"), _fold(store, 1, "p1")], store=store)
    assert _prefix(joined) == "p1"
    other = join_folds([_fold(store, 0, "p1", 2.0), _fold(store, 1, "p1", 2.0)], store=store)
    found = compare_runs([other, joined], resamples=100)
    assert found["pairs"][0]["difference"] == pytest.approx(1.0)
    assert "protocol.prefix" not in [d["field"] for d in found["differences"]]


def test_folds_with_other_prefixes_are_refused(store: RunStore) -> None:
    with pytest.raises(CombineError, match="different prefix graphs"):
        join_folds([_fold(store, 0, "p1"), _fold(store, 1, "p2")], store=store)
    # the prefix of one fold is not known, so that of the result is not either
    assert _prefix(join_folds([_fold(store, 0, "p1"), _fold(store, 1, None)], store=store)) is None


def test_a_prediction_file_has_no_known_prefix(scored: Any, store: RunStore) -> None:
    """The comparison says so; it does not take the protocol for another one."""
    file = scored("file", _probs(1), "faces")
    rows = [
        {**r, "prediction": [float(v) for v in p], "found": True}
        for r, p in zip(file.predictions("T"), _probs(2), strict=True)
    ]
    data = file.record["identity"]["data"]
    run = _made(store, "faces", "x", rows, prefix="p1", data=data)

    def prefixes(*runs: Run) -> list[Any]:
        found = compare_runs(runs, resamples=100)["differences"]
        return [d["values"] for d in found if d["field"] == "protocol.prefix"]

    assert prefixes(run, file) == [{run.id: ["p1"], file.id: ["unknown"]}]
    second = scored("second", _probs(3), "faces")
    assert prefixes(file, second) == [{file.id: ["unknown"], second.id: ["unknown"]}]
    same = _made(store, "faces", "y", rows, prefix="p1", data=data)
    assert prefixes(run, same) == []
    other = _made(store, "faces", "z", rows, prefix="p2", data=data)
    with pytest.raises(CompareError, match="another copy of the protocol"):
        compare_runs([run, other])
    with pytest.raises(CompareError, match="another copy of the protocol"):
        compare_runs([file, run, other])  # also when the prefix of the first is not known
    plain = [scored(f"plain{k}", _probs(k)) for k in range(2)]
    assert prefixes(*plain) == []  # the protocol has no prefix

    assert _prefix(combine_runs([run, same], store=store)) == "p1"
    mixed = [combine_runs(pair, store=store) for pair in ([run, file], [file, run])]
    assert mixed[0].id == mixed[1].id and _prefix(mixed[0]) is None
    # no face in the first image: not scored, whichever of the two has the first id
    for name in "abcd":
        rows[0] |= {"prediction": None, "found": False}
        lost = _made(store, "faces", name, rows, prefix="p1", data=data)
        mean = combine_runs([lost, file], store=store).predictions("T")
        assert mean[0]["found"] is False and mean[0]["prediction"] is None
        assert all(r["found"] for r in mean[1:])
        others = combine_runs([lost, file], store=store, missing="others")
        assert [r["found"] for r in others.predictions("T")] == [r["found"] for r in mean]
        assert others.metrics["datasets"]["T"]["n"] == len(rows) - 1
