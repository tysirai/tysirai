"""The per-sample views of the board build (`samples.json`, #423): counts, hardest samples that
cannot tell the label, error types and the confusion of a single-label board."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tysirai.runs.leaderboard.build import _sample_views, hashed_id

ROOT = Path(__file__).parents[2]
NODE = shutil.which("node")


class _Run:
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    def predictions(self, name: str) -> list[dict[str, Any]]:
        return self.records


def _part(**protocol: Any) -> Any:
    entry = SimpleNamespace(name="test", dataset="lab/Set@v1")
    protocol = {"multiclass": None, "vqa": None, "prefix_found": False, **protocol}
    return SimpleNamespace(ref="p", protocol=SimpleNamespace(datasets=[entry], **protocol))


def _models(*runs: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
    return [(f"lab/m{i}@v1", {"p": _Run(r)}) for i, r in enumerate(runs)]


def _cls(sid: str, label: int, *probs: float | None) -> dict[str, Any]:
    return {"sample_id": sid, "label": label, "prediction": None if None in probs else list(probs)}


def test_multiclass_views_list_only_samples_that_keep_the_label_open() -> None:
    part = _part(family="multiclass", multiclass=SimpleNamespace(classes=["a", "b", "c", "d"]))
    m0 = [_cls("s1", 0, 0.9, 0, 0, 0.1), _cls("s2", 3, 0, 1, 0, 0), _cls("s3", 3, 0, 0.6, 0.4, 0)]
    m1 = [_cls("s1", 0, 0.1, 0.9, 0, 0), _cls("s2", 3, None), _cls("s3", 3, 0.6, 0, 0.4, 0)]
    views = _sample_views([part], _models(m0, m1), hashed=False)
    assert views is not None
    test = views["datasets"]["test"]
    assert test["n"] == 3 and test["right"] == [2, 1, 0]
    # s1 is right once; s2 shows b and s3 shows a and b: two labels stay open for both
    assert [h["sample_id"] for h in test["hardest"]] == ["s2", "s3"]
    assert test["hardest"][0]["predictions"] == {"lab/m0@v1": "b", "lab/m1@v1": ""}
    assert views["errors"]["lab/m1@v1"] == {"no_answer": 1, "wrong": 2}
    assert test["confusion"]["lab/m1@v1"][3] == [1, 0, 0, 0, 1]
    assert views["classes"] == ["a", "b", "c", "d"]


def test_a_two_class_board_lists_no_sample() -> None:
    part = _part(family="multiclass", multiclass=SimpleNamespace(classes=["no", "yes"]))
    views = _sample_views([part], _models([_cls("s1", 1, 0.9, 0.1)]), hashed=False)
    assert views is not None and views["datasets"]["test"]["hardest"] == []


def test_vqa_views_list_open_questions_only_with_hashed_ids() -> None:
    part = _part(family="vqa", vqa=SimpleNamespace(kind=None, values={}))
    records = [
        {"sample_id": "q1", "label": "yes", "prediction": "no"},
        {"sample_id": "q2", "label": "liver", "prediction": "lung"},
        {"sample_id": "q3", "label": "liver", "prediction": "Liver"},
        {"sample_id": "q4", "label": "heart", "prediction": None},
    ]
    views = _sample_views([part], _models(records), hashed=True)
    assert views is not None
    hardest = views["datasets"]["test"]["hardest"]
    want = sorted([hashed_id("lab/Set@v1", "q2"), hashed_id("lab/Set@v1", "q4")])
    assert [h["sample_id"] for h in hardest] == want
    assert views["errors"]["lab/m0@v1"] == {"empty": 1, "closed": 1, "open": 1}
    assert views["datasets"]["test"]["right"] == [3, 1]


def test_other_families_have_no_views() -> None:
    assert _sample_views([_part(family="text")], _models([]), hashed=False) is None
    assert _sample_views([_part(family="number")], _models([]), hashed=False) is None


CHECKS = r"""
const assert = require("assert");
globalThis.SPACE = { metric: "accuracy", datasetColumns: [], samplesTitle: "Samples" };
const B = require(process.argv[2]);
const samples = JSON.parse(process.argv[3]);
const rows = [
  { model: "lab/m0", version: "v1", rank: 1 },
  { model: "lab/m1", version: "v1", rank: 2 },
];
assert.strictEqual(B.readByTable(samples, "test").headers[0], "Answered right by");
assert.deepStrictEqual(B.hardestTable(samples, "test").headers.slice(1, 3),
  ["Answered right by", "Most common answer"]);
assert.strictEqual(B.sampleTable(samples, "test", "s2", rows).headers[2], "Answer");
const e = B.errorsTable(samples, rows);
assert.deepStrictEqual(e.headers.slice(2), ["Errors", "No answer", "Wrong class"]);
const counts = e.rows.map((x) => x.slice(2).map((c) => c.text));
assert.deepStrictEqual(counts, [["2", "0", "2"], ["3", "1", "2"]]);
const c = B.confusionTable(samples, "test", "lab/m1@v1");
assert.deepStrictEqual(c.headers, ["Label", "a", "b", "c", "d", "No answer"]);
assert.deepStrictEqual(c.rows[3].map((x) => x.text), ["d", "1", "0", "0", "0", "1"]);
assert.deepStrictEqual(B.confusionTable(samples, "test", "lab/none@v1").rows, []);
// the same counts as a chart: none, one or both models right, and where the middle sample is
const spread = B.distribution(samples, "test");
assert.deepStrictEqual(spread.bars.map((b) => [b.right, b.count]), [[0, 2], [1, 1], [2, 0]]);
assert.deepStrictEqual(spread.facts.map((f) => f.value), ["0.00%", "66.67%", "0 of 2"]);
// the share of samples as a bar, the largest full; the errors and the confusion as shades of a row
const shares = B.readByTable(samples, "test").rows.map((x) => x[2].bar.at);
assert.strictEqual(Math.max(...shares), 1);
assert.deepStrictEqual(e.rows[0].slice(3).map((x) => x.heat), [0, 1]);
const m0 = { "lab/m0@v1": samples.errors["lab/m0@v1"] };  // errors of one type: no shade
const alone = B.errorsTable({ ...samples, errors: m0 }, rows);
assert.deepStrictEqual(alone.rows[0].slice(3).map((x) => x.heat), [undefined, undefined]);
assert.deepStrictEqual(c.rows[3].slice(1).map((x) => x.heat), [0.5, 0, 0, 0, 0.5]);
console.log("ok");
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_board_js_draws_the_views_of_a_single_label_board(tmp_path: Path) -> None:
    part = _part(family="multiclass", multiclass=SimpleNamespace(classes=["a", "b", "c", "d"]))
    m0 = [_cls("s1", 0, 0.9, 0, 0, 0.1), _cls("s2", 3, 0, 1, 0, 0), _cls("s3", 3, 0, 0.6, 0.4, 0)]
    m1 = [_cls("s1", 0, 0.1, 0.9, 0, 0), _cls("s2", 3, None), _cls("s3", 3, 0.6, 0, 0.4, 0)]
    script = tmp_path / "checks.js"
    script.write_text(CHECKS, encoding="utf-8")
    board = ROOT / "boards" / "spaces" / "common" / "board.js"
    views = _sample_views([part], _models(m0, m1), hashed=False)
    result = subprocess.run(
        [str(NODE), str(script), str(board), json.dumps(views)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
