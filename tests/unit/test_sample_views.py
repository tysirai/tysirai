"""Per-sample views of a text board (scripts/sample_views.py) and their tables in board.js."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
_spec = importlib.util.spec_from_file_location("sample_views", ROOT / "scripts" / "sample_views.py")
assert _spec is not None and _spec.loader is not None
sv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sv)
NODE = shutil.which("node")


def _views() -> dict:
    pytest.importorskip("rapidfuzz")
    a, b = "org/A@v1", "org/B@v1"

    def row(sid: str, label: str, pa: str, pb: str) -> tuple:
        right = {a: pa == label, b: pb == label}
        pred = {a: {"text": pa.upper(), "normalized": pa}, b: {"text": pb, "normalized": pb}}
        return (sid, label, right, pred)

    rows = [
        row("s1", "cat", "cat", "cat"),
        row("s2", "dog", "dag", "dog"),  # read by B only: never listed with its readings
        row("s3", "bird", "", "birds"),
        row("s4", "sun", "sn", "sunny"),
        row("s5", "x", "__proto__", "__proto__"),
    ]
    return sv.views([a, b], {"D": rows}, hardest=5)


def test_views_count_and_list_only_samples_that_no_model_reads() -> None:
    v = _views()
    d = v["datasets"]["D"]
    assert d["n"] == 5 and d["right"] == [3, 1, 1]  # read by 0, 1 and 2 models
    assert [h["sample_id"] for h in d["hardest"]] == ["s3", "s4", "s5"]
    assert d["hardest"][0]["predictions"] == {"org/A@v1": "", "org/B@v1": "birds"}
    assert v["errors"]["org/A@v1"] == {
        "empty": 1, "one_character": 2, "shorter": 0, "longer": 1, "other": 0
    }  # fmt: skip
    assert v["errors"]["org/B@v1"] == {
        "empty": 0, "one_character": 1, "shorter": 0, "longer": 2, "other": 0
    }  # fmt: skip
    assert "label" not in json.dumps(v) and 'bird"' not in json.dumps(v)


CHECKS = r"""
const assert = require("assert");
globalThis.SPACE = { metric: "word_accuracy", datasetColumns: [], samplesTitle: "Samples" };
const B = require(process.argv[2]);
const samples = JSON.parse(process.argv[3]);
const rows = [
  { model: "org/B", version: "v1", rank: 1 },
  { model: "org/A", version: "v1", rank: 2 },
];
const r = B.readByTable(samples, "D");
assert.deepStrictEqual(r.rows.map((x) => x[0].text), ["2 of 2", "1 of 2", "0 of 2"]);
assert.strictEqual(r.headers[0], "Read right by");  // the text defaults without `titles`
const h = B.hardestTable(samples, "D");
assert.deepStrictEqual(h.rows.map((x) => x[0].text), ["s3", "s4", "s5"]);
assert.deepStrictEqual([h.rows[2][2].text, h.rows[2][3].text], ["__proto__", "1"]);
assert.strictEqual(h.rows[0][2].text, "(nothing)");  // ties: the empty reading sorts first
const s = B.sampleTable(samples, "D", "s4", rows);
assert.deepStrictEqual(s.rows.map((x) => [x[0].text, x[2].text]), [["1", "sunny"], ["2", "SN"]]);
assert.deepStrictEqual(B.sampleTable(samples, "D", "s2", rows).rows, []);  // not listed
const e = B.errorsTable(samples, rows);
assert.deepStrictEqual(e.rows.map((x) => x[2].text), ["3", "4"]);
console.log("ok");
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_board_js_tables(tmp_path: Path) -> None:
    script = tmp_path / "checks.js"
    script.write_text(CHECKS, encoding="utf-8")
    board = ROOT / "boards" / "spaces" / "common" / "board.js"
    result = subprocess.run(
        [str(NODE), str(script), str(board), json.dumps(_views())],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
