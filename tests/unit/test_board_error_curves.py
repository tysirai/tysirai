"""The error of the models of a single-label board when they leave out the samples they are
least sure of (#965): the numbers in the rows of the build, and the chart of the page."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tysirai.runs.leaderboard.build import _with_curve

SPACES = Path(__file__).parents[2] / "boards" / "spaces"
NODE = shutil.which("node")
RECORDS = [
    # sure and right, sure and wrong, unsure and right, no answer
    {"sample_id": "1", "label": 0, "prediction": [0.9, 0.1]},
    {"sample_id": "2", "label": 0, "prediction": [0.2, 0.8]},
    {"sample_id": "3", "label": 1, "prediction": [0.4, 0.6]},
    {"sample_id": "4", "label": 1, "prediction": None},
]


def _run(records: list[dict[str, Any]] = RECORDS) -> Any:
    return SimpleNamespace(id="r", predictions=lambda name: records)


def _protocol(**more: Any) -> Any:
    given = {"multiclass": SimpleNamespace(classes=["a", "b"]), "prefix_found": False}
    return SimpleNamespace(**given | more)


def test_the_build_adds_the_curve_of_a_run_without_one() -> None:
    scores = {"n": 3, "accuracy": 0.5}
    found = _with_curve(_run(), _protocol(), "X", scores)
    curve = found["error_at_coverage"]
    assert len(curve) == 20 and "error_at_coverage" not in scores
    # 25%, 50%, 75% and 100% of the samples: 1, 2, 3 and 4 of them
    assert [curve[i] for i in (4, 9, 14, 19)] == [0, 0.5, pytest.approx(1 / 3), 0.5]


def test_the_curve_leaves_out_the_samples_that_the_prefix_dropped() -> None:
    """As the scores of the run do (`not_found: drop`)."""
    seen = [{"label": 0, "prediction": [0.9, 0.1], "found": True}] * 60
    lost = [{"label": 0, "prediction": None, "found": False}] * 40
    scores = {"n": 60, "no_face": 40, "accuracy": 1.0}
    drop = _protocol(prefix_found=True)
    assert _with_curve(_run(seen + lost), drop, "X", scores)["error_at_coverage"] == [0] * 20
    kept = _with_curve(_run(seen + lost), _protocol(), "X", scores)  # another `not_found`
    assert kept["error_at_coverage"][-1] == pytest.approx(0.4)
    assert _with_curve(_run(lost), drop, "X", {"n": 0}) == {"n": 0}  # nothing to draw


def test_the_build_keeps_the_curve_of_the_run_and_other_families() -> None:
    own = {"error_at_coverage": [0.5]}
    assert _with_curve(_run(), _protocol(), "X", own) is own
    scores = {"mae": 1.0}
    assert _with_curve(_run(), _protocol(multiclass=None), "X", scores) is scores


BOARD = r"""
const assert = require("assert");
globalThis.SPACE = { metric: "accuracy", datasetColumns: [], samplesTitle: "Samples" };
const B = require(process.argv[2]);
const curve = (last) => Array.from({ length: 20 }, (_, i) => (last * (i + 1)) / 20);
const row = (i, own) => ({ model: `lab/m${i}`, version: "v1", rank: i, datasets: { X: own } });
const all = Array.from({ length: 10 }, (_, i) => row(i + 1, { error_at_coverage: curve(0.2) }));
all.splice(1, 0, row(99, { n: 3 }));  // an older row, without a curve
let c = B.errorCurves(all, all, "X");
assert.strictEqual(c.length, 10);
// the first eight curves of the board have a color each; the others share the grey (0)
assert.deepStrictEqual(c.map((x) => x.slot), [1, 2, 3, 4, 5, 6, 7, 8, 0, 0]);
assert.deepStrictEqual(c[0].points[0], { x: 5, y: 1 });
assert.deepStrictEqual(c[0].points[19], { x: 100, y: 20 });
// a filter does not change the color of a model
c = B.errorCurves(all, all.slice(3, 5), "X");
assert.deepStrictEqual(c.map((x) => [x.model, x.slot]), [["m3", 3], ["m4", 4]]);
assert.deepStrictEqual(B.errorCurves(all, all, "Y"), []);
const t = B.curveTable(c);
assert.deepStrictEqual(t.headers, ["Model", ...c[0].points.map((p) => `${p.x}%`)]);  // every step
assert.deepStrictEqual([t.headers[1], t.headers[2], t.headers[20]], ["5%", "10%", "100%"]);
const shown = [0, 1, 2, 20].map((i) => t.rows[0][i].text);
assert.deepStrictEqual(shown, ["m3", "1.00", "2.00", "20.00"]);
assert.deepStrictEqual(B.curveTable([]), { headers: ["Model"], rows: [] });
assert.deepStrictEqual([0, 0.4, 1.9, 7, 23, 60, 100].map(B.tickStep), [1, 1, 1, 2, 5, 20, 20]);
console.log("ok");
"""


def _node(tmp_path: Path, script: str, *args: Path) -> None:
    file = tmp_path / "checks.js"
    file.write_text(script, encoding="utf-8")
    result = subprocess.run(
        [str(NODE), str(file), *map(str, args)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_board_js_shapes_the_curves(tmp_path: Path) -> None:
    _node(tmp_path, BOARD, SPACES / "common" / "board.js")


PAGE = r"""
const assert = require("assert");
require(process.argv[3]);
globalThis.SPACES = [];
globalThis.Board = require(process.argv[2]);
const els = {};
const node = (tag) => ({
  tag, value: "", textContent: "", hidden: false, children: [], dataset: {}, style: {},
  pick() { this.value ||= this.children[0]?.value ?? ""; },  // a select takes its first option
  replaceChildren(...c) { this.children = c; this.pick(); },
  appendChild(c) { this.children.push(c); this.pick(); return c; },
  setAttribute(k, v) { this[k] = v; },
  addEventListener(type, f) { this["on" + type] = f; },
  getBoundingClientRect: () => ({ left: 0, width: 980 }),
});
globalThis.document = {
  getElementById: (id) => (id === "tab-samples" ? null : (els[id] ||= node(id))),
  createElement: node, createElementNS: (ns, tag) => node(tag), querySelectorAll: () => [],
};
const row = (model, rank, curve) => ({
  rank, model, version: "v1", primary: 0.5, average: {}, groups: {}, complexity: {},
  datasets: { X: { n: 4, ...(curve ? { error_at_coverage: curve } : {}) } },
});
const steps = (f) => Array.from({ length: 20 }, (_, i) => f((i + 1) * 5));
let rows = [row("lab/a", 1, steps((c) => c / 1000)), row("lab/b", 2, steps(() => 0.25))];
globalThis.fetch = async (url) => {
  const body = url.includes("/refs") ? { tags: [] } : url.includes("/revision/") ? { sha: "s" }
    : { protocol: { ref: "p@v1" }, averaged: ["X"], datasets: [] };
  const lines = rows.map((r) => JSON.stringify(r)).join("\n");
  return { ok: true, json: async () => body, text: async () => lines };
};
const { state, start } = require(process.argv[4]);
const text = () => els["curves-legend"].children.map((c) => c.textContent);
(async () => {
  await start();
  assert.strictEqual(els.status.textContent, "");
  assert.strictEqual(els["curves-body"].hidden, false);
  const [svg] = els["curves-plot"].children;
  assert.strictEqual(svg.children.filter((c) => c.tag === "path").length, 2);
  // the legend gives the error on every sample, then the one of the share under the pointer
  assert.match(els["curves-at"].textContent, /100%/);
  assert.deepStrictEqual(text(), ["a: 10.00", "b: 25.00"]);
  svg.onpointermove({ clientX: 0 });  // left of the first point: the first point
  assert.match(els["curves-at"].textContent, / 5%/);
  assert.deepStrictEqual(text(), ["a: 0.50", "b: 25.00"]);
  svg.onpointerleave();
  assert.deepStrictEqual(text(), ["a: 10.00", "b: 25.00"]);
  rows = [row("lab/a", 1)];  // an edition without curves
  els.edition.onchange({ target: { value: "live" } });
  for (let i = 0; i < 20; i++) await new Promise((r) => setImmediate(r));
  assert.strictEqual(els["curves-body"].hidden, true);
  console.log("ok");
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_page_draws_the_curves(tmp_path: Path) -> None:
    common = SPACES / "common"
    args = (common / "board.js", SPACES / "brain" / "config.js", common / "app.js")
    _node(tmp_path, PAGE, *args)


@pytest.mark.parametrize("space", ["brain", "histo", "retina"])
def test_the_pages_of_single_label_boards_have_the_chart(space: str) -> None:
    page = (SPACES / space / "index.html").read_text(encoding="utf-8")
    assert '<div id="curves-body" hidden>' in page
    for part in ("curves-at", "curves-legend", "curves-plot", "curves-table"):
        assert f'id="{part}"' in page
