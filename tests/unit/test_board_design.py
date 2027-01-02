"""How the board pages show their values: the table, the chart of the Analysis tab, the notes."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

SPACES = Path(__file__).parents[2] / "boards" / "spaces"
COMMON = SPACES / "common"
NODE = shutil.which("node")
PAGES = sorted(p.parent.name for p in SPACES.glob("*/index.html"))

DATA = r"""
const assert = require("assert");
globalThis.SPACE = { metric: "accuracy", primaryTitle: "Accuracy", averageColumns: [] };
const B = require(process.argv[2]);
const board = { averaged: ["X"], statistics: { confidence: 0.95 } };
const row = (i, primary, ci) => ({
  rank: i, rank_group: i, model: `lab/m${i}`, type: "vlm", primary, ci, average: {}, groups: {},
  datasets: { X: {} },
});
const three = [row(1, 0.9, [0.8, 1]), row(2, 0.6, [0.5, 0.7]), row(3, 0.5, null)];
const t = B.table(board, three, false);
// the score is next to the name, so a phone shows both
const first = ["Rank", "Group", "Model", "Accuracy", "95% CI", "Type"];
assert.deepStrictEqual(t.headers.slice(0, 6), first);
assert.deepStrictEqual([t.ties, t.score], ["Group", "Accuracy"]);
// the bar of a score starts at 0; a full bar is the best end of an interval on the board
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} is not ${b}`);
const bars = t.rows.map((r) => r[3].bar);
assert.deepStrictEqual(bars[0], { low: 0.8, high: 1, at: 0.9 });
assert.deepStrictEqual(bars[2], { low: 0.5, high: 0.5, at: 0.5 });  // no interval
assert.deepStrictEqual(t.rows[0][4], { text: "80.00 to 100.00", value: 80 });
// a best score of 60% fills the bar too
const weak = [row(1, 0.5, [0.4, 0.6]), row(2, 0.3, [0.2, 0.36])];
const [top, under] = B.table(board, weak, false).rows.map((r) => r[3].bar);
assert.strictEqual(top.high, 1);
near(top.at, 0.5 / 0.6);
near(under.at, 0.5);
// a filter does not change the scale: it is the one of the whole board
assert.deepStrictEqual(B.table(board, [weak[1]], false, weak).rows[0][3].bar, under);
// for an error in years the smallest is the best, so its bar is the longest
globalThis.SPACE.lowerIsBetter = true;
const [young, old] = B.table(board, [row(1, 4, [3, 5]), row(2, 8, [6, 10])], false)
  .rows.map((r) => r[3].bar);
assert.deepStrictEqual(young, { low: 0.6, high: 1, at: 0.75 });
assert.deepStrictEqual([old.low, old.at, old.high], [0.3, 0.375, 0.5]);
// an error of zero is the best there is: a full bar, and the others by their distance to it
const [exact, off] = B.table(board, [row(1, 0, [0, 1]), row(2, 2, [1, 4])], false)
  .rows.map((r) => r[3].bar);
assert.deepStrictEqual(exact, { low: 0.75, high: 1, at: 1 });
assert.deepStrictEqual(off, { low: 0, high: 0.75, at: 0.5 });
delete globalThis.SPACE.lowerIsBetter;
const plain = B.table({ averaged: ["X"] }, [{ ...row(1, 0.9), rank_group: undefined }], false);
assert.strictEqual(plain.ties, null);  // a board without statistics has no groups

// a card has every value of the row, the score first and no empty value
const full = {
  ...row(2, 0.6, [0.5, 0.7]), rank_group: 2, arxiv: "2101.1", complexity: { parameters: 5e6 },
  licenses: { weights: "mit" }, training: ["lab/A"],
};
const rows = [row(1, 0.9, [0.8, 1]), full, { ...row(null, 0.95, null), rank_group: null }];
const [best, second, open] = B.modelCards(board, rows, rows, false);
assert.deepStrictEqual([best.name.text, best.rank.text, best.score.text], ["m1", "1", "90.00"]);
assert.ok(best.leads && !second.leads && !open.leads);
assert.strictEqual(best.gap, "");
assert.strictEqual(second.gap, "30.00 behind the first");
assert.strictEqual(open.gap, "");  // no rank: no place behind the first
assert.deepStrictEqual(second.facts.map(([k, c]) => [k, c.text]), [
  ["Group", "2"], ["Parameters (M)", "5.00"]]);
assert.deepStrictEqual(second.more.map(([k, c]) => [k, c.text]), [
  ["Paper", "arXiv:2101.1"], ["License", "mit"], ["Training data", "A"]]);
const [alone] = B.modelCards(board, rows, [full], false);
assert.strictEqual(alone.gap, "30.00 behind the first");  // of the board, also with a filter
const [tied] = B.modelCards(board, rows, [{ ...full, rank_group: 1 }], false);
assert.strictEqual(tied.gap, "30.00 behind the first, not significant");

// the advanced filters: name, license, size, year and the first group
const list = [
  { ...row(1, 0.9), model: "lab/Alpha", year: 2025, licenses: { weights: "mit" },
    complexity: { parameters: 5e6 } },
  { ...row(2, 0.8), model: "lab/beta", year: 2021, complexity: { parameters: 5e9 } },
  { ...row(3, 0.7), model: "lab/gamma", complexity: { parameters: null } },
];
const kept = (more) => B.filterRows(list, "all", "all", "all", more).map((r) => r.rank);
assert.deepStrictEqual(kept({}), [1, 2, 3]);
assert.deepStrictEqual(kept({ query: " ALPHA " }), [1]);
assert.deepStrictEqual(kept({ query: "lab" }), [], "the name, not the organization");
assert.deepStrictEqual(kept({ license: "mit" }), [1]);
assert.deepStrictEqual(kept({ maxParams: 1e8 }), [1]);  // an unknown size is not known to fit
assert.deepStrictEqual(kept({ since: 2022 }), [1]);
assert.deepStrictEqual(kept({ leaders: true }), [1]);
assert.deepStrictEqual(kept({ query: "", license: "", maxParams: 0, since: 0 }), [1, 2, 3]);
// only choices that can change the table are offered
const offered = { licenses: ["mit"], sizes: [1e7, 1e8, 1e9], years: [2025] };
assert.deepStrictEqual(B.choices(list), offered);
assert.deepStrictEqual(B.choices([list[2]]), { licenses: [], sizes: [], years: [] });

// the numbers of the header
assert.deepStrictEqual(B.headline(board, three).map((s) => [s.title, s.value, s.note]),
  [["Models", "3", ""], ["Test sets", "1", ""], ["Best Accuracy", "90.00", "m1"]]);

// a board of several protocols counts them, not the folds of a protocol
const protocols = { ...board, protocols: [{ ref: "a@v1" }, { ref: "b@v1" }] };
assert.strictEqual(B.headline(protocols, three)[1].value, "2");

// a test set: a bar for the ranking value, on the scale of all rows. The number of samples is a
// column unless every row has the one that the facts of the test set give
globalThis.SPACE.datasetColumns = [{ key: "accuracy", title: "Accuracy" }];
globalThis.SPACE.samplesTitle = "Samples";
const on = (i, accuracy, n) => ({ ...row(i, accuracy), datasets: { X: { accuracy, n } } });
const both = [on(1, 0.5, 100), on(2, 0.25, 100)];
const set = B.datasetTable(both, "X", both, 100);
assert.deepStrictEqual([set.score, set.hide], ["Accuracy", "Samples"]);
assert.deepStrictEqual(set.rows.map((r) => r[2].bar.at), [1, 0.5]);
assert.strictEqual(B.datasetTable([both[1]], "X", both).rows[0][2].bar.at, 0.5);
const hidden = (rows, total) => B.datasetTable(rows, "X", both, total).hide;
assert.strictEqual(hidden([both[0], on(2, 0.25, 99)], 100), undefined);
assert.strictEqual(hidden([on(1, 0.5, 98)], 100), undefined);  // one model, fewer images scored
assert.strictEqual(hidden(both, undefined), undefined);  // an edition without the facts

// the unit is written once on the y axis, also when the title has it
assert.strictEqual(B.axisTitle("Classic"), "Classic (%)");
assert.strictEqual(B.axisTitle("Kappa (%)"), "Kappa (%)");
// a table of errors by group: each value shaded against the largest
const errors = { headers: ["Model", "a", "b", "c"], rows: [[
  { text: "m" }, { text: "2 (3)", value: 2 }, { text: "4 (1)", value: 4 }, { text: "(0)" }]] };
const shades = B.shaded(errors).rows[0].map((c) => c.heat);
assert.deepStrictEqual(shades, [undefined, 0.5, 1, undefined]);

// a handful of lines, also for the thousands of samples of a chart of counts
for (const most of [3, 103, 1240, 33402]) assert.ok(most / B.countStep(most) <= 8, String(most));
assert.deepStrictEqual([1, 9, 103, 1240].map(B.countStep), [1, 2, 20, 500]);

const a = B.axis([2, 33000], true);  // four orders of magnitude: a tick for each
assert.deepStrictEqual(a.ticks, [1, 10, 100, 1000, 10000]);
assert.ok(a.at(2) > 0 && a.at(33000) < 1);
near(a.at(1000) - a.at(100), a.at(100) - a.at(10));
assert.deepStrictEqual(B.axis([20, 400], true).ticks, [20, 50, 100, 200, 500]);
assert.ok(B.axis([86, 90], true).ticks.length >= 2);  // a short range has ticks too
assert.deepStrictEqual(B.axis([2017, 2019]).ticks, [2017, 2018, 2019]);  // no half years
assert.ok(B.axis([0, 33000]).lo >= 0);  // no negative size
const { ticks } = B.axis([0, 5], true);  // zero has no logarithm
assert.ok(ticks.length > 1 && ticks.every(Number.isFinite), String(ticks));
assert.ok(B.axis([7]).ticks.length >= 1);
assert.deepStrictEqual([0.5, 20, 10000].map((v) => B.tickText(v)), ["0.5", "20", "10,000"]);
assert.strictEqual(B.tickText(2019, true), "2019");  // a year

// names: beside the point, on a free side, or none
const at = (x, y) => ({ x, y, width: 50 });
const box = { left: 0, right: 200, top: 0, bottom: 100 };
assert.deepStrictEqual(B.labelSides([at(20, 50)], box), ["right"]);
assert.deepStrictEqual(B.labelSides([at(180, 50)], box), ["left"]);
const crowd = B.labelSides(Array.from({ length: 9 }, (_, i) => at(100 + i, 50)), box);
assert.ok(crowd.includes("right") && crowd.includes("left") && crowd.includes(null));
console.log("ok");
"""

SETS = r"""
const assert = require("assert");
require(process.argv[3]);
const B = require(process.argv[2]);
const entry = (name, group, samples, license, commercial, year, more) => ({ name, group, samples,
  license, commercial, year, card: `lab/${name}@v1`, title: `${name} images`, split: "test",
  averaged: true, redistribution: "unstated", source: "https://x.org/a", paper: "", ...more });
const board = { datasets: [
  entry("SVT", "classic", 647, "unknown", "unstated", 2011, { paper: "Wang, End-to-End, ICCV" }),
  entry("IIIT5K", "classic", 3000, "CC-BY-4.0", "allowed", 2012),
  entry("COCO", "harder", 13697, "unknown", "forbidden", 2016),
  entry("curve", "harder", null, "unknown", "unstated", null),
] };
const sets = B.testSets(board);
const names = (filter) => B.filterSets(sets, filter).map((s) => s["Test set"].text);
const all = ["SVT", "IIIT5K", "COCO", "curve"];
assert.deepStrictEqual(names({}), all);  // no filter: all, in the order of the board
// the text is looked for in the name, the title and the paper; every word has to be there
assert.deepStrictEqual(names({ query: " svt " }), ["SVT"]);
assert.deepStrictEqual(names({ query: "iccv wang" }), ["SVT"]);
assert.deepStrictEqual(names({ query: "images" }), all);
assert.deepStrictEqual(names({ query: "wang coco" }), []);
assert.deepStrictEqual(names({ group: "Harder" }), ["COCO", "curve"]);
assert.deepStrictEqual(names({ license: "unknown" }), ["SVT", "COCO", "curve"]);
assert.deepStrictEqual(names({ commercial: "not stated", license: "unknown" }), ["SVT", "curve"]);
// a size holds its lower end, and not a test set of unknown size
assert.deepStrictEqual(names({ size: "1000" }), ["IIIT5K"]);
assert.deepStrictEqual(names({ size: "0" }), ["SVT"]);
assert.deepStrictEqual(names({ size: "10000" }), ["COCO"]);
// what is not known is last in both directions
assert.deepStrictEqual(names({ order: "most" }), ["COCO", "IIIT5K", "SVT", "curve"]);
assert.deepStrictEqual(names({ order: "fewest" }), ["SVT", "IIIT5K", "COCO", "curve"]);
assert.deepStrictEqual(names({ order: "newest" }), ["COCO", "IIIT5K", "SVT", "curve"]);
assert.deepStrictEqual(names({ order: "name" }), ["COCO", "curve", "IIIT5K", "SVT"]);
// a filter is offered when it has a choice
const choices = B.setChoices(sets);
assert.deepStrictEqual(choices.license,
  [["CC-BY-4.0", "CC-BY-4.0 (1)"], ["unknown", "unknown (3)"]]);
assert.deepStrictEqual(choices.size.map(([value]) => value), ["0", "1000", "10000"]);
assert.ok(choices.size.every(([, text]) => text.endsWith(" (1)")));
const one = B.setChoices(sets.slice(0, 1));
assert.deepStrictEqual(one, { group: [], license: [], commercial: [], size: [] });
console.log("ok");
"""

PAGE = r"""
const assert = require("assert");
require(process.argv[3]);
globalThis.SPACES = [];
globalThis.Board = require(process.argv[2]);
const els = {};
const node = (tag) => ({
  tag, value: "", textContent: "", hidden: false, children: [], dataset: {},
  pick() { this.value ||= this.children[0]?.value ?? ""; },
  replaceChildren(...c) { this.children = c; this.pick(); },
  appendChild(c) { this.children.push(c); this.pick(); return c; },
  setAttribute(k, v) { this[k] = v; },
  addEventListener(type, f) { this["on" + type] = f; },
  querySelectorAll: () => [],
});
const views = ["table", "cards"].map((value) => ({ ...node("input"), value }));
const notes = ["\u2020", "\u2021"].map((mark) => ({ dataset: { mark }, hidden: false }));
let samplesTab = null;
globalThis.document = {
  getElementById: (id) => (id === "tab-samples" ? samplesTab : (els[id] ||= node(id))),
  createElement: node, createElementNS: (ns, tag) => node(tag),
  querySelectorAll: (q) => (q === "[data-mark]" ? notes : q === "[name=view]" ? views : []),
};
const row = (i, group, more) => ({
  rank: i, rank_group: group, model: `lab/m${i}`, version: "v1", primary: 1 - i / 10,
  ci: [0.9 - i / 10, 1 - i / 10], average: {}, groups: {}, datasets: { X: { n: 4 } },
  complexity: { parameters: 10 ** (5 + i) }, ...more,
  datasets: { X: { n: 4, [globalThis.SPACE.metric]: 1 - i / 10 } },
});
const rows = [row(1, 1), row(2, 1), row(3, 2, { test_overlap: true }), row(4, 3)];
globalThis.fetch = async (url) => {
  const body = url.includes("/refs") ? { tags: [] } : url.includes("/revision/") ? { sha: "s" }
    : { protocol: { ref: "p@v1" }, averaged: ["X"], datasets: [{ name: "X", card: "lab/X@v1",
      title: "Set X", split: "test", samples: 4, averaged: true, paper: "P", license: "MIT",
      redistribution: "allowed", commercial: "forbidden", source: "https://x.org/a" }],
      statistics: { confidence: 0.95 } };
  const lines = rows.map((r) => JSON.stringify(r)).join("\n");
  return { ok: true, json: async () => body, text: async () => lines };
};
const { state, start } = require(process.argv[4]);
const table = () => els["board-table"].children[0];
const classes = () => table().children[1].children.map((tr) => tr.class || "");
const sort = (name) => table().children[0].children[0].children
  .map((th) => th.children[0]).find((b) => b.textContent === name).onclick();
(async () => {
  await start();
  assert.strictEqual(els.status.textContent, "");
  // the first group, which holds no significant difference, and a line before each other group
  assert.deepStrictEqual(classes(), ["leaders", "leaders", "next-group", "next-group"]);
  sort("Model");
  assert.deepStrictEqual(classes(), ["", "", "", ""]);  // another order has no groups
  sort("Rank");
  assert.deepStrictEqual(classes(), ["leaders", "leaders", "next-group", "next-group"]);
  const [dagger, double] = notes;
  assert.deepStrictEqual([dagger.hidden, double.hidden], [false, true]);  // only the marks in use
  // the cards take the place of the table, with the same rows
  const view = (value) => views.find((v) => v.value === value).onchange();
  view("cards");
  assert.deepStrictEqual([els["board-table"].hidden, els["board-cards"].hidden], [true, false]);
  assert.strictEqual(els["board-cards"].children.length, 4);
  view("table");
  assert.deepStrictEqual([els["board-table"].hidden, els["board-cards"].hidden], [false, true]);
  assert.strictEqual(els["board-table"]["aria-busy"], "false");  // the results are in
  assert.strictEqual(els.stats.children.length, 3);
  // a column without any value takes no room
  const ths = () => table().children[0].children[0].children;
  const headers = () => ths().map((th) => th.children[0].textContent);
  assert.ok(headers().includes("Parameters (M)") && !headers().includes("License"));
  // a search narrows the table, says how many are left, and can be cleared
  const shownRows = () => table().children[1].children.length;
  const shownNames = () => table().children[1].children
    .map((tr) => tr.children.find((td) => td.dataset.header === "Model").children[0].textContent);
  const search = (text) => { els.search.value = text; els.search.oninput(); };
  search("m2");
  // typing does not draw the bars and cards from zero again
  const still = ["board-table", "board-cards"].map((id) => els[id].dataset.sorted);
  assert.deepStrictEqual(still, ["1", "1"]);
  assert.deepStrictEqual([shownNames(), els.count.textContent], [["m2"], "1 of 4 models"]);
  assert.strictEqual(els.reset.hidden, false);
  search("nothing like this");
  assert.deepStrictEqual([shownRows(), els.count.textContent], [0, "0 of 4 models"]);
  assert.strictEqual(els["board-cards"].children[0].class, "empty");  // the cards say it too
  els.reset.onclick();
  assert.deepStrictEqual([shownRows(), els.search.value, els.reset.hidden], [4, "", true]);
  // the other choices are behind "More filters", with the number of those in use
  els.params.onchange({ target: { value: "10000000" } });
  assert.deepStrictEqual([shownNames(), els["active-count"].textContent], [["m1", "m2"], "(1)"]);
  els.leaders.onchange({ target: { checked: true } });
  assert.strictEqual(els["active-count"].textContent, "(2)");
  els.reset.onclick();
  assert.deepStrictEqual([shownRows(), els["active-count"].textContent], [4, ""]);
  const inside = (n) => [n, ...n.children.flatMap(inside)];
  const within = (id) => inside(els[id]);
  // the test set chosen: its facts above the table, a bar in it and no column of equal counts
  assert.ok(within("dataset-facts").some((c) => c.tag === "dd" && c.textContent === "4"));
  assert.ok(within("dataset-table").some((c) => c.class === "bar"));
  const sorts = within("dataset-table").filter((c) => c.class === "sort");
  const setHeads = sorts.map((c) => c.textContent);
  assert.ok(setHeads.includes("Model") && !setHeads.some((h) => /^(Samples|Images)$/.test(h)));
  // a card per test set
  const sets = within("datasets-table").filter((c) => c.class === "set-card");
  assert.strictEqual(sets.length, 1);
  assert.ok(inside(sets[0]).some((c) => c.textContent === "Set X"));
  assert.strictEqual(els["sets-filters"].hidden, true);  // nothing to choose from one test set
  // several test sets can be browsed: a filter narrows the cards, says how many are left
  const more = { name: "Y", card: "lab/Y@v1", title: "Set Y", split: "test", samples: 9000,
    averaged: true, license: "CC0", redistribution: "allowed", commercial: "allowed", group: "g" };
  state.board.datasets.push(more);
  els.reset.onclick();
  assert.strictEqual(els["sets-filters"].hidden, false);
  const cards = () => within("datasets-table").filter((c) => c.class === "set-card")
    .map((c) => inside(c).find((x) => x.tag === "a").textContent);
  const heads = () => within("datasets-table").filter((c) => c.tag === "h3").length;
  const count = () => els["sets-count"].textContent;
  assert.deepStrictEqual([cards(), heads(), count()], [["X", "Y"], 2, "2 test sets"]);
  const choose = (id, on, value) => { els[id].value = value; els[id]["on" + on](); };
  choose("sets-search", "input", "set y");
  assert.deepStrictEqual([cards(), count()], [["Y"], "1 of 2 test sets"]);
  assert.strictEqual(els["sets-reset"].hidden, false);
  assert.strictEqual(shownRows(), 4);  // the models are not filtered by it
  choose("sets-license", "change", "MIT");
  assert.deepStrictEqual(cards(), []);
  assert.ok(within("datasets-table").some((c) => /No test set matches/.test(c.textContent)));
  els["sets-reset"].onclick();
  assert.deepStrictEqual(cards(), ["X", "Y"]);
  assert.deepStrictEqual([els["sets-search"].value, els["sets-reset"].hidden], ["", true]);
  choose("sets-order", "change", "most");  // one list, so each card says its group
  assert.deepStrictEqual([cards(), heads()], [["Y", "X"], 0]);
  assert.ok(within("datasets-table").some((c) => c.tag === "dt" && c.textContent === "Group"));
  choose("sets-order", "change", "");
  state.board.datasets.pop();
  els.reset.onclick();
  assert.ok(/Higher is better/.test(els["plot-hint"].textContent));
  const [svg] = els.plot.children.filter((c) => c.tag === "svg");
  const names = svg.children.filter((c) => /^label/.test(c.class));
  assert.strictEqual(svg.children.filter((c) => /^dot /.test(c.class)).length, 4);
  assert.strictEqual(names.length, 4);  // every name is there: a hidden one is shown on its point
  // right after its point, which the style needs to show it
  const before = (n) => svg.children[svg.children.indexOf(n) - 1];
  for (const name of names) assert.match(before(name).class, /^dot /);
  // two models of the same name have the color of their own type
  const [one, two] = state.rows;
  Object.assign(two, { model: "other/m1", type: "vlm" });
  one.type = "specialized";
  els.reset.onclick();
  const dots = els.plot.children.find((c) => c.tag === "svg").children
    .filter((c) => /^dot /.test(c.class)).map((c) => c.class);
  assert.notStrictEqual(dots[0], dots[1]);
  assert.ok(svg.children.some((c) => /log scale/.test(c.textContent)));
  // the samples by the number of models that are right: a column per number, and a summary
  samplesTab = node("section");
  state.samples = { models: ["lab/m1@v1", "lab/m2@v1"], errors: {}, classes: [], types: [],
    datasets: { X: { n: 4, right: [1, 0, 3], hardest: [], confusion: {} } } };
  els.reset.onclick();
  const columns = within("samples-distribution").filter((c) => c.class === "column");
  assert.strictEqual(columns.length, 2);  // no column for a number without samples
  const tip = "2 of 2 models: 3 samples (75.00%)";
  assert.ok(within("samples-distribution").some((c) => c.textContent === tip));
  assert.ok(within("samples-summary").some((c) => c.tag === "dd" && c.textContent === "75.00%"));
  // a test set without listed samples says so, and does not speak of filters
  const said = (id) => within(id).map((c) => c.textContent).join(" ");
  for (const id of ["samples-hardest", "samples-sample-table"]) {
    assert.ok(/No sample/.test(said(id)) && !/filters/.test(said(id)), said(id));
  }
  // a board that does not load leaves nothing of the last one, its notes neither
  assert.strictEqual(dagger.hidden, false);
  globalThis.fetch = async () => { throw new Error("offline"); };
  globalThis.SPACE = { ...globalThis.SPACE, title: "Other" };  // another board is selected
  els.edition.onchange({ target: { value: "live" } });
  for (let i = 0; i < 20; i++) await new Promise((r) => setImmediate(r));
  assert.match(els.status.textContent, /could not be loaded/);
  assert.deepStrictEqual([els["board-table"].children.length, dagger.hidden], [0, true]);
  console.log("ok");
})().catch((e) => { console.error(e); process.exit(1); });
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
def test_the_table_and_the_axes(tmp_path: Path) -> None:
    _node(tmp_path, DATA, COMMON / "board.js")


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_page_marks_the_groups_and_shows_the_notes_in_use(tmp_path: Path) -> None:
    _node(tmp_path, PAGE, COMMON / "board.js", SPACES / "brain" / "config.js", COMMON / "app.js")


def test_the_test_sets_can_be_searched_filtered_and_sorted(tmp_path: Path) -> None:
    _node(tmp_path, SETS, COMMON / "board.js", SPACES / "str" / "config.js")


@pytest.mark.parametrize("space", PAGES)
def test_every_page_can_browse_its_test_sets(space: str) -> None:
    html = (SPACES / space / "index.html").read_text(encoding="utf-8")
    tab = html[html.index('id="tab-datasets"') : html.index('id="tab-analysis"')]
    assert re.search(r'<div id="sets-filters"[^>]* role="search"[^>]* hidden>', tab)
    for name in ["search", "order", "count", "reset"]:
        assert f'id="sets-{name}"' in tab
    for name in ["group", "license", "commercial", "size"]:
        assert f'id="sets-{name}"' in tab and f'id="sets-{name}-control" hidden' in tab


def test_a_hidden_name_of_the_chart_is_shown_on_its_point() -> None:
    style = (COMMON / "style.css").read_text(encoding="utf-8")
    assert re.search(r"#plot \.label-hidden \{[^}]*visibility: hidden", style)
    assert re.search(r"#plot \.dot:hover \+ \.label \{[^}]*visibility: visible", style)


@pytest.mark.parametrize("card", [".model-card", ".sets .set-card"])
def test_a_card_is_a_link_with_a_line_on_hover(card: str) -> None:
    """The link of the title covers the card; what has its own action in the card is over it."""
    style = (COMMON / "style.css").read_text(encoding="utf-8")
    rules: dict[str, str] = {}
    for names, body in re.findall(r"^ *([^{}@/]+?) \{([^{}]*)\}", style, re.M):
        for name in re.split(r", (?![^(]*\))", names):  # not the comma in :is(h3, h4)
            rules[name] = rules.get(name, "") + body
    cover = rules[f"{card} :is(h3, h4) a::after"]
    assert "position: absolute" in cover and "inset: 0" in cover
    assert "z-index: 1" in rules[f"{card} :is(dd a, summary)"]
    assert "scaleX(0)" in rules[f"{card}::before"]
    assert "scaleX(1)" in rules[f"{card}:hover::before"]
    # a click leaves the focus on the card, so only the focus of the keyboard shows the line
    assert f"{card}:focus-within::before" not in rules
    assert "scaleX(1)" in rules[f"{card}:has(a:focus-visible)::before"]
    assert not any("border-top:" in b for n, b in rules.items() if n == card)


@pytest.mark.parametrize("space", PAGES)
def test_every_page_starts_with_a_short_text(space: str) -> None:
    """The table comes soon on a phone: the details of the boards are in a part that opens."""
    page = (SPACES / space / "index.html").read_text(encoding="utf-8")
    intro = re.search(r'<p class="intro">(.*?)</p>', page, re.S)
    assert intro and len(re.sub(r"<[^>]+>", "", intro[1]).split()) <= 40
    assert '<details class="more">' in page
    assert '<header class="hero">' in page and 'id="stats"' in page
    assert 'role="search"' in page and '<details id="more-filters"' in page
    for part in ('id="dataset-facts"', 'id="plot-hint"', '<ol class="steps">', '<div class="cta">'):
        assert part in page, part
    assert '<div id="datasets-table" class="datasets">' in page
    # every tab but the ranking starts with a title and a line that says what it shows
    for tab in re.findall(r'<section id="tab-(\w+)".*?</section>', page, re.S):
        part = page[page.index(f'<section id="tab-{tab}"') :].split("</section>")[0]
        if tab != "board":
            assert re.search(r'<div class="section-head">\s*<div>\s*<h2>[^<]+</h2>\s*<p', part), tab
    if 'id="tab-samples"' in page:
        assert 'id="samples-distribution"' in page and 'id="samples-summary"' in page
    assert page.count('type="radio" name="view"') == 2 and 'id="board-cards"' in page
    if "not medical devices" in page:
        assert "not medical devices" in intro[1]  # a warning is not hidden
    for mark in re.findall(r"<p[^>]*>\s*&([dD]agger);", page):
        assert f'<p data-mark="&{mark};">' in page
