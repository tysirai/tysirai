"""boards/spaces/common/app.js with a fake page and a fetch answering in a chosen order (#429)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

SPACES = Path(__file__).parents[2] / "boards" / "spaces"
NODE = shutil.which("node")

CHECKS = r"""
const assert = require("assert");
require(process.argv[3]);  // the medical VQA settings: two boards
globalThis.Board = require(process.argv[2]);
const [rad, slake] = globalThis.SPACES;

const els = {};
const node = () => ({
  value: "", textContent: "", hidden: false, disabled: false, children: [], dataset: {},
  // a select takes the value of its first option when it has none of its options
  pick() {
    if (!this.children.some((c) => c.value === this.value)) {
      this.value = this.children[0]?.value ?? "";
    }
  },
  replaceChildren(...c) { this.children = c; this.pick(); },
  appendChild(c) { this.children.push(c); this.pick(); return c; },
  setAttribute(k, v) { this[k] = v; },
  addEventListener(type, f) { this["on" + type] = f; },
  focus() {},
});
globalThis.document = {
  // a page without a Samples tab
  getElementById: (id) => (id === "tab-samples" ? null : (els[id] ||= node())),
  createElement: node, createElementNS: node, querySelectorAll: () => [],
};

const pending = [];  // the requests not answered yet
globalThis.fetch = (url, { signal } = {}) => new Promise((resolve, reject) => {
  pending.push({ url, resolve });
  signal?.addEventListener("abort", () => reject(new Error("aborted")));
});
const tick = () => new Promise((r) => setImmediate(r));
const settle = async () => { for (let i = 0; i < 10; i++) await tick(); };
const reply = (body) => ({ ok: true, json: async () => body, text: async () => body });
const repo = (space) => space.resultsRepo;
async function answer(part, body, status = 200) {
  await settle();
  const i = pending.findIndex((p) => p.url.includes(part));
  assert.ok(i >= 0, `no request for ${part} in ${pending.map((p) => p.url)}`);
  const [p] = pending.splice(i, 1);
  p.resolve(status === 200 ? reply(body) : { ok: false, status });
  await settle();
}
const board = (space) => ({
  schema: "board-results/2", protocol: { ref: "medvqa/p@v1" }, averaged: ["X"],
  datasets: [{ name: "X", card: "tysirai/X@v1", group: "test", averaged: true }],
  spec: { name: "toy", title: space.title, primary: { metric: "exact_match" } },
  statistics: { confidence: 0.95, resamples: 10, seed: 0 },
});
const row = (model) => ({
  rank: 1, model, primary: 0.5, average: { exact_match: 0.5 },
  groups: { test: { exact_match: 0.5 } },
  datasets: { X: { n: 1, exact_match: 0.5 } },
  complexity: { parameters: null, flops: null, weights_bytes: null },
  training: null, test_overlap: null,
});
// the revision, then both files (the live edition is the main branch)
async function serve(space, sha, models, edition = "main") {
  await answer(`${repo(space)}/revision/${edition}`, { sha });
  await answer(`${repo(space)}/resolve/${sha}/board.json`, board(space));
  const lines = models.map((m) => JSON.stringify(row(m))).join("\n");
  await answer(`${repo(space)}/resolve/${sha}/results.jsonl`, lines);
}
const shown = () => state.rows.map((r) => r.model).join(",");  // RAD rows: a; SLAKE rows: b, c
const options = () => els.edition.children.map((c) => c.textContent);
const edition = (name) => {  // the Edition selector: its value changes, then the event
  els.edition.value = name;
  return els.edition.onchange({ target: { value: name } });
};
const choose = (i) => {  // the Board selector
  els.board.value = String(i);
  return els.board.onchange({ target: { value: String(i) } });
};

const { state, start } = require(process.argv[4]);
(async () => {
  // the first board loads
  start();
  assert.strictEqual(els.edition.disabled, true);  // no list yet
  await answer(`${repo(rad)}/refs`, { tags: [{ name: "2026.1" }] });
  assert.strictEqual(els.edition.disabled, false);
  await serve(rad, "r1", ["a"]);
  assert.strictEqual(shown(), "a");
  assert.strictEqual(els.status.textContent, "");

  // 1. a late reply after a switch: an edition of RAD is loading when SLAKE is chosen
  edition("2026.1");
  choose(1);
  assert.strictEqual(shown(), "");  // the rows of RAD are off the page at once
  assert.strictEqual(els.edition.disabled, true);
  await answer(`${repo(slake)}/refs`, { tags: [{ name: "2026.2" }] });
  await serve(slake, "s1", ["b"]);
  await answer(`${repo(rad)}/revision/2026.1`, { sha: "r2" });  // late
  assert.ok(!pending.some((p) => p.url.includes("r2")), "files of the old board requested");
  assert.strictEqual(shown(), "b");
  assert.ok(options().includes("2026.2") && !options().includes("2026.1"));

  // 2. an edition change during a switch is ignored: the selector is off until the list is in
  choose(0);
  edition("2026.2");  // an edition of SLAKE, while the list of RAD loads
  await answer(`${repo(rad)}/refs`, { tags: [{ name: "2026.1" }] });
  await serve(rad, "r1", ["a"]);
  assert.ok(!pending.some((p) => p.url.includes("2026.2")), "edition of the other board requested");
  assert.strictEqual(shown(), "a");
  choose(1);
  await answer(`${repo(slake)}/refs`, { tags: [{ name: "2026.2" }] });
  await serve(slake, "s1", ["b"]);

  // 3. a switch and back before the replies: the late list of the other board is dropped
  choose(0);
  choose(1);
  await answer(`${repo(slake)}/refs`, { tags: [{ name: "2026.2" }] });
  await serve(slake, "s1", ["b", "c"]);
  await answer(`${repo(rad)}/refs`, { tags: [{ name: "2099.9" }] });  // late
  assert.ok(!options().includes("2099.9"), "editions of the old board shown");
  assert.ok(!pending.length, `requests of the old board: ${pending.map((p) => p.url)}`);
  assert.strictEqual(shown(), "b,c");

  // 4. a failed edition of the board shown keeps what is shown
  edition("2026.2");
  await answer(`${repo(slake)}/revision/2026.2`, null, 500);
  assert.strictEqual(shown(), "b,c");
  assert.strictEqual(els.edition.value, "live");
  assert.match(els.status.textContent, /2026\.2 could not be loaded \(HTTP 500\); showing live/);

  // 5. a failed board shows no rows and stays selected
  choose(0);
  await answer(`${repo(rad)}/refs`, { tags: [] });
  await answer(`${repo(rad)}/revision/main`, null, 503);
  assert.strictEqual(shown(), "");
  assert.strictEqual(els.board.value, "0");
  assert.deepStrictEqual(els["board-table"].children, []);
  assert.match(els.status.textContent, /The board VQA-RAD could not be loaded \(HTTP 503\)/);

  for (const id of ["type", "family", "regime", "every", "dataset", "x-axis", "y-axis"]) {
    els[id].onchange({ target: { value: "", checked: true } });  // no board: nothing to draw
  }

  // 6. a failed list of editions: live only, with a note
  choose(1);
  await answer(`${repo(slake)}/refs`, null, 500);
  await serve(slake, "s1", ["b"]);
  assert.strictEqual(shown(), "b");
  assert.deepStrictEqual(options(), ["live"]);
  assert.match(els.status.textContent, /The list of editions could not be loaded \(HTTP 500\)/);

  // 7. a request with no reply ends with an error, not "Loading..." for ever
  const wait = globalThis.setTimeout;
  globalThis.setTimeout = (f) => wait(f, 0);  // the timeout of fetchOk at once
  choose(0);  // the list of editions times out (live only), then the revision of live
  for (let i = 0; i < 100 && els.status.textContent === "Loading..."; i++) {
    await new Promise((r) => wait(r, 5));  // real time: a timer of 0 ms waits 1 ms in Node
  }
  globalThis.setTimeout = wait;
  pending.length = 0;
  assert.deepStrictEqual(options(), ["live"]);
  const timeout = /The board VQA-RAD could not be loaded \(no reply in 30 s\)/;
  assert.match(els.status.textContent, timeout);
  console.log("ok");
})().catch((e) => { console.error(e); process.exit(1); });
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_board_and_edition_changes_in_any_order(tmp_path: Path) -> None:
    script = tmp_path / "checks.js"
    script.write_text(CHECKS, encoding="utf-8")
    common = SPACES / "common"
    args = [common / "board.js", SPACES / "medvqa" / "config.js", common / "app.js"]
    result = subprocess.run(
        [str(NODE), str(script), *map(str, args)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


# the harness of CHECKS, with an address that names a board and an edition
LINKS = (
    CHECKS.split("const { state, start }")[0]
    + r"""
const hash = "#board=SLAKE+%28English%29&edition=2026.2";
globalThis.location = { hash, pathname: "/", search: "" };
const written = [];
globalThis.history = { replaceState: (s, t, url) => written.push(url) };
const { state, start } = require(process.argv[4]);
(async () => {
  start();
  assert.strictEqual(els.board.value, "1");  // the board of the address, not the first
  await answer(`${repo(slake)}/refs`, { tags: [{ name: "2026.2" }, { name: "2026.1" }] });
  assert.strictEqual(els.edition.value, "2026.2");
  await serve(slake, "s2", ["b"], "2026.2");  // the edition of the address, not live
  assert.strictEqual(state.edition, "2026.2");
  assert.strictEqual(written.at(-1), "#board=SLAKE+%28English%29&edition=2026.2");
  edition("live");  // a change writes the address again; live is the default, not written
  await serve(slake, "s1", ["b"]);
  assert.strictEqual(written.at(-1), "#board=SLAKE+%28English%29");
  choose(0);  // the address is used once: a board change shows the live edition
  await answer(`${repo(rad)}/refs`, { tags: [{ name: "2026.2" }] });
  await serve(rad, "r1", ["a"]);
  assert.strictEqual(written.at(-1), "#board=VQA-RAD");
  console.log("ok");
})().catch((e) => { console.error(e); process.exit(1); });
"""
)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_address_names_the_board_and_the_edition(tmp_path: Path) -> None:
    script = tmp_path / "links.js"
    script.write_text(LINKS, encoding="utf-8")
    common = SPACES / "common"
    args = [common / "board.js", SPACES / "medvqa" / "config.js", common / "app.js"]
    result = subprocess.run(
        [str(NODE), str(script), *map(str, args)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
