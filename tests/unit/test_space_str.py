"""The STR Space (boards/spaces/str): its card, and the data logic of board.js run with Node
with the STR settings (config.js). board.js and app.js are shared, in boards/spaces/common."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

SPACE = Path(__file__).parents[2] / "boards" / "spaces" / "str"
COMMON = SPACE.parent / "common"
NODE = shutil.which("node")

CHECKS = r"""
const assert = require("assert");
require(process.argv[3]);  // the settings, before board.js
const B = require(process.argv[2]);
const board = { protocol: { ref: "str/benchmark@v1" }, averaged: ["IIIT5K", "SVHN"] };
const row = (rank, model, iiit, svhn, extra = {}) => ({
  rank, model, primary: (iiit + svhn) / 2,
  average: { word_accuracy: (iiit + svhn) / 2, one_minus_ned: 0.85 },
  groups: { u14m: { word_accuracy: 0.3 }, classic: { word_accuracy: iiit } },
  datasets: {
    "incomplete-ori": { n: 1495, word_accuracy: 0.5, one_minus_ned: 0.7 },
    SVHN: { n: 26032, word_accuracy: svhn, one_minus_ned: 0.8 },
    IIIT5K: { n: 3000, word_accuracy: iiit, one_minus_ned: 0.9 },
  },
  complexity: { parameters: 8331301, flops: 1410287616, weights_bytes: 2 ** 25 },
  year: 2017, arxiv: "1507.05717", paper: "CRNN",
  licenses: { code: "MIT", weights: "MIT", training_data: "unknown" }, ...extra,
});
const rows = [row(1, "tysirai/A-STR", 0.9, 0.5), row(2, "tysirai/B-STR", 0.8, 0.6)];

assert.deepStrictEqual(
  B.editions(["2026.1", "2027.1", "2026.10", "2026.2", "v1", "draft"]),
  ["live", "2027.1", "2026.10", "2026.2", "2026.1"]);
assert.strictEqual(B.revision("live"), "main");
assert.ok(B.fileUrl("2026.1", "board.json").endsWith(
  "/datasets/tysirai/STR-Leaderboard-results/resolve/2026.1/board.json"));
assert.ok(B.revisionUrl("live").endsWith(
  "/api/datasets/tysirai/STR-Leaderboard-results/revision/main"));

const t = B.table(board, rows, false);
assert.deepStrictEqual(t.headers.slice(0, 5), ["Rank", "Model", "Average", "Classic", "Union14M"]);
const first = Object.fromEntries(t.headers.map((h, i) => [h, t.rows[0][i]]));
assert.deepStrictEqual(first.Model,
  { text: "A-STR", href: "https://huggingface.co/tysirai/A-STR" });
assert.strictEqual(first.Average.text, "70.00");
assert.strictEqual(first["Parameters (M)"].value, 8.33);
assert.strictEqual(first["Size (MB)"].text, "32.00");
assert.strictEqual(first.Paper.href, "https://arxiv.org/abs/1507.05717");
assert.strictEqual(first.License.text, "MIT");

const every = B.table(board, rows, true);
assert.deepStrictEqual(every.headers.slice(5, 8), ["IIIT5K", "SVHN", "incomplete-ori"]);

const d = B.datasetTable(rows, "SVHN");
assert.deepStrictEqual(d.rows.map((r) => r[1].text), ["B-STR", "A-STR"]);
assert.strictEqual(d.rows[0][4].text, "26032");
assert.strictEqual(d.rows[0][5].value, 2);

const p = B.points([...rows, row(3, "tysirai/C-STR", 0.1, 0.1, { year: null })], "Year", "Classic");
assert.deepStrictEqual(p[0], { model: "A-STR", x: 2017, y: 90 });
assert.strictEqual(p.length, 2);
assert.deepStrictEqual(B.yAxes(rows), ["Average", "Classic", "Union14M"]);

const noArxiv = B.table(board, [row(1, "tysirai/A-STR", 0.5, 0.5,
  { arxiv: null, paper: "[CITATION NEEDED]" })], false);
assert.strictEqual(noArxiv.rows[0][noArxiv.headers.indexOf("Paper")].text, "");

const parsed = B.parseJsonl(rows.slice().reverse().map((r) => JSON.stringify(r)).join("\n") + "\n");
assert.deepStrictEqual(parsed.map((r) => r.rank), [1, 2]);
assert.ok(B.summary(board, rows, "2026.1").endsWith("(snapshot 2026.1)."));
assert.strictEqual(B.ciHeader(board, rows), null);  // board-results/1: no statistics

const board2 = { ...board, statistics: { confidence: 0.95, resamples: 1000, seed: 0 } };
const rows2 = [
  row(1, "tysirai/A-STR", 0.9, 0.5, { rank_group: 1, ci: [0.69, 0.71] }),
  row(2, "tysirai/B-STR", 0.8, 0.6, { rank_group: 1, ci: [0.6812, 0.7188] }),
];
const t2 = B.table(board2, rows2, false);
assert.deepStrictEqual(t2.headers.slice(0, 5), ["Rank", "Group", "Model", "Average", "95% CI"]);
assert.deepStrictEqual(t2.rows[1][1], { text: "1", value: 1 });
assert.deepStrictEqual(t2.rows[1][4], { text: "68.12 to 71.88", value: 68.12 });
const none = B.table(board2, [row(1, "tysirai/A-STR", 1, 1, { rank_group: 1, ci: null })], false);
assert.strictEqual(none.headers[4], "95% CI");
assert.strictEqual(none.rows[0][4].text, "no error seen");
assert.ok(B.summary(board2, rows2, "live").endsWith("first row of the group (paired bootstrap)."));
assert.ok(B.ASCENDING.includes("Group"));

const typed = [
  row(1, "tysirai/A-STR", 0.9, 0.5, { type: "specialized" }),
  row(2, "tysirai/Qwen-VL", 0.8, 0.6, { type: "vlm" }),
];
assert.deepStrictEqual(B.types(typed), ["specialized", "vlm"]);
assert.deepStrictEqual(B.types(rows), ["specialized"]);  // rows without type: specialized
assert.deepStrictEqual(B.filterRows(typed, "vlm").map((r) => r.rank), [2]);
assert.strictEqual(B.filterRows(typed, B.ALL).length, 2);
const fam = [
  row(1, "tysirai/CRNN-STR", 0.9, 0.5, { families: { prediction: ["ctc"] } }),
  row(2, "tysirai/PARSeq-STR", 0.8, 0.6, { families: { prediction: ["parallel_lm"] } }),
  row(3, "tysirai/Old-STR", 0.7, 0.6),
];
assert.deepStrictEqual(B.families(fam), ["ctc", "parallel_lm"]);
assert.deepStrictEqual(B.filterRows(fam, B.ALL, "ctc").map((r) => r.rank), [1]);
assert.strictEqual(B.filterRows(fam, B.ALL).length, 3);
assert.deepStrictEqual(B.filterRows(fam, "vlm", "ctc"), []);
const trainedOn = [
  row(1, "tysirai/A-STR", 0.9, 0.5, { regime: "zero-shot" }),
  row(2, "tysirai/B-STR", 0.8, 0.6, { regime: null }),
  row(3, "tysirai/C-STR", 0.7, 0.6, { regime: "real" }),
];
assert.deepStrictEqual(B.regimes(trainedOn), ["real", "zero-shot", "unknown"]);
assert.deepStrictEqual(B.regimes(fam), []);  // no regime on the board: no filter
assert.deepStrictEqual(B.filterRows(trainedOn, B.ALL, B.ALL, "real").map((r) => r.rank), [3]);
assert.deepStrictEqual(B.filterRows(trainedOn, B.ALL, B.ALL, "unknown").map((r) => r.rank), [2]);
assert.strictEqual(B.filterRows(trainedOn, B.ALL).length, 3);
const tt = B.table(board, typed, false);
assert.deepStrictEqual(tt.headers.slice(0, 4), ["Rank", "Model", "Type", "Average"]);
assert.strictEqual(tt.rows[1][2].text, "VLM");

const made = { tysirai: ["0.1.8"], torch: ["2.9.1"], device: ["cuda"], precision: ["float32"],
  commit: ["c7693ae1234"] };
const mw = B.table(board, [
  row(1, "tysirai/A-STR", 0.9, 0.5, { made_with: made }),
  row(2, "tysirai/B-STR", 0.8, 0.6, { made_with: { ...made, precision: [null], commit: [null] } }),
], false);
assert.strictEqual(mw.headers.at(-1), "Made with");
assert.deepStrictEqual(mw.rows[0].at(-1), {
  text: "TysirAI 0.1.8 (c7693ae); PyTorch 2.9.1; device cuda; precision float32",
  href: "https://github.com/tysirai/tysirai/commit/c7693ae1234" });
assert.deepStrictEqual(mw.rows[1].at(-1), {
  text: "TysirAI 0.1.8; PyTorch 2.9.1; device cuda; precision not recorded" });
assert.ok(!t.headers.includes("Made with"));  // an older edition
const mixed = { ...board, made_with: { precision: ["float32", null] } };
assert.ok(B.summary(mixed, rows, "live").endsWith(
  "The rows were made with different precisions (float32 and not recorded)."));

const withCards = { ...board, datasets: [
  { name: "IIIT5K", card: "tysirai/IIIT5K-STR@v1", split: "test", group: "classic",
    averaged: true, title: "IIIT 5K-Word", samples: 3000, paper: "Mishra et al., BMVC 2012",
    arxiv: null, year: 2012, source: "https://cvit.iiit.ac.in/x", license: "unknown",
    redistribution: "unstated", commercial: "forbidden" },
  { name: "incomplete-ori", card: "tysirai/Union14M-L-STR@v1", split: "benchmark_incomplete_ori",
    group: "u14m_extra", averaged: false, title: "Union14M-L", samples: null,
    paper: "[CITATION NEEDED]", arxiv: "2307.08723", year: 2023, source: "[CITATION NEEDED]",
    license: "MIT", redistribution: "allowed", commercial: "allowed" },
] };
const ds = B.datasetsTable(withCards);
const iiit = Object.fromEntries(ds.headers.map((h, i) => [h, ds.rows[0][i]]));
assert.deepStrictEqual(iiit["Test set"],
  { text: "IIIT5K", href: "https://huggingface.co/datasets/tysirai/IIIT5K-STR" });
assert.strictEqual(iiit.Group.text, "Classic");
assert.deepStrictEqual(iiit.Samples, { text: "3000", value: 3000 });
assert.deepStrictEqual(iiit.Source, { text: "cvit.iiit.ac.in", href: "https://cvit.iiit.ac.in/x" });
assert.strictEqual(iiit.Paper.text, "Mishra et al., BMVC 2012");
assert.strictEqual(iiit.Redistribution.text, "not stated");
assert.strictEqual(iiit["Commercial use"].text, "not allowed");
const ori = Object.fromEntries(ds.headers.map((h, i) => [h, ds.rows[1][i]]));
assert.strictEqual(ori.Averaged.text, "no");
assert.strictEqual(ori.Samples.text, "");
assert.deepStrictEqual(ori.Source, { text: "" });  // not a link
assert.strictEqual(ori.Paper.href, "https://arxiv.org/abs/2307.08723");
assert.strictEqual(ori.Group.text, "Union14M (not averaged)");
assert.deepStrictEqual(B.datasetsTable(board).rows, []);  // an edition without dataset details
const badUrl = B.datasetsTable({ datasets: [{ ...withCards.datasets[0],
  source: "https://example.org:bad/dataset" }] });
assert.deepStrictEqual(badUrl.rows[0][badUrl.headers.indexOf("Source")], { text: "" });
const linked = B.table(withCards, rows, true);
assert.strictEqual(linked.links.IIIT5K, "https://huggingface.co/datasets/tysirai/IIIT5K-STR");
assert.strictEqual(linked.links["incomplete-ori"],
  "https://huggingface.co/datasets/tysirai/Union14M-L-STR");
assert.deepStrictEqual(B.table(board, rows, true).links, {});
console.log("ok");
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_board_js(tmp_path: Path) -> None:
    script = tmp_path / "checks.js"
    script.write_text(CHECKS, encoding="utf-8")
    result = subprocess.run(
        [str(NODE), str(script), str(COMMON / "board.js"), str(SPACE / "config.js")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_space_card() -> None:
    text = (SPACE / "README.md").read_text(encoding="utf-8")
    front = yaml.safe_load(text.split("---")[1])
    assert front["sdk"] == "static" and front["app_file"] == "index.html"
    assert "tysirai/STR-Leaderboard-results" in front["datasets"]


def test_page_loads_its_scripts_and_no_remote_code() -> None:
    page = (SPACE / "index.html").read_text(encoding="utf-8")
    scripts = ["config.js", "board.js", "app.js"]
    places = [page.index(f'<script src="{name}"></script>') for name in scripts]
    assert places == sorted(places)  # the settings load first
    assert '<script src="http' not in page  # no script from another host
    app = (COMMON / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in app  # values from the results are set as text only
    parts = set(re.findall(r'part\("([\w-]+)"\)', app)) - {"tab"}  # the Samples tab
    assert parts and 'id="tab-samples"' in page
    assert not {n for n in parts if f'id="samples-{n}"' not in page}
    assert json.dumps("tysirai/STR-Leaderboard-results")[1:-1] in (SPACE / "config.js").read_text(
        encoding="utf-8"
    )


@pytest.mark.skipif(NODE is None, reason="node is not installed")
@pytest.mark.parametrize("space", ["str", "age", "face-detection"])
def test_the_scripts_of_a_page_share_one_scope(space: str, tmp_path: Path) -> None:
    """The classic scripts of a page share their top-level names: the page fails to load when
    two of them declare the same name, which the tests of board.js alone do not see."""
    folder = SPACE.parent / space
    page = (folder / "index.html").read_text(encoding="utf-8")
    names = re.findall(r'<script src="([^"]+)"', page)
    assert names, space
    code = []
    for name in names:
        path = folder / name if (folder / name).is_file() else COMMON / name
        code.append(path.read_text(encoding="utf-8"))
    combined = tmp_path / "page.js"
    combined.write_text("\n;\n".join(code), encoding="utf-8")
    result = subprocess.run(
        [str(NODE), "--check", str(combined)], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
