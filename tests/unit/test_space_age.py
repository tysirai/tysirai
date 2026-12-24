"""The age estimation Space (boards/spaces/age): its card, its page, and board.js run with
Node with the age settings (config.js): errors in years, lowest first, several protocols."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

SPACE = Path(__file__).parents[2] / "boards" / "spaces" / "age"
COMMON = SPACE.parent / "common"
NODE = shutil.which("node")

CHECKS = r"""
const assert = require("assert");
require(process.argv[3]);
const B = require(process.argv[2]);
const board = {
  protocols: [{ ref: "age/fg-net@v1" }, { ref: "age/appa-real@v1" }], averaged: ["FG-NET"],
  datasets: [
    { name: "FG-NET", card: "tysirai/FG-NET-Age@v1", group: "test" },
    { name: "APPA-REAL", card: "tysirai/APPA-REAL-Age@v1", group: "test" },
  ],
  statistics: { confidence: 0.95 },
};
const row = (model, rank, mae) => ({
  rank, rank_group: rank, model, primary: mae, ci: [mae - 0.1, mae + 0.1],
  average: { mae, "cs@5": 0.7 },
  groups: { "age/fg-net": { mae, "cs@5": 0.7 }, "age/appa-real": { mae: 4.5, "cs@5": 0.6 } },
  datasets: {
    "FG-NET": { n: 998, mae, "cs@5": 0.7 }, "APPA-REAL": { n: 1977, mae: 6 - mae, "cs@5": 0.6 },
  },
  complexity: {},
});
const rows = [row("tysirai/A-Age", 1, 3.77), row("tysirai/B-Age", 2, 4.5)];
const t = B.table(board, rows, false);
assert.ok(t.headers.includes("MAE") && t.headers.includes("FG-NET"));
assert.strictEqual(t.rows[0][3].text, "3.77");  // years, not percent
assert.strictEqual(t.rows[0][4].text, "3.67 to 3.87");
assert.ok(t.rows[0].some((c) => c.text === "70.00"));  // CS@5 in percent
const d = B.datasetTable(rows, "APPA-REAL");  // lowest MAE first: B (1.5) before A (2.23)
assert.strictEqual(d.rows[0][1].text, "B-Age");
assert.ok(B.summary(board, rows, "live").includes("age/fg-net@v1, age/appa-real@v1"));
const none = row("tysirai/C-Age", 3, 5.0);
none.datasets["APPA-REAL"].mae = null;  // no image scored
none.groups["age/appa-real"].mae = null;
none.complexity = { parameters: 1e6 };
const withNone = B.datasetTable([none, ...rows], "APPA-REAL");
assert.strictEqual(withNone.rows[2][1].text, "C-Age");  // a missing MAE is listed last
const appa = "APPA-REAL (apparent, not averaged)";
assert.deepStrictEqual(B.points([none], "Parameters (M)", appa), []);
assert.deepStrictEqual(B.protocolRefs({ protocol: { ref: "x@v1" } }), ["x@v1"]);
assert.deepStrictEqual(B.groupings(rows, "FG-NET"), []);  // no groups: the view is hidden
const grouped = row("tysirai/D-Age", 4, 4.0);
const fg = grouped.datasets["FG-NET"];
fg.mae_by_group = { "0-12": { n: 3, mae: 2.5 }, "13+": { n: 0, mae: null } };
fg.mae_by_layer = {
  race: { "0": { n: 2, mae: 1 } }, gender: { female: { n: 1, mae: 3 } },
  age: { x: { n: 1, mae: 9 } },
  makeup: {},  // a layer without a value is not offered
};
const names = B.groupings([grouped, ...rows], "FG-NET");
assert.deepStrictEqual(names, [B.AGE_GROUPS, "layer:age", "layer:gender", "layer:race"]);
const g = B.groupTable([grouped, ...rows], "FG-NET", B.AGE_GROUPS);  // rows without: left out
assert.deepStrictEqual(g.headers, ["Model", "0-12", "13+"]);
assert.strictEqual(g.rows.length, 1);
assert.deepStrictEqual(g.rows[0].slice(1), [{ text: "2.50 (3)", value: 2.5 }, { text: "(0)" }]);
assert.strictEqual(B.groupTable([grouped], "FG-NET", "layer:gender").rows[0][1].text, "3.00 (1)");
assert.strictEqual(B.groupTable([grouped], "FG-NET", "layer:age").rows[0][1].text, "9.00 (1)");
assert.deepStrictEqual(B.groupTable([grouped], "FG-NET", "layer:race").headers, ["Model", "White"]);
console.log("ok");
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_board_js_with_the_age_settings(tmp_path: Path) -> None:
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


def test_space_card_and_page() -> None:
    text = (SPACE / "README.md").read_text(encoding="utf-8")
    front = yaml.safe_load(text.split("---")[1])
    assert front["sdk"] == "static" and front["app_file"] == "index.html"
    assert front["datasets"] == ["tysirai/Facial-Age-Estimation-Leaderboard-results"]
    page = (SPACE / "index.html").read_text(encoding="utf-8")
    scripts = ("config.js", "board.js", "app.js")
    places = [page.index(f'<script src="{n}"></script>') for n in scripts]
    assert places == sorted(places) and '<script src="http' not in page
    assert 'href="https://tysirai.com/literature/facial-age-estimation/"' in page  # the papers
    used = set(re.findall(r'\$\("([\w-]+)"\)', (COMMON / "app.js").read_text(encoding="utf-8")))
    assert used and not {n for n in used if f'id="{n}"' not in page}
