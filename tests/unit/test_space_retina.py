"""The retina Space (boards/spaces/retina): its card, its page, and board.js run with Node with
the settings of its four boards (config.js sets globalThis.SPACES; the page swaps
globalThis.SPACE between them)."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

SPACE = Path(__file__).parents[2] / "boards" / "spaces" / "retina"
COMMON = SPACE.parent / "common"
NODE = shutil.which("node")

CHECKS = r"""
const assert = require("assert");
require(process.argv[3]);
const B = require(process.argv[2]);
const [dr, dme, rfmid, risk] = globalThis.SPACES;
assert.strictEqual(globalThis.SPACE, dr);
const grades = { quadratic_kappa: 0.774, accuracy: 0.6, balanced_accuracy: 0.5, f1_macro: 0.45 };
const board = (ref, name, card) => ({
  protocol: { ref }, averaged: [name], datasets: [{ name, card, group: "test" }],
});
const row = (model, primary, values) => ({
  rank: 1, model, primary, average: values, groups: { test: values },
  datasets: { X: { n: 103, ...values } },
  complexity: { parameters: 23561152, flops: null, weights_bytes: 98472264 },
  training: ["tysirai/IDRiD-Grading@v1"], test_overlap: null,
  input: { pixels: 512, view: "full frame" },
});
const url = () => B.fileUrl("live", "board.json");
let t = B.table(board("retina/idrid-dr@v1", "IDRiD", "tysirai/IDRiD-Grading@v1"),
  [row("tysirai/FLAIR-IDRiD-DR", 0.774, grades)], false);
assert.ok(t.headers.includes("Quadratic kappa (%)") && t.headers.includes("Macro F1 (%)"));
assert.strictEqual(t.headers.length, new Set(t.headers).size);
assert.strictEqual(t.rows[0][t.headers.indexOf("Quadratic kappa (%)")].text, "77.40");
assert.strictEqual(t.rows[0].length, t.headers.length);
assert.strictEqual(t.rows[0][t.headers.indexOf("Input")].text, "512 px, full frame");
const older = { ...row("tysirai/FLAIR-IDRiD-DR", 0.774, grades), input: undefined };
const before = B.table(board("retina/idrid-dr@v1", "IDRiD", "tysirai/IDRiD-Grading@v1"),
  [older], false);
assert.ok(!before.headers.includes("Input"));  // a snapshot built before the field
assert.strictEqual(before.rows[0].length, before.headers.length);
assert.ok(url().includes("/tysirai/Retina-IDRiD-DR-Leaderboard-results/"));
globalThis.SPACE = dme;  // what the Board selector does
assert.ok(url().includes("/tysirai/Retina-IDRiD-DME-Leaderboard-results/"));
globalThis.SPACE = rfmid;
assert.strictEqual(rfmid.averageColumns.length, 28);
const labels = Object.fromEntries(rfmid.averageColumns.map((c) => [c.key, 0.9]));
t = B.table(board("retina/rfmid@v1", "RFMiD", "tysirai/RFMiD@v1"),
  [row("tysirai/FLAIR-RFMiD", 0.896, { auroc_mean: 0.896, ...labels })], false);
assert.ok(t.headers.includes("Mean AUROC (%)") && t.headers.includes("OTHER"));
assert.strictEqual(t.rows[0][t.headers.indexOf("Mean AUROC (%)")].text, "89.60");
assert.ok(url().includes("/tysirai/Retina-RFMiD-Leaderboard-results/"));
globalThis.SPACE = risk;
const binary = { auroc: 0.98, accuracy: 0.9, balanced_accuracy: 0.85, f1_macro: 0.8 };
t = B.table(board("retina/rfmid-risk@v1", "RFMiD", "tysirai/RFMiD@v1"),
  [row("tysirai/FLAIR-RFMiD-Risk", 0.98, binary)], false);
assert.ok(t.headers.includes("AUROC (%)") && !t.headers.includes("Macro F1 (%)"));
assert.strictEqual(t.rows[0][t.headers.indexOf("AUROC (%)")].text, "98.00");
assert.ok(url().includes("/tysirai/Retina-RFMiD-Risk-Leaderboard-results/"));
console.log("ok");
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_board_js_with_the_settings_of_the_four_boards(tmp_path: Path) -> None:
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
    assert front["datasets"] == [
        f"tysirai/Retina-{b}-Leaderboard-results"
        for b in ("IDRiD-DR", "IDRiD-DME", "RFMiD", "RFMiD-Risk")
    ]
    page = (SPACE / "index.html").read_text(encoding="utf-8")
    scripts = ("config.js", "board.js", "app.js")
    places = [page.index(f'<script src="{n}"></script>') for n in scripts]
    assert places == sorted(places) and '<script src="http' not in page
    used = set(re.findall(r'\$\("([\w-]+)"\)', (COMMON / "app.js").read_text(encoding="utf-8")))
    assert used and not {n for n in used if f'id="{n}"' not in page}
    assert 'id="board-control" hidden' in page  # shown by app.js when SPACES has several boards
