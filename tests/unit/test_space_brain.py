"""The brain Space (boards/spaces/brain): its card, its page, and board.js run with Node with
the settings of its three boards (config.js sets globalThis.SPACES; the page swaps
globalThis.SPACE between them)."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

SPACE = Path(__file__).parents[2] / "boards" / "spaces" / "brain"
COMMON = SPACE.parent / "common"
NODE = shutil.which("node")

CHECKS = r"""
const assert = require("assert");
require(process.argv[3]);
const B = require(process.argv[2]);
const [figshare, folds, bdneuro] = globalThis.SPACES;
assert.strictEqual(globalThis.SPACE, figshare);
const values = { balanced_accuracy: 0.9347, accuracy: 0.9354, f1_macro: 0.9253 };
const board = {
  protocol: { ref: "brain/figshare@v1" }, averaged: ["Figshare"],
  datasets: [{ name: "Figshare", card: "tysirai/Figshare-Brain-Tumor-Cls@v1", group: "test" }],
};
const row = {
  rank: 1, model: "tysirai/ViT-L-IN21k-Figshare", primary: 0.9347, average: values,
  groups: { test: values }, datasets: { Figshare: { n: 542, ...values } },
  complexity: { parameters: 303304707, flops: null, weights_bytes: 1213218828 },
  training: ["tysirai/Figshare-Brain-Tumor-Cls@v1"], test_overlap: null,
};
const t = B.table(board, [row], false);
assert.ok(t.headers.includes("Balanced accuracy (%)") && t.headers.includes("Macro F1 (%)"));
assert.strictEqual(t.headers.length, new Set(t.headers).size);
assert.strictEqual(t.rows[0][t.headers.indexOf("Balanced accuracy (%)")].text, "93.47");
assert.ok(B.fileUrl("live", "board.json").includes("/tysirai/Brain-Figshare-Leaderboard-results/"));
globalThis.SPACE = folds;
const ff = "/tysirai/Brain-Figshare-5fold-Leaderboard-results/";
assert.ok(B.fileUrl("live", "board.json").includes(ff));
const refs = ["brain/figshare", "brain/figshare-fold2", "brain/figshare-fold3",
              "brain/figshare-fold4", "brain/figshare-fold5"];
const names = refs.map((r, i) => `Figshare-fold${i + 1}`);
const five = {
  protocols: refs.map((r) => ({ ref: `${r}@v1` })), averaged: names,
  datasets: names.map((name, i) => ({ name, card: board.datasets[0].card, group: refs[i] })),
};
const mean = {
  ...row,
  groups: Object.fromEntries(refs.map((r, i) => [r, { balanced_accuracy: 0.9 + i / 100 }])),
  datasets: Object.fromEntries(names.map((n) => [n, { n: 600, ...values }])),
};
const f = B.table(five, [mean], false);
refs.forEach((r, i) =>
  assert.strictEqual(f.rows[0][f.headers.indexOf(`Fold ${i + 1}`)].text, (90 + i).toFixed(2)));
globalThis.SPACE = bdneuro;
const bd = "/tysirai/Brain-BDNeuro-Leaderboard-results/";
assert.ok(B.fileUrl("2026.1", "board.json").includes(bd));
const u = B.table(board, [row], false);
assert.strictEqual(u.rows[0][u.headers.indexOf("Balanced accuracy (%)")].text, "93.47");
console.log("ok");
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_board_js_with_the_settings_of_the_board(tmp_path: Path) -> None:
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
        "tysirai/Brain-Figshare-Leaderboard-results",
        "tysirai/Brain-Figshare-5fold-Leaderboard-results",
        "tysirai/Brain-BDNeuro-Leaderboard-results",
    ]
    page = (SPACE / "index.html").read_text(encoding="utf-8")
    scripts = ("config.js", "board.js", "app.js")
    places = [page.index(f'<script src="{n}"></script>') for n in scripts]
    assert places == sorted(places) and '<script src="http' not in page
    used = set(re.findall(r'\$\("([\w-]+)"\)', (COMMON / "app.js").read_text(encoding="utf-8")))
    assert used and not {n for n in used if f'id="{n}"' not in page}
    assert 'id="board-control" hidden' in page  # shown by app.js when SPACES has several boards
