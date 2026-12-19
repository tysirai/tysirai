"""The histopathology Space (boards/spaces/histo): its card, its page, and board.js run with
Node with the settings of both boards (config.js sets globalThis.SPACES; the page swaps
globalThis.SPACE between them)."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

SPACE = Path(__file__).parents[2] / "boards" / "spaces" / "histo"
COMMON = SPACE.parent / "common"
NODE = shutil.which("node")

CHECKS = r"""
const assert = require("assert");
require(process.argv[3]);
const B = require(process.argv[2]);
const [crc, pcam] = globalThis.SPACES;
assert.strictEqual(globalThis.SPACE, crc);
const values = { balanced_accuracy: 0.768, accuracy: 0.778, f1_macro: 0.71, auroc: 0.942 };
const board = (ref, name) => ({
  protocol: { ref }, averaged: [name],
  datasets: [{ name, card: "tysirai/NCT-CRC-HE-Cls@v1", group: "test" }],
});
const row = (model, primary) => ({
  rank: 1, model, primary, average: values, groups: { test: values },
  datasets: { X: { n: 7180, ...values } },
  complexity: { parameters: 11181129, flops: null, weights_bytes: 44700000 },
  training: ["NCT-CRC-HE-100K-NONORM"], test_overlap: false,
});
const crcBoard = board("histo/crc@v1", "CRC-VAL-HE-7K");
let t = B.table(crcBoard, [row("tysirai/TIAToolbox-ResNet18-NCT-CRC", 0.768)], false);
assert.ok(t.headers.includes("Balanced accuracy (%)") && t.headers.includes("Macro F1 (%)"));
assert.strictEqual(t.headers.length, new Set(t.headers).size);
assert.strictEqual(t.rows[0][t.headers.indexOf("Balanced accuracy (%)")].text, "76.80");
const url = () => B.fileUrl("live", "board.json");
assert.ok(url().includes("/tysirai/Histopathology-CRC-Leaderboard-results/"));
globalThis.SPACE = pcam;  // what the Board selector does
const pcamBoard = board("histo/pcam@v1", "PCam");
t = B.table(pcamBoard, [row("tysirai/TIAToolbox-ResNet18-PCam", 0.857)], false);
assert.ok(t.headers.includes("Accuracy (%)") && t.headers.includes("AUROC (%)"));
assert.ok(!t.headers.includes("Macro F1 (%)"));
assert.strictEqual(t.rows[0][t.headers.indexOf("Accuracy (%)")].text, "85.70");
assert.ok(url().includes("/tysirai/Histopathology-PCam-Leaderboard-results/"));
console.log("ok");
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_board_js_with_the_settings_of_both_boards(tmp_path: Path) -> None:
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
    assert front["datasets"][:2] == [
        "tysirai/Histopathology-CRC-Leaderboard-results",
        "tysirai/Histopathology-PCam-Leaderboard-results",
    ]
    page = (SPACE / "index.html").read_text(encoding="utf-8")
    scripts = ("config.js", "board.js", "app.js")
    places = [page.index(f'<script src="{n}"></script>') for n in scripts]
    assert places == sorted(places) and '<script src="http' not in page
    used = set(re.findall(r'\$\("([\w-]+)"\)', (COMMON / "app.js").read_text(encoding="utf-8")))
    assert used and not {n for n in used if f'id="{n}"' not in page}
    assert 'id="board-control" hidden' in page  # shown by app.js when SPACES has two boards
