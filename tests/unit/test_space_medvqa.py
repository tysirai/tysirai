"""The medical VQA Space (boards/spaces/medvqa): its card, its page, and board.js run with
Node with the settings of both boards (config.js sets globalThis.SPACES; the page swaps
globalThis.SPACE between them)."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

SPACE = Path(__file__).parents[2] / "boards" / "spaces" / "medvqa"
COMMON = SPACE.parent / "common"
NODE = shutil.which("node")

CHECKS = r"""
const assert = require("assert");
require(process.argv[3]);
const B = require(process.argv[2]);
const [rad, slake] = globalThis.SPACES;
assert.strictEqual(globalThis.SPACE, rad);
const values = {
  exact_match: 0.539, exact_match_closed: 0.729, exact_match_open: 0.3, token_recall: 0.57,
};
const board = (ref, name) => ({
  protocol: { ref }, averaged: [name],
  datasets: [{ name, card: "tysirai/VQA-RAD-VQA@v1", group: "test" }],
});
const row = (model, primary) => ({
  rank: 1, model, primary, average: values, groups: { test: values },
  datasets: { X: { n: 451, ...values } },
  complexity: { parameters: null, flops: null, weights_bytes: null },
  training: null, test_overlap: null,
});
const radBoard = board("medvqa/vqa-rad@v1", "VQA-RAD");
let t = B.table(radBoard, [row("tysirai/Qwen2.5-VL-7B-MedVQA", 0.539)], false);
assert.ok(t.headers.includes("Exact match (%)") && t.headers.includes("Open (%)"));
assert.strictEqual(t.headers.length, new Set(t.headers).size);
assert.strictEqual(t.rows[0][t.headers.indexOf("Exact match (%)")].text, "53.90");
const url = () => B.fileUrl("abc123", "board.json");  // a commit sha, as load() passes
assert.strictEqual(url(), "https://huggingface.co/datasets/tysirai/Medical-VQA-RAD-Leaderboard-results/resolve/abc123/board.json");
globalThis.SPACE = slake;  // what the Board selector does
const slakeBoard = board("medvqa/slake@v1", "SLAKE");
t = B.table(slakeBoard, [row("tysirai/InternVL3-8B-MedVQA", 0.662)], false);
assert.strictEqual(t.rows[0][t.headers.indexOf("Exact match (%)")].text, "66.20");
assert.strictEqual(url(), "https://huggingface.co/datasets/tysirai/Medical-VQA-SLAKE-Leaderboard-results/resolve/abc123/board.json");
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
        "tysirai/Medical-VQA-RAD-Leaderboard-results",
        "tysirai/Medical-VQA-SLAKE-Leaderboard-results",
    ]
    page = (SPACE / "index.html").read_text(encoding="utf-8")
    scripts = ("config.js", "board.js", "app.js")
    places = [page.index(f'<script src="{n}"></script>') for n in scripts]
    assert places == sorted(places) and '<script src="http' not in page
    used = set(re.findall(r'\$\("([\w-]+)"\)', (COMMON / "app.js").read_text(encoding="utf-8")))
    assert used and not {n for n in used if f'id="{n}"' not in page}
    assert 'id="board-control" hidden' in page  # shown by app.js when SPACES has two boards
