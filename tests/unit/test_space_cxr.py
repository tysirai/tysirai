"""The chest X-ray Space (boards/spaces/cxr): its card, its page, and board.js run with Node
with the cxr settings (config.js): the 14 findings, the training data and the flag of a model
that may be trained on test images."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

SPACE = Path(__file__).parents[2] / "boards" / "spaces" / "cxr"
COMMON = SPACE.parent / "common"
NODE = shutil.which("node")

CHECKS = r"""
const assert = require("assert");
require(process.argv[3]);
const B = require(process.argv[2]);
const board = {
  protocol: { ref: "cxr/nih14@v1" }, averaged: ["NIH14"],
  datasets: [{ name: "NIH14", card: "tysirai/NIH-ChestXray14@v1", group: "test" }],
};
const auroc = { auroc_mean: 0.8123, auroc_atelectasis: 0.8, auroc_hernia: 0.9 };
const row = (model, extra) => ({
  rank: 1, model, primary: 0.8123, average: auroc, groups: { test: auroc },
  datasets: { NIH14: { n: 25596, ...auroc } },
  complexity: { parameters: 6955906, flops: null, weights_bytes: 27900000 }, ...extra,
});
const flagged = row("tysirai/XRV-DenseNet121-NIH-CXR", {
  training: ["tysirai/NIH-ChestXray14"], test_overlap: true,
});
const probe = row("tysirai/Probe-CXR", {
  training: ["tysirai/CheXpert"], test_overlap: false, seeds: [0],
});
const several = { ...probe, seeds: [0, 7] };
const clean = row("tysirai/Clean-CXR", { training: ["tysirai/CheXpert"], test_overlap: false });
const secret = row("tysirai/Secret-CXR", { training: null, test_overlap: null });
const t = B.table(board, [flagged, clean, secret], false);
assert.ok(t.headers.includes("Mean AUROC (%)") && t.headers.includes("Hernia"));
assert.strictEqual(t.headers.length, new Set(t.headers).size);
const findings = globalThis.SPACE.averageColumns.map((c) => c.title);
assert.ok(findings.length === 14 && findings.every((f) => t.headers.includes(f)));
const col = t.headers.indexOf("Training data"), model = t.headers.indexOf("Model");
assert.strictEqual(t.rows[0][col].text, "NIH-ChestXray14 (may include test images)");
assert.ok(t.rows[0][model].text.endsWith(" \u2020"));
assert.strictEqual(t.rows[1][col].text, "CheXpert");
assert.ok(!t.rows[1][model].text.includes("\u2020"));
assert.strictEqual(t.rows[2][col].text, "undisclosed");
assert.strictEqual(t.rows[0][t.headers.indexOf("Mean AUROC (%)")].text, "81.23");
const seeded = B.table(board, [probe, several], false);
assert.strictEqual(seeded.rows[0][col].text, "CheXpert; one seed");
assert.strictEqual(seeded.rows[1][col].text, "CheXpert");
const old = B.table(board, [row("tysirai/Old-CXR", {})], false);  // a build before #318
assert.ok(!old.headers.includes("Training data"));
assert.ok(!old.headers.includes("Counted answers (%)"));
const held = (median) => ({
  answer_mass: { "NIH-ChestXray14": median === null ? null : { median } },
});
const vlms = B.table(board, [row("tysirai/Low", held(0.0001)), row("tysirai/High", held(0.98)),
  row("tysirai/V1", held(null)), row("tysirai/Net", {})], false);
const at = vlms.headers.indexOf("Counted answers (%)");
assert.deepStrictEqual(vlms.rows.map((r) => r[at].text), ["< 0.1", "98.0", "not recorded", ""]);
assert.deepStrictEqual(vlms.rows.map((r) => r[vlms.headers.indexOf("Model")].text),
  ["Low \u2021", "High", "V1", "Net"]);
assert.strictEqual(B.cardUrl(board.datasets[0]),
  "https://github.com/tysirai/catalog/blob/main/datasets/NIH-ChestXray14/card.yaml");
assert.ok(B.summary(board, [clean], "live").includes("14 findings"));
assert.ok(B.fileUrl("live", "board.json").includes("/tysirai/Chest-X-ray-Leaderboard-results/"));
console.log("ok");
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_board_js_with_the_cxr_settings(tmp_path: Path) -> None:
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
    assert front["datasets"] == ["tysirai/Chest-X-ray-Leaderboard-results"]
    page = (SPACE / "index.html").read_text(encoding="utf-8")
    scripts = ("config.js", "board.js", "app.js")
    places = [page.index(f'<script src="{n}"></script>') for n in scripts]
    assert places == sorted(places) and '<script src="http' not in page
    used = set(re.findall(r'\$\("([\w-]+)"\)', (COMMON / "app.js").read_text(encoding="utf-8")))
    assert used and not {n for n in used if f'id="{n}"' not in page}
