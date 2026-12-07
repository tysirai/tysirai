"""The face detection Space (boards/spaces/face-detection): its card, its page, and board.js
run with Node with the face settings (config.js)."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

SPACE = Path(__file__).parents[2] / "boards" / "spaces" / "face-detection"
COMMON = SPACE.parent / "common"
NODE = shutil.which("node")

CHECKS = r"""
const assert = require("assert");
require(process.argv[3]);
const B = require(process.argv[2]);
const board = {
  protocol: { ref: "face/wider@v1" }, averaged: ["WIDER-FACE"],
  datasets: [{ name: "WIDER-FACE", card: "tysirai/WIDER-FACE-Detection@v1", group: "val" }],
};
const ap = { "ap@easy": 0.88, "ap@medium": 0.86, "ap@hard": 0.75 };
const row = {
  rank: 1, model: "tysirai/YuNet-FaceDet", primary: 0.75, average: ap, groups: { val: ap },
  datasets: { "WIDER-FACE": { n: 3226, ...ap } },
  complexity: { parameters: null, flops: null, weights_bytes: 232589 },
};
const t = B.table(board, [row], false);
assert.ok(t.headers.includes("AP Hard") && t.headers.includes("AP Easy"));
assert.ok(!t.headers.includes("Validation"));  // the single group is not a column
assert.strictEqual(B.cardUrl(board.datasets[0]),
  "https://github.com/tysirai/catalog/blob/main/datasets/WIDER-FACE-Detection/card.yaml");
assert.ok(B.summary(board, [row], "live").includes("AP on the Hard subset of WIDER FACE val"));
assert.deepStrictEqual(B.points([row], "GFLOPs", "AP Hard"), []);  // not counted: no point
assert.ok(B.fileUrl("live", "board.json").includes("/tysirai/Face-Detection-Leaderboard-results/"));
console.log("ok");
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_board_js_with_the_face_settings(tmp_path: Path) -> None:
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
    assert front["datasets"] == ["tysirai/Face-Detection-Leaderboard-results"]
    page = (SPACE / "index.html").read_text(encoding="utf-8")
    scripts = ("config.js", "board.js", "app.js")
    places = [page.index(f'<script src="{n}"></script>') for n in scripts]
    assert places == sorted(places) and '<script src="http' not in page
    used = set(re.findall(r'\$\("([\w-]+)"\)', (COMMON / "app.js").read_text(encoding="utf-8")))
    for space in (SPACE, SPACE.parent / "str"):  # every element app.js looks up is on each page
        html = (space / "index.html").read_text(encoding="utf-8")
        assert used and not {n for n in used if f'id="{n}"' not in html}, space.name
