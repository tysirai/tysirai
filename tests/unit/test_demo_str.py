"""The STR demo (demos/str): its card and page, and recognize.js run with Node against the
Python steps it writes again (torchvision and Pillow, as `str.ImageProcessor@1`)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import yaml

DEMO = Path(__file__).parents[2] / "demos" / "str"
NODE = shutil.which("node")

RUN = r"""
const R = require(process.argv[2]);
const cases = JSON.parse(require("fs").readFileSync(process.argv[3], "utf-8"));
const out = cases.map((c) => Array.from(R.preprocess(Uint8Array.from(c.rgba), c.w, c.h, 32, 100)));
const scores = [0, 9, 0,  0, 9, 0,  9, 0, 0,  0, 0, 9];  // steps of 3 classes: a a - b
out.push(R.decode(scores, 4, 3, "ab"));
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_recognize_js_gives_the_network_input_of_python(tmp_path: Path) -> None:
    pytest.importorskip("torchvision")
    import torch

    from tysirai.packs.str.nodes.processing import ImageProcessor

    node = ImageProcessor(
        channels_size=1, image_size=[32, 100], normalize=[0.5, 0.5], resize_method="bilinear"
    )
    rng = np.random.default_rng(0)
    # wider and narrower, taller and shorter than 100 x 32; 55 x 45 and 116 x 76 take the
    # vertical pass first in Pillow 13
    sizes = [(226, 55), (55, 45), (116, 76), (85, 122), (100, 32), (37, 20), (343, 262)]
    cases, expected = [], []
    for w, h in sizes:
        rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        rgba = np.concatenate([rgb, np.full((h, w, 1), 255, np.uint8)], axis=2)
        cases.append({"w": w, "h": h, "rgba": rgba.flatten().tolist()})
        pixels = node(images=torch.from_numpy(rgb).permute(2, 0, 1)[None])["pixels"]
        expected.append(pixels[0, 0].flatten().numpy())
    (tmp_path / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    (tmp_path / "run.js").write_text(RUN, encoding="utf-8")
    result = subprocess.run(
        [
            str(NODE),
            str(tmp_path / "run.js"),
            str(DEMO / "recognize.js"),
            str(tmp_path / "cases.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    *got, text = json.loads(result.stdout)
    for (w, h), mine, theirs in zip(sizes, got, expected, strict=True):
        assert np.array_equal(np.asarray(mine, np.float32), theirs), (w, h)
    assert text == "ab"


def test_demo_card_and_page() -> None:
    text = (DEMO / "README.md").read_text(encoding="utf-8")
    front = yaml.safe_load(text.split("---")[1])
    assert front["sdk"] == "static" and front["app_file"] == "index.html"
    assert len(front["short_description"]) <= 60
    page = (DEMO / "index.html").read_text(encoding="utf-8")
    local = re.findall(r'src="([^":]+)"', page)
    assert local and all((DEMO / name).is_file() for name in local)
    assert 'integrity="sha384-' in page  # the script from the CDN is pinned by its hash
    config = (DEMO / "config.js").read_text(encoding="utf-8")
    assert re.search(r'modelSha256: "[0-9a-f]{64}"', config)
