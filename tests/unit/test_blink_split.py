"""`scripts/blink_validation_split.py` on synthetic parquet files: shots stay together across eyes
and spans, the classes are stratified, the run is deterministic."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
SCRIPT = Path(__file__).parents[2] / "scripts" / "blink_validation_split.py"


def write(path: Path, span: int) -> None:
    rows = [
        {"path": f"training/{c}/{i}/{span}/{eye}", "label": int(c == "blink"), "eye": eye}
        for c in ("blink", "unblink")
        for i in range(20)
        for eye in ("zuo", "you")
    ]
    rows.append({"path": f"training/unblink/3/{span}/{span}", "label": 0, "eye": str(span)})
    pq.write_table(pa.Table.from_pylist(rows), path)


def run(tmp_path: Path, out: str, fraction: str = "0.15", draw: str = "numpy") -> dict:
    args = [
        str(tmp_path / "t13.parquet"),
        str(tmp_path / "t10.parquet"),
        "--out",
        str(tmp_path / out),
        "--fraction",
        fraction,
        "--draw",
        draw,
    ]
    subprocess.run([sys.executable, str(SCRIPT), *args], check=True, capture_output=True)
    return json.loads((tmp_path / out / "summary.json").read_text(encoding="utf-8"))


def test_shots_stay_together_and_classes_are_stratified(tmp_path: Path) -> None:
    write(tmp_path / "t13.parquet", 13)
    write(tmp_path / "t10.parquet", 10)
    summary = run(tmp_path, "a")
    assert summary["shots"] == 40 and summary["val_shots_by_class"] == {"1": 3, "0": 3}
    shots = {}
    for span in ("span13", "span10"):
        for part in ("train-sub", "val"):
            for line in (tmp_path / "a" / span / f"{part}.txt").read_text().split():
                _, c, i, _, eye = line.split("/")
                assert eye in ("zuo", "you")  # the row with eye "13" or "10" is left out
                assert shots.setdefault(f"{c}/{i}", part) == part  # one side per shot
    assert summary["sources"]["span13"]["file"] == "t13.parquet"
    assert summary["sources"]["span13"]["val"]["size"] == 12  # 6 shots, both eyes
    assert run(tmp_path, "b") == summary  # the same draw
    with pytest.raises(subprocess.CalledProcessError):  # a folder with a set: never replaced
        run(tmp_path, "b")
    (tmp_path / "e").mkdir()
    (tmp_path / "e" / ".writing").touch()  # another run holds the folder
    with pytest.raises(subprocess.CalledProcessError):
        run(tmp_path, "e")
    assert [p.name for p in (tmp_path / "e").iterdir()] == [".writing"]
    write(tmp_path / "t10.parquet", 13)  # two inputs of one span: refused, nothing written
    with pytest.raises(subprocess.CalledProcessError):
        run(tmp_path, "c")
    assert not (tmp_path / "c").exists()
    write(tmp_path / "t10.parquet", 10)
    with pytest.raises(subprocess.CalledProcessError):  # no shot drawn: an empty validation part
        run(tmp_path, "d", "0.001")
    assert not (tmp_path / "d").exists()


def test_the_split_files_of_the_pack_are_those_of_the_paper() -> None:
    import hashlib

    folder = Path(__file__).parents[2] / "src" / "tysirai" / "packs" / "blink" / "splits"
    want = {  # tysirai/tysirai#373; made by --draw paper (#375) --fraction 0.15 --seed 0
        "13/train-sub.txt": "425a0b3266cc8c3b20c4fec7c730dc806da01930a47cadaba1cb5776565d87f9",
        "13/val.txt": "711ed3b0036bcc7e77dbb884f092c8865242baa5abf5e8b79f94dcab980edbb9",
        "10/train-sub.txt": "ebec69b97daf5d84538fa19c1a2bddc612cb49e1b8cb2bf434fdf422e56232c2",
        "10/val.txt": "c4640c499d8ca556fd1a4b67f8f8c45588b1c985fbf92e03d22dbd9a8f470739",
    }
    for name, digest in want.items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest, name


def test_the_paper_draw_uses_one_python_generator_and_keeps_the_file_order(tmp_path: Path) -> None:
    import random

    write(tmp_path / "t13.parquet", 13)
    write(tmp_path / "t10.parquet", 10)
    summary = run(tmp_path, "paper", draw="paper")
    assert summary["draw"] == "paper"
    rng, want = random.Random(0), set()
    for c in ("unblink", "blink"):  # label 0, then 1
        shots = sorted(f"{c}/{i}" for i in range(20))
        rng.shuffle(shots)
        want |= set(shots[:3])  # round(0.15 * 20)
    val = (tmp_path / "paper" / "span13" / "val.txt").read_text(encoding="utf-8").split()
    assert {"/".join(v.split("/")[1:3]) for v in val} == want
    rows = pq.read_table(tmp_path / "t13.parquet").column("path").to_pylist()
    assert val == [r for r in rows if r in set(val)]  # the order of the parquet file


def test_each_blink_graph_has_a_recipe_on_the_split_of_its_span() -> None:
    from tysirai.train.recipe import Pretrained, Recipe

    pack = Path(__file__).parents[2] / "src" / "tysirai" / "packs" / "blink"
    graphs = sorted(p.stem for p in (pack / "graphs").glob("*.json"))
    assert sorted(p.stem for p in (pack / "recipes").glob("*.yaml")) == graphs
    for name in graphs:
        recipe = Recipe.load(pack / "recipes" / f"{name}.yaml")
        graph = json.loads(recipe.file(recipe.model).read_bytes())
        span = "10" if graph["nodes"]["sample"]["args"]["num_frames"] == 10 else "13"
        files = [s.ids for s in recipe.data.train + recipe.data.val]
        assert files == [f"../splits/{span}/train-sub.txt", f"../splits/{span}/val.txt"], name
        assert all(recipe.file(f).is_file() for f in files if f)
        assert isinstance(recipe.init, Pretrained) and recipe.seeds == [42, 43, 44, 45, 46]
        # VideoMAE: every encoder weight from the checkpoint; R3D-18 keeps its fc in the same node
        assert recipe.init.cover == ([] if name == "r3d18" else ["backbone"]), name
