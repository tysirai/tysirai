"""The chest X-ray pack: the NIH ChestX-ray14 label reader and split table, on synthetic files."""

from __future__ import annotations

from pathlib import Path

import pytest

from tysirai.data.loaders import _labels
from tysirai.packs.cxr import NIH14_FINDINGS, nih14_assignments, read_nih14

HEADER = (
    "Image Index,Finding Labels,Follow-up #,Patient ID,Patient Age,Patient Sex,View Position,"
    "OriginalImage[Width,Height],OriginalImagePixelSpacing[x,y]"
)


def copy(tmp_path: Path, rows: list[tuple[str, str]]) -> Path:
    root = tmp_path / "copy"
    (root / "meta").mkdir(parents=True)
    lines = [HEADER] + [f"{name},{labels},0,1,50,M,PA,2,2,0.1,0.1" for name, labels in rows]
    (root / "meta" / "Data_Entry_2017_v2020.csv").write_text("\n".join(lines), encoding="utf-8")
    return root


def test_findings_in_the_order_of_the_protocol(tmp_path: Path) -> None:
    root = copy(tmp_path, [("a.png", "Hernia|Atelectasis"), ("b.png", "No Finding")])
    found = read_nih14(root, ["images/a.png", "images/b.png", "images/c.png"])
    assert found["images/a.png"]["findings"] == [1] + [0] * 12 + [1]
    assert found["images/b.png"]["findings"] == [0] * 14
    assert "images/c.png" not in found  # no row: no labels
    assert len(NIH14_FINDINGS) == 14 and NIH14_FINDINGS[12] == "Pleural_Thickening"
    assert _labels("cxr.nih14") is read_nih14


@pytest.mark.parametrize("labels", ["Atelectasis|Unknown", "No Finding|Mass"])
def test_unexpected_findings_are_refused(tmp_path: Path, labels: str) -> None:
    with pytest.raises(ValueError, match="unexpected findings"):
        read_nih14(copy(tmp_path, [("a.png", labels)]), ["a.png"])


def test_two_rows_of_one_image_must_agree(tmp_path: Path) -> None:
    same = copy(tmp_path / "same", [("a.png", "Mass"), ("a.png", "Mass")])
    assert read_nih14(same, ["a.png"])["a.png"]["findings"][4] == 1
    with pytest.raises(ValueError, match="two rows with different findings"):
        read_nih14(copy(tmp_path / "other", [("a.png", "Mass"), ("a.png", "Atelectasis")]), [])


def test_the_split_of_each_image_comes_from_the_list_files(tmp_path: Path) -> None:
    root = copy(tmp_path, [])
    (root / "train_val_list.txt").write_text("a.png\nb.png", encoding="utf-8")
    (root / "test_list.txt").write_text("c.png\n", encoding="utf-8")
    assert nih14_assignments(root) == {"a.png": "train_val", "b.png": "train_val", "c.png": "test"}
    (root / "test_list.txt").write_text("a.png\n", encoding="utf-8")
    with pytest.raises(ValueError, match="two list files"):
        nih14_assignments(root)
    (root / "test_list.txt").unlink()
    with pytest.raises(FileNotFoundError, match="found 0"):
        nih14_assignments(root)


def test_the_split_table_from_the_command_line(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    root = copy(tmp_path, [])
    (root / "train_val_list.txt").write_text("a.png", encoding="utf-8")
    (root / "test_list.txt").write_text("b.png", encoding="utf-8")
    src = str(Path(__file__).resolve().parents[2] / "src")
    env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    out = subprocess.run(
        [sys.executable, "-m", "tysirai.packs.cxr", str(root)],
        capture_output=True, text=True, check=True, env=env,
    ).stdout  # fmt: skip
    assert out.splitlines() == ["a.png\ttrain_val", "b.png\ttest"]
