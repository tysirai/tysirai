"""The manifest script and the reading of its output by dataset cards."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import pytest

from tysirai.catalog.cards import read_manifest

SPEC = importlib.util.spec_from_file_location(
    "make_manifest", Path(__file__).resolve().parents[2] / "scripts" / "make_manifest.py"
)
assert SPEC is not None and SPEC.loader is not None
make_manifest = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(make_manifest)


def test_manifest_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "copy"
    for rel in ["train/b.jpg", "train/a.jpg", "test/c.jpg", "gt.csv", "skip.txt"]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(rel.encode())
    out = tmp_path / "m.tsv"
    args = [str(root), "--out", str(out), "--split", "train=train/*", "--split", "test=test/*"]
    assert make_manifest.main([*args, "--other", "*.csv"]) == 0
    files, splits = read_manifest(out.read_text(encoding="utf-8"))
    assert splits == {"train": ["train/a.jpg", "train/b.jpg"], "test": ["test/c.jpg"]}
    assert files["gt.csv"] == hashlib.sha256(b"gt.csv").hexdigest()
    assert "skip.txt" not in files
    printed = capsys.readouterr().out
    assert hashlib.sha256(out.read_bytes()).hexdigest() in printed
    with pytest.raises(SystemExit, match="is in the splits"):
        make_manifest.main([*args, "--split", "all=*/*.jpg"])
    with pytest.raises(SystemExit, match="no file matches"):
        make_manifest.main([str(root), "--out", str(out), "--split", "x=none/*"])


def test_overlapping_patterns_and_the_output_inside_the_copy(tmp_path: Path) -> None:
    root = tmp_path / "copy"
    for rel in ["img/a.jpg", "annotations/ages.csv"]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(rel.encode())
    out = root / "manifest.tsv"
    args = [str(root), "--out", str(out), "--split", "all=img/*"]
    args += ["--other", "*.csv", "--other", "annotations/*", "--other", "*"]
    for _ in range(2):  # the second run must not list the manifest of the first
        assert make_manifest.main(args) == 0
        files, _ = read_manifest(out.read_text(encoding="utf-8"))
        assert sorted(files) == ["annotations/ages.csv", "img/a.jpg"]


def test_splits_assigned_by_the_end_of_the_path(tmp_path: Path) -> None:
    root = tmp_path / "copy"
    for rel in ["AgeDB/1_A_20_m.jpg", "AgeDB/2_B_30_f.jpg", "AgeDB/3_C_40_m.jpg", "x/13/p.jpg"]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(rel.encode())
    table = tmp_path / "assign.tsv"
    table.write_text("1_A_20_m.jpg\tfolder8\n3_C_40_m.jpg\tfolder0\n13/p.jpg\tfolder0\n")
    out = tmp_path / "m.tsv"
    assert make_manifest.main([str(root), "--out", str(out), "--assign", str(table)]) == 0
    _, splits = read_manifest(out.read_text(encoding="utf-8"))
    assert splits == {
        "folder0": ["AgeDB/3_C_40_m.jpg", "x/13/p.jpg"],
        "folder8": ["AgeDB/1_A_20_m.jpg"],
    }
    table.write_text("1_A_20_m.jpg\tfolder8\nAgeDB/1_A_20_m.jpg\tfolder1\n")
    with pytest.raises(SystemExit, match="assigned to the splits"):
        make_manifest.main([str(root), "--out", str(out), "--assign", str(table)])
    table.write_text("missing.jpg\tfolder0\n")
    with pytest.raises(SystemExit, match="no file matches a key"):
        make_manifest.main([str(root), "--out", str(out), "--assign", str(table)])


def test_release_names_that_differ_from_a_key_get_its_split(tmp_path: Path) -> None:
    root = tmp_path / "copy"
    names = ["part3/24_0_1_20170116220224657 .jpg", "part3/44_1_4_20170116235150272.pg"]
    for rel in [*names, "part3/55_0_0_20170116232725357jpg"]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(rel.encode())
    table = tmp_path / "assign.tsv"  # as the split files of the UTKFace release name them
    table.write_text(
        "24_0_1_20170116220224657.jpg\tfolder3\n44_1_4_20170116235150272.jpg\tfolder3\n"
        "55_0_0_20170116232725357.jpg\tfolder3\n"
    )
    out = tmp_path / "m.tsv"
    assert make_manifest.main([str(root), "--out", str(out), "--assign", str(table)]) == 0
    _, splits = read_manifest(out.read_text(encoding="utf-8"))
    assert splits == {"folder3": names}  # a suffix without its dot is not matched
