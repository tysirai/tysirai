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
