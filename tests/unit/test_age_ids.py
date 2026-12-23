"""The published ids of the files of a local copy of an age dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from tysirai.packs.age import ids


def test_every_file_gets_the_id_of_the_board(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "part1").mkdir()
    (tmp_path / "part1" / "10_0_0_20170104013211746.jpg").write_bytes(b"x")
    want = hashlib.sha256(b"UTKFace-Age/part1/10_0_0_20170104013211746.jpg").hexdigest()
    assert ids.ids("tysirai/UTKFace-Age@v1", tmp_path) == {
        "part1/10_0_0_20170104013211746.jpg": want
    }
    assert ids.main(["tysirai/UTKFace-Age@v1", str(tmp_path)]) == 0
    assert capsys.readouterr().out == f'{want} "part1/10_0_0_20170104013211746.jpg"\n'


def test_a_missing_root_is_refused(tmp_path: Path) -> None:
    assert ids.main(["tysirai/UTKFace-Age@v1", str(tmp_path / "none")]) == 2
