"""A label in a file of its own beside the image, and names without a separator."""

from __future__ import annotations

import gzip
import io
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_listed_cards import catalog, sha, write  # noqa: F401  (fixture)

from tysirai import service
from tysirai.catalog.listed import TreeEntry, name_pattern
from tysirai.catalog.scanner import ScanError
from tysirai.data.functions import read_pts, read_xy
from tysirai.data.loaders import DataNotFoundError, load_dataset

NAME = "lab/Beside@v1"
PHOTOS = ["001A02", "001A05a", "001A05b", "010A41"]


def pts(n: int) -> bytes:
    return f"version: 1\nn_points: 2\n{{\n{n}.5 1\n2 3\n}}\n".encode()


@pytest.fixture
def beside(catalog: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:  # noqa: F811
    pytest.importorskip("datasets")
    image = pytest.importorskip("PIL.Image")
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    rows, root = ["split\tpath\tsize\tsha256"], tmp_path / "beside"
    for n, name in enumerate(PHOTOS):
        buffer = io.BytesIO()
        image.new("RGB", (8, 6), (n, n, n)).save(buffer, "PNG")
        for split, path, data in (
            ("all", f"images/{name}.JPG", buffer.getvalue()),
            ("", f"points/{name.lower()}.pts", pts(n)),
        ):
            write(root / path, data)
            rows.append(f"{split}\t{path}\t{len(data)}\t{sha(data)}")
    folder = catalog / "Beside"
    listed = write(folder / "manifests/release.tsv.gz", gzip.compress("\n".join(rows).encode()))
    entries: list[dict[str, Any]] = [
        {"path": "images/{identity:3}A{age:2}*.JPG", "field": "image", "labels": "in the name"},
        {"path": "points/{identity:3}a{age:2}*.pts", "field": "points", "read": "points.pts@1"},
    ]
    tree = write(folder / "files.yaml", {"files": "files/1", "card": NAME, "tree": entries})
    card = yaml.safe_load((catalog / "Toy/card.yaml").read_text(encoding="utf-8"))
    card |= {
        "name": "lab/Beside",
        "version": "v1",
        "layers": {
            "age": card["layers"]["age"],
            "identity": {"type": "face.identity", "scheme": "number"},
            "points": {"type": "face.landmarks", "scheme": "x, y in pixels"},
        },
        "splits": {"all": {"size": 4}},
        "files": {
            "format": "image-folder", "list": "manifests/release.tsv.gz", "names": "readable",
        },
        "sha256": {"files.yaml": tree, "manifests/release.tsv.gz": listed},
    }  # fmt: skip
    write(folder / "card.yaml", card)
    (copy,) = service.data_scan([root])["copies"]
    assert (copy["splits_ok"], copy["missing"], copy["extra"]) == (["all"], [], [])
    return root


def test_each_image_has_its_points(beside: Path) -> None:
    rows = list(load_dataset(NAME, "all"))
    assert [(r["identity"], r["age"], r["points"]) for r in rows] == [
        ("001", 2, [[0.5, 1.0], [2.0, 3.0]]),
        ("001", 5, [[1.5, 1.0], [2.0, 3.0]]),
        ("001", 5, [[2.5, 1.0], [2.0, 3.0]]),
        ("010", 41, [[3.5, 1.0], [2.0, 3.0]]),
    ]


def test_only_the_files_that_are_asked_for_are_read(beside: Path) -> None:
    (beside / "points/001a05b.pts").write_bytes(b"other")
    data = load_dataset(NAME, "all", needs=["image", "age"])
    assert len(data) == 4 and "points" not in data.column_names


def test_a_changed_or_missing_file_with_a_label(beside: Path) -> None:
    file = beside / "points/001a05b.pts"
    file.write_bytes(pts(9) + b" ")
    with pytest.raises(ScanError, match=r"001a05b\.pts does not match"):
        load_dataset(NAME, "all")
    file.unlink()
    (copy,) = service.data_scan([beside])["copies"]
    assert copy["missing"] == ["points/001a05b.pts"]
    assert [r["points"] is None for r in load_dataset(NAME, "all")] == [False, False, True, False]
    with pytest.raises(DataNotFoundError, match="1 of the 4 samples"):
        load_dataset(NAME, "all", needs=["points"])
    assert len(load_dataset(NAME, "all", needs=["points"], missing="drop")) == 3


def test_a_part_with_a_width() -> None:
    pattern = name_pattern("{who:3}A{age:2}*.JPG", {"who"})
    found = pattern.fullmatch("001A02a.JPG")
    assert found is not None and found.groupdict() == {"who": "001", "age": "02"}
    assert not pattern.fullmatch("01A02.JPG") and not pattern.fullmatch("001Ab2.JPG")


def test_wrong_points_and_wrong_entries() -> None:
    with pytest.raises(ValueError, match="number of points"):
        read_pts(b"n_points: 3\n{\n1 2\n}")
    assert read_xy(b"1.5 2\n3 4\n\n") == [[1.5, 2.0], [3.0, 4.0]]
    with pytest.raises(ValueError, match="one x y"):
        read_xy(b"1 2 3\n")
    with pytest.raises(ValueError, match="one layer"):
        TreeEntry.model_validate({"path": "a", "field": ["b", "c"], "read": "points.pts@1"})
