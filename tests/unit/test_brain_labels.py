"""The brain pack: the Figshare slice reader and the layout by patient, on synthetic slices."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from tysirai.data.loaders import _labels  # noqa: E402
from tysirai.packs.brain import read_figshare, read_slice, to_uint8  # noqa: E402
from tysirai.packs.brain.layout import layout  # noqa: E402


def write_slice(path: Path, image: np.ndarray, label: int, pid: str) -> None:
    """A slice as MATLAB v7.3 writes it: arrays column first, the PID as 16-bit characters."""
    with h5py.File(path, "w") as f:
        g = f.create_group("cjdata")
        g["image"] = image.astype(np.int16).T
        g["label"] = np.array([[float(label)]])
        g["PID"] = np.array([[ord(c)] for c in pid], dtype=np.uint16)
        g["tumorMask"] = np.zeros(image.shape[::-1], np.uint8)


def test_read_slice_transposes_the_matlab_array(tmp_path: Path) -> None:
    image = np.arange(12).reshape(3, 4)  # 3 rows, 4 columns in MATLAB
    write_slice(tmp_path / "1.mat", image, 2, "MR0531C")
    found = read_slice(tmp_path / "1.mat")
    assert found["label"] == 2 and found["patient"] == "MR0531C"
    np.testing.assert_array_equal(found["image"], image)


def test_to_uint8_rounds_half_away_from_zero_as_matlab() -> None:
    # 255 / 6 * 1 = 42.5: MATLAB gives 43, numpy's round would give 42
    out = to_uint8(np.array([[0, 1, 6]], np.int16))
    assert out.dtype == np.uint8 and out.tolist() == [[0, 43, 255]]
    assert to_uint8(np.full((2, 2), 7, np.int16)).tolist() == [[0, 0], [0, 0]]


def test_layout_by_patient_then_read(tmp_path: Path) -> None:
    release, out = tmp_path / "release", tmp_path / "copy"
    release.mkdir()
    write_slice(release / "1.mat", np.array([[0, 6], [3, 1]]), 1, "100360")
    write_slice(release / "2.mat", np.array([[5, 5], [0, 9]]), 3, "MR054683")
    (release / "cvind.mat").write_bytes(b"folds")
    (release / "README 2024.txt").write_text("readme")
    assert layout(release, out) == 2
    assert (out / "100360" / "1.mat").read_bytes() == (release / "1.mat").read_bytes()
    assert (out / "cvind.mat").is_file() and (out / "README 2024.txt").is_file()
    found = read_figshare(out, ["100360/1.mat", "MR054683/2.mat", "cvind.mat"])
    assert sorted(found) == ["100360/1.mat", "MR054683/2.mat"]
    first = found["100360/1.mat"]
    assert first["tumor"] == 0 and first["patient"] == "100360"
    assert first["image"].mode == "RGB" and first["image"].size == (2, 2)
    assert np.asarray(first["image"])[:, :, 0].tolist() == [[0, 255], [128, 43]]
    assert found["MR054683/2.mat"]["tumor"] == 2
    assert _labels("brain.figshare") is read_figshare


def test_read_figshare_refuses_a_file_in_the_folder_of_another_patient(tmp_path: Path) -> None:
    (tmp_path / "100360").mkdir()
    write_slice(tmp_path / "100360" / "1.mat", np.eye(2), 1, "100416")
    with pytest.raises(ValueError, match="patient 100416"):
        read_figshare(tmp_path, ["100360/1.mat"])


def test_read_slice_refuses_a_label_out_of_range(tmp_path: Path) -> None:
    write_slice(tmp_path / "1.mat", np.eye(2), 4, "100360")
    with pytest.raises(ValueError, match="label 4"):
        read_slice(tmp_path / "1.mat")


def test_load_dataset_takes_the_image_that_the_reader_decodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("datasets")
    from tysirai.catalog.cards import DatasetCard
    from tysirai.catalog.scanner import Registry, scan
    from tysirai.data.loaders import load_dataset
    from tysirai.hosts.integrity import sha256_file

    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf"))
    copy = tmp_path / "copy"
    (copy / "100360").mkdir(parents=True)
    write_slice(copy / "100360" / "7.mat", np.array([[0, 6], [3, 1]]), 2, "100360")
    rels = ["100360/7.mat"]
    card = DatasetCard.parse(
        {
            "name": "lab/Slices",
            "version": "v1",
            "title": "Slices",
            "tasks": ["medical/classification/multiclass"],
            "license": {
                "name": "unknown",
                "redistribution": "unstated",
                "commercial": "unstated",
                "checked": "2026-12-24",
            },
            "acquire": {"access": "open", "source": "https://example.org"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {
                "id": "{path}",
                "media": {"image": "image"},
                "cluster": {"unit": "patient", "pattern": "^([^/]+)/"},
            },
            "layers": {
                "tumor": {"type": "cls.label", "scheme": "0 meningioma, 1 glioma, 2 pituitary"}
            },
            "splits": {"fold1": {"size": 1}},
            "variants": {
                "by-patient": {
                    "format": "image-folder",
                    "labels": "brain.figshare",
                    "columns": {"image": "image", "tumor": "tumor"},
                    "splits": {"fold1": rels},
                    "files": {rels[0]: sha256_file(copy / rels[0])},
                }
            },
        }
    )
    catalog = tmp_path / "catalog"
    card.save(catalog / "Slices")
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    data = load_dataset("lab/Slices@v1", "fold1", catalogs=[catalog])
    row = data[0]
    assert row["sample_id"] == "100360/7.mat" and row["tumor"] == 1
    assert row["image"].mode == "RGB"
    assert np.asarray(row["image"])[:, :, 1].tolist() == [[0, 255], [128, 43]]
    assert (
        card.samples.cluster is not None and card.samples.cluster.of(row["sample_id"]) == "100360"
    )
