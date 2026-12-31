"""Image files give the same 8-bit RGB pixels in every path, and are refused when they cannot
(#827)."""

from pathlib import Path

import datasets
import numpy as np
import PIL.Image as PIL
import pyarrow as pa
import pytest

from tysirai.data.images import ImageDepthError, rgb
from tysirai.data.photos import DamagedImageWarning, Photo, beside
from tysirai.eval.evaluator import EvaluationError, _read_mask, _read_rows, _to_tensor
from tysirai.service import read_image

RAMP = np.linspace(0, 255, 96).astype(np.uint8).reshape(8, 12)


@pytest.mark.parametrize("mode", ["L", "1", "P", "LA", "RGB", "RGBA", "CMYK", "YCbCr"])
def test_an_8_bit_image_keeps_the_pixels_of_pillow(tmp_path: Path, mode: str) -> None:
    image = PIL.fromarray(np.stack([RAMP, RAMP[::-1], 255 - RAMP], axis=-1)).convert(mode)
    file = tmp_path / ("a.tiff" if mode in ("CMYK", "YCbCr") else "a.png")
    image.save(file)
    with PIL.open(file) as saved:
        assert saved.mode == mode
        want = np.asarray(saved.convert("RGB"))
        assert np.array_equal(np.asarray(rgb(saved)), want)
        assert np.array_equal(_to_tensor(saved).permute(1, 2, 0).numpy(), want)
    assert np.array_equal(read_image(file)[0].permute(1, 2, 0).numpy(), want)


@pytest.mark.parametrize(
    ("suffix", "dtype", "top"),
    [("png", np.uint16, 65535), ("tiff", np.uint16, 4095), ("tiff", np.int32, 70000),
     ("tiff", np.float32, 1.0)],
)  # fmt: skip
def test_more_than_8_bits_is_refused(tmp_path: Path, suffix: str, dtype: type, top: float) -> None:
    file = tmp_path / f"xray.{suffix}"
    PIL.fromarray((RAMP / 255 * top).astype(dtype)).save(file)
    with pytest.raises(ImageDepthError, match=rf"^xray\.{suffix} is not .* 0 to {top:g}\)"):
        read_image(file)
    rows = datasets.Dataset.from_dict({"sample_id": ["test/7"], "image": [str(file)]})
    with pytest.raises(ImageDepthError, match=r"^test/7 is not an 8-bit"):
        _read_rows(rows.cast_column("image", datasets.Image()), 0, 1, 1, "image")
    with PIL.open(file) as image, pytest.raises(ImageDepthError, match=rf"xray\.{suffix} is not"):
        rgb(image)  # no name given: its file


def test_masks_of_0_and_1_are_refused(tmp_path: Path) -> None:
    half = np.zeros((8, 8), np.uint8)
    half[:4] = 1
    file = tmp_path / "m.png"
    for scale in (1, 127):
        PIL.fromarray(half * scale).save(file)
        with pytest.raises(EvaluationError, match=rf"m\.png: no pixel .* \(its values: 0, {scale}"):
            _read_mask(str(file))
    PIL.fromarray(half * 255).save(file)
    assert np.array_equal(_read_mask(str(file)), half == 1)
    PIL.fromarray(half.astype(bool)).save(file)  # a 1-bit file: Pillow reads 0 and 255
    assert np.array_equal(_read_mask(str(file)), half == 1)
    PIL.fromarray(half * 0).save(file)  # a really empty mask
    assert not _read_mask(str(file)).any()


def test_a_photo_that_is_cut_short(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pixels = np.kron(RAMP, np.ones((16, 16), np.uint8))
    PIL.fromarray(pixels).convert("RGB").save(tmp_path / "whole.jpg")
    data = (tmp_path / "whole.jpg").read_bytes()
    (tmp_path / "cut.jpg").write_bytes(data[: len(data) * 3 // 4])
    (tmp_path / "lost.jpg").write_bytes(data[:100])
    files = [str(tmp_path / f"{name}.jpg") for name in ("whole", "cut", "lost")]
    column = datasets.Dataset.from_dict({"image": files}).cast_column("image", Photo())
    assert column.features["image"] == datasets.Image() == Photo()
    # the other steps of a user keep it
    kept = datasets.concatenate_datasets([column.select([2, 1, 0]).flatten_indices(), column])
    with pytest.warns(DamagedImageWarning, match=r"cut\.jpg is cut short .* grey"):
        cut = np.asarray(kept[1]["image"])
    whole = np.asarray(kept[2]["image"])
    assert (cut[:32] == whole[:32]).all() and (cut[-16:] == 128).all()
    monkeypatch.setattr("PIL.ImageFile.LOAD_TRUNCATED_IMAGES", True)
    assert (np.asarray(PIL.open(files[1]).convert("RGB")) == cut).all()  # as Pillow reads it
    monkeypatch.undo()
    with pytest.raises(OSError, match=r"lost\.jpg: "):  # nothing to show
        kept[0]
    with pytest.raises(OSError, match="truncated"):  # Pillow itself is as before
        PIL.open(files[1]).load()


def test_a_field_made_from_a_photo_that_is_cut_short(tmp_path: Path) -> None:
    from tysirai.data.derive import Applied, _add

    PIL.fromarray(np.kron(RAMP, np.ones((16, 16), np.uint8))).save(tmp_path / "a.jpg")
    data = (tmp_path / "a.jpg").read_bytes()
    (tmp_path / "a.jpg").write_bytes(data[: len(data) * 3 // 4])
    column = datasets.Dataset.from_dict({"image": [str(tmp_path / "a.jpg")], "n": [1]})
    column = column.cast_column("image", Photo())
    spec = {"from": "image", "apply": "image.resize@1", "settings": {"width": 8, "height": 8}}
    feature = Applied({"image": column.features["image"]}, spec)
    table = pa.table({"image": column.data.column("image")}).combine_chunks()
    chunks = [pa.StructArray.from_arrays(b.columns, names=["image"]) for b in table.to_batches()]
    made = _add(column, "small", pa.chunked_array(chunks, type=feature()), feature)
    made = beside(made, datasets.Dataset.from_dict({"other": [2]})).select([0])
    with pytest.warns(DamagedImageWarning):
        row = made[0]
    assert row["small"].size == (8, 8) and row["image"].size == (192, 128) and row["other"] == 2
