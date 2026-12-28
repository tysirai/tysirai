"""Image files give the same 8-bit RGB pixels in every path, and are refused when they cannot
(#827)."""

from pathlib import Path

import numpy as np
import PIL.Image as PIL
import pytest

from tysirai.data.images import ImageDepthError, rgb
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
    with PIL.open(file) as image, pytest.raises(ImageDepthError, match=r"^test/7 is not an 8-bit"):
        _read_rows(Rows(sample_id=["test/7"], image=[image]), *READ)
    with PIL.open(file) as image, pytest.raises(ImageDepthError, match=rf"xray\.{suffix} is not"):
        rgb(image)  # no name given: its file


class Rows(dict[str, list[object]]):
    """One batch of a dataset."""

    def __getitem__(self, key: object) -> object:
        return self if isinstance(key, slice) else super().__getitem__(key)


READ = (0, 1, 1, "image")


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
