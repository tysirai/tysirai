"""Image files as 8-bit RGB: the one conversion of the evaluator, the trainer, the service and
the label readers, so that all of them give a model the same pixels.

Built on: Pillow.
"""

from __future__ import annotations

from typing import Any


class ImageDepthError(ValueError):
    """An image with more than 8 bits per value, which has no single right 8-bit version."""


def rgb(image: Any, name: str = "") -> Any:
    """A PIL image as an 8-bit RGB image. Pillow cuts 16-bit, 32-bit and float values at 255,
    and the right window depends on the data (a 12-bit X-ray divided by 256 is nearly black),
    so such an image is refused; `name` is the sample for the message (its file when not given)."""
    if image.mode in ("I", "F") or image.mode.startswith("I;16"):
        low, high = image.getextrema()
        what = name or getattr(image, "filename", "") or "the image"
        raise ImageDepthError(
            f"{what} is not an 8-bit image (Pillow mode {image.mode}, values {low:g} to "
            f"{high:g}): convert the file to 8 bits with the window that fits the data"
        )
    return image.convert("RGB")
