"""The image column of a dataset that is read from files: a photo whose file is cut short, as some
releases have them, is read as far as it goes, with a warning, in place of an error.

Only JPEG files are read this way. The missing part is grey, the same pixels as with the switch
`LOAD_TRUNCATED_IMAGES` of Pillow, which would change every image of the program and say nothing.

Built on: datasets (Hugging Face), Pillow.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import datasets

__all__ = ["DamagedImageWarning", "Photo", "beside"]


class DamagedImageWarning(UserWarning):
    """A photo is cut short: the part that is missing is grey."""


class Photo(datasets.Image):
    """`datasets.Image`, equal to it and saved as it, that also reads a photo that is cut short."""

    def __eq__(self, other: object) -> bool:
        return isinstance(other, datasets.Image) and vars(self) == vars(other)

    __hash__ = None  # type: ignore[assignment]  # like `datasets.Image`

    def decode_example(self, value: dict[str, Any], token_per_repo_id: Any = None) -> Any:
        try:
            return super().decode_example(value, token_per_repo_id)
        except OSError as exc:
            path, data = value["path"], value["bytes"]
            if data is None and path is not None and Path(path).is_file():
                data = Path(path).read_bytes()
            if data is None or not data.startswith(b"\xff\xd8"):
                raise
            name = "/".join(Path(path).parts[-3:]) if path else "a photo"
            try:  # with the end mark of a JPEG file, the decoder fills what is missing
                image = super().decode_example({"path": None, "bytes": data + b"\xff\xd9"})
            except OSError:
                raise OSError(f"{name}: {exc}") from exc
            warnings.warn(
                f"{name} is cut short ({exc}): the part that is missing is grey",
                DamagedImageWarning,
                stacklevel=2,
            )
            return image


def beside(data: Any, column: Any) -> Any:
    """`data` with the columns of `column` added. `datasets` makes the features of such a table
    again from their saved form, where a `Photo` is a `datasets.Image`: they are put back."""
    out = datasets.concatenate_datasets([data, column], axis=1)
    out.info.features = datasets.Features({**data.features, **column.features})
    return out
