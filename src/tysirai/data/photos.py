"""The image column of a dataset that is read from files: a photo whose file is cut short, as some
releases have them, is read as far as it goes, with a warning, in place of an error.

Only JPEG files are read this way. The missing part is grey, the same pixels as with the switch
`LOAD_TRUNCATED_IMAGES` of Pillow, which would change every image of the program and say nothing.

Built on: datasets (Hugging Face), Pillow.
"""

from __future__ import annotations

import copy
import warnings
from pathlib import Path
from typing import Any

import datasets

__all__ = ["DamagedImageWarning", "HiddenPhoto", "Photo", "beside", "joined"]


class DamagedImageWarning(UserWarning):
    """A photo is cut short: the part that is missing is grey."""


class Photo(datasets.Image):
    """`datasets.Image`, equal to it and saved as it, that also reads a photo that is cut short."""

    def __eq__(self, other: object) -> bool:
        return isinstance(other, datasets.Image) and vars(self) == vars(other)

    __hash__ = None  # type: ignore[assignment]  # like `datasets.Image`

    def _name(self, path: str | None) -> str:
        """The photo in the text of the warning."""
        return "/".join(Path(path).parts[-3:]) if path else "a photo"

    def decode_example(self, value: dict[str, Any], token_per_repo_id: Any = None) -> Any:
        try:
            return super().decode_example(value, token_per_repo_id)
        except OSError as exc:
            path, data = value["path"], value["bytes"]
            if data is None and path is not None and Path(path).is_file():
                data = Path(path).read_bytes()
            if data is None or not data.startswith(b"\xff\xd8"):
                raise
            name = self._name(path)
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


class HiddenPhoto(Photo):
    """A photo of a card that hides the names of its files: the warning does not have the name."""

    def _name(self, path: str | None) -> str:
        return "a photo"


def joined(parts: list[Any]) -> Any:
    """The rows of all `parts`. `datasets` keeps the features of the first one only: a photo
    whose name is hidden in one of them stays hidden, also as the source of a derived field."""
    out = datasets.concatenate_datasets(parts)
    out.info.features = datasets.Features(
        {
            name: _hidden([kind, *(p.features[name] for p in parts if name in p.features)])
            for name, kind in out.features.items()
        }
    )
    return out


def _hidden(kinds: list[Any]) -> Any:
    """The first of the features of a column, with the photos that any of them hides hidden."""
    if found := [kind for kind in kinds if isinstance(kind, HiddenPhoto)]:
        return found[0]
    first = kinds[0]
    if type(first).__name__ == "Applied":  # `tysirai.data.derive`, which imports this module
        same = [kind for kind in kinds if type(kind) is type(first)]  # or null: an empty column
        first = copy.copy(first)
        first.sources = {s: _hidden([kind.sources[s] for kind in same]) for s in first.sources}
    return first


def beside(data: Any, column: Any) -> Any:
    """`data` with the columns of `column` added. `datasets` makes the features of such a table
    again from their saved form, where a `Photo` is a `datasets.Image`: they are put back."""
    out = datasets.concatenate_datasets([data, column], axis=1)
    out.info.features = datasets.Features({**data.features, **column.features})
    return out
