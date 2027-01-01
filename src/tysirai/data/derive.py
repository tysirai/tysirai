"""Derived fields (`tysirai.catalog.derived`) as columns of a `datasets.Dataset`.

A field of labels and numbers is computed at once. A field of an image, an array or another medium
is computed each time a sample is read, by the feature type `Applied` of its column, so the
transforms and formats of the user still work on it. With `when: once` it is computed one time and
kept in the cache folder.

Built on: datasets (Hugging Face), pyarrow.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from datasets.features.features import generate_from_dict, register_feature

from tysirai.catalog.cards import ArraySpec, DatasetCard
from tysirai.catalog.derived import Derived, _files, trusting_code
from tysirai.data.photos import beside

__all__ = ["Applied", "derive"]


@dataclass
class Applied:
    """The feature of a column that holds the stored values of the fields a function reads."""

    sources: dict[str, Any]
    """Field to its own feature."""
    spec: dict[str, Any]
    arrays: dict[str, Any] = field(default_factory=dict)
    """Field to its array in the card."""
    file: str | None = None
    id: str | None = field(default=None, repr=False)
    dtype: ClassVar[str] = "dict"
    _type: str = field(default="tysirai.Applied", init=False, repr=False)

    def __post_init__(self) -> None:  # `datasets` writes a feature as a dict, and reads it back
        self.sources = {
            k: generate_from_dict(v) if isinstance(v, dict) and "_type" in v else v
            for k, v in self.sources.items()
        }

    def __call__(self) -> Any:
        from datasets.features.features import get_nested_type

        return get_nested_type(self.sources)

    def __setstate__(self, state: dict[str, Any]) -> None:  # in a worker process
        self.__dict__ = state
        if self.file is not None:
            _files[self.spec["sha256"]] = Path(self.file)

    def __getstate__(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if k != "_make"}

    def encode_example(self, value: Any) -> Any:
        raise TypeError("a field made by a function is not written: use when: once")

    def decode_example(self, value: Any, token_per_repo_id: Any = None) -> Any:
        from datasets.features.features import decode_nested_example

        if "_make" not in self.__dict__:
            with trusting_code():  # allowed when the column was made
                self.__dict__["_make"] = Derived.model_validate(self.spec).make()
        given = []
        for name, feature in self.sources.items():
            one = value[name]
            if one is not None and name in self.arrays:
                from tysirai.data.arrays import read_array

                one = read_array(one, ArraySpec.model_validate(self.arrays[name]), name)
            elif one is not None:
                one = decode_nested_example(feature, one)
            given.append(one)
        return self.__dict__["_make"](*given)


with warnings.catch_warnings():  # `datasets` says that this function is experimental
    warnings.simplefilter("ignore", UserWarning)
    register_feature(Applied, "tysirai.Applied")


def derive(data: Any, fields: Mapping[str, Derived], card: DatasetCard, key: str) -> Any:
    """`data` with the column of each of `fields`, which are in the order they are needed. `key`
    names the samples, for the cache of `when: once`."""
    for name, spec in fields.items():
        if lost := [s for s in spec.source if s not in data.column_names]:
            from tysirai.data.loaders import DataNotFoundError

            raise DataNotFoundError(f"{card.name}: {name!r} is made from {lost}, not in this copy")
        data = _with(data, name, spec, card, key)
        key = f"{key} {name} {spec.content()}"
    return data


def _with(data: Any, name: str, spec: Derived, card: DatasetCard, key: str) -> Any:
    import pyarrow as pa
    from datasets.features.features import require_decoding

    make = spec.make()  # a function that may not run is an error now, not at the first sample
    arrays = {s: card.samples.arrays[s] for s in spec.source if s in card.samples.arrays}
    if not arrays and not any(require_decoding(data.features[s]) for s in spec.source):
        columns = [data[s][:] for s in spec.source]
        values = [make(*row) for row in zip(*columns, strict=True)]
        return data.add_column(name, values)
    data = data.flatten_indices() if data._indices is not None else data
    table = data.data.table.select(spec.source).combine_chunks()
    chunks = [
        pa.StructArray.from_arrays(batch.columns, names=spec.source) for batch in table.to_batches()
    ]
    feature = Applied(
        {s: data.features[s] for s in spec.source},
        spec.model_dump(mode="json", by_alias=True, exclude_none=True),
        {s: a.model_dump(mode="json", exclude_none=True) for s, a in arrays.items()},
        str(_files[spec.sha256]) if spec.sha256 is not None else None,
    )
    column = pa.chunked_array(chunks, type=feature())
    data = _add(data, name, column, feature)
    return data if spec.when == "each" else _kept(data, name, spec, card, key)


def _add(data: Any, name: str, column: Any, feature: Any) -> Any:
    import datasets
    import pyarrow as pa

    info = datasets.DatasetInfo(features=datasets.Features({name: feature}))
    one = datasets.Dataset(pa.table({name: column}), info=info)
    return beside(data, one)


def _kept(data: Any, name: str, spec: Derived, card: DatasetCard, key: str) -> Any:
    """`data` with the values of the column `name` read from the cache folder, made if needed."""
    import datasets

    from tysirai.data.loaders import read_column
    from tysirai.hosts.config import cache_dir
    from tysirai.runs.store import canonical_hash

    made = canonical_hash(
        {
            "card": card.model_dump(mode="json"), "samples": key, "field": spec.content(),
            "ids": read_column(data, "sample_id"),
        }
    )  # fmt: skip
    column = datasets.Dataset.from_generator(
        _values,
        cache_dir=str(cache_dir() / "fields"),
        gen_kwargs={"data": data.select_columns([name]), "name": name},
        fingerprint=made,
    )
    return beside(data.remove_columns([name]), column)


def _values(data: Any, name: str) -> Any:
    for row in data:
        value = row[name]
        if hasattr(value, "shape"):
            raise ValueError(
                f"{name}: when: once keeps images, numbers and text, not arrays: use each"
            )
        yield {name: value}
