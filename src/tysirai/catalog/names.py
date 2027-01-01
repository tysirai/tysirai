"""The names of a dataset: cards renamed, versions with the same samples, and datasets made from
another one (#891).

A card has the name of its dataset, whatever the task. `names.yaml`, at the root of the catalog,
keeps what the cards cannot say about each other:

    names: names/1
    renamed:                             # old name: the name of the card
      tysirai/Toy-Age: tysirai/Toy
    same_samples:                        # versions of a card that differ in their labels only
      tysirai/Toy: [[v1, v2]]
    derived_from:                        # other samples, made from those of these datasets
      tysirai/Toy-Crops: [tysirai/Toy]

It is a separate file, since the hash of a card is in the id of every run. A catalog without it
has no such names.

Built on: pydantic, PyYAML, the catalog source.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from tysirai.core.schema import load_yaml

__all__ = ["NAMES_FILE", "Names", "NamesError", "known_names", "load_names"]

NAMES_FILE = "names.yaml"

Name = Annotated[str, Field(pattern=r"^[^\s/@]+/[^\s/@]+$")]


class NamesError(ValueError):
    """`names.yaml` cannot be read."""


class Names(BaseModel):
    """`names.yaml` of a catalog. Every method takes a name with or without its version."""

    model_config = ConfigDict(extra="forbid")

    names: Literal["names/1"] = "names/1"
    renamed: dict[Name, Name] = Field(default_factory=dict)
    same_samples: dict[Name, list[Annotated[list[str], Field(min_length=2)]]] = Field(
        default_factory=dict
    )
    derived_from: dict[Name, Annotated[list[Name], Field(min_length=1)]] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def _check(self) -> Names:
        used = {*self.renamed.values(), *self.same_samples, *self.derived_from}
        used.update(source for sources in self.derived_from.values() for source in sources)
        if old := sorted(used & set(self.renamed)):
            raise ValueError(f"{old} are old names: write the name of the card")
        if loops := sorted(n for n in self.derived_from if n in self._sources(n)):
            raise ValueError(f"derived_from: {loops} are made from themselves")
        return self

    def current(self, ref: str) -> str:
        """The name of the card, without the version."""
        name = ref.partition("@")[0]
        return self.renamed.get(name, name)

    def all(self, ref: str) -> list[str]:
        """Every name of the dataset, the one of the card first."""
        name = self.current(ref)
        return [name, *sorted(old for old, new in self.renamed.items() if new == name)]

    def same(self, a: str, b: str) -> bool:
        """The same dataset under any of its names, in any version."""
        return self.current(a) == self.current(b)

    def same_version(self, a: str, b: str) -> bool:
        """The same samples with the same ids: the same dataset, in the same version or in two
        versions that differ in their labels only."""
        if not self.same(a, b):
            return False
        versions = {a.partition("@")[2], b.partition("@")[2]}
        groups = self.same_samples.get(self.current(a), [])
        return len(versions) == 1 or any(versions <= set(group) for group in groups)

    def same_card(self, a: str, b: str) -> bool:
        """The same dataset in the same version, so with the same labels."""
        return self.same(a, b) and a.partition("@")[2] == b.partition("@")[2]

    def with_versions(self, dataset: str, version: str, earlier: Iterable[str]) -> Names:
        """These names, and the `earlier` versions of a dataset whose sample ids are those of
        `version`, as its card says (`same_samples` of a card of the format 3)."""
        if not (versions := list(earlier)):
            return self
        name = self.current(dataset)
        groups = [*self.same_samples.get(name, []), [version, *versions]]
        return self.model_copy(update={"same_samples": {**self.same_samples, name: groups}})

    def related(self, a: str, b: str) -> bool:
        """Two datasets that share a source, or one made from the other: their samples have
        other ids and can show the same thing."""
        a, b = self.current(a), self.current(b)
        return a != b and bool({a, *self._sources(a)} & {b, *self._sources(b)})

    def _sources(self, name: str) -> set[str]:
        found: set[str] = set()
        todo = list(self.derived_from.get(name, []))
        while todo:
            if (source := todo.pop()) not in found:
                found.add(source)
                todo += self.derived_from.get(source, [])
        return found


def load_names(root: Path | None = None) -> Names:
    """The names of the core catalog, or of the catalog folder `root`."""
    from tysirai.catalog.source import core_root

    path = (root or core_root()) / NAMES_FILE
    try:
        stat = path.stat()
    except FileNotFoundError:
        return Names()
    return _read(path, stat.st_mtime_ns, stat.st_size)


def known_names() -> Names:
    """The names of the core catalog; none when it cannot be fetched, so that work on datasets
    that were not renamed needs no network."""
    from tysirai.catalog.source import CatalogUnavailableError

    try:
        return load_names()
    except CatalogUnavailableError:
        return Names()


@lru_cache(maxsize=8)
def _read(path: Path, mtime_ns: int, size: int) -> Names:
    try:
        return Names.model_validate(load_yaml(path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, yaml.YAMLError, ValidationError) as exc:
        raise NamesError(f"{path.name}: {exc}") from None
