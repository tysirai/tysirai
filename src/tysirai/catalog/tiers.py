"""Catalog search: the user catalogs of the configuration, then the core catalog.

The core catalog is `datasets/` of the catalog folder given by `tysirai.catalog.source` (the
published `tysirai/catalog`, kept in the cache, or a local folder). A card is found by its
logical name and version (`tysirai/IIIT5K-STR@v1`); the first catalog in order that has the
name gives the card. A renamed card is found by its old names too (`tysirai.catalog.names`).

Built on: the dataset cards (`tysirai.catalog.cards`) and the user configuration.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from tysirai.catalog.cards import CARD_FILE, DatasetCard, card_folder, earlier_cards, load_catalog
from tysirai.catalog.names import load_names
from tysirai.catalog.source import core_root
from tysirai.hosts.config import home, load_config
from tysirai.hosts.names import LATEST, RefError, parse_ref

__all__ = [
    "CatalogError",
    "Found",
    "all_cards",
    "catalog_dirs",
    "core_catalog",
    "find_card",
    "imported_catalogs",
    "imports_folder",
    "list_cards",
    "own_root",
]


class CatalogError(LookupError):
    """A dataset name cannot be resolved in the catalogs."""


@dataclass(frozen=True)
class Found:
    """A card and the catalog folder it was found in."""

    card: DatasetCard
    catalog: Path
    pinned: bool
    """`False` if the name had no version and the latest one was taken."""

    @property
    def folder(self) -> Path:
        """The folder of the card, which also has its lists and its `protocols.yaml`."""
        return card_folder(self.catalog / self.card.short_name, self.card.version)


def core_catalog() -> Path:
    """The dataset cards of the core catalog (`<catalog>/datasets`)."""
    return core_root() / "datasets"


def catalog_dirs(extra: list[Path] | None = None, *, core: bool = True) -> list[Path]:
    """Catalog folders in search order: `extra`, the configured catalogs, the datasets of the
    user (`own_root`), the core catalog.

    With `core=False` the core catalog is left out, so it is not fetched.
    """
    dirs = list(extra or []) + [Path(p) for p in load_config().catalogs]
    dirs += sorted(home().glob("own/*/datasets"))
    if core:
        dirs.append(core_catalog())
    return [d for d in dirs if d.is_dir()]


def own_root(dataset: str) -> Path:
    """The folder of the user for `org/name`: the cards that `tysirai data init` writes
    (`datasets/`) and the folds that are made here (`benchmarks/`). It has one folder per `org`."""
    return home() / "own" / dataset.partition("/")[0]


def imports_folder() -> Path:
    """The folder of the protocols of other people (`tysirai protocol import`)."""
    return home() / "protocols"


def imported_catalogs(dataset: str = "*/*") -> list[Path]:
    """The folders of the imported protocols of `org/name`, each a small catalog with the card and
    the benchmark that it needs. They are searched after every catalog."""
    return sorted(imports_folder().glob(f"{dataset}/[!.]*"))


def list_cards(dirs: list[Path] | None = None) -> dict[str, Found]:
    """Every card of the catalogs, by name; a name is taken from the first catalog that has it.

    Only the latest version of each dataset (`<name>/card.yaml`); see `all_cards`.
    """
    found: dict[str, Found] = {}
    for folder in dirs if dirs is not None else [*catalog_dirs(), *imported_catalogs()]:
        for name, card in load_catalog(folder).items():
            found.setdefault(name, Found(card, folder, True))
    return found


def all_cards(dirs: list[Path] | None = None) -> list[DatasetCard]:
    """Every card of every catalog, one per name and version (the first catalog in order wins).

    The scanner uses all of them, so a copy of any version that `find_card` can return is
    recognized.
    """
    seen: dict[tuple[str, str], DatasetCard] = {}
    for folder in dirs if dirs is not None else [*catalog_dirs(), *imported_catalogs()]:
        latest = load_catalog(folder)
        for card in [*latest.values(), *earlier_cards(folder, latest)]:
            seen.setdefault((card.name, card.version), card)
    return list(seen.values())


def find_card(name: str, dirs: list[Path] | None = None) -> Found:
    """The card of `org/name@v1`, `org/name@latest` or `org/name` (latest, `pinned=False`).

    With a version, the first catalog in order that has that version of the name gives the
    card; without one (or with `latest`), the first catalog that has the name. A name that no
    catalog has is searched again under the other names of the dataset (`names.yaml` of the core
    catalog, or beside the last folder of `dirs`).
    """
    try:
        ref = parse_ref(name)
    except RefError as exc:
        raise CatalogError(str(exc)) from None
    if ref.kind != "logical":
        raise CatalogError(f"{name!r}: a dataset is named 'org/name@v1'")

    def search(folders: list[Path], repos: list[str]) -> list[Found]:
        # a card lives only in the folder of its short name (load_catalog refuses any other),
        # so reading that one file finds what a parse of the whole catalog would find
        found = []
        for folder in folders:
            for repo in repos:
                path = card_folder(folder / repo.split("/", 1)[1], ref.version) / CARD_FILE
                if os.path.lexists(path):  # an unreadable card of the name is an error, not absent
                    card = DatasetCard.load(path)
                    if card.name == repo:
                        found.append(Found(card, folder, ref.version is not None))
        return found

    def enough(found: list[Found]) -> bool:
        latest = ref.version is None or ref.version == LATEST
        return bool(found) and (latest or any(f.card.version == ref.version for f in found))

    folders = dirs if dirs is not None else catalog_dirs(core=False)
    found = search(folders, [ref.repo])
    if not enough(found):
        if dirs is None:  # the core catalog is fetched only when the others do not have the card
            folders = catalog_dirs()
        names = load_names(folders[-1].parent).all(ref.repo) if folders else [ref.repo]
        # the name asked first, then the others: a private catalog can still have the old one
        found = search(folders, [ref.repo, *(n for n in names if n != ref.repo)])
        if dirs is None and not enough(found):
            found += search(imported_catalogs(ref.repo), [ref.repo])
    if not found:
        raise CatalogError(f"{ref.repo} is in no catalog")
    if ref.version is None or ref.version == LATEST:
        return found[0]
    for item in found:
        if item.card.version == ref.version:
            return item
    earlier = [p for f in found for p in f.folder.glob(f"v[0-9]*/{CARD_FILE}")]
    known = sorted({*(f.card.version for f in found), *(p.parent.name for p in earlier)})
    raise CatalogError(f"{ref.repo}@{ref.version} not found; the catalogs have {known}")
