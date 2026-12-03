"""Catalog search: the user catalogs of the configuration, then the core catalog.

The core catalog is `catalog/datasets/` of the repository; an installed package carries a copy
(`tysirai/_catalog/datasets`). A card is found by its logical name and version
(`tysirai/IIIT5K-STR@v1`); the first catalog in order that has the name gives the card.

Built on: the dataset cards (`tysirai.catalog.cards`) and the user configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from tysirai.catalog.cards import DatasetCard, load_catalog
from tysirai.hosts.config import load_config
from tysirai.hosts.names import LATEST, RefError, parse_ref

__all__ = ["CatalogError", "Found", "catalog_dirs", "core_catalog", "find_card", "list_cards"]


class CatalogError(LookupError):
    """A dataset name cannot be resolved in the catalogs."""


@dataclass(frozen=True)
class Found:
    """A card and the catalog folder it was found in."""

    card: DatasetCard
    catalog: Path
    pinned: bool
    """`False` if the name had no version and the latest one was taken."""


def core_catalog() -> Path:
    """The core catalog: the copy in the installed package, or the repository folder."""
    packaged = Path(__file__).resolve().parents[1] / "_catalog" / "datasets"
    if packaged.is_dir():
        return packaged
    return Path(__file__).resolve().parents[3] / "catalog" / "datasets"


def catalog_dirs(extra: list[Path] | None = None) -> list[Path]:
    """Catalog folders in search order: `extra`, the configured catalogs, the core catalog."""
    dirs = list(extra or []) + [Path(p) for p in load_config().catalogs] + [core_catalog()]
    return [d for d in dirs if d.is_dir()]


def list_cards(dirs: list[Path] | None = None) -> dict[str, Found]:
    """Every card of the catalogs, by name; a name is taken from the first catalog that has it.

    A catalog folder holds one version of each dataset (`<name>/card.yaml`).
    """
    found: dict[str, Found] = {}
    for folder in dirs if dirs is not None else catalog_dirs():
        for name, card in load_catalog(folder).items():
            found.setdefault(name, Found(card, folder, True))
    return found


def find_card(name: str, dirs: list[Path] | None = None) -> Found:
    """The card of `org/name@v1`, `org/name@latest` or `org/name` (latest, `pinned=False`)."""
    try:
        ref = parse_ref(name)
    except RefError as exc:
        raise CatalogError(str(exc)) from None
    if ref.kind != "logical":
        raise CatalogError(f"{name!r}: a dataset is named 'org/name@v1'")
    found = list_cards(dirs).get(ref.repo)
    if found is None:
        raise CatalogError(f"{ref.repo} is in no catalog")
    if ref.version is None:
        return Found(found.card, found.catalog, False)
    if ref.version not in (LATEST, found.card.version):
        raise CatalogError(
            f"{ref.repo}@{ref.version} not found; the catalog has {found.card.version}"
        )
    return found
