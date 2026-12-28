"""Write a variant of a dataset from its official release.

    tysirai data make org/name@v1 --from downloads --out data/name

    from tysirai.data.makers import make_variant   # the same in Python

    make_variant("org/name@v1", "release", source="downloads", out="data/name")

Some datasets are released in a form that the loaders do not read, for example an archive of raw
records. The variant of the card then names a maker: a function registered by TysirAI or a pack
with `register_maker`. A card only names it and never carries code.

The user downloads the official files, under their terms; a maker downloads nothing. The files
are checked against the SHA-256 of the card before they are read, and the files written are
checked against the SHA-256 of the variant, as any other copy. A maker must therefore write the
same bytes on every machine: raw pixels or copied files, not the output of a compressor, which
changes with its version.

Built on: the dataset cards and the scanner.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path

from tysirai.catalog.scanner import Copy, Registry, check_copy
from tysirai.catalog.tiers import find_card
from tysirai.hosts.integrity import check_files

__all__ = ["MakerError", "make_variant", "register_maker"]

MakerFunction = Callable[..., None]
"""`(source folder, output folder, **settings)`: writes the files of the variant."""
_makers: dict[str, MakerFunction] = {}


class MakerError(RuntimeError):
    """A variant cannot be made, or its files are not those of the card."""


def register_maker(name: str, maker: MakerFunction) -> None:
    """Register the maker `name` (for example `cifar.binary`)."""
    if name in _makers and _makers[name] is not maker:
        raise ValueError(f"maker {name!r} is already registered")
    _makers[name] = maker


def _maker(name: str) -> MakerFunction:
    if name not in _makers:
        from tysirai.core.registry import load_plugins

        load_plugins()  # packs register their makers on import
    if name not in _makers:
        raise MakerError(f"no maker {name!r}; install the pack that provides it")
    return _makers[name]


def make_variant(
    name: str,
    variant: str | None,
    source: str | Path,
    out: str | Path,
    *,
    registry: Path | None = None,
    catalogs: list[Path] | None = None,
) -> Copy:
    """Write `variant` of the dataset `name` into the new folder `out`, from the official files in
    `source`, and register the copy. `None` is the only variant of the card with a maker.

    Raises `IntegrityError` when an official file is missing or differs, and `MakerError` when the
    variant has no maker, `out` exists or the files written are not those of the card. Nothing is
    left in `out` after an error.
    """
    card = find_card(name, catalogs).card
    ref = f"{card.name}@{card.version}"
    if variant is None:
        made = [key for key, v in card.variants.items() if v.maker is not None]
        if len(made) != 1:
            raise MakerError(
                f"several variants of {ref} have a maker, name one: {sorted(made)}"
                if made
                else f"{ref} has no maker; its official source is {card.acquire.source}"
            )
        variant = made[0]
    if variant not in card.variants:
        raise MakerError(f"{ref} has no variant {variant!r}; it has {sorted(card.variants)}")
    spec = card.variants[variant]
    if spec.maker is None:
        raise MakerError(f"the variant {variant!r} of {ref} has no maker: {card.acquire.source}")
    source, out = Path(source).resolve(), Path(out).resolve()
    if out.exists():
        raise MakerError(f"{out} exists; give a new folder")
    maker = _maker(spec.maker.name)
    check_files(source, spec.maker.sources)
    out.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{out.name}.", dir=out.parent))
    try:
        maker(source, work, **spec.maker.settings)
        copy = check_copy(card, variant, spec, work)
        if not copy.complete or copy.extra:
            raise MakerError(
                f"{spec.maker.name} did not write the files of {ref} {variant!r}: "
                f"{len(copy.missing)} missing, {len(copy.changed)} changed, "
                f"{len(copy.extra)} extra"
            )
        os.replace(work, out)
    finally:
        shutil.rmtree(work, ignore_errors=True)  # gone after the rename
    copy.root = str(out)
    with Registry.locked(registry) as known:
        known.update([copy], [out])
        known.save()
    return copy
