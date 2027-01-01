"""File checksums. A version is identified by the SHA-256 of every file, on every host.

Built on: hashlib (standard library).
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
from collections.abc import Collection
from pathlib import Path

from tysirai.core.model import IntegrityError, check_relative
from tysirai.files import replace

logger = logging.getLogger(__name__)

CHUNK = 1 << 20

__all__ = [
    "IntegrityError",
    "check_bytes",
    "check_files",
    "check_relative",
    "manifest",
    "sha256_file",
]


HOST_MANIFEST = "manifest.json"
"""File name reserved by the hosts for the record of a version; never part of an item."""
DRAFT_NAME = "tysirai_card.draft.yaml"
"""The unfinished card of a saved model of another library."""


def refuse_draft(files: Collection[str]) -> None:
    """Refuse to publish `files` when one of them is a draft card."""
    if any(rel.rsplit("/", 1)[-1].casefold() == DRAFT_NAME for rel in files):
        raise ValueError(
            f"the folder has a draft card, {DRAFT_NAME}: complete it and rename it to "
            "tysirai_card.yaml before you publish"
        )


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file, as a lowercase hexadecimal string."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(folder: str | Path) -> dict[str, str]:
    """SHA-256 of every file under `folder`, keyed by POSIX path relative to it, sorted.

    Symbolic links are followed only when their target stays inside `folder`; a link to a
    file outside it raises `IntegrityError`, so a manifest always passes `check_files`.
    """
    root = Path(folder)
    resolved_root = root.resolve()
    out: dict[str, str] = {}
    for p in sorted(p for p in root.rglob("*") if p.is_file()):
        if resolved_root not in p.resolve().parents:
            raise IntegrityError(f"{p.relative_to(root).as_posix()} points outside the folder")
        out[p.relative_to(root).as_posix()] = sha256_file(p)
    return out


def check_bytes(rel: str, data: bytes, expected: dict[str, str]) -> bytes:
    """`data`, the content of the file `rel`, if `expected` has `rel` with its checksum; raise
    `IntegrityError` otherwise."""
    if rel not in expected:
        raise IntegrityError(f"{rel} is not a file of the version")
    if hashlib.sha256(data).hexdigest() != expected[rel]:
        raise IntegrityError(f"{rel} does not match its recorded SHA-256")
    return data


def check_files(folder: str | Path, expected: dict[str, str]) -> None:
    """Raise `IntegrityError` unless every file of `expected` exists in `folder` with that
    checksum. Paths must stay inside `folder`."""
    root = Path(folder).resolve()
    for rel, digest in expected.items():
        file = (root / rel).resolve()
        if root not in file.parents:
            raise IntegrityError(f"{rel!r} is outside the folder")
        if not file.is_file():
            raise IntegrityError(f"{rel} is missing")
        actual = sha256_file(file)
        if actual != digest:
            raise IntegrityError(f"{rel} does not match its recorded SHA-256")


def chosen(files: dict[str, str], names: Collection[str] | None) -> dict[str, str]:
    """The entries of `files` in `names`, or all for None."""
    if names is None:
        return files
    if unknown := sorted(set(names) - set(files)):
        raise IntegrityError(f"{unknown} are no files of the version")
    return {rel: files[rel] for rel in names}


def absent_files(folder: str | Path, expected: dict[str, str]) -> dict[str, str]:
    """The files of `expected` that are not in `folder`. Those that are there are checked, as
    `check_files` does; something else in the place of one is an `IntegrityError` too."""
    absent = {rel: d for rel, d in expected.items() if _found(Path(folder), rel) is None}
    check_files(folder, {rel: d for rel, d in expected.items() if rel not in absent})
    return absent


def _found(folder: Path, rel: str) -> Path | None:
    """What is in the place of the file `rel`: itself, or a file or a link where one of its
    folders would be."""
    place = folder
    for part in Path(rel).parts[:-1]:
        place /= part
        if os.path.lexists(place) and (place.is_symlink() or not place.is_dir()):
            return place
    return folder / rel if os.path.lexists(folder / rel) else None


def _check_place(folder: Path, place: Path) -> None:
    """Raise when writing or deleting `place` would act outside `folder`, through a link."""
    root, parent = os.path.realpath(folder), os.path.realpath(place.parent)
    if parent != root and not parent.startswith(root + os.sep):
        raise IntegrityError(f"{place.relative_to(folder).as_posix()!r} is outside the folder")


def remove_damaged(folder: Path, expected: dict[str, str]) -> None:
    """Delete the files of `expected` that fail their check, and keep every other file."""
    for rel, digest in expected.items():
        try:
            absent_files(folder, {rel: digest})
        except IntegrityError:
            if (place := _found(folder, rel)) is None:
                continue  # another process removed it
            _check_place(folder, place)
            if place.is_dir() and not place.is_symlink():
                shutil.rmtree(place)
            else:
                place.unlink()


def _add_files(tmp: Path, target: Path, expected: dict[str, str]) -> None:
    """Move the files of the checked download `tmp` that `target` does not have into it, one by
    one. Another process may add the same ones: a file is there whole or not at all."""
    for rel in absent_files(target, expected):
        _check_place(target, target / rel)
        (target / rel).parent.mkdir(parents=True, exist_ok=True)
        try:
            replace(tmp / rel, target / rel)
        except OSError:  # open in the process that put it there first
            if not (target / rel).is_file():
                raise
    check_files(target, expected)


def commit_folder(tmp: Path, target: Path, expected: dict[str, str]) -> None:
    """Move a checked download `tmp` into place as `target`. When another process put a
    copy there first (two runs fetching the same version at once), keep that copy, add the files
    that it does not have, check them, and drop `tmp`. When that copy is gone by then (another
    process removed a damaged one), move `tmp` in place after all."""
    try:
        replace(tmp, target)
    except OSError:
        if not target.is_dir():
            os.replace(tmp, target)  # raises again if the rename fails for another reason
            return
        _add_files(tmp, target, expected)  # raises IntegrityError if the copy is damaged
        shutil.rmtree(tmp, ignore_errors=True)
        if tmp.exists():
            # a log line, not a warning: warnings set to errors must not fail a good fetch
            logger.warning(
                "could not remove the extra download %s in %s", tmp.name, target.parent.name
            )
