"""File checksums. A version is identified by the SHA-256 of every file, on every host.

Built on: hashlib (standard library).
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import shutil
from pathlib import Path, PurePosixPath

from tysirai.core.model import IntegrityError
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


def commit_folder(tmp: Path, target: Path, expected: dict[str, str]) -> None:
    """Move a checked download `tmp` into place as `target`. When another process put a
    complete copy there first (two runs fetching the same version at once), keep that copy,
    after checking its files, and drop `tmp`. When that copy is gone by then (another process
    removed a damaged one), move `tmp` in place after all."""
    try:
        replace(tmp, target)
    except OSError:
        if not target.is_dir():
            os.replace(tmp, target)  # raises again if the rename fails for another reason
            return
        check_files(target, expected)  # raises IntegrityError if the other copy is damaged
        shutil.rmtree(tmp, ignore_errors=True)
        if tmp.exists():
            # a log line, not a warning: warnings set to errors must not fail a good fetch
            logger.warning(
                "could not remove the extra download %s in %s", tmp.name, target.parent.name
            )


_PLAIN = re.compile(r"(?:\w[\w. -]*/)*\w[\w. -]*")  # every part starts with a letter, digit or _


def check_relative(rel: str) -> None:
    """Raise `IntegrityError` unless `rel` is a safe relative POSIX path: no absolute path,
    drive letter, backslash, NUL character, empty part, `.` or `..`."""
    if _PLAIN.fullmatch(rel):  # most of the 500,000 names of a list, 10 x faster
        return
    path = PurePosixPath(rel)
    if (
        not rel
        or "\\" in rel
        or "\0" in rel
        or path.is_absolute()
        or not path.parts  # "." has no parts
        or ":" in path.parts[0]
        or any(p in ("", ".", "..") for p in path.parts)
    ):
        raise IntegrityError(f"invalid file path {rel!r} in the manifest")
