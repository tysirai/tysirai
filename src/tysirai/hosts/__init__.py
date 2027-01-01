"""Hosts and external services, reached through interfaces.

- `names`: logical names (`tysirai/CRNN-STR@v1`) and explicit addresses.
- `base`: the `Store` (with the optional `FileReader` and `OutsideReader`), `Publisher`,
  `Archive`, `Tracker` and `Launcher` interfaces.
- `config`: hosts of the user configuration, in resolution order.
- `integrity`: SHA-256 of files.
- `outside`: repositories of other libraries, at one commit.
"""

from tysirai.hosts.base import (
    FileReader,
    HostError,
    NotFoundError,
    Publisher,
    Resolved,
    Store,
    VersionExistsError,
)
from tysirai.hosts.config import HostConfig, UserConfig, load_config
from tysirai.hosts.integrity import IntegrityError, check_files, manifest, sha256_file
from tysirai.hosts.names import LATEST, Ref, parse_ref

__all__ = [
    "LATEST",
    "FileReader",
    "HostConfig",
    "HostError",
    "IntegrityError",
    "NotFoundError",
    "Publisher",
    "Ref",
    "Resolved",
    "Store",
    "UserConfig",
    "VersionExistsError",
    "check_files",
    "load_config",
    "manifest",
    "parse_ref",
    "sha256_file",
]
