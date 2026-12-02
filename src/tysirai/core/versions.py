"""Versioned type names and version states.

A node type is named `namespace.Name@version`, for example `cls.LinearHead@1`. A released
version is frozen: a change of behavior is a new version, and the old one stays loadable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

_NAME = re.compile(
    r"(?P<name>[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)+)(@(?P<version>[1-9][0-9]*))?"
)


class VersionState(StrEnum):
    """Life cycle of a node version."""

    ACTIVE = "active"
    DEPRECATED = "deprecated"
    REMOVED = "removed"


@dataclass(frozen=True)
class TypeName:
    """A parsed type name; `version` is `None` when the name has no `@version`."""

    name: str
    version: int | None

    def __str__(self) -> str:
        return self.name if self.version is None else f"{self.name}@{self.version}"


def parse_type_name(text: str) -> TypeName:
    """Parse `ns.Name@1` or `ns.Name`; raise `ValueError` on anything else."""
    match = _NAME.fullmatch(text)
    if not match:
        raise ValueError(
            f"invalid type name {text!r}; expected 'namespace.Name@version', "
            "for example 'cls.LinearHead@1'"
        )
    version = match.group("version")
    return TypeName(match.group("name"), int(version) if version else None)
