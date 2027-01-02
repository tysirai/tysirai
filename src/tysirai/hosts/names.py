"""Logical names, versions and explicit addresses.

Cards, configurations and runs name what they use with logical names, never with host
addresses:

- `tysirai/CRNN-STR@v1`: organization, name and a frozen version;
- `tysirai/CRNN-STR@latest` or `tysirai/CRNN-STR`: the latest version (resolved, then recorded);
- `google/vit-base-patch16-224@<full commit>`: a repository of another library;
- `hf://org/repo[@revision]` and `file:///path`: explicit addresses, for one-off use;
- `<scheme>://org/name[@v1]`: an address of a configured host whose kind comes from a package
  (`tysirai.hosts.kinds`), for one's own computer.

Built on: re (standard library).
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal

_PART = r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,94}[A-Za-z0-9])?"
_LOGICAL = re.compile(rf"(?P<org>{_PART})/(?P<name>{_PART})(?:@(?P<version>[^@/\s]+))?")
_VERSION = re.compile(r"v[1-9][0-9]*")
COMMIT = re.compile(r"[0-9a-f]{40}")
"""A full commit SHA: the only revision that fixes the files of a repository."""
_PATH = re.compile(r"[/.~\\]|[A-Za-z]:[/\\]|[^/\\]*[/\\][^/\\]*[/\\]")  # what a path starts with
_HF = re.compile(rf"hf://(?P<org>{_PART})/(?P<name>{_PART})(?:@(?P<rev>[^@\s]+))?")

_OTHER = re.compile(
    rf"(?P<scheme>[a-z][a-z0-9+.-]*)://(?P<org>{_PART})/(?P<name>{_PART})(?:@(?P<rev>[^@/\s]+))?"
)
URL_SCHEMES = frozenset(
    {"file", "ftp", "git", "gs", "hf", "http", "https", "rtsp", "s3", "sftp", "ssh"}
)
"""Schemes with a meaning of their own, which a package cannot take for its addresses."""

LATEST = "latest"

Kind = Literal["logical", "hf", "file", "package"]


class RefError(ValueError):
    """A name or address cannot be parsed."""


@dataclass(frozen=True)
class Ref:
    """A parsed reference to a model, dataset or other published item.

    For `logical` and `hf` references, `org` and `name` are set; `version` is a tag such as
    `v1`, `latest`, or `None` when no version was written. For `hf`, `version` is the raw
    revision after `@`. For `file`, `path` is set. `package` is an address with the `scheme` of
    a kind of host from a package, with an `org`, a `name` and a version tag.
    """

    kind: Kind
    org: str | None = None
    name: str | None = None
    version: str | None = None
    path: str | None = None
    scheme: str | None = None

    @property
    def repo(self) -> str:
        """`org/name`, for `logical` and `hf` references."""
        if self.org is None or self.name is None:
            raise RefError(f"{self} has no organization and name")
        return f"{self.org}/{self.name}"

    def with_version(self, version: str) -> Ref:
        """The same reference with another version."""
        return replace(self, version=version)

    def __str__(self) -> str:
        if self.kind == "file":
            return f"file://{self.path}"
        prefix = {"hf": "hf://", "package": f"{self.scheme}://"}.get(self.kind, "")
        suffix = f"@{self.version}" if self.version else ""
        return f"{prefix}{self.org}/{self.name}{suffix}"


def redact(value: object) -> object:
    """`value` without the user and password of a URL (`rtsp://user:pass@host`), and without
    its query and fragment, which can hold a token too (a `file://` path has neither)."""
    if isinstance(value, Mapping):  # a structured argument: every value in it
        return {key: redact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    if isinstance(value, os.PathLike):  # a path is written as its text, masked as one
        value = os.fsdecode(value)
    if not isinstance(value, str):
        return value
    # every authority, also one nested in another URL (`concat:rtsp://user:pass@host`), and
    # without parsing, which fails on some URLs (`http://[`)
    # URL parsers drop tabs and line breaks (`rtsp:/\t/user:pass@host` still opens)
    value = re.sub(r"//[^/?#]*@", "//***@", re.sub(r"[\t\r\n]", "", value))
    if "://" not in value or value.startswith("file://"):
        return value
    return re.split(r"[?#]", value, maxsplit=1)[0]


def redact_text(text: str) -> str:
    """A message, for example the error of a library, without the user and password of the
    URLs in it, also of a URL that was read as a path (`https:/user:pass@host`)."""
    text = re.sub(r"//[^\s/?#]*@", "//***@", text)
    return re.sub(r"(?<=\w\w:)([/\\])[^\s/\\?#]*@", r"\1***@", text)


def parse_ref(text: str) -> Ref:
    """Parse a logical name or an explicit address.

    Raises `RefError` with a message that shows the expected forms, and no credentials of an
    address: the text can end in a log or a report.
    """
    if not isinstance(text, str) or not text or text != text.strip():
        raise RefError(f"invalid name {redact(text)!r}: empty, or with spaces around it")
    shown = redact(text)
    if text.startswith("file://"):
        path = text[len("file://") :]
        # file:///C:/x is the drive path C:/x on Windows (RFC 8089); elsewhere /C:/x is a path
        if os.name == "nt" and re.match(r"/[A-Za-z]:[/\\]", path):
            path = path[1:]
        if not path:
            raise RefError(f"{shown!r}: a file address needs a path, e.g. file:///data/model")
        return Ref("file", path=path)
    if text.startswith("hf://"):
        m = _HF.fullmatch(text)
        if not m:
            raise RefError(f"{shown!r}: expected hf://org/repo or hf://org/repo@revision")
        return Ref("hf", m["org"], m["name"], m["rev"])
    if (m := _OTHER.fullmatch(text)) and m["scheme"] not in URL_SCHEMES:
        if m["rev"] not in (None, LATEST):
            check_version(m["rev"])
        return Ref("package", m["org"], m["name"], m["rev"], scheme=m["scheme"])
    if "://" in text:
        raise RefError(f"{shown!r}: unknown address scheme; use hf:// or file://")
    m = _LOGICAL.fullmatch(text)
    if not m:
        # a filesystem path is the usual wrong form: name the address that takes one
        path = " (a local folder is written file:// and its path)" if _PATH.match(text) else ""
        raise RefError(
            f"invalid name {shown!r}; expected 'org/name', 'org/name@v1' or 'org/name@latest'{path}"
        )
    version = m["version"]
    fixed = version is None or version == LATEST or _VERSION.fullmatch(version)
    if not fixed and not COMMIT.fullmatch(version or ""):
        raise RefError(
            f"{shown!r}: a version is 'v1', 'v2', ... or 'latest', or for a model of another "
            f"library a full commit (40 characters 0 to 9 and a to f), got {version!r}"
        )
    return Ref("logical", m["org"], m["name"], version)


def check_version(version: str) -> str:
    """Return `version` if it is a frozen version tag (`v1`, `v2`, ...); raise otherwise."""
    if not _VERSION.fullmatch(version):
        raise RefError(f"a published version is 'v1', 'v2', ..., got {version!r}")
    return version


def version_number(version: str) -> int:
    """The number of a version tag: `v12` gives 12."""
    return int(check_version(version)[1:])
