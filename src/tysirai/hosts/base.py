"""Interfaces of external services: `Store`, `Publisher`, `Archive`, `Tracker`, `Launcher`.

Every external service is reached through one of these interfaces, with one backend per
service. Hugging Face is the first host, not a fixed part of the design: a new host is added
by writing a backend, without changing cards, configurations or runs. `Store` (with the
optional `FileReader`) and `Publisher` are implemented in this release; the other interfaces
are declared for later backends.

Built on: typing.Protocol.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


class HostError(RuntimeError):
    """A host cannot do what was asked."""


class NotFoundError(HostError, LookupError):
    """The name or version does not exist on the host."""

    note: str = ""
    """What the host adds to the miss for the user, for example that it may be a refusal."""

    def __str__(self) -> str:
        return super().__str__() + self.note


class VersionExistsError(HostError):
    """A version is frozen: it cannot be published twice."""


@dataclass(frozen=True)
class Resolved:
    """A name resolved to a frozen version on one host."""

    repo: str
    """`org/name`."""
    version: str
    """Our version tag, for example `v1`."""
    host: str
    """Name of the host in the user configuration."""
    revision: str | None = None
    """Revision of the host (for example a git commit), kept as extra information."""
    files: dict[str, str] = field(default_factory=dict)
    """SHA-256 of every file, when the host records them."""
    kind: str | None = None
    """Kind of the host, when it comes from a package (`tysirai.hosts.kinds`)."""


@runtime_checkable
class Store(Protocol):
    """Read access to published items."""

    name: str

    def versions(self, repo: str) -> list[str]:
        """Published versions of `org/name`, oldest first. Empty if the repo does not exist."""
        ...

    def resolve(self, repo: str, version: str | None = None) -> Resolved:
        """Resolve a version (`v1`, `latest` or `None` for the latest). Raises `NotFoundError`."""
        ...

    def fetch(self, resolved: Resolved, files: Collection[str] | None = None) -> Path:
        """Local folder with the files of a resolved version, checked against their checksums.
        With `files`, only these are needed there, and the folder may have no others."""
        ...


@runtime_checkable
class FileReader(Protocol):
    """Read one file of a version without fetching the others, for example the card of a
    model without its weights. Optional: a `Store` without it fetches the whole version."""

    def read_file(self, resolved: Resolved, rel: str) -> bytes:
        """The content of the file `rel` of a resolved version, checked against its checksum."""
        ...


@runtime_checkable
class NoteReader(Protocol):
    """Read a file that a host keeps beside the versions, such as `training.json`. Optional."""

    def read_note(self, repo: str, rel: str) -> bytes | None:
        """The content of the file `rel` beside the latest version of `repo`, None if absent."""
        ...


def unread_note(exc: Exception) -> dict[str, str]:
    """What the leak check says when a host cannot be asked for the training record. The run is
    published: the text of an `OSError` may have a local path, with the user name."""
    why = str(exc).partition("\n")[0] if isinstance(exc, HostError) else type(exc).__name__
    return {"unread": f"the record of its training could not be read from the host ({why})"}


@dataclass(frozen=True)
class Outside:
    """A repository of another library at one commit, as its host describes it."""

    host: str
    """Kind of the host, for example `huggingface`."""
    repo: str
    """`org/name`, as the host writes it."""
    commit: str
    sizes: dict[str, int]
    """Every file of the repository, with its size in bytes."""
    sha256: dict[str, str] = field(default_factory=dict)
    """SHA-256 of the files where it is known: from the host, or from an earlier download."""
    license: str | None = None


@runtime_checkable
class OutsideReader(Protocol):
    """Read repositories that were not made for TysirAI (`hosts/outside.py`). Optional."""

    name: str

    def find(self, repo: str, commit: str | None = None) -> Outside:
        """`repo` at the full `commit`, by default its newest one."""
        ...

    def get(self, found: Outside, files: Collection[str]) -> Path:
        """Local folder that has `files`, each checked against its checksum where one is known."""
        ...


@runtime_checkable
class Publisher(Protocol):
    """Write access: publish a folder as a new frozen version."""

    name: str

    def publish(self, folder: Path, repo: str, version: str) -> Resolved:
        """Publish `folder` as `repo@version`. Raises `VersionExistsError` if it exists."""
        ...


@runtime_checkable
class Archive(Protocol):
    """Long-term archive with a citable identifier (for example a DOI). Planned."""

    def archive(self, folder: Path, metadata: dict[str, Any]) -> str:
        """Archive a folder; return its identifier."""
        ...


@runtime_checkable
class Tracker(Protocol):
    """Experiment tracker for training logs. Planned; the run directory is the default."""

    def log(self, step: int, values: dict[str, float]) -> None:
        """Log scalar values at a step."""
        ...


@runtime_checkable
class Launcher(Protocol):
    """Compute for sweeps and release tests (local queue, SLURM, ...). Planned."""

    def submit(self, command: list[str], resources: dict[str, Any]) -> str:
        """Submit a job; return its identifier."""
        ...
