"""Kinds of hosts from installed packages (#1147).

A package adds a kind with an entry point of the group `tysirai.hosts`, whose name is the kind
and whose value is a class:

    [project.entry-points."tysirai.hosts"]
    labstore = "labstore.tysirai:LabStore"

The class has the methods of `Store`, and optionally those of `FileReader`, `NoteReader` and
`Publisher`. It also has:

- `Settings`, a pydantic model of its settings in `config.yaml`;
- `open(name, settings)`, which makes the host;
- optionally `scheme`, the scheme of its addresses (`labstore://org/name@v1`).

A package is imported only when `config.yaml` names its kind. Its host is asked only for the
names of the `organizations` of the configuration, never for those of `tysirai`. The first line
of its errors has no text of the package, which can name the server.

Built on: importlib.metadata, pydantic.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Collection, Iterator
from dataclasses import replace
from importlib.metadata import EntryPoint, entry_points
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from tysirai.hosts.base import HostError, NotFoundError, Resolved, Store, VersionExistsError
from tysirai.hosts.config import BUILT_IN, HostConfig
from tysirai.hosts.integrity import IntegrityError, check_relative
from tysirai.hosts.names import LATEST, URL_SCHEMES, check_version

GROUP = "tysirai.hosts"
_SCHEME = re.compile(r"[a-z][a-z0-9+.-]*")


def _package(point: EntryPoint) -> str:
    return point.dist.name if point.dist is not None else point.value


def installed() -> list[str]:
    """The kinds that a configuration can name: ours, then those of the installed packages."""
    return [*BUILT_IN, *sorted({p.name for p in entry_points(group=GROUP)} - {*BUILT_IN})]


def find_kind(kind: str) -> Any:
    """The class of the kind `kind` of an installed package."""
    points = [p for p in entry_points(group=GROUP) if p.name == kind]
    if not points:
        raise HostError(f"there is no kind of host {kind!r}; installed are {installed()}")
    if len(points) > 1:
        raise HostError(
            f"several packages have the kind of host {kind!r}: {sorted(map(_package, points))}; "
            "uninstall all but one"
        )
    where = f"the kind of host {kind!r} of the package {_package(points[0])}"
    try:
        found = points[0].load()
    except Exception as exc:  # the code of a package
        raise HostError(f"{where} cannot be imported: {exc}") from exc
    settings = getattr(found, "Settings", None)
    if not (isinstance(settings, type) and issubclass(settings, BaseModel)):
        raise HostError(f"{where} has no pydantic model `Settings`")
    if not callable(getattr(found, "open", None)):
        raise HostError(f"{where} has no method `open(name, settings)`")
    scheme = getattr(found, "scheme", None)
    if scheme is not None and (
        not isinstance(scheme, str) or not _SCHEME.fullmatch(scheme) or scheme in URL_SCHEMES
    ):
        raise HostError(f"{where} has the scheme {scheme!r}, which it cannot have")
    return found


class PackageHost:
    """A host of a package, asked only for the names of its organizations."""

    def __init__(self, config: HostConfig, inner: Store, scheme: str | None) -> None:
        self.name, self.kind, self.scheme = config.name, config.kind, scheme
        self.organizations = list(config.organizations or ())
        self.inner = inner

    def serves(self, org: str) -> bool:
        """Whether the configuration gives the names of `org` to this host."""
        return org.casefold() in {o.casefold() for o in self.organizations}

    def _check(self, repo: str) -> None:
        if not self.serves(repo.partition("/")[0]):
            raise NotFoundError(f"host {self.name!r} serves {self.organizations}, not {repo!r}")

    @contextlib.contextmanager
    def _asked(self, repo: str) -> Iterator[None]:
        """Check the organization, and put the text of an error of the package on a second line:
        the first line can enter a published run, and the text can name the server."""
        self._check(repo)
        try:
            yield
        except Exception as exc:  # the code of a package
            kept = (NotFoundError, VersionExistsError, IntegrityError)
            kind = next((k for k in kept if isinstance(exc, k)), HostError)
            raise kind(
                f"host {self.name!r} failed for {repo} ({type(exc).__name__})\n{exc}"
            ) from exc

    def versions(self, repo: str) -> list[str]:
        with self._asked(repo):
            return self.inner.versions(repo)

    def resolve(self, repo: str, version: str | None = None) -> Resolved:
        with self._asked(repo):
            found = self.inner.resolve(repo, version)
        if found.repo != repo or version not in (None, LATEST, found.version):
            raise HostError(f"host {self.name!r} gave another version for {repo}@{version}")
        check_version(found.version)
        return replace(found, host=self.name, kind=self.kind)

    def fetch(self, resolved: Resolved, files: Collection[str] | None = None) -> Path:
        with self._asked(resolved.repo):
            return self.inner.fetch(resolved, files)

    def read_file(self, resolved: Resolved, rel: str) -> bytes:
        """One file; a host that reads whole versions only fetches the version."""
        check_relative(rel)
        with self._asked(resolved.repo):
            if callable(read := getattr(self.inner, "read_file", None)):
                data: bytes = read(resolved, rel)
                return data
            return (self.inner.fetch(resolved, [rel]) / rel).read_bytes()


class _Notes(PackageHost):
    def read_note(self, repo: str, rel: str) -> bytes | None:
        with self._asked(repo):
            data: bytes | None = self.inner.read_note(repo, rel)  # type: ignore[attr-defined]
        return data


class _Publishes(PackageHost):
    def publish(self, folder: Path, repo: str, version: str) -> Resolved:
        with self._asked(repo):
            made: Resolved = self.inner.publish(folder, repo, version)  # type: ignore[attr-defined]
        return replace(made, host=self.name, kind=self.kind)


class _NotesAndPublishes(_Notes, _Publishes):
    pass


def open_package_host(config: HostConfig) -> PackageHost:
    """The host of a kind that a package gives, with its settings checked."""
    found = find_kind(config.kind)
    given = config.settings
    if unknown := sorted(given.keys() - found.Settings.model_fields.keys()):
        raise HostError(
            f"host {config.name!r}: {unknown} are not settings of the kind {config.kind!r}, "
            f"which has {sorted(found.Settings.model_fields)}"
        )
    try:
        settings = found.Settings.model_validate(given)
    except ValidationError as exc:  # without the values: one may hold a password
        wrong = "; ".join(
            f"{'.'.join(map(str, e['loc'])) or 'settings'}: {e['msg']}"
            for e in exc.errors(include_input=False, include_context=False, include_url=False)
        )
        raise HostError(f"host {config.name!r}: {wrong}") from None
    inner = found.open(config.name, settings)
    able = {
        (False, False): PackageHost, (True, False): _Notes,
        (False, True): _Publishes, (True, True): _NotesAndPublishes,
    }  # fmt: skip
    wrapper = able[callable(getattr(inner, "read_note", None)),
                   callable(getattr(inner, "publish", None))]  # fmt: skip
    return wrapper(config, inner, getattr(found, "scheme", None))
