"""Where the core catalog comes from: a published item on the hosts, kept in the local cache.

The core catalog (dataset cards and their manifests, protocols, boards and the graph
configurations of the zoo) is not part of the package. It is the published item
`tysirai/catalog`, fetched through the configured hosts like a model, or a local folder:

    catalog: tysirai/catalog@v13         # default: the version this release was built for
    catalog: tysirai/catalog            # the latest version, kept until a refresh
    catalog: tysirai/catalog@v3         # another pinned version
    catalog: file:///path/to/catalog    # a local folder, for example a clone of the repository

`TYSIRAI_CATALOG` replaces the setting of `config.yaml`. The version in use is written to
`catalog.json` in the TysirAI folder; later sessions use it from the cache, without the network.
`tysirai catalog refresh` fetches the setting again: the latest version for a name without a
version, the same version for a pinned one. The default is pinned, so that a newer catalog,
with fields this release does not read, never reaches its users; each release pins the version
published with it (`scripts/catalog_check.py`). A catalog folder holds `catalog.yaml`
(`schema: catalog/1`) at its root.

Built on: the host backends and `tysirai.api.fetch`.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import yaml

from tysirai.core.schema import load_yaml
from tysirai.hosts.config import home, load_config
from tysirai.hosts.integrity import IntegrityError, check_files
from tysirai.hosts.names import LATEST, parse_ref, redact

__all__ = [
    "DEFAULT_CATALOG",
    "MARKER",
    "CatalogUnavailableError",
    "catalog_ref",
    "core_root",
    "current",
    "in_use",
    "revision",
    "status",
]

DEFAULT_CATALOG = "tysirai/catalog@v13"
"""The catalog this release was built for; the release pull request moves it (CONTRIBUTING.md)."""
MARKER = "catalog.yaml"
STATE_FILE = "catalog.json"
_VERIFIED: set[Path] = set()  # the cached copies whose files this process checked
logger = logging.getLogger(__name__)


class CatalogUnavailableError(LookupError):
    """The core catalog is neither in the cache nor reachable."""


def catalog_ref() -> str:
    """The catalog setting: `TYSIRAI_CATALOG`, else `catalog` of `config.yaml`, else the default."""
    return os.environ.get("TYSIRAI_CATALOG") or load_config().catalog or DEFAULT_CATALOG


def core_root(*, refresh: bool = False) -> Path:
    """The local folder of the core catalog (see `current`)."""
    return current(refresh=refresh)[0]


def current(*, refresh: bool = False) -> tuple[Path, str]:
    """The local folder of the core catalog and its name as runs record it, from one state.

    A local folder is used as it is. A published catalog is taken from the cache when
    `catalog.json` records a fetched copy for the same setting, after its files are checked
    against their recorded SHA-256 (once per process); otherwise, or with `refresh`, it is
    resolved and fetched through the hosts, and `catalog.json` is updated. A copy whose files
    changed is fetched again, in the same version.
    """

    ref = catalog_ref()
    parsed = parse_ref(ref)
    if parsed.kind == "file":
        assert parsed.path is not None
        return _checked(Path(parsed.path).expanduser(), ref), "local folder"
    state = _read_state()
    wanted = ref if parsed.version is not None else str(parsed.with_version(LATEST))
    if not refresh and state.get("ref") == ref:
        folder = Path(state.get("folder", ""))
        if (folder / MARKER).is_file():
            try:
                if folder not in _VERIFIED:
                    check_files(folder, state.get("files", {}))  # none in a state before 0.1.8
                    _VERIFIED.add(folder)
                return folder, str(state["name"])
            except IntegrityError as exc:
                wanted = str(state["name"])
                logger.warning("the cached catalog %s changed (%s); fetching it again", wanted, exc)
    from tysirai.api import fetch  # the model loader; imported only when a fetch is needed

    try:
        folder, resolved = fetch(wanted)
    except Exception as exc:  # network, host or cache errors all mean the same to the user
        raise CatalogUnavailableError(
            f"the catalog {ref} cannot be fetched ({exc}). Connect to the network and run "
            "'tysirai catalog refresh', or set 'catalog: file:///path/to/catalog' in config.yaml "
            "(or TYSIRAI_CATALOG)"
        ) from exc
    _checked(folder, ref)
    assert resolved is not None
    name = str(parsed.with_version(resolved.version))
    _write_state(
        {
            "ref": ref, "name": name, "revision": resolved.revision, "folder": str(folder),
            "files": dict(resolved.files),
        }
    )  # fmt: skip
    _VERIFIED.add(folder)  # checked by the fetch
    return folder, name


def in_use() -> str:
    """The catalog in use, for run records: `tysirai/catalog@v3`, or `local folder`.

    A local path is never returned, since runs hold no local path.
    """
    return current()[1]


def revision(name: str | None) -> str | None:
    """The host revision (commit) behind the catalog `name` of a run record; `None` for a local
    folder, or a host without revisions."""
    state = _read_state()
    return state.get("revision") if name is not None and state.get("name") == name else None


def status(*, latest: bool = True) -> dict[str, Any]:
    """The setting, the version in use (if fetched) and, with `latest`, the latest version."""
    ref = catalog_ref()
    parsed = parse_ref(ref)
    saved = _read_state()
    state = saved if saved.get("ref") == ref else {}
    report: dict[str, Any] = {"setting": redact(ref), "in_use": state.get("name")}
    if parsed.kind == "file":
        report["in_use"] = "local folder"
    elif latest:
        try:
            if parsed.kind == "hf":
                from tysirai.hosts.huggingface import HuggingFaceHost

                assert parsed.org is not None
                versions = HuggingFaceHost(f"hf://{parsed.org}", parsed.org).versions(parsed.repo)
            else:
                from tysirai.hosts.resolver import open_hosts, resolve

                versions = [resolve(parsed.repo, None, open_hosts())[1].version]
            report["latest"] = str(parsed.with_version(versions[-1])) if versions else None
        except Exception as exc:
            report["latest_error"] = str(exc)
    return report


def _checked(folder: Path, ref: str) -> Path:
    marker = folder / MARKER
    if not marker.is_file():
        raise CatalogUnavailableError(f"{redact(ref)}: {folder.name or folder} has no {MARKER}")
    data = load_yaml(marker.read_text(encoding="utf-8"), MARKER, strict=False) or {}
    if not isinstance(data, dict) or data.get("schema") != "catalog/1":
        raise CatalogUnavailableError(f"{redact(ref)}: {MARKER} must have 'schema: catalog/1'")
    return folder


def _read_state() -> dict[str, Any]:
    path = home() / STATE_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_state(data: dict[str, Any]) -> None:
    path = home() / STATE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
