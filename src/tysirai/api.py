"""High-level functions: load, build, evaluate, train, scan.

This release has `fetch` and `load`; the other functions come with their issues.

Names are resolved through the configured hosts, in order (`~/.tysirai/config.yaml`):

- `tysirai/CRNN-STR@v1`: a frozen version;
- `tysirai/CRNN-STR@latest`: the latest version;
- `tysirai/CRNN-STR`: the latest version, with a warning, because the result changes when a
  new version is published. The resolved version is always returned and recorded;
- `hf://org/repo` or `hf://org/repo@v1`: a Hugging Face repository in the TysirAI layout
  (version tags and `manifest.json`), from any publisher, without the configured hosts;
- `file:///path/to/folder`: a local folder, without any host.

A version is frozen on each host. Two hosts can still hold different files under the same
name, and the first host in order that has the version is used; `model.provenance` records
the host, the revision and the SHA-256 of every file, so a run can detect a change.

Built on: the host backends (`tysirai.hosts`) and `GraphModel.from_pretrained`.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from tysirai.core.model import CONFIG_NAME, META_NAME, WEIGHTS_NAME, GraphModel, IntegrityError
from tysirai.hosts.base import Resolved, Store
from tysirai.hosts.config import cache_dir
from tysirai.hosts.names import LATEST, RefError, check_version, parse_ref
from tysirai.hosts.resolver import open_hosts, resolve

__all__ = ["UnpinnedVersionWarning", "check_model_files", "fetch", "load"]


class UnpinnedVersionWarning(UserWarning):
    """A name without a version was resolved to the latest version."""


def fetch(name: str, *, hosts: Sequence[Store] | None = None) -> tuple[Path, Resolved | None]:
    """Local folder of a published item, and the version it was resolved to.

    `hosts` replaces the configured hosts (for tests and scripts). The resolved version is
    `None` for a `file://` address, which has no version.
    """
    folder, resolved, _ = _fetch(name, hosts, stacklevel=3)
    return folder, resolved


def load(
    name: str,
    *,
    hosts: Sequence[Store] | None = None,
    strict: bool = True,
    trust_code: bool = False,
    overrides: Mapping[str, Any] | None = None,
) -> GraphModel:
    """Load a model by logical name or address (see the module documentation).

    The folder is fetched (and checked against the host checksums), then loaded with
    `GraphModel.from_pretrained`, which checks the model checksums and node versions.
    A published graph comes from its publisher: unless `trust_code=True`, only registered
    node types and plain `torch.nn` classes are allowed (`UntrustedCodeError` otherwise).
    `model.loaded_from` records the resolved name, for example `tysirai/CRNN-STR@v1`, and
    `model.provenance` the host, revision and file checksums. `overrides` changes node
    arguments, as `{"processing.keep_ratio": True}` (`GraphModel.from_pretrained`).
    """
    folder, resolved, pinned = _fetch(name, hosts, stacklevel=3)
    if resolved is not None:
        check_model_files(resolved)
    model = GraphModel.from_pretrained(
        folder, strict=strict, trust_code=trust_code, overrides=overrides
    )
    model.loaded_from = pinned
    if resolved is not None:
        model.provenance = {
            "name": pinned,
            "host": resolved.host,
            "revision": resolved.revision,
            "files": dict(resolved.files),
        }
    return model


def check_model_files(resolved: Resolved) -> None:
    """Require the host manifest to list every file a model reads (host checksums cover them)."""
    missing = {CONFIG_NAME, WEIGHTS_NAME, META_NAME} - set(resolved.files)
    if missing:
        raise IntegrityError(
            f"{resolved.repo}@{resolved.version}: the host manifest does not list {sorted(missing)}"
        )


def _fetch(
    name: str, hosts: Sequence[Store] | None, *, stacklevel: int
) -> tuple[Path, Resolved | None, str]:
    """Folder, resolved version, and the pinned name (`org/name@v1`, `hf://org/name@v1`)."""
    ref = parse_ref(name)
    if ref.kind == "file":
        assert ref.path is not None
        folder = Path(ref.path).expanduser()
        if not folder.is_dir():
            raise FileNotFoundError(f"{name}: {folder} is not a folder")
        return folder, None, f"file://{folder}"
    store: Store
    if ref.kind == "hf":
        from tysirai.hosts.huggingface import HuggingFaceHost

        if ref.version is not None and ref.version != LATEST:
            try:
                check_version(ref.version)
            except RefError:
                raise RefError(
                    f"{name}: only version tags ('v1', 'v2', ...) of repositories published "
                    "by TysirAI can be loaded, not other revisions"
                ) from None
        assert ref.org is not None
        # Explicit addresses have their own cache, apart from the configured hosts.
        cache = cache_dir() / "addresses" / "hf"
        store = HuggingFaceHost(f"hf://{ref.org}", ref.org, cache=cache)
        resolved = store.resolve(ref.repo, ref.version)
    else:
        stores = list(hosts) if hosts is not None else open_hosts()
        store, resolved = resolve(ref.repo, ref.version, stores)
    pinned = str(ref.with_version(resolved.version))
    if ref.version is None:
        warnings.warn(
            f"{name} has no version; using the latest, {pinned}. "
            f"Write {pinned} to get this version again when a newer one is published.",
            UnpinnedVersionWarning,
            stacklevel=stacklevel,
        )
    return store.fetch(resolved), resolved, pinned
