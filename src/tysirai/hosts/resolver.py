"""Open the configured hosts and resolve names through them, in order.

A backend is a factory from a `HostConfig` to a `Store` (and, if it can, a `Publisher`).
Backends register by kind; `filesystem` and `huggingface` are built in.
"""

from __future__ import annotations

from collections.abc import Callable

from tysirai.hosts.base import HostError, NotFoundError, Resolved, Store
from tysirai.hosts.config import HostConfig, UserConfig, cache_dir, check_publisher, load_config
from tysirai.hosts.filesystem import FilesystemHost
from tysirai.hosts.names import LATEST, Ref, RefError, check_version

Factory = Callable[[HostConfig], Store]


def _filesystem(config: HostConfig) -> Store:
    assert config.root is not None  # checked by HostConfig
    return FilesystemHost(config.name, config.root)


def _huggingface(config: HostConfig) -> Store:
    from tysirai.hosts.huggingface import HuggingFaceHost

    return HuggingFaceHost(config.name, config.namespace or "tysirai", token_env=config.token_env)


BACKENDS: dict[str, Factory] = {"filesystem": _filesystem, "huggingface": _huggingface}
"""Host kind to backend factory."""


def register_backend(kind: str, factory: Factory) -> None:
    """Add or replace the backend of a host kind."""
    BACKENDS[kind] = factory


def open_host(config: HostConfig) -> Store:
    """The backend of one configured host."""
    factory = BACKENDS.get(config.kind)
    if factory is None:
        raise HostError(f"host {config.name!r}: no backend for kind {config.kind!r} yet")
    return factory(config)


def open_hosts(config: UserConfig | None = None) -> list[Store]:
    """Backends of the configured hosts, in order. Hosts without a backend are skipped."""
    config = config if config is not None else load_config()
    return [open_host(h) for h in config.hosts if h.kind in BACKENDS]


def address_host(ref: Ref) -> Store:
    """The host of an explicit `hf://` address. It has its own cache, apart from the configured
    hosts."""
    from tysirai.hosts.huggingface import HuggingFaceHost

    if ref.version is not None and ref.version != LATEST:
        try:
            check_version(ref.version)
        except RefError:
            raise RefError(
                f"{ref}: only version tags ('v1', 'v2', ...) of repositories published "
                "by TysirAI can be loaded, not other revisions"
            ) from None
    assert ref.org is not None
    check_publisher(ref.org, str(ref))
    return HuggingFaceHost(f"hf://{ref.org}", ref.org, cache=cache_dir() / "addresses" / "hf")


def dataset_host(org: str) -> Store:
    """The published tables of `org`, which are dataset repositories of Hugging Face."""
    from tysirai.hosts.huggingface import HuggingFaceHost

    return HuggingFaceHost("hf", org, repo_type="dataset", cache=cache_dir() / "datasets")


def served(org: str, stores: list[Store]) -> bool:
    """Whether the names of `org` belong to TysirAI or to one of the hosts, so that a missing one
    is an error and never looked for elsewhere. A host that cannot tell counts as serving it."""
    return org.casefold() == "tysirai" or any(
        not hasattr(store, "serves") or store.serves(org) for store in stores
    )


def resolve(repo: str, version: str | None, stores: list[Store]) -> tuple[Store, Resolved]:
    """Resolve `repo@version` on the first host, in order, that has it."""
    tried = []
    hints = []
    notes = []
    for store in stores:
        try:
            return store, store.resolve(repo, version)
        except NotFoundError as exc:
            tried.append(store.name)
            hint = str(exc).removesuffix(exc.note).partition("; did you mean ")[2]
            if hint:
                hints.append(hint.rstrip("?"))
            if exc.note:
                notes.append(exc.note)
    wanted = f"{repo}@{version}" if version else repo
    found = f"; did you mean {', '.join(hints)}?" if hints else ""
    raise NotFoundError(f"{wanted} not found on the hosts {tried}{found}{''.join(notes)}")
