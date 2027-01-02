"""Open the configured hosts and resolve names through them, in order.

A backend is a factory from a `HostConfig` to a `Store` (and, if it can, a `Publisher`).
`filesystem` and `huggingface` are built in; other kinds come from installed packages
(`tysirai.hosts.kinds`), or from `register_backend` in the same process.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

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
    """The backend of one configured host: one of `BACKENDS`, else of an installed package."""
    if (factory := BACKENDS.get(config.kind)) is not None:
        return factory(config)
    from tysirai.hosts.kinds import open_package_host

    return open_package_host(config)


def open_hosts(config: UserConfig | None = None) -> list[Store]:
    """Backends of the configured hosts, in order. A kind that is not installed is an error."""
    config = config if config is not None else load_config()
    stores = [open_host(h) for h in config.hosts]
    schemes: dict[str, str] = {}
    for store in stores:
        scheme, kind = getattr(store, "scheme", None), getattr(store, "kind", "")
        if scheme is not None and schemes.setdefault(scheme, kind) != kind:
            raise HostError(
                f"the kinds of hosts {schemes[scheme]!r} and {kind!r} both have addresses with "
                f"{scheme}://; keep one of them in config.yaml"
            )
    return stores


def address_host(ref: Ref, stores: Sequence[Store] | None = None) -> Store:
    """The host of an explicit address: for `hf://` one with its own cache, apart from the
    configured hosts; for the scheme of a package the first of `stores` (default: the
    configured hosts) that has it and serves the organization."""
    if ref.kind == "package":
        check_publisher(ref.org or "", str(ref))
        own = [
            store for store in (open_hosts() if stores is None else stores)
            if getattr(store, "scheme", None) == ref.scheme
        ]  # fmt: skip
        for store in own:
            if served_by(store, ref.org or ""):
                return store
        missing = (
            f"add {ref.org!r} to `organizations` of the host {own[0].name!r}"
            if own
            else "add a host whose kind has this scheme to `hosts`"
        )
        raise HostError(f"{ref}: no configured host reads this address; {missing} in config.yaml")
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
    return org.casefold() == "tysirai" or any(served_by(store, org) for store in stores)


def served_by(store: Store, org: str) -> bool:
    """Whether the names of `org` belong to the host; True when it cannot tell."""
    return not hasattr(store, "serves") or bool(store.serves(org))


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
