"""Registry of node types.

Node classes register under a versioned name with `@register_node("cls.LinearHead@1")`.
Packages add nodes through the entry point group `tysirai.nodes`; each entry point names a
module that registers its nodes in the global registry when imported. A type that is not
registered can be given by dotted path (`torch.nn.Linear`, `timm.create_model`); plain modules
are wrapped in `ModuleNode` with the default signature.
"""

from __future__ import annotations

import difflib
import importlib
import logging
import re
import threading
import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from importlib.metadata import entry_points
from typing import Any, Literal

from torch import nn

from tysirai.core.node import ModuleNode, Node
from tysirai.core.versions import TypeName, VersionState, parse_type_name

ENTRY_POINT_GROUP = "tysirai.nodes"
Build = Literal["class", "factory"]
TERM = r"^[a-z][a-z0-9_]*$"
"""A taxonomy term: role, family or method (`prediction`, `ctc`, `crnn`)."""

logger = logging.getLogger(__name__)


class RegistryError(LookupError):
    """A node type cannot be registered or resolved."""


class _Roles(Mapping[str, str]):
    """Read-only roles of a registered node type; unlike `MappingProxyType` it can be copied
    and pickled, so a model that holds its node types can be deep-copied."""

    __slots__ = ("_data",)

    def __init__(self, data: Mapping[str, str]) -> None:
        self._data = dict(data)

    def __getitem__(self, key: str) -> str:
        return self._data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        return repr(self._data)


@dataclass(frozen=True)
class _Entry:
    cls: type[Node]
    state: VersionState
    roles: Mapping[str, str] = field(default_factory=dict, hash=False)
    method: str | None = None


@dataclass(frozen=True)
class NodeType:
    """A resolved node type: the class that declares its ports, and how to build it.

    `name` is the identity of the type (with its version for registered nodes); it comes
    from the registry entry, never from attributes of the class.
    """

    name: str
    node_class: type[Node]
    """Class whose `inputs`, `outputs`, `unit` and `kind` declare the ports."""
    target: Callable[..., Any]
    """The class or factory called with the node arguments."""
    registered: bool
    wraps: bool = False
    """True when `target` builds a plain module that is wrapped in `ModuleNode`."""
    roles: Mapping[str, str] = field(default_factory=dict, hash=False)
    """Taxonomy roles of the node, each with its family (`core.taxonomy`)."""
    method: str | None = None
    """Taxonomy method of the node, if it implements one."""

    def build(self, args: dict[str, Any], build: Build = "class") -> Node:
        """Instantiate the node with its arguments."""
        obj = self.target(**args)
        if self.wraps:
            if isinstance(obj, Node):
                # The ports were resolved as the default signature; a Node has its own.
                raise RegistryError(
                    f"{self.name} returned a {type(obj).__name__} node; register its class "
                    "and use the registered type name instead of a factory path"
                )
            if isinstance(obj, nn.Module):
                return ModuleNode(obj)
        elif isinstance(obj, self.node_class):
            return obj
        raise RegistryError(
            f"{self.name} with build={build!r} returned {type(obj).__name__}, "
            f"expected {self.node_class.__name__}"
        )


class Registry:
    """Versioned registry of node classes.

    Plugins always register in the global registry `REGISTRY`; other registries (for example
    in tests) look up their own entries first and then the global ones.
    """

    def __init__(self) -> None:
        self._nodes: dict[str, dict[int, _Entry]] = {}

    def register(
        self,
        spec: str,
        cls: type[Node],
        state: VersionState = VersionState.ACTIVE,
        *,
        roles: Mapping[str, str] | None = None,
        method: str | None = None,
    ) -> None:
        """Register `cls` under `spec`, which must carry a version (`ns.Name@1`).

        A released version is frozen: registering a different class object under it fails,
        even one with the same qualified name (for example after `importlib.reload`).
        Registering the same class object again is allowed. `roles` (role to family) and
        `method` place the node in the taxonomy; the terms are checked against the taxonomy
        of the task when a model's record is derived. Registering a known version again without
        them (for example to change its state) keeps its declaration.
        """
        tname = parse_type_name(spec)
        if tname.version is None:
            raise RegistryError(f"{spec!r}: a registered node type needs a version, e.g. @1")
        existing = self._nodes.get(tname.name, {}).get(tname.version)
        if existing is not None and roles is None and method is None:
            roles, method = existing.roles, existing.method
        if tname.name.split(".", 1)[0] == "torch":
            # `torch.nn.X` names a PyTorch class by its path; a registration must not shadow it
            raise RegistryError(f"{spec!r}: the namespace 'torch' is reserved for PyTorch paths")
        if not (isinstance(cls, type) and issubclass(cls, Node)):
            raise RegistryError(f"{spec}: {cls!r} is not a subclass of Node")
        roles = dict(roles or {})
        terms = [*roles, *roles.values(), *([method] if method is not None else [])]
        bad = [t for t in terms if not (isinstance(t, str) and re.fullmatch(TERM, t))]
        if bad:
            raise RegistryError(f"{spec}: not taxonomy terms: {bad}")
        if method is not None and not roles:
            raise RegistryError(f"{spec}: a method is declared with the roles it fills")
        versions = self._nodes.setdefault(tname.name, {})
        existing = versions.get(tname.version)
        if existing is not None and existing.cls is not cls:
            raise RegistryError(
                f"{spec} is already registered by {_qualname(existing.cls)}; "
                "a released version is frozen, register a new version instead"
            )
        if existing is not None and (dict(existing.roles), existing.method) != (roles, method):
            raise RegistryError(
                f"{spec} is already registered with other taxonomy roles or method; "
                "a released version is frozen, register a new version instead"
            )
        versions[tname.version] = _Entry(cls, VersionState(state), _Roles(roles), method)

    def names(self) -> list[str]:
        """All registered names with their versions, sorted (plugins included)."""
        load_plugins()
        return sorted(f"{n}@{v}" for n, vs in self._all().items() for v in vs)

    def resolve(self, text: str) -> NodeType:
        """Resolve a type name or a dotted path to a `NodeType`."""
        tname = parse_type_name(text)
        if tname.version is None:
            load_plugins()  # the latest version may come from a plugin
        entry = self._lookup(tname)
        if entry is None:
            load_plugins()
            entry = self._lookup(tname)
        if entry is not None:
            version, found = entry
            name = f"{tname.name}@{version}"
            if found.state is VersionState.REMOVED:
                raise RegistryError(f"{name} has been removed; migrate the configuration")
            if found.state is VersionState.DEPRECATED:
                warnings.warn(f"{name} is deprecated", FutureWarning, stacklevel=2)
            return NodeType(
                name, found.cls, found.cls, registered=True, roles=found.roles, method=found.method
            )
        if tname.version is not None:
            known = sorted(self._all().get(tname.name, {}))
            hint = f"; known versions: {known}" if known else self.close_names(tname.name)
            raise RegistryError(
                f"unknown node type {text!r}{hint}; a type of another package is known when "
                "that package is installed"
            )
        try:
            return self._resolve_path(tname.name)
        except (ImportError, ValueError, RegistryError) as exc:  # the cause is kept in the text
            hint = self.close_names(tname.name)
            if not hint:
                raise
            raise RegistryError(f"{exc}{hint}") from exc

    def close_names(self, name: str) -> str:
        """`; did you mean ...` with the registered names close to `name`, or nothing."""
        known = self._all()
        close = difflib.get_close_matches(name, list(known), n=3)
        return (
            f"; did you mean {', '.join(f'{n}@{max(known[n])}' for n in close)}?" if close else ""
        )

    def _all(self) -> dict[str, dict[int, _Entry]]:
        merged: dict[str, dict[int, _Entry]] = {}
        sources = [self] if self is REGISTRY else [REGISTRY, self]
        for reg in sources:
            for name, versions in reg._nodes.items():
                merged.setdefault(name, {}).update(versions)
        return merged

    def _lookup(self, tname: TypeName) -> tuple[int, _Entry] | None:
        versions = self._all().get(tname.name)
        if not versions:
            return None
        if tname.version is None:
            latest = max(versions)
            warnings.warn(
                f"{tname.name} has no version; using {tname.name}@{latest}. "
                "Saved configurations always record the version.",
                UserWarning,
                stacklevel=3,
            )
            return latest, versions[latest]
        if tname.version in versions:
            return tname.version, versions[tname.version]
        return None

    def _resolve_path(self, path: str) -> NodeType:
        target = import_string(path)
        if isinstance(target, type) and issubclass(target, Node):
            return NodeType(path, target, target, registered=False)
        if (isinstance(target, type) and issubclass(target, nn.Module)) or callable(target):
            return NodeType(path, ModuleNode, target, registered=False, wraps=True)
        raise RegistryError(f"{path} is neither a node, a module nor a factory")


_plugins_loaded = False
_loading = threading.local()


def load_plugins() -> None:
    """Import every module of the `tysirai.nodes` entry point group, once per process.

    A plugin that fails to import is logged and skipped; the others are still loaded.

    No lock of ours is held across the imports: a thread that calls this while another thread
    loads imports the same modules, and the import locks of Python make it wait until each
    plugin is registered (and break the cycle of two threads that import each other's plugin).
    A plugin that resolves a node at import time calls this again in the same thread: that
    call returns at once. A plugin must not wait, while it is imported, on another thread that
    loads plugins or resolves nodes: that thread waits on the import of the plugin, and neither
    finishes.
    """
    global _plugins_loaded
    if _plugins_loaded or getattr(_loading, "active", False):
        return
    _loading.active = True
    try:
        for ep in entry_points(group=ENTRY_POINT_GROUP):
            try:
                ep.load()
            except Exception:  # a broken plugin must not break the others
                logger.exception("failed to load node plugin %r (%s)", ep.name, ep.value)
    finally:
        _loading.active = False
    _plugins_loaded = True


def import_string(path: str) -> Any:
    """Import `package.module.attr` and return `attr`.

    Only a missing module on the path itself is skipped; a missing dependency inside an
    existing module is raised as it is.
    """
    parts = path.split(".")
    for i in range(len(parts) - 1, 0, -1):
        module_name, attrs = ".".join(parts[:i]), parts[i:]
        try:
            obj: Any = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            missing = exc.name or ""
            if missing == module_name or module_name.startswith(missing + "."):
                continue
            raise
        try:
            for attr in attrs:
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        return obj
    raise RegistryError(f"cannot import {path!r}")


def _qualname(cls: type) -> str:
    return f"{cls.__module__}.{cls.__qualname__}"


REGISTRY = Registry()


def register_node(
    spec: str,
    state: VersionState | str = VersionState.ACTIVE,
    *,
    roles: Mapping[str, str] | None = None,
    method: str | None = None,
) -> Callable[[type[Node]], type[Node]]:
    """Class decorator: register a node class in the global registry.

    `roles={"prediction": "ctc"}, method="crnn"` places the node in the taxonomy; a node that
    is a whole model declares several roles.
    """

    def decorator(cls: type[Node]) -> type[Node]:
        REGISTRY.register(spec, cls, VersionState(state), roles=roles, method=method)
        return cls

    return decorator
