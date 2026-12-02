"""Registry of node types.

Node classes register under a versioned name with `@register_node("cls.LinearHead@1")`.
Packages add nodes through the entry point group `tysirai.nodes`; each entry point names a
module that registers its nodes when imported. A type that is not registered can be given by
dotted path (`torch.nn.Linear`, `timm.create_model`); plain modules are wrapped in
`ModuleNode` with the default signature.
"""

from __future__ import annotations

import importlib
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import entry_points
from typing import Any, Literal

from torch import nn

from tysirai.core.node import ModuleNode, Node
from tysirai.core.versions import TypeName, VersionState, parse_type_name

ENTRY_POINT_GROUP = "tysirai.nodes"
Build = Literal["class", "factory"]


class RegistryError(LookupError):
    """A node type cannot be registered or resolved."""


@dataclass(frozen=True)
class _Entry:
    cls: type[Node]
    state: VersionState


@dataclass(frozen=True)
class NodeType:
    """A resolved node type: the class that declares its ports, and how to build it."""

    name: str
    """The resolved type name, with its version for registered nodes."""
    node_class: type[Node]
    """Class whose `inputs`, `outputs`, `unit` and `kind` declare the ports."""
    target: Callable[..., Any]
    """The class or factory called with the node arguments."""
    registered: bool

    def build(self, args: dict[str, Any], build: Build = "class") -> Node:
        """Instantiate the node with its arguments."""
        obj = self.target(**args)
        if isinstance(obj, Node):
            return obj
        if isinstance(obj, nn.Module):
            return ModuleNode(obj)
        raise RegistryError(
            f"{self.name} with build={build!r} returned {type(obj).__name__}, "
            "expected a torch.nn.Module"
        )


class Registry:
    """Versioned registry of node classes."""

    def __init__(self) -> None:
        self._nodes: dict[str, dict[int, _Entry]] = {}
        self._plugins_loaded = False

    def register(
        self, spec: str, cls: type[Node], state: VersionState = VersionState.ACTIVE
    ) -> None:
        """Register `cls` under `spec`, which must carry a version (`ns.Name@1`)."""
        tname = parse_type_name(spec)
        if tname.version is None:
            raise RegistryError(f"{spec!r}: a registered node type needs a version, e.g. @1")
        if not (isinstance(cls, type) and issubclass(cls, Node)):
            raise RegistryError(f"{spec}: {cls!r} is not a subclass of Node")
        versions = self._nodes.setdefault(tname.name, {})
        existing = versions.get(tname.version)
        if existing is not None and _qualname(existing.cls) != _qualname(cls):
            raise RegistryError(
                f"{spec} is already registered by {_qualname(existing.cls)}; "
                "a released version is frozen, register a new version instead"
            )
        versions[tname.version] = _Entry(cls, VersionState(state))
        cls.type_name = tname.name
        cls.type_version = tname.version

    def names(self) -> list[str]:
        """All registered names with their versions, sorted."""
        self.load_plugins()
        return sorted(f"{n}@{v}" for n, vs in self._nodes.items() for v in vs)

    def resolve(self, text: str) -> NodeType:
        """Resolve a type name or a dotted path to a `NodeType`."""
        tname = parse_type_name(text)
        entry = self._lookup(tname)
        if entry is None:
            self.load_plugins()
            entry = self._lookup(tname)
        if entry is not None:
            version, found = entry
            name = f"{tname.name}@{version}"
            if found.state is VersionState.REMOVED:
                raise RegistryError(f"{name} has been removed; migrate the configuration")
            if found.state is VersionState.DEPRECATED:
                warnings.warn(f"{name} is deprecated", DeprecationWarning, stacklevel=2)
            return NodeType(name, found.cls, found.cls, registered=True)
        if tname.version is not None:
            known = sorted(self._nodes.get(tname.name, {}))
            hint = f"; known versions: {known}" if known else ""
            raise RegistryError(f"unknown node type {text!r}{hint}")
        return self._resolve_path(tname.name)

    def _lookup(self, tname: TypeName) -> tuple[int, _Entry] | None:
        versions = self._nodes.get(tname.name)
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
            return NodeType(path, ModuleNode, target, registered=False)
        raise RegistryError(f"{path} is neither a node, a module nor a factory")

    def load_plugins(self) -> None:
        """Import every module of the `tysirai.nodes` entry point group, once."""
        if self._plugins_loaded:
            return
        self._plugins_loaded = True
        for ep in entry_points(group=ENTRY_POINT_GROUP):
            try:
                ep.load()
            except Exception as exc:  # a broken plugin must not break the others
                warnings.warn(f"failed to load node plugin {ep.name!r}: {exc}", stacklevel=2)


def import_string(path: str) -> Any:
    """Import `package.module.attr` and return `attr`."""
    parts = path.split(".")
    for i in range(len(parts) - 1, 0, -1):
        module_name, attrs = ".".join(parts[:i]), parts[i:]
        try:
            obj: Any = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            if exc.name and module_name.startswith(exc.name):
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
    spec: str, state: VersionState | str = VersionState.ACTIVE
) -> Callable[[type[Node]], type[Node]]:
    """Class decorator: register a node class in the global registry."""

    def decorator(cls: type[Node]) -> type[Node]:
        REGISTRY.register(spec, cls, VersionState(state))
        return cls

    return decorator
