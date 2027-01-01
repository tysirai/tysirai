"""A field that is made from other fields of a sample, as the section `fields` of a protocol file
writes it.

- `bins`: a number to the name of its interval, both ends included;
- `map`: a value to another value;
- `join`: several values to one text, with a space between them;
- `apply`: a function of TysirAI (`image.gray@1`, `register_function`), or one of a Python file
  beside the protocol file (`my_functions.py:to_gray`). It gets the values of the fields, then
  `settings` as named arguments.

A value that is missing, or that no interval or name takes, gives no value. The function of a file
runs only within `trusting_code()`, which `--trust-code` sets, and its file must be the one that
the protocol was read with: the SHA-256 of the file is a part of the protocol.

Built on: pydantic, importlib.
"""

from __future__ import annotations

import hashlib
import importlib.util
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

__all__ = [
    "Derived",
    "UntrustedFunctionError",
    "bases",
    "closure",
    "function",
    "locate",
    "register_function",
    "sensitive_inputs",
    "trusting_code",
]

if TYPE_CHECKING:
    from tysirai.catalog.cards import DatasetCard

NonEmpty = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_OWN = re.compile(r"(?P<file>[^:]+\.py):(?P<name>[A-Za-z_]\w*)")
_BUILT_IN = re.compile(r"[a-z][a-z0-9_]*(\.[A-Za-z][A-Za-z0-9_]*)+@\d+")

_functions: dict[str, Callable[..., Any]] = {}
_files: dict[str, Path] = {}
"""SHA-256 of a Python file to where it is on this computer."""
_loaded: dict[tuple[str, str], Callable[..., Any]] = {}
_trust: ContextVar[bool] = ContextVar("tysirai_trust_functions", default=False)


class UntrustedFunctionError(ValueError):
    """A function of a Python file that the user did not allow to run."""


@contextmanager
def trusting_code(trust: bool = True) -> Iterator[None]:
    """Allow the functions of Python files, when `trust` is set."""
    token = _trust.set(trust or _trust.get())
    try:
        yield
    finally:
        _trust.reset(token)


def register_function(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Give a function a name with a version, `image.gray@1`, for `apply`."""
    if not _BUILT_IN.fullmatch(name):
        raise ValueError(f"{name!r}: a function has a name such as image.gray@1")

    def add(call: Callable[..., Any]) -> Callable[..., Any]:
        if _functions.setdefault(name, call) is not call:
            raise ValueError(f"the function {name!r} exists")
        return call

    return add


class Derived(BaseModel):
    """One field made from others: exactly one of `bins`, `map`, `join` and `apply`."""

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    source: list[NonEmpty] = Field(alias="from", min_length=1)
    bins: dict[NonEmpty, tuple[float, float]] | None = None
    map: dict[str, str | int | float] | None = None
    join: Literal[True] | None = None
    apply: NonEmpty | None = None
    settings: dict[str, Any] = Field(default_factory=dict)
    type: NonEmpty | None = None
    """What a label is, as in the layers of a card, for example `age.real`: datasets are joined only
    when it is the same."""
    sha256: str | None = None
    """The SHA-256 of the Python file of `apply`."""
    when: Literal["once", "each"] = "each"
    """`once` keeps the result of a function of an image or an array on the disk."""

    @field_validator("source", mode="before")
    @classmethod
    def _one(cls, value: Any) -> Any:
        return [value] if isinstance(value, str) else value

    @field_validator("map", mode="before")
    @classmethod
    def _keys(cls, value: Any) -> Any:
        if not isinstance(value, dict):
            return value
        if wrong := [v for v in [*value, *value.values()] if isinstance(v, bool)]:
            raise ValueError(f"write yes, no, true and false in quotes, got {wrong[0]}")
        return {str(k): v for k, v in value.items()}

    @model_validator(mode="after")
    def _check(self) -> Derived:
        ways = [n for n in ("bins", "map", "join", "apply") if getattr(self, n) is not None]
        if len(ways) != 1:
            raise ValueError("give one of bins, map, join, apply, or model or graph")
        if ways[0] in ("bins", "map") and len(self.source) != 1:
            raise ValueError(f"{ways[0]}: from: name one field")
        if self.settings and self.apply is None:
            raise ValueError("settings: only for apply")
        if self.bins is not None:
            edges = sorted(self.bins.values())
            if any(low > high for low, high in edges):
                raise ValueError("bins: write [lowest, highest]")
            if any(a[1] >= b[0] for a, b in pairwise(edges)):
                raise ValueError("bins: two intervals have a common value")
        if self.apply is not None and not (_OWN.fullmatch(self.apply) or self.built_in):
            raise ValueError(
                f"apply: {self.apply!r} is not my_functions.py:name, nor a function of TysirAI: "
                f"{sorted(_functions)}"
            )
        return self

    @property
    def built_in(self) -> bool:
        import tysirai.data.functions  # noqa: F401  (registers them)

        return self.apply in _functions

    @property
    def names(self) -> list[Any] | None:
        """The values that the field can have, when the file says them."""
        if self.bins is not None:
            return list(self.bins)
        return None if self.map is None else list(dict.fromkeys(self.map.values()))

    def content(self) -> dict[str, Any]:
        """What decides the values, for a hash: not `when` and `type`, which change no value."""
        return self.model_dump(
            mode="json", by_alias=True, exclude_none=True, exclude={"when", "type"}
        )

    def make(self) -> Callable[..., Any]:
        """The function of the values of `source`. Raises `UntrustedFunctionError`."""
        call = self._call()

        def value(*given: Any) -> Any:
            return None if any(v is None for v in given) else call(*given)

        return value

    def _call(self) -> Callable[..., Any]:
        if (bins := self.bins) is not None:
            return lambda v: next((n for n, (a, b) in bins.items() if a <= v <= b), None)
        if (names := self.map) is not None:
            # 1.0 is written 1 in a file
            return lambda v: names.get(
                str(int(v) if isinstance(v, float) and v.is_integer() else v)
            )
        if self.apply is None:
            return lambda *values: " ".join(map(str, values))
        call, settings = function(self.apply, self.sha256), self.settings
        return lambda *values: call(*values, **settings)


def locate(spec: Derived, folder: Path) -> Derived:
    """`spec` with the SHA-256 of its Python file, which is in `folder`. A spec that has the hash
    already (an imported protocol) keeps it. No code runs."""
    if spec.apply is None or (own := _OWN.fullmatch(spec.apply)) is None:
        return spec
    path = folder / own["file"]
    if not path.is_file():
        if spec.sha256 is not None:
            return spec  # `function` says what is missing
        raise ValueError(f"apply: no file {path}")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    if spec.sha256 not in (None, sha):
        raise ValueError(f"apply: {path} is not the file that the protocol was made with")
    _files[sha] = path.resolve()
    # only the name: the folder is not a part of what the function does
    return spec.model_copy(update={"sha256": sha, "apply": f"{path.name}:{own['name']}"})


def function(name: str, sha256: str | None = None) -> Callable[..., Any]:
    """The function that `apply` names; a Python file is run once, when the user allowed it."""
    if name in _functions:
        return _functions[name]
    own = _OWN.fullmatch(name)
    if own is None or sha256 is None:
        raise ValueError(f"no function {name!r}")
    if not _trust.get():
        raise UntrustedFunctionError(
            f"{name} is Python code of a file. Read the file, then allow it with --trust-code "
            "(trust_code=True in Python)"
        )
    if (name, sha256) not in _loaded:
        path = _files.get(sha256)
        if path is None:
            raise ValueError(
                f"the file {own['file']} (SHA-256 {sha256[:12]}...) is not here: ask the author of "
                "the protocol for it and put it beside the protocol file"
            )
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise ValueError(f"{path} changed after the protocol was read")
        spec = importlib.util.spec_from_loader(f"_tysirai_{sha256[:16]}", None, origin=str(path))
        assert spec is not None
        module = importlib.util.module_from_spec(spec)
        module.__file__ = str(path)
        sys.modules[spec.name] = module
        exec(compile(data, str(path), "exec"), module.__dict__)  # the bytes that were hashed
        call = getattr(module, own["name"], None)
        if not callable(call):
            raise ValueError(f"{path} has no function {own['name']!r}")
        _loaded[name, sha256] = call
    return _loaded[name, sha256]


def closure(names: Iterable[str], known: Mapping[str, Derived]) -> dict[str, Derived]:
    """The derived fields that `names` need, each after those it is made from."""
    out: dict[str, Derived] = {}

    def add(name: str, seen: tuple[str, ...]) -> None:
        if name in seen:
            raise ValueError(f"fields: {' from '.join((*seen, name))}")
        if name in out or name not in known:
            return
        for source in known[name].source:
            add(source, (*seen, name))
        out[name] = known[name]

    for name in names:
        add(name, ())
    return out


def bases(names: Iterable[str], known: Mapping[str, Derived]) -> set[str]:
    """The fields that `names` are made from in the end, which are not derived."""
    names = set(names)
    needed = names.union(*(spec.source for spec in closure(names, known).values()))
    return needed - known.keys()


def sensitive_inputs(
    card: DatasetCard,
    names: Iterable[str],
    allowed: Iterable[str] | None,
    derived: Mapping[str, Derived],
    models: Mapping[str, Any],
) -> list[str]:
    """The sensitive labels of `card` that the inputs `names` of a model are, or are made from: by
    functions (`derived`) or by a model (`models`, with its `source`). One that `allowed` does not
    name raises `ValueError`; None refuses nothing."""
    needed = bases(names, derived)
    needed |= bases([models[n].source for n in needed & models.keys()], derived)
    found = sorted(n for n in needed & card.layers.keys() if card.layers[n].is_sensitive)
    permitted = found if allowed is None else {*allowed}
    if refused := [n for n in found if n not in permitted]:
        raise ValueError(
            f"the model would read the sensitive labels {refused} of {card.name}; to allow it, "
            f"write allow_sensitive: [{', '.join(found)}]"
        )
    return found
