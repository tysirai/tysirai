"""Node base class and the versioned registry."""

from __future__ import annotations

import warnings
from typing import Any, ClassVar

import pytest
from torch import nn

from tysirai.core.node import ModuleNode, Node, infer_output_dims
from tysirai.core.registry import REGISTRY, Registry, RegistryError
from tysirai.core.types import Port, Tensor
from tysirai.core.versions import VersionState, parse_type_name


class A1(Node):
    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B")}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"y": inputs["x"]}


class A2(A1):
    pass


def test_parse_type_name() -> None:
    assert str(parse_type_name("cls.LinearHead@1")) == "cls.LinearHead@1"
    assert parse_type_name("torch.nn.Linear").version is None
    for bad in ("Linear", "cls.Head@0", "cls.Head@v1", "cls..Head@1"):
        with pytest.raises(ValueError):
            parse_type_name(bad)


def test_versions_resolve_separately() -> None:
    reg = Registry()
    reg.register("t.A@1", A1)
    reg.register("t.A@2", A2)
    assert reg.resolve("t.A@1").node_class is A1
    assert reg.resolve("t.A@2").node_class is A2
    with pytest.warns(UserWarning, match="no version"):
        assert reg.resolve("t.A").name == "t.A@2"


def test_registered_version_is_frozen() -> None:
    reg = Registry()
    reg.register("t.A@1", A1)
    reg.register("t.A@1", A1)  # same class again: allowed (module re-import)
    with pytest.raises(RegistryError, match="frozen"):
        reg.register("t.A@1", A2)


def test_registration_needs_version_and_node() -> None:
    reg = Registry()
    with pytest.raises(RegistryError, match="version"):
        reg.register("t.A", A1)
    with pytest.raises(RegistryError, match="Node"):
        reg.register("t.B@1", nn.Linear)  # type: ignore[arg-type]


def test_states() -> None:
    reg = Registry()
    reg.register("t.A@1", A1, VersionState.DEPRECATED)
    reg.register("t.A@2", A2, VersionState.REMOVED)
    with pytest.warns(DeprecationWarning):
        reg.resolve("t.A@1")
    with pytest.raises(RegistryError, match="removed"):
        reg.resolve("t.A@2")


def test_unknown_version_lists_known() -> None:
    reg = Registry()
    reg.register("t.A@1", A1)
    with pytest.raises(RegistryError, match=r"known versions: \[1\]"):
        reg.resolve("t.A@3")


def test_builtin_entry_point_is_found() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ntype = REGISTRY.resolve("cls.LinearHead@1")
    assert ntype.registered and ntype.node_class.__name__ == "LinearHead"
    assert "cls.LinearHead@1" in REGISTRY.names()


def test_plain_module_by_dotted_path() -> None:
    ntype = REGISTRY.resolve("torch.nn.Linear")
    assert ntype.node_class is ModuleNode
    node = ntype.build({"in_features": 4, "out_features": 2})
    assert isinstance(node, ModuleNode)
    assert set(node.inputs) == {"x"} and set(node.outputs) == {"out"}


def test_unknown_path() -> None:
    with pytest.raises(RegistryError):
        REGISTRY.resolve("torch.nn.NoSuchLayer")


def test_meta_dry_run_gives_output_dims() -> None:
    assert infer_output_dims(lambda: nn.Linear(16, 5), (16,)) == (5,)
    assert infer_output_dims(lambda: nn.Conv2d(3, 8, 3), (3, 10, 10)) == (8, 8, 8)


def test_sizes_from_args() -> None:
    head = REGISTRY.resolve("cls.LinearHead@1").node_class
    assert head.resolve_sizes({"in_features": 8, "num_classes": 3}) == {"D": 8, "C": 3}
