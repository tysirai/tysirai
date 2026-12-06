"""Node base class and the versioned registry."""

from __future__ import annotations

import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, ClassVar

import pytest
from torch import nn

from tysirai.core import registry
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
    for bad in ("Linear", "cls.Head@0", "cls.Head@v1", "cls..Head@1", "cls.Head@1\n"):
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
    reg.register("t.A@1", A1)  # the same class object again is allowed
    with pytest.raises(RegistryError, match="frozen"):
        reg.register("t.A@1", A2)


def test_same_qualname_different_object_is_rejected() -> None:
    # Decision: a reloaded module creates new class objects; they cannot replace a released
    # version. Use a fresh Registry, or a new version, when classes are redefined.
    def make() -> type[Node]:
        class Head(A1):
            pass

        return Head

    reg = Registry()
    reg.register("t.H@1", make())
    with pytest.raises(RegistryError, match="frozen"):
        reg.register("t.H@1", make())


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
    with pytest.warns(FutureWarning, match="deprecated"):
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


class _MeanOverBatch(nn.Module):
    def forward(self, x: Any) -> Any:
        return x.mean(dim=0)


def test_meta_dry_run_needs_batch_axis() -> None:
    with pytest.raises(ValueError, match="batch axis"):
        infer_output_dims(_MeanOverBatch, (4,))


def test_builtin_found_from_a_cold_interpreter() -> None:
    code = (
        "import sys\n"
        "from tysirai.core.registry import REGISTRY\n"
        "assert 'tysirai.nodes' not in sys.modules\n"
        "print(REGISTRY.resolve('cls.LinearHead@1').name)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "cls.LinearHead@1"


def test_local_registry_sees_plugins() -> None:
    assert Registry().resolve("cls.LinearHead@1").name == "cls.LinearHead@1"


def test_broken_plugin_does_not_stop_the_others(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    loaded = []

    class EP:
        def __init__(self, name: str, ok: bool) -> None:
            self.name, self.value, self.ok = name, f"pkg.{name}", ok

        def load(self) -> None:
            if not self.ok:
                raise ImportError("boom")
            loaded.append(self.name)

    monkeypatch.setattr(registry, "_plugins_loaded", False)
    eps = [EP("bad", False), EP("good", True)]
    monkeypatch.setattr(registry, "entry_points", lambda group: eps)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        registry.load_plugins()
    assert loaded == ["good"]
    assert "bad" in caplog.text


def test_factory_returning_a_node_is_rejected() -> None:
    ntype = registry.NodeType(
        "pkg.make_head", ModuleNode, lambda: A1(), registered=False, wraps=True
    )
    with pytest.raises(RegistryError, match="register its class"):
        ntype.build({})


def test_missing_dependency_inside_a_module_is_raised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pkg = tmp_path / "pkgx"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "layers.py").write_text("import pkgx.layer\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ModuleNotFoundError, match=r"pkgx.layer"):
        registry.import_string("pkgx.layers.Thing")


def test_sizes_from_args() -> None:
    head = REGISTRY.resolve("cls.LinearHead@1").node_class
    assert head.resolve_sizes({"in_features": 8, "num_classes": 3}) == {"D": 8, "C": 3}


def test_linear_head_forward_respects_wanted() -> None:
    import torch

    head = REGISTRY.resolve("cls.LinearHead@1").build({"in_features": 4, "num_classes": 3})
    x = torch.randn(5, 4)
    out = head(features=x)
    assert set(out) == {"logits", "probs", "label"}
    torch.testing.assert_close(out["probs"], torch.softmax(out["logits"], -1))
    assert torch.equal(out["label"], out["logits"].argmax(-1))
    head.wanted = frozenset({"logits"})
    assert set(head(features=x)) == {"logits"}


def test_registered_module_node_builds() -> None:
    reg = Registry()
    reg.register("t.W@1", ModuleNode)
    import torch

    module = nn.Linear(2, 2)
    node = reg.resolve("t.W@1").build({"module": module})
    assert isinstance(node, ModuleNode)
    assert node.module is module
    x = torch.randn(3, 2)
    torch.testing.assert_close(node(x=x)["out"], module(x))


def test_a_plugin_that_resolves_at_import_does_not_load_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class EP:
        name, value = "nested", "pkg.nested"

        def load(self) -> None:
            calls.append("load")
            registry.load_plugins()  # a plugin module that resolves a node at import time

    monkeypatch.setattr(registry, "_plugins_loaded", False)
    monkeypatch.setattr(registry, "entry_points", lambda group: [EP()])
    registry.load_plugins()
    registry.load_plugins()
    assert calls == ["load"]


def test_a_new_state_keeps_the_declaration() -> None:
    reg = Registry()
    reg.register("t.A@1", A1, roles={"head": "linear"}, method="toy")
    reg.register("t.A@1", A1, VersionState.DEPRECATED)
    resolved = reg.resolve("t.A@1")
    assert (dict(resolved.roles), resolved.method) == ({"head": "linear"}, "toy")
    assert hash(resolved) == hash(reg.resolve("t.A@1"))  # usable as a cache key
    with pytest.raises(RegistryError, match="other taxonomy roles"):
        reg.register("t.A@1", A1, roles={"head": "mlp"})


def test_resolved_roles_can_be_copied() -> None:
    import copy
    import pickle

    reg = Registry()
    reg.register("t.A@1", A1, roles={"head": "linear"})
    resolved = reg.resolve("t.A@1")
    for twin in (copy.deepcopy(resolved.roles), pickle.loads(pickle.dumps(resolved.roles))):
        assert dict(twin) == {"head": "linear"} and twin == resolved.roles
    with pytest.raises(TypeError):
        resolved.roles["head"] = "mlp"  # type: ignore[index]
