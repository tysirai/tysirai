"""DTR `PipelineConfig` to `graph/1`: the 12 configurations of the DTR STR models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch

from tysirai.core.compat.dtr import (
    DTRError,
    from_dtr,
    is_dtr_config,
    node_type,
    weight_map,
)
from tysirai.core.graph import Graph
from tysirai.core.node import Node
from tysirai.core.registry import REGISTRY, Registry, RegistryError
from tysirai.core.types import ELLIPSIS, Port, Tensor
from tysirai.models.remap import WeightMap, apply_map

FIXTURES = Path(__file__).parent.parent / "fixtures" / "dtr"
CONFIGS = sorted(FIXTURES.glob("*.json"))


def read(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def stub_registry(configs: list[dict[str, Any]]) -> Registry:
    """A registry with one stub node class per DTR type: as many ports as the configs use,
    named in0, in1, ... and out0, out1, ..., and any constructor argument."""
    counts: dict[str, tuple[int, int]] = {}
    for config in configs:
        for name, module in config["modules"].items():
            if module["type"].startswith("torch.nn."):
                continue
            route = config["routing"][name]
            n_in, n_out = counts.get(module["type"], (0, 0))
            counts[module["type"]] = (
                max(n_in, len(route["inputs"])),
                max(n_out, len(route["outputs"])),
            )
    registry = Registry()
    for dtr, (n_in, n_out) in counts.items():
        attrs: dict[str, Any] = {
            "inputs": {f"in{i}": Tensor("B", ELLIPSIS) for i in range(n_in)},
            "outputs": {
                f"out{i}": Tensor("B", ELLIPSIS, semantic="features") for i in range(n_out)
            },
            "__init__": lambda self, **kwargs: Node.__init__(self),
        }
        registry.register(node_type(dtr), type(dtr.rsplit(".", 1)[1], (Node,), attrs))
    return registry


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_every_dtr_config_converts_and_builds(path: Path) -> None:
    config = json.loads(path.read_text(encoding="utf-8"))
    registry = stub_registry([config])
    assert is_dtr_config(config)
    conversion = from_dtr(config, registry=registry)
    doc = conversion.document
    assert doc.task == "str/recognition" and doc.inputs == {"images": "image"}
    assert "text:out0" in doc.outputs  # the labels of the tokenizer
    Graph.build(doc, registry=registry)  # dry run: bindings, types, order, without weights


def _registered(config: dict[str, Any]) -> bool:
    try:
        for module in config["modules"].values():
            REGISTRY.resolve(node_type(module["type"]))
    except RegistryError:
        return False
    return True


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_dry_run_with_the_str_nodes(path: Path) -> None:
    config = json.loads(path.read_text(encoding="utf-8"))
    if not _registered(config):
        pytest.skip("the str.* node types come with the STR nodes (#43, #44)")
    Graph.build(from_dtr(config).document)


def test_crnn_conversion_in_detail() -> None:
    config = read("CRNN-STR")
    conversion = from_dtr(config, registry=stub_registry([config]))
    doc = conversion.document
    assert conversion.notes == []  # padding "none" is what DTR computed
    assert doc.nodes["processing"].type == "str.ImageProcessor@1"
    assert "padding" not in doc.nodes["processing"].args
    assert doc.nodes["processing"].inputs == {"in0": "images"}
    assert doc.nodes["feature_extraction"].inputs == {"in0": "processing:out0"}
    assert doc.nodes["tokenizer"].inputs == {"in0": "permute_2:out0"}
    assert doc.outputs == {"text:out0": "tokenizer:out0"}
    assert "order" not in doc.to_dict()


def test_padding_that_dtr_ignored_is_reported() -> None:
    config = read("ResNet-CTC-STR")
    conversion = from_dtr(config, registry=stub_registry([config]))
    assert conversion.notes == [
        "processing: padding='left' was ignored by DTR; the converted graph uses 'none', "
        "as DTR computed"
    ]
    assert "padding" not in conversion.document.nodes["processing"].args


def test_other_outputs_keep_their_node() -> None:
    config = read("LMIM-STR")
    doc = from_dtr(config, registry=stub_registry([config])).document
    assert set(doc.outputs) == {"text:out0", "lmim_encoder:out0"}


def test_plain_torch_modules_use_the_default_signature() -> None:
    config = read("VGG-CTC-STR")
    registry = stub_registry([config])
    doc = from_dtr(config, registry=registry).document
    linear = [n for n in doc.nodes.values() if n.type == "torch.nn.Linear"]
    assert linear and set(linear[0].inputs) == {"x"}


def test_weight_map_renames_dtr_keys() -> None:
    config = read("VGG-CTC-STR")
    registry = stub_registry([config])
    doc = from_dtr(config, registry=registry).document
    linear = next(name for name, n in doc.nodes.items() if n.type == "torch.nn.Linear")
    state = {
        "pipeline_modules.feature_extraction.conv.weight": torch.zeros(1),
        f"pipeline_modules.{linear}.weight": torch.zeros(1),
    }
    out = apply_map(state, WeightMap.parse(weight_map(doc)))
    assert set(out) == {"nodes.feature_extraction.conv.weight", f"nodes.{linear}.module.weight"}


class Strict(Node):
    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", ELLIPSIS)}
    outputs: ClassVar[dict[str, Port]] = {"y": Tensor("B", ELLIPSIS, semantic="features")}

    def __init__(self, size: int = 1) -> None:
        super().__init__()


def tiny(**changes: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "inputs": ["images"],
        "modules": {
            "a": {"type": "DeepTextRecognition.Strict", "config": {"args": {"size": 2}}},
            "tokenizer": {"type": "DeepTextRecognition.Strict", "config": {"args": {}}},
        },
        "order": ["a", "tokenizer"],
        "routing": {
            "a": {"inputs": ["images"], "outputs": ["a:features"]},
            "tokenizer": {"inputs": ["a:features"], "outputs": ["tokenizer:labels"]},
        },
        "outputs": ["tokenizer:labels"],
    }
    config.update(changes)
    return config


@pytest.fixture
def registry() -> Registry:
    reg = Registry()
    reg.register("str.Strict@1", Strict)
    return reg


def test_tiny_config(registry: Registry) -> None:
    doc = from_dtr(tiny(), registry=registry).document
    assert doc.outputs == {"text:y": "tokenizer:y"}
    assert doc.nodes["tokenizer"].inputs == {"x": "a:y"}
    Graph.build(doc, registry=registry)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"order": ["tokenizer", "a"]}, "order: tokenizer comes before a, which it reads"),
        ({"order": ["a"]}, "order: lists"),
        ({"outputs": ["tokenizer:nothing"]}, "is not produced by any module"),
        (
            {"modules": {**tiny()["modules"], "a": {"type": "Other.Strict"}}},
            "is not a DTR class or a torch.nn class",
        ),
        (
            {
                "modules": {
                    **tiny()["modules"],
                    "a": {"type": "DeepTextRecognition.Strict", "config": {"args": {"bad": 1}}},
                }
            },
            "'bad' is not an argument of the node",
        ),
        (
            {
                "routing": {
                    **tiny()["routing"],
                    "a": {"inputs": ["images", "images"], "outputs": ["a:features"]},
                }
            },
            r"2 inputs, the node has \['x'\]",
        ),
    ],
)
def test_invalid_configs(registry: Registry, changes: dict, message: str) -> None:
    with pytest.raises(DTRError, match=message):
        from_dtr(tiny(**changes), registry=registry)


def test_unknown_node_type_is_named() -> None:
    with pytest.raises(DTRError, match=r"modules\.a: .*str\.Strict"):
        from_dtr(tiny(), registry=Registry())


def test_not_a_dtr_config() -> None:
    assert not is_dtr_config({"schema": "graph/1", **tiny()})
    with pytest.raises(DTRError, match="not a DTR configuration"):
        from_dtr({"nodes": {}})


def test_weight_map_with_only_wrapped_modules() -> None:
    from tysirai.core.schema import parse_document

    doc = parse_document(
        {
            "schema": "graph/1",
            "inputs": {"x": "features"},
            "nodes": {
                "fc": {"type": "torch.nn.Linear", "args": {"in_features": 2, "out_features": 2}},
                "act": {"type": "torch.nn.ReLU", "inputs": {"x": "fc:out"}},
            },
            "outputs": {"cls:logits": "act:out"},
        }
    )
    state = {"pipeline_modules.fc.weight": torch.zeros(2, 2)}
    out = apply_map(state, WeightMap.parse(weight_map(doc)))
    assert set(out) == {"nodes.fc.module.weight"}


@pytest.mark.parametrize(
    "name",
    ["torch.nn.functional.relu", "torch.nn.modules.os", "os.system", "DeepTextRecognition.a-b"],
)
def test_only_dtr_and_torch_nn_classes(name: str) -> None:
    with pytest.raises(DTRError, match=r"is not a DTR class or a torch.nn class"):
        node_type(name)


def test_weightless_graph_maps_an_empty_checkpoint() -> None:
    from tysirai.core.schema import parse_document

    doc = parse_document(
        {
            "schema": "graph/1",
            "inputs": {"x": "features"},
            "nodes": {"act": {"type": "torch.nn.ReLU", "inputs": {"x": "x"}}},
            "outputs": {"cls:logits": "act:out"},
        }
    )
    assert apply_map({}, WeightMap.parse(weight_map(doc))) == {}


def test_torch_nn_types_do_not_use_the_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    class NoLookup(Registry):
        def resolve(self, text: str):  # type: ignore[override]
            raise AssertionError(f"the registry was asked for {text}")

    config = {
        "inputs": ["images"],
        "modules": {"tokenizer": {"type": "torch.nn.ReLU", "config": {"args": {}}}},
        "order": ["tokenizer"],
        "routing": {"tokenizer": {"inputs": ["images"], "outputs": ["tokenizer:labels"]}},
        "outputs": ["tokenizer:labels"],
    }
    doc = from_dtr(config, registry=NoLookup()).document
    assert doc.nodes["tokenizer"].type == "torch.nn.ReLU"
    with pytest.raises(DTRError, match=r"is not a torch.nn module class"):
        from_dtr(
            {**config, "modules": {"tokenizer": {"type": "torch.nn.Nothing"}}},
            registry=NoLookup(),
        )


def test_torch_namespace_cannot_be_registered() -> None:
    with pytest.raises(RegistryError, match="reserved for PyTorch paths"):
        Registry().register("torch.nn.Linear@1", Strict)
