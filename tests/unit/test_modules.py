"""Modules: a part of a graph saved once and used as one node (`tysirai.modules`)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

import tysirai
from tysirai import modules, service
from tysirai.service import NotFoundError, UsageError

SETTINGS = {"width": ["conv.out_channels", "norm.num_features"], "entry": ["conv.in_channels"]}
SMALL = {"images": {"shape": [3, 20, 20], "dtype": "uint8"}}


@pytest.fixture(autouse=True)
def _home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path))


def block(width: int = 4) -> dict[str, Any]:
    conv = {"in_channels": 3, "out_channels": width, "kernel_size": 3, "padding": 1}
    nodes = {
        "conv": {"type": "torch.nn.Conv2d", "args": conv, "inputs": {"x": "x"}},
        "norm": {
            "type": "torch.nn.BatchNorm2d",
            "args": {"num_features": width},
            "inputs": {"x": "conv:out"},
        },
        "act": {"type": "torch.nn.ReLU", "inputs": {"x": "norm:out"}},
    }
    return {
        "schema": "graph/1",
        "inputs": {"x": "tensor"},
        "nodes": nodes,
        "outputs": {"out": "act:out"},
    }


def use(source: str, ref: str, **args: Any) -> dict[str, Any]:
    return {"type": "graph", "source": source, "args": args, "inputs": {"x": ref}}


def design() -> dict[str, Any]:
    """The same block twice, with its own settings each time, and a head."""
    source = service.module_save("block", block(), SETTINGS, "Convolution, norm, ReLU")["source"]
    pre = {"type": "cls.ImagePreprocess@1", "args": {"resize": 8, "crop": 8}}
    head = {"type": "cls.LinearHead@1", "args": {"in_features": 16, "num_classes": 2}}
    pool = {"type": "torch.nn.AdaptiveAvgPool2d", "args": {"output_size": 1}}
    return {
        "schema": "graph/1",
        "inputs": {"images": "image"},
        "nodes": {
            "pre": {**pre, "inputs": {"images": "images"}},
            "one": use(source, "pre:pixels"),
            "two": use(source, "one:out", width=16, entry=4),
            "pool": {**pool, "inputs": {"x": "two:out"}},
            "flat": {"type": "torch.nn.Flatten", "inputs": {"x": "pool:out"}},
            "head": {**head, "inputs": {"features": "flat:out"}},
        },
        "outputs": {"cls:logits": "head:logits"},
    }


def test_a_module_is_used_twice_with_its_own_weights_and_settings(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    graph = design()
    model = tysirai.build(graph).eval()
    one, two = (model.executor.node(f"{n}__conv").module for n in ("one", "two"))
    assert one.weight.shape == (4, 3, 3, 3) and two.weight.shape == (16, 4, 3, 3)
    images = torch.zeros((1, 3, 8, 8), dtype=torch.uint8)
    with torch.inference_mode():
        expected = model(images=images)["cls:logits"]
    model.save_pretrained(tmp_path / "saved")
    for file in modules.root().rglob("*.json"):  # a saved model does not need its modules
        file.unlink()
    with torch.inference_mode():
        again = tysirai.load(f"file://{tmp_path / 'saved'}").eval()(images=images)["cls:logits"]
    assert torch.equal(again, expected)
    assert not service.validate(graph)["valid"]  # the design does


def test_the_design_tab_sees_ports_shapes_and_the_flat_graph() -> None:
    pytest.importorskip("torch")
    graph = design()
    drawn = service.design(graph, SMALL)
    assert drawn["valid"], drawn["errors"]
    assert drawn["nodes"]["two"]["shapes"] == {"out": [16, 8, 8]}
    assert list(drawn["nodes"]["one"]["inputs"]) == ["x"]
    assert "two__norm" in drawn["flat"]["nodes"] and "module://" not in json.dumps(drawn["flat"])

    graph["nodes"]["two"]["args"]["entry"] = 5
    seen = service.design(graph, SMALL)["nodes"]["two"]
    assert seen["note"].startswith("conv: ") and seen["shapes"] == {}
    del graph["nodes"]["two"]["inputs"]  # unfinished: the ports are still known
    seen = service.design(graph, SMALL)
    assert seen["nodes"]["two"]["known"] and "x: input of the component" in seen["errors"][0]


def test_modules_nest_and_a_setting_reaches_inside() -> None:
    source = service.module_save("block", block(), SETTINGS)["source"]
    nested = {
        "schema": "graph/1",
        "inputs": {"x": "tensor"},
        "nodes": {
            "a": use(source, "x", width=6),
            "b": use(source, "a:out", entry=6, width=6),
        },
        "outputs": {"out": "b:out"},
    }
    saved = service.module_save("stage", nested, {"width": ["a.width", "b.entry", "b.width"]})
    assert saved["defaults"] == {"width": 6}
    graph = design()
    graph["nodes"]["one"] = use(saved["source"], "pre:pixels", width=4)
    flat = service.design(graph)["flat"]["nodes"]
    assert flat["one__a__norm"]["args"]["num_features"] == 4
    assert flat["one__b__conv"]["args"]["in_channels"] == 4


def test_versions_are_never_changed() -> None:
    first = service.module_save("block", block(), SETTINGS)
    assert service.module_save("block", block(), SETTINGS)["version"] == 1  # nothing changed
    second = service.module_save("block", block(8), SETTINGS)
    assert (first["source"], second["source"]) == ("module://block@v1", "module://block@v2")
    assert service.module_get("block", 1)["defaults"]["width"] == 4
    (row,) = service.modules_list()
    assert row["versions"] == [1, 2] and row["settings"] == {"width": 8, "entry": 3}


def test_what_is_not_a_module_is_refused() -> None:
    unlinked = block()
    del unlinked["nodes"]["norm"]["inputs"]
    code = block()
    code["nodes"]["act"]["type"] = "some_package.Layer"
    for name, graph, settings, why in (
        ("Block", block(), {}, "name"),
        ("../up", block(), {}, "name"),
        ("block", block(), {"width": ["conv.out_channels", "conv.in_channels"]}, "same value"),
        ("block", block(), {"width": ["conv.stride"]}, "not an argument set"),
        ("block", unlinked, {}, "not valid"),
        ("block", code, {}, "not valid"),
    ):
        with pytest.raises(UsageError, match=why):
            service.module_save(name, graph, settings)
    assert service.modules_list() == []
    with pytest.raises(NotFoundError, match="no module"):
        service.module_get("block", 1)

    graph = design()
    graph["nodes"]["one"]["args"] = {"depth": 3}
    assert "no settings ['depth']" in service.validate(graph)["errors"][0]
    file = modules.root() / "block" / "v1.json"
    looped = json.loads(file.read_text(encoding="utf-8"))
    looped["graph"]["nodes"]["act"] = use("module://block@v1", "norm:out")
    file.write_text(json.dumps(looped), encoding="utf-8")
    assert "contains itself" in service.validate(design_with(graph))["errors"][0]


def design_with(graph: dict[str, Any]) -> dict[str, Any]:
    changed = copy.deepcopy(graph)
    changed["nodes"]["one"]["args"] = {}
    return changed


def test_a_slot_of_a_design_is_filled_in_its_module(monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai.core.schema import load_document

    monkeypatch.setattr(service, "_component", lambda name, guard: load_document(tagged()))
    graph = {
        "schema": "graph/1",
        "inputs": {"x": "tensor"},
        "slots": {"m": "org/Model@v1"},
        "nodes": {"m": {"type": "graph", "source": "${m}", "inputs": {"x": "x"}}},
        "outputs": {"cls:logits": "m:cls:logits"},
    }
    saved = service.module_save("wrapped", graph, {})
    assert saved["graph"]["nodes"]["m"]["source"] == "org/Model@v1"
    outer = {**graph, "nodes": {"w": use(saved["source"], "x")}, "slots": {}}
    outer["outputs"] = {"cls:logits": "w:cls:logits"}
    drawn = service.design(outer)
    assert drawn["valid"], drawn["errors"]
    assert drawn["flat"]["nodes"]["w__m"]["source"] == "org/Model@v1"


def tagged() -> dict[str, Any]:
    head = {"type": "cls.LinearHead@1", "args": {"in_features": 4, "num_classes": 2}}
    return {
        "schema": "graph/1",
        "inputs": {"x": "tensor"},
        "nodes": {"head": {**head, "inputs": {"features": "x"}}},
        "outputs": {"cls:logits": "head:logits"},
    }


def test_a_drawn_model_with_modules_is_trained_flat() -> None:
    pytest.importorskip("accelerate")
    graph = design()
    recipe = {
        "data": {"train": [{"dataset": "a/B@v1", "split": "train"}], "target": "label"},
        "loss": {"type": "cross_entropy", "logits": "two:out"},
        "optimizer": {"lr": 0.1},
        "epochs": 1,
        "batch_size": 2,
    }
    made = Path(service.save_design(graph, recipe)["recipe"])
    assert json.loads(made.read_text(encoding="utf-8"))["loss"]["logits"] == "two__act:out"
    written = json.loads((made.parent / "graph.json").read_text(encoding="utf-8"))
    assert "two__act" in written["nodes"]
