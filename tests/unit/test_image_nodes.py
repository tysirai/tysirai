"""The generic image classification nodes (#625) and the shape preview of the Design tab."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from tysirai import service
from tysirai.core.model import GraphModel

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")
EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "image_classifier.json"


def example(**backbone: Any) -> dict[str, Any]:
    document: dict[str, Any] = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    document["nodes"]["backbone"]["args"].update(backbone)
    return document


def test_the_nodes_give_the_outputs_of_the_libraries() -> None:
    from torchvision import transforms as T

    from tysirai.nodes.images import ImagePreprocess, TimmBackbone, TimmClassifier

    images = torch.randint(0, 256, (2, 3, 40, 50), dtype=torch.uint8)
    prepare = ImagePreprocess(36, 32, (0.4, 0.5, 0.6), (0.2, 0.2, 0.3), "bicubic")
    pixels = prepare(images=images)["pixels"]
    bicubic = T.InterpolationMode.BICUBIC
    steps = [T.ToPILImage(), T.Resize(36, bicubic), T.CenterCrop(32), T.ToTensor(),
             T.Normalize((0.4, 0.5, 0.6), (0.2, 0.2, 0.3))]  # fmt: skip
    assert torch.allclose(pixels, torch.stack([T.Compose(steps)(i) for i in images]))
    wide = torch.randint(0, 256, (3, 40, 70), dtype=torch.uint8)  # another size: a list
    listed = prepare(images=[images[0], wide])["pixels"]
    assert torch.equal(listed[0], pixels[0]) and listed.shape == pixels.shape
    for node, classes in ((TimmBackbone("resnet18"), 0), (TimmClassifier("resnet18", 3), 3)):
        original = timm.create_model("resnet18", num_classes=classes).eval()
        original.load_state_dict(node.net.state_dict())
        with torch.inference_mode():
            first = next(iter(node.eval()(pixels=pixels).values()))
            assert torch.equal(first, original(pixels))


def test_an_architecture_name_fetches_nothing() -> None:
    from tysirai.nodes.images import TimmBackbone, TimmClassifier

    for name in ("hf-hub:timm/resnet18.a1_in1k", "local-dir:x", "no_such_model"):
        with pytest.raises(ValueError, match="timm architecture name"):
            TimmBackbone(name)
    with pytest.raises(ValueError, match="at least 1"):
        TimmClassifier("resnet18", 0)


def test_the_cifar_stem_of_a_classifier_trained_from_scratch() -> None:
    import torch

    from tysirai.nodes.images import TimmClassifier

    node = TimmClassifier("resnet18", 10, stem="cifar").eval()
    assert node.net.conv1.kernel_size == (3, 3) and node.net.conv1.stride == (1, 1)
    assert isinstance(node.net.maxpool, torch.nn.Identity)
    node.wanted = {"logits", "probs"}
    assert node(pixels=torch.zeros(2, 3, 32, 32))["probs"].shape == (2, 10)
    with pytest.raises(ValueError, match="stem must be"):
        TimmClassifier("resnet18", 10, stem="small")
    with pytest.raises(ValueError, match="ResNet or a DenseNet"):
        TimmClassifier("vit_tiny_patch16_224", 10, stem="cifar")


def test_the_hub_classifier_loads_pinned_weights_and_saves_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from safetensors.torch import save_file

    import tysirai.hosts.pinned
    from tysirai.nodes.images import HubTimmClassifier

    nn = torch.nn
    resnet = timm.create_model("resnet18", num_classes=10)
    resnet.conv1, resnet.maxpool = nn.Conv2d(3, 64, 3, padding=1, bias=False), nn.Identity()
    dense = timm.create_model("densenet121", num_classes=10, growth_rate=12)
    dense.features.conv0 = nn.Conv2d(3, 24, 3, padding=1, bias=False)
    dense.features.norm0 = dense.features.pool0 = nn.Identity()
    plain = timm.create_model("resnet18", num_classes=10)
    calls: list[tuple[str, ...]] = []

    def fetch(*pinned: str) -> Path:
        calls.append(pinned)
        return tmp_path / "model.safetensors"

    monkeypatch.setattr(tysirai.hosts.pinned, "fetch_hub", fetch)
    source = ("someone/classifier", "a" * 40, "model.safetensors", "b" * 64)
    pixels = torch.rand(2, 3, 32, 32)
    for original, args in (
        (resnet, {"arch": "resnet18", "stem": "cifar"}),
        (dense, {"arch": "densenet121", "stem": "cifar", "growth_rate": 12}),
        (plain, {"arch": "resnet18"}),
    ):
        save_file(original.state_dict(), str(tmp_path / "model.safetensors"))
        calls.clear()
        node = HubTimmClassifier(*source, num_classes=10, **args).eval()
        assert calls == []  # nothing is fetched before the first batch
        node.wanted = frozenset({"logits", "probs", "label"})
        with torch.inference_mode():
            want, got = original.eval()(pixels), node(pixels=pixels)
            node(pixels=pixels)
        assert torch.allclose(got["logits"], want, atol=1e-5)
        assert torch.allclose(got["probs"], want.softmax(-1), atol=1e-5)
        assert torch.equal(got["label"], want.argmax(-1))
        assert calls == [source] and node.state_dict() == {}
    with pytest.raises(RuntimeError, match="conv1"), torch.inference_mode():
        HubTimmClassifier(*source, "resnet18", 10, stem="cifar").eval()(pixels=pixels)
    for bad, match in (
        ({"arch": "hf-hub:a/b"}, "timm architecture name"),
        ({"arch": "vit_small_patch16_224", "stem": "cifar"}, "ResNet or a DenseNet"),
        ({"stem": "small"}, "stem"),
        ({"num_classes": 0}, "at least 1"),
    ):
        with pytest.raises(ValueError, match=match):
            HubTimmClassifier(*source, **{"arch": "resnet18", "num_classes": 10, **bad})
    assert HubTimmClassifier.roles_for({"arch": "resnet18"}) == {"backbone": "resnet"}


def test_the_role_follows_the_model() -> None:
    graph = GraphModel(example()).graph
    cls = graph.nodes["backbone"].cls
    assert cls.roles_for({"model": "resnet18"}) == {"backbone": "resnet"}
    assert cls.roles_for({"model": "vit_small_patch16_224"}) == {"backbone": "vit"}
    assert cls.roles_for({"model": "convnext_tiny"}) == {}


def pixels(height: int, width: int, name: str = "images") -> dict[str, dict[str, list[int]]]:
    return {name: {"shape": [3, height, width]}}


def test_the_shape_preview() -> None:
    drawn = service.design(example(), pixels(50, 300))["nodes"]
    assert drawn["prepare"]["shapes"] == {"pixels": [3, 224, 224]}  # declared: PIL needs values
    assert drawn["backbone"]["shapes"] == {"features": [512]}  # from a run on `meta`
    assert drawn["prepare"]["dtypes"] == {"pixels": "float32"}
    assert drawn["head"]["dtypes"]["label"] == "int64"
    assert drawn["head"]["shapes"] == {"logits": [2], "probs": [2], "label": []}
    assert "shapes" not in service.design(example())["nodes"]["head"]

    wide = service.design(example(model="resnet50"), pixels(224, 224))
    assert wide["valid"] and "2048 but 512 is required" in wide["nodes"]["head"]["note"]
    wrong = service.design(example(model="hf-hub:a/b"), pixels(224, 224))["nodes"]
    assert "architecture name" in wrong["backbone"]["note"] and "shapes" not in wrong["head"]
    for given, why in (
        ({"shape": [3, 0, 224]}, "size"),
        ({"shape": [224, 224]}, "dimensions"),
        ({"shape": [3, 8, 8], "dtype": "float32"}, "dtype"),
    ):
        with pytest.raises(service.UsageError, match=why):
            service.design(example(), {"images": given})


def test_the_shapes_for_an_input_of_any_size_and_dtype() -> None:
    line = {"type": "torch.nn.Linear", "args": {"in_features": 8, "out_features": 4}}
    graph = {"schema": "graph/1", "inputs": {"x": "tensor"}, "nodes": {"line": line}}
    line["inputs"] = {"x": "x"}
    seen = service.design(graph, {"x": {"shape": [5, 8]}}, part=True)["nodes"]["line"]
    assert seen["shapes"] == {"out": [5, 4]} and seen["dtypes"] == {"out": "float32"}
    for spec in (
        line,
        {"type": "torch.nn.BatchNorm1d", "args": {"num_features": 8}},
        {"type": "cls.LinearHead@1", "args": {"in_features": 8, "num_classes": 2}},
    ):  # `meta` alone takes any dtype here
        port = "features" if "Head" in spec["type"] else "x"
        graph["nodes"] = {"n": {**spec, "inputs": {port: "x"}}}
        for dtype, fits in (("int64", False), ("float32", True)):
            seen = service.design(graph, {"x": {"shape": [8], "dtype": dtype}})["nodes"]["n"]
            assert (seen["note"] is None) == fits, seen
    graph["nodes"] = {"line": line}
    assert "shapes" not in service.design(graph, {})["nodes"]["line"]
    with pytest.raises(service.UsageError, match="dtype"):
        service.design(graph, {"x": {"shape": [8], "dtype": "load"}})
    kinds = service.nodes_list()["inputs"]
    assert kinds["tensor"] == {"dims": None, "dtype": None} and kinds["text"] is None
    assert kinds["image"] == {"dims": ["C", "H", "W"], "dtype": "uint8"}
    assert kinds["tokens"] == {"dims": ["T"], "dtype": "int64"}


def test_the_shapes_of_an_unfinished_graph_of_layers() -> None:
    conv = {"in_channels": 3, "out_channels": 8, "kernel_size": 3}
    layers = {
        "conv": {"type": "torch.nn.Conv2d", "args": conv, "inputs": {"x": "pre:pixels"}},
        "flat": {"type": "torch.nn.Flatten", "inputs": {"x": "conv:out"}},
        "alone": {"type": "torch.nn.ReLU"},
        "code": {"type": "some_package.Layer", "inputs": {"x": "conv:out"}},
    }
    pre = {"type": "cls.ImagePreprocess@1", "args": {"crop": 10}, "inputs": {"images": "i"}}
    graph = {"schema": "graph/1", "inputs": {"i": "image"}, "nodes": {"pre": pre, **layers}}
    assert (
        "shapes" not in service.design(graph, pixels(20, 20, "i"))["nodes"]["conv"]
    )  # untrusted code
    del graph["nodes"]["code"]
    huge = {"in_features": 10**9, "out_features": 10**6, "device": "cpu"}  # nothing is allocated
    graph["nodes"]["huge"] = {"type": "torch.nn.Linear", "args": huge, "inputs": {"x": "flat:out"}}
    drawn = service.design(graph, pixels(20, 20, "i"))["nodes"]
    assert drawn["huge"]["shapes"] == {} and "1000000000" in drawn["huge"]["note"]
    assert drawn["conv"]["shapes"] == {"out": [8, 8, 8]}
    assert drawn["flat"]["shapes"] == {"out": [512]} and "shapes" not in drawn["alone"]


def test_a_drawn_model_is_saved_with_its_recipe_and_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    datasets = pytest.importorskip("datasets")
    pytest.importorskip("accelerate")
    image = pytest.importorskip("PIL.Image")
    from tysirai.train.trainer import train

    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path))
    graph = example()
    graph["nodes"]["prepare"]["args"] = {"resize": 32, "crop": 32}
    recipe = {
        "data": {"train": [{"dataset": "toy/Grey@v1", "split": "train"}], "target": "label"},
        "loss": {"type": "cross_entropy", "logits": "head:logits"},
        "optimizer": {"name": "adam", "lr": 0.001},
        "steps": 12,
        "batch_size": 4,
    }
    made = service.save_design(graph, recipe)
    images = [image.new("RGB", (32, 32), (v, v, v)) for v in (20, 240) * 8]
    rows = datasets.Dataset.from_dict({"image": images, "label": [0, 1] * 8})
    (tmp_path / "graph.json").write_text("{}", encoding="utf-8")  # not the graph of the design
    monkeypatch.chdir(tmp_path)
    model = train(made["recipe"], made["out"], data=rows, device="cpu")
    log = (Path(made["out"]) / "log.jsonl").read_text(encoding="utf-8").splitlines()
    losses = [json.loads(line)["loss"] for line in log]
    assert sum(losses[-4:]) < 0.5 * sum(losses[:4])
    stack = {"schema": "graph/1", "inputs": {"i": "image"}, "outputs": {"y": "m:cls:label"},
             "nodes": {"m": {"type": "graph", "source": f"file://{model}",
                             "inputs": {"images": "i"}}}}  # fmt: skip
    assert service.validate(stack)["valid"]  # the trained model is a component
    with pytest.raises(service.UsageError, match="published model inside"):
        service.save_design(stack, recipe)

    unlinked = copy.deepcopy(graph)
    del unlinked["nodes"]["head"]["inputs"]
    no_port = {**recipe, "loss": {"type": "l1", "logits": "no:out"}}
    refused = [
        (unlinked, recipe, "graph is not valid"),
        (graph, {**recipe, "model": "x"}, "written by"),
        (graph, {**recipe, "steps": "many"}, "recipe is not valid"),
        (graph, no_port, "no output"),
        (graph, {**recipe, "loss": {"type": "l1", "logits": "head:gone"}}, "no output"),
    ]
    for document, bad, why in refused:
        with pytest.raises(service.UsageError, match=why):
            service.save_design(document, bad)
    assert len(list((tmp_path / "designs").iterdir())) == 1  # nothing is left by a refusal
