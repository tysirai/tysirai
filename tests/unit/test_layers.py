"""`tysirai export --to layers`: every operation of a network, and the network built from them."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, ClassVar

import pytest
import torch
from safetensors.torch import load_file, save_file
from typer.testing import CliRunner

from tysirai.cli.main import app
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.models import layers
from tysirai.models.cards import make_card
from tysirai.models.export import ExportError, export
from tysirai.models.fidelity import make_fidelity_set

LICENSES = {"code": "Apache-2.0", "weights": "Apache-2.0", "training_data": "unknown"}
DOC = Path(__file__).resolve().parents[2] / "docs" / "reference" / "layers.md"


@register_node("layerstest.Net@1")
class Net(Node):
    """A small network with the cases that need care: normalization, operations in place, an
    LSTM, dropout, numbers without a weight, and two names of one weight."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {
        "logits": Tensor("B", "K", semantic="cls.logits", dtype="float32")
    }

    def __init__(self, turns: bool = False) -> None:
        super().__init__()
        self.turns = turns
        self.blocks = torch.nn.Sequential(
            torch.nn.Sequential(
                torch.nn.Conv2d(1, 4, 3, padding=1), torch.nn.BatchNorm2d(4), torch.nn.ReLU(True)
            ),
            torch.nn.MaxPool2d(2),
        )
        self.rnn = torch.nn.LSTM(8, 4, batch_first=True, bidirectional=True)
        self.drop = torch.nn.Dropout(0.5)
        self.first = torch.nn.Linear(8, 8, bias=False)
        self.second = torch.nn.Linear(8, 8, bias=False)
        self.second.weight = self.first.weight
        self.register_buffer("scale", torch.tensor([1.0, 2.0]), persistent=False)
        self.register_buffer("shift", torch.arange(128.0).reshape(16, 8), persistent=False)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = self.blocks(inputs["x"].reshape(-1, 1, 8, 8))  # B, 4, 4, 4
        x = x.flatten(1).view(-1, 8, 8) * self.scale[1]
        x, _ = self.rnn(x)
        x = self.drop(x + self.shift[:8] * 0.01)
        x = self.second(torch.relu_(self.first(x)))
        if self.turns and x.sum() > 0:  # a step that depends on the values
            x = -x
        return {"logits": x.masked_fill(x > 1e6, float("-inf")).mean(1)}


def published(tmp_path: Path, **args: Any) -> Path:
    torch.manual_seed(0)
    model = GraphModel({
        "schema": "graph/1", "task": "cls/toy", "inputs": {"x": "features"},
        "nodes": {"net": {"type": "layerstest.Net@1", "args": args, "inputs": {"x": "x"}}},
        "outputs": {"cls:logits": "net:logits"},
    })  # fmt: skip
    path = model.save_pretrained(tmp_path / "toy")
    make_fidelity_set(model, {"x": torch.randn(4, 64)}, path / "fidelity")
    make_card(
        path,
        name="tysirai/toy",
        version="v1",
        licenses=LICENSES,
        fidelity={"set": "fidelity", "tolerances": {"cls:logits": {"atol": 1e-6}}},
    ).save(path)
    return path


def test_the_network_is_built_again_from_the_file_and_the_weights(tmp_path: Path) -> None:
    folder = published(tmp_path)
    result = export(f"file://{folder}", tmp_path / "out", to="layers")
    document = json.loads(result.file.read_text(encoding="utf-8"))
    assert result.file.name == "layers.json" and document == result.manifest
    weights = {
        "main": load_file(folder / document["weights"]["main"]["file"]),
        "constants": load_file(tmp_path / "out" / document["weights"]["constants"]["file"]),
    }
    model = GraphModel.from_pretrained(folder)
    for batch in (1, 2, 5):
        x = torch.randn(batch, 64)
        with torch.no_grad():
            want = model(x=x)["cls:logits"]
        assert torch.equal(layers.run(document, weights, x)[0], want)
    assert document["check"]["equal"] and document["check"]["max_abs_diff"] == {"net:logits": 0.0}
    assert document["check"]["atol"] == 1e-4


def test_the_file_says_what_each_operation_is(tmp_path: Path) -> None:
    result = export(f"file://{published(tmp_path)}", tmp_path / "out", to="layers")
    document = result.manifest
    by_op: dict[str, list[dict[str, Any]]] = {}
    for step in document["operations"]:
        by_op.setdefault(step["op"], []).append(step)
    (conv,), (norm,), (lstm,) = by_op["conv2d"], by_op["batch_norm"], by_op["lstm"]
    assert conv["weights"]["weight"] == "main:nodes.net.blocks.0.0.weight"
    assert conv["settings"]["padding"] == [1, 1] and conv["shape"] == ["batch", 4, 8, 8]
    assert conv["from"] == {"node": "net", "path": "blocks.0.0", "class": "torch.nn.Conv2d"}
    assert norm["shape"] == ["batch", 4, 8, 8] and set(norm["settings"]) == {"eps"}
    assert norm["name"] == "batch_norm" and by_op["linear"][1]["name"] == "linear_1"
    assert len(lstm["weights"]["params"]) == 8 and len(lstm["shape"]) == 3
    first, second = by_op["linear"]
    assert first["weights"]["weight"] == second["weights"]["weight"]  # one tensor in the file
    assert by_op["masked_fill"][0]["settings"]["value"] == "-inf"
    # the dropout: some versions of PyTorch write it as a `clone`, others leave it out themselves
    assert document["left_out"] in ({}, {"clone": 1})
    assert not any(op.rpartition(".")[2].endswith("_") for op in by_op)
    assert document["inputs"][0]["shape"] == ["batch", 64]
    small = [c for c in document["constants"].values() if "values" in c]
    assert [c["values"] for c in small] == [[1.0, 2.0]]
    gt = by_op["aten.gt.Scalar"][0]
    assert gt["listed"] is False and "listed" not in conv


def test_a_network_that_cannot_be_exported_gives_the_reason(tmp_path: Path) -> None:
    folder = published(tmp_path, turns=True)
    with pytest.raises(ExportError, match=r"torch\.export failed: .*data-dependent"):
        export(f"file://{folder}", tmp_path / "out", to="layers")
    assert not (tmp_path / "out").exists()


def test_a_file_that_gives_other_outputs_is_not_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = published(tmp_path)
    right = layers.run
    monkeypatch.setattr(layers, "run", lambda *a: [out + 0.01 for out in right(*a)])
    with pytest.raises(ExportError, match="changes the outputs"):
        export(f"file://{folder}", tmp_path / "out", to="layers")
    assert not (tmp_path / "out").exists()


def test_the_outputs_after_each_block_are_written_on_demand(tmp_path: Path) -> None:
    folder = published(tmp_path)
    args = ["export", f"file://{folder}", "--out", str(tmp_path / "out"), "--blocks"]
    assert CliRunner().invoke(app, args).exit_code == 1  # with ONNX there are none
    done = CliRunner().invoke(app, [*args, "--to", "layers"])
    assert done.exit_code == 0, done.output
    found = load_file(tmp_path / "out" / "blocks.safetensors")
    assert set(found) == {"input", "net.blocks.0", "net.blocks.1", "net:logits"}
    assert found["net.blocks.0"].shape == (1, 4, 8, 8)
    with torch.no_grad():
        want = GraphModel.from_pretrained(folder)(x=found["input"])["cls:logits"]
    assert torch.equal(found["net:logits"], want)


def test_an_operation_outside_the_table_must_read_a_value() -> None:
    step = {"name": "f", "op": "aten.from_file.default", "listed": False, "inputs": [],
            "settings": {"filename": "secret", "size": 4}}  # fmt: skip
    document = {"inputs": [{"name": "x"}], "outputs": [], "constants": {}, "operations": [step]}
    with pytest.raises(layers.LayersError, match="must read a value"):
        layers.run(document, {}, torch.zeros(1))


def test_the_table_of_the_documentation_has_every_operation() -> None:
    table = DOC.read_text(encoding="utf-8").partition("## 4.")[2].partition("## 5.")[0]
    assert re.findall(r"^\| `(\w+)` \|", table, re.M) and set(
        re.findall(r"^\| `(\w+)` \|", table, re.M)
    ) == set(layers.OPERATIONS)


@pytest.mark.parametrize("library", ["timm", "transformers", "diffusers"])
def test_the_networks_of_other_libraries(library: str) -> None:
    pytest.importorskip(library)
    net, x = _of(library)
    held = {k: v.clone() for k, v in net.state_dict().items()}
    found = layers.describe(net, x.clone(), {k: f"main:{k}" for k in held}, _NoGraph())  # type: ignore[arg-type]
    document = json.loads(json.dumps(vars(found) | {"tensors": None}, allow_nan=False))
    tensors = {"main": held, "constants": found.tensors}
    with torch.no_grad():
        for given in (x, x[:1]) if found.batch else (x,):
            assert torch.allclose(layers.run(document, tensors, given)[0], net(given)[0], atol=1e-5)


class _NoGraph:
    keys: ClassVar[dict[str, str]] = {}


class _First(torch.nn.Module):
    """The first tensor that a network gives, as a tuple."""

    def __init__(self, net: torch.nn.Module, *args: Any) -> None:
        super().__init__()
        self.net, self.args = net, args

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.net(x, *self.args)
        return (out if isinstance(out, torch.Tensor) else out[0],)


def _of(library: str) -> tuple[torch.nn.Module, torch.Tensor]:
    torch.manual_seed(0)
    if library == "timm":
        import timm

        net = timm.create_model("vit_tiny_patch16_224", depth=2, img_size=64)
        return _First(net).eval(), torch.randn(2, 3, 64, 64)
    if library == "transformers":
        from transformers import ViTConfig, ViTModel

        config = ViTConfig(hidden_size=48, num_hidden_layers=2, num_attention_heads=3,
                           intermediate_size=96, image_size=64)  # fmt: skip
        return _First(ViTModel(config)).eval(), torch.randn(2, 3, 64, 64)
    from diffusers import UNet2DModel

    unet = UNet2DModel(
        sample_size=16, block_out_channels=(16, 32), layers_per_block=1, norm_num_groups=8,
        down_block_types=("DownBlock2D", "AttnDownBlock2D"),
        up_block_types=("AttnUpBlock2D", "UpBlock2D"),
    )  # fmt: skip
    return _First(unet, 10, None, False).eval(), torch.randn(2, 3, 16, 16)


SMALL_VIT = {"patch_size": 16, "embed_dim": 32, "depth": 1, "num_heads": 2}


def hub_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, saved: Any, node: dict[str, Any]
) -> tuple[Path, Path]:
    """A published model whose encoder reads `saved`, a file of another repository."""
    import tysirai.hosts.pinned
    import tysirai.packs.histo
    import tysirai.packs.retina

    file = tmp_path / node["args"]["file"]
    if file.suffix == ".safetensors":
        save_file(saved, str(file))
    else:
        torch.save(saved, file)
    monkeypatch.setattr(tysirai.hosts.pinned, "fetch_hub", lambda *_: file)
    pinned = {"model": "someone/encoder", "revision": "a" * 40, "sha256": "b" * 64}
    node = {**node, "args": {**pinned, **node["args"]}, "inputs": {"pixels": "x"}}
    torch.manual_seed(1)
    model = GraphModel({
        "schema": "graph/1", "task": "cls/toy", "inputs": {"x": "image"},
        "nodes": {"enc": node}, "outputs": {"cls:features": "enc:features"},
    })  # fmt: skip
    path = model.save_pretrained(tmp_path / "toy")
    make_fidelity_set(model, {"x": torch.rand(4, 3, 32, 32)}, path / "fidelity")
    make_card(
        path,
        name="tysirai/toy",
        version="v1",
        licenses=LICENSES,
        fidelity={"set": "fidelity", "tolerances": {"cls:features": {"atol": 1e-6}}},
    ).save(path)
    return path, file


def test_weights_of_another_repository_keep_their_names_and_their_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("timm")
    from tysirai.nodes.hub import timm_vit

    # other names than in the network, a head it has not, and 3 x 3 patches for its 2 x 2
    net = timm_vit("vit_small_patch16_224", {**SMALL_VIT, "img_size": 48})
    names = {k: f"backbone.{k.replace('mlp.fc1.', 'mlp.w12.')}" for k in net.state_dict()}
    teacher = {names[k]: v for k, v in net.state_dict().items()}
    teacher["dino_head.weight"] = torch.zeros(4, 32)
    args = {"file": "enc.pth", "arch": "vit_small_patch16_224", "key": "teacher"}
    args["args"] = {**SMALL_VIT, "img_size": 32, "global_pool": "avg"}  # type: ignore[assignment]
    node = {"type": "retina.RETFound@1", "args": args}
    folder, _ = hub_model(tmp_path, monkeypatch, {"teacher": teacher}, node)
    result = export(f"file://{folder}", tmp_path / "out", to="layers")
    document = json.loads(result.file.read_text(encoding="utf-8"))
    assert document["weights"]["hub-enc"] == {
        "file": f"hf:someone/encoder@{'a' * 40}/enc.pth",
        "sha256": "b" * 64,
        "key": "teacher",
    }
    text = result.file.read_text(encoding="utf-8")
    assert "hub-enc:backbone.blocks.0.mlp.w12.weight" in text and "dino_head" not in text
    loading = [step for step in document["operations"] if step.get("at_loading")]
    assert document["operations"][: len(loading)] == loading
    assert "upsample_bicubic2d" in {step["op"] for step in loading}
    assert loading[-1]["from"] == {"node": "enc", "path": "pos_embed", "class": None}
    assert loading[-1]["shape"] == [1, 5, 32]
    paths = {step["from"]["path"] for step in document["operations"]}
    assert "blocks.0.mlp.fc1" in paths  # the place in the network, not in our node
    assert document["check"]["max_abs_diff"] == {"enc:features": 0.0}


@pytest.mark.parametrize(
    "dtype",
    [
        "float32",
        pytest.param(
            "bfloat16",
            marks=pytest.mark.skipif(
                sys.platform == "win32", reason="CPU bfloat16 crashes some Windows runners (#403)"
            ),
        ),
    ],
)
def test_weights_of_another_repository_in_float16_are_read_as_float32(
    dtype: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("timm")
    from tysirai.nodes.hub import timm_vit

    config = {**SMALL_VIT, "img_size": 32}
    half = {k: v.half() for k, v in timm_vit("vit_small_patch16_224", config).state_dict().items()}
    args = {"file": "enc.safetensors", "arch": "vit_small_patch16_224", "args": config}
    args["dtype"] = dtype  # of the autocast
    node = {"type": "histo.HubTimmViT@1", "args": args}
    folder, _ = hub_model(tmp_path, monkeypatch, half, node)
    result = export(f"file://{folder}", tmp_path / "out", to="layers", blocks=True)
    assert "enc.blocks.0" in load_file(tmp_path / "out" / "blocks.safetensors")
    assert result.manifest["weights"]["hub-enc"]["read_as"] == "float32"
    steps = result.manifest["operations"]
    assert any(step["op"] == "to" and step["dtype"] == dtype for step in steps) == (
        dtype != "float32"
    )
    assert "blocks.0.mlp.fc1" in {step["from"]["path"] for step in steps}
    assert result.manifest["check"]["max_abs_diff"] == {"enc:features": 0.0}


def test_a_change_at_loading_that_the_node_does_not_describe_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("timm")
    from tysirai.nodes.hub import timm_vit
    from tysirai.packs.histo.nodes import HubTimmViT

    config = {**SMALL_VIT, "img_size": 32}
    saved = timm_vit("vit_small_patch16_224", config).state_dict()
    args = {"file": "enc.safetensors", "arch": "vit_small_patch16_224", "args": config}
    build = HubTimmViT.build

    def doubled(self: Any, weights: Any) -> torch.nn.Module:
        net = build(self, weights)
        with torch.no_grad():
            net.cls_token.mul_(2)  # type: ignore[operator, union-attr]
        return net

    monkeypatch.setattr(HubTimmViT, "build", doubled)
    node = {"type": "histo.HubTimmViT@1", "args": args}
    folder, _ = hub_model(tmp_path, monkeypatch, saved, node)
    with pytest.raises(ExportError, match="cls_token is changed at loading"):
        export(f"file://{folder}", tmp_path / "out", to="layers")


def test_a_rebuild_model_names_the_weights_of_its_original_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One original weight is split into two of ours, and the head is a file of the model."""
    import yaml

    import tysirai.hosts.pinned
    from tysirai.hosts.filesystem import FilesystemHost
    from tysirai.hosts.integrity import sha256_file

    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    folder = published(tmp_path)
    ours = load_file(folder / "model.safetensors")
    ends = [f"nodes.net.rnn.weight_ih_l0{end}" for end in ("", "_reverse")]
    joint = torch.cat([ours.pop(name) for name in ends])
    names = ["nodes.net.first.weight", "nodes.net.second.weight"]  # one weight of ours
    tied = next(ours.pop(name) for name in names if name in ours)
    head = {name: tied.clone() for name in names}
    original = tmp_path / "original.safetensors"
    renamed = {name.replace("nodes.net.", "old."): value for name, value in ours.items()}
    save_file({**renamed, "old.joint": joint, "old.unused": torch.zeros(3)}, original)
    (folder / "model.safetensors").unlink()
    (folder / "tysirai_card.yaml").unlink()
    save_file(head, folder / "head.safetensors")
    rules = [
        {"drop": {"match": r"old\.unused"}},
        {"split": {"match": r"old\.joint", "into": ends}},
        {"rename": {"match": r"old\.(.*)", "to": r"nodes.net.\1"}},
    ]
    document = {"schema": "weight-map/1", "rules": rules}
    (folder / "weight_map.yaml").write_text(yaml.safe_dump(document), encoding="utf-8")
    url = f"https://huggingface.co/org/encoder/resolve/{'a' * 40}/model.safetensors"
    sources = [
        {"url": url, "sha256": sha256_file(original)},
        {"file": "head.safetensors", "sha256": sha256_file(folder / "head.safetensors")},
    ]
    make_card(
        folder,
        name="tysirai/hub",
        version="v1",
        licenses=LICENSES,
        rebuild={"method": "remap", "sources": sources, "map": "weight_map.yaml"},
        fidelity={"set": "fidelity", "tolerances": {"cls:logits": {"atol": 1e-6}}},
    ).save(folder)
    monkeypatch.setattr(tysirai.hosts.pinned, "fetch_hub", lambda *_: original)
    host = FilesystemHost("lab", str(tmp_path / "store"), cache=tmp_path / "host")
    host.publish(folder, "tysirai/hub", "v1")
    result = export("tysirai/hub@v1", tmp_path / "out", to="layers", hosts=[host])
    found = result.manifest
    assert found["weights"]["original-1"]["file"] == (
        f"hf:org/encoder@{'a' * 40}/model.safetensors"
    )
    assert found["weights"]["main"]["file"] == "head.safetensors"
    read = {r for s in found["operations"] for r in re.findall(r'"([\w-]+:[^"]+)"', json.dumps(s))}
    assert {"original-1:old.joint", "original-1:old.blocks.0.0.weight"} <= read
    assert read & {f"main:{name}" for name in names} and "original-1:old.unused" not in read
    parts = [s for s in found["operations"] if s.get("at_loading")]
    assert [s["settings"]["start"] for s in parts if s["op"] == "slice"] == [0, 16]
    assert found["check"]["max_abs_diff"] == {"net:logits": 0.0}


def test_a_part_of_a_rebuild_model_needs_only_its_own_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The head has its weights in two files, and the encoder, which another repository has, is
    not in the exported part."""
    pytest.importorskip("timm")
    import yaml

    import tysirai.hosts.pinned
    import tysirai.packs.histo
    from tysirai.hosts.filesystem import FilesystemHost
    from tysirai.hosts.integrity import sha256_file
    from tysirai.nodes.hub import timm_vit

    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    config = {**SMALL_VIT, "img_size": 32}
    encoder = tmp_path / "enc.safetensors"
    save_file(timm_vit("vit_small_patch16_224", config).state_dict(), encoder)
    monkeypatch.setattr(tysirai.hosts.pinned, "fetch_hub", lambda *_: encoder)
    args = {"model": "someone/encoder", "revision": "a" * 40, "sha256": "b" * 64,
            "file": encoder.name, "arch": "vit_small_patch16_224", "args": config}  # fmt: skip
    head = {"type": "cls.LinearHead@1", "args": {"in_features": 32, "num_classes": 3}}
    model = GraphModel({
        "schema": "graph/1", "task": "cls/toy", "inputs": {"x": "image"},
        "nodes": {
            "enc": {"type": "histo.HubTimmViT@1", "args": args, "inputs": {"pixels": "x"}},
            "head": {**head, "inputs": {"features": "enc:features"}},
        },
        "outputs": {"cls:logits": "head:logits"},
    })  # fmt: skip
    folder = model.save_pretrained(tmp_path / "toy")
    make_fidelity_set(model, {"x": torch.rand(4, 3, 32, 32)}, folder / "fidelity")
    saved = load_file(folder / "model.safetensors")
    (folder / "model.safetensors").unlink()
    assert len(saved) == 2
    sources = []
    for name, value in saved.items():
        file = folder / f"{name.rpartition('.')[2]}.safetensors"
        save_file({name: value}, file)
        sources.append({"file": file.name, "sha256": sha256_file(file)})
    rules = {"schema": "weight-map/1", "rules": []}
    (folder / "weight_map.yaml").write_text(yaml.safe_dump(rules), encoding="utf-8")
    make_card(
        folder,
        name="tysirai/part",
        version="v1",
        licenses=LICENSES,
        external=[{"repository": "someone/encoder", "revision": "a" * 40, "license": "MIT"}],
        rebuild={"method": "remap", "sources": sources, "map": "weight_map.yaml"},
        fidelity={"set": "fidelity", "tolerances": {"cls:logits": {"atol": 1e-6}}},
    ).save(folder)
    host = FilesystemHost("lab", str(tmp_path / "store"), cache=tmp_path / "host")
    host.publish(folder, "tysirai/part", "v1")
    result = export(
        "tysirai/part@v1", tmp_path / "out", to="layers", start="enc:features", hosts=[host]
    )
    files = {name: one["file"] for name, one in result.manifest["weights"].items()}
    assert files == {"main": sources[0]["file"], "main-2": sources[1]["file"]}
    assert result.manifest["check"]["max_abs_diff"] == {"head:logits": 0.0}


def test_constants_of_two_changes_at_loading_stay_apart() -> None:
    class Keys:
        keys: ClassVar[dict[str, str]] = {"a": "a", "b": "b"}

    writer = layers._Writer({}, Keys(), False)  # type: ignore[arg-type]
    large = {name: torch.rand(100) for name in Keys.keys}
    for name, held in large.items():
        change = layers.Change(f"hub-{name}:w", torch.ones(100), lambda x, held=held: x + held)
        writer.change(f"executor.nodes.{name}.w", change)
    assert len(writer.operations) == len(writer.tensors) == 2
    for step, held in zip(writer.operations, large.values(), strict=True):
        (ref,) = re.findall(r'constants:([^"]+)', json.dumps(step))
        assert torch.equal(writer.tensors[ref], held)
