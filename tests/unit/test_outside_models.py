"""Models of transformers and timm by name, address and folder, against the original library."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("timm")
import timm
import transformers as tf
from huggingface_hub import constants
from safetensors.torch import load_file, save_file
from test_outside import NEW, OLD, FakeHub

import tysirai
from tysirai import api
from tysirai.api import UnpinnedVersionWarning
from tysirai.core.model import GraphModel
from tysirai.hosts import outside
from tysirai.hosts.base import HostError, NotFoundError
from tysirai.hosts.names import RefError
from tysirai.hosts.outside import PICKLE
from tysirai.models.outside import OutsideModelError, is_outside
from tysirai.nodes.library import LibraryImages, class_names

NAMES = ["tabby, tabby cat", "dog", "owl"]
LABELS = {"id2label": dict(enumerate(NAMES)), "label2id": {n: i for i, n in enumerate(NAMES)}}
SMALL = {"hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2, "image_size": 32}
ONLY = ("config.json", "preprocessor_config.json", "model.safetensors")


def _images() -> list[torch.Tensor]:
    torch.manual_seed(3)
    return [torch.randint(0, 256, (3, h, w), dtype=torch.uint8) for h, w in ((50, 80), (64, 64))]


def _vit(folder: Path) -> Path:
    torch.manual_seed(0)
    config = tf.ViTConfig(**SMALL, intermediate_size=16, patch_size=8, **LABELS)
    tf.ViTForImageClassification(config).save_pretrained(folder)
    tf.ViTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(folder)
    return folder


def _resnet(folder: Path) -> Path:
    torch.manual_seed(0)
    config = tf.ResNetConfig(embedding_size=8, hidden_sizes=[8, 8], depths=[1, 1], **LABELS)
    tf.ResNetForImageClassification(config).save_pretrained(folder)
    tf.ConvNextImageProcessor(size={"shortest_edge": 32}, crop_pct=0.875).save_pretrained(folder)
    return folder


def _swin(folder: Path) -> Path:
    torch.manual_seed(0)
    config = tf.SwinConfig(
        image_size=32, patch_size=4, embed_dim=8, depths=[1, 1], num_heads=[1, 2], window_size=4,
        **LABELS,
    )  # fmt: skip
    tf.SwinForImageClassification(config).save_pretrained(folder)
    tf.ViTImageProcessor(size={"height": 32, "width": 32}).save_pretrained(folder)
    return folder


def _dinov2(folder: Path) -> Path:
    torch.manual_seed(0)
    tf.Dinov2Model(tf.Dinov2Config(**SMALL, patch_size=8)).save_pretrained(folder)
    tf.BitImageProcessor(
        size={"shortest_edge": 40}, crop_size={"height": 32, "width": 32}
    ).save_pretrained(folder)
    return folder


def _timm(folder: Path, **cfg: Any) -> Path:
    torch.manual_seed(0)
    net = timm.create_model("test_vit", pretrained=False, num_classes=3)
    folder.mkdir(parents=True)
    save_file(net.state_dict(), str(folder / "model.safetensors"))
    kept = (
        "input_size",
        "fixed_input_size",
        "interpolation",
        "crop_pct",
        "crop_mode",
        "mean",
        "std",
        "classifier",
    )
    settings = {
        "architecture": "test_vit", "num_classes": 3, "label_names": NAMES,
        "pretrained_cfg": {**{k: net.pretrained_cfg[k] for k in kept}, "num_classes": 3, **cfg},
    }  # fmt: skip
    (folder / "config.json").write_text(json.dumps(settings), encoding="utf-8")
    return folder


def _address(folder: Path) -> str:
    return f"file://{folder.as_posix()}"


@pytest.fixture(autouse=True)
def _home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("TYSIRAI_PUBLISHERS", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeHub:
    """`lab/Model` holds the small ViT; no repository has version tags of ours."""
    fake = FakeHub()
    folder = _vit(tmp_path / "vit")
    fake.commits[NEW] = {rel: (folder / rel).read_bytes() for rel in ONLY}
    host = outside.HuggingFaceRepositories(api=fake, cache=tmp_path / "cache")
    monkeypatch.setattr(outside, "HuggingFaceRepositories", lambda: host)

    def ours(ref: Any, hosts: Any = None) -> Any:
        raise NotFoundError(f"{ref} has no versions")

    monkeypatch.setattr(api, "resolve_ref", ours)
    return fake


@pytest.mark.parametrize("make", [_vit, _resnet, _swin])
def test_a_classifier_gives_the_outputs_of_transformers(tmp_path: Path, make: Any) -> None:
    folder = make(tmp_path / "model")
    model = tysirai.load(_address(folder))
    processor = tf.AutoImageProcessor.from_pretrained(folder)
    net = tf.AutoModelForImageClassification.from_pretrained(folder).eval()
    with torch.no_grad():
        wanted = net(**processor(images=_images(), return_tensors="pt")).logits
        found = model(images=_images())
    assert torch.equal(found["cls:logits"], wanted)
    assert torch.equal(found["cls:label"], wanted.argmax(-1))
    assert torch.allclose(found["cls:probs"].sum(-1), torch.ones(2))
    assert model.executor.node("model").class_names == NAMES
    assert not model.training
    with torch.no_grad():  # the nodes can be moved
        assert torch.equal(model.to("cpu")(images=_images())["cls:logits"], wanted)


@pytest.mark.parametrize("make", [_resnet, _swin, _dinov2])
def test_the_features_are_the_pooled_output(tmp_path: Path, make: Any) -> None:
    folder = make(tmp_path / "model")
    model = tysirai.load(_address(folder), task=None if make is _dinov2 else "features")
    processor = tf.AutoImageProcessor.from_pretrained(folder)
    net = tf.AutoModel.from_pretrained(folder).eval()
    with torch.no_grad():
        wanted = net(**processor(images=_images(), return_tensors="pt")).pooler_output.flatten(1)
        assert torch.equal(model(images=_images())["features"], wanted)
    assert model.document.nodes["model"].args["pool"] == "pooler"


def test_a_pooler_without_weights_is_not_drawn_at_random(tmp_path: Path) -> None:
    folder = _vit(tmp_path / "model")  # the classifier has no pooler, its encoder class has one
    model = tysirai.load(_address(folder), task="features")
    assert model.document.nodes["model"].args["pool"] == "token"
    net = tf.ViTForImageClassification.from_pretrained(folder).eval()
    pixels = tf.AutoImageProcessor.from_pretrained(folder)(images=_images(), return_tensors="pt")
    with torch.no_grad():
        features = model(images=_images())["features"]
        assert torch.equal(net.classifier(features), net(**pixels).logits)


def test_a_processor_without_its_class(tmp_path: Path) -> None:
    folder = _vit(tmp_path / "model")
    wanted = tysirai.load(_address(folder))
    old = {"do_normalize": True, "do_resize": True, "size": 32}
    old |= {"image_mean": [0.5] * 3, "image_std": [0.5] * 3}  # the file of google/vit-base
    (folder / "preprocessor_config.json").write_text(json.dumps(old), encoding="utf-8")
    model = tysirai.load(_address(folder))
    args = model.document.nodes["prepare"].args["settings"]
    assert args["image_processor_type"].startswith("ViTImageProcessor")
    with torch.no_grad():
        assert torch.equal(
            model(images=_images())["cls:logits"], wanted(images=_images())["cls:logits"]
        )


def test_missing_weights_are_an_error(tmp_path: Path) -> None:
    folder = _vit(tmp_path / "model")
    tensors = load_file(folder / "model.safetensors")
    del tensors["classifier.weight"]
    save_file(tensors, str(folder / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(OutsideModelError, match=r"no weights for \['classifier.weight'\]"):
        tysirai.load(_address(folder))


@pytest.mark.parametrize(
    ("cfg", "node"),
    [({}, "cls.ImagePreprocess@1"), ({"crop_mode": "squash"}, "cls.LibraryImages@1")],
)
def test_timm_gives_the_same(tmp_path: Path, cfg: dict[str, Any], node: str) -> None:
    from timm.data import create_transform, resolve_data_config
    from torchvision.transforms.functional import to_pil_image

    folder = _timm(tmp_path / "model", **cfg)
    settings = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    net = timm.create_model("test_vit", pretrained=False, num_classes=3).eval()
    net.load_state_dict(load_file(folder / "model.safetensors"))
    apply = create_transform(**resolve_data_config({}, pretrained_cfg=settings["pretrained_cfg"]))
    pixels = torch.stack([apply(to_pil_image(image)) for image in _images()])
    model = tysirai.load(_address(folder))
    encoder = tysirai.load(_address(folder), task="features")
    assert model.graph.nodes["prepare"].node_type.name == node
    with torch.no_grad():
        assert torch.equal(model(images=_images())["cls:logits"], net(pixels))
        features = net.forward_head(net.forward_features(pixels), pre_logits=True)
        assert torch.equal(encoder(images=_images())["features"], features)
    assert model.executor.node("model").class_names == NAMES


def test_the_three_forms_of_a_name(hub: FakeHub, tmp_path: Path) -> None:
    with pytest.warns(UnpinnedVersionWarning, match=f"Write lab/Model@{NEW}"):
        newest = tysirai.load("lab/Model")
    pinned = tysirai.load(f"lab/Model@{NEW}")
    address = tysirai.load(f"hf://lab/Model@{NEW}")
    folder = tysirai.load(_address(tmp_path / "vit"))
    assert newest.document == pinned.document == address.document
    assert newest.loaded_from == address.loaded_from == f"lab/Model@{NEW}"
    source = pinned.document.nodes["model"].args["source"]
    assert (source["host"], source["repository"], source["commit"]) == (
        "huggingface", "lab/Model", NEW,
    )  # fmt: skip
    local = folder.document.nodes["model"].args
    assert local["source"] == {"host": "folder", "files": source["files"]}  # and no path
    assert (local["weights"], pinned.document.nodes["model"].args["weights"]) == (
        "inside", "source",
    )  # fmt: skip
    assert pinned.provenance is not None
    assert pinned.provenance["license"] == "apache-2.0" and pinned.provenance["revision"] == NEW
    assert {*pinned.provenance["files"]} == {*ONLY}
    with torch.no_grad():
        outputs = [m(images=_images())["cls:logits"] for m in (newest, address, folder)]
    assert torch.equal(outputs[0], outputs[1]) and torch.equal(outputs[0], outputs[2])


def test_the_graph_alone_gives_the_model_again(hub: FakeHub) -> None:
    from tysirai.core.model import GraphModel

    model = tysirai.load(f"lab/Model@{NEW}")
    assert not model.executor.node("model").state_dict()  # weights stay outside
    again = GraphModel(model.document).eval()
    with torch.no_grad():
        assert torch.equal(
            again(images=_images())["cls:logits"], model(images=_images())["cls:logits"]
        )
    assert api.read_graph(f"lab/Model@{NEW}") == model.document


def test_a_saved_model_loads_in_a_new_process(tmp_path: Path) -> None:
    """There, only the import of TysirAI itself registers the nodes."""
    model = tysirai.load(_address(_vit(tmp_path / "vit")))
    assert model.executor.node("model").state_dict()  # inside, for a local folder
    model.save_pretrained(tmp_path / "saved")
    save_file({str(i): x for i, x in enumerate(_images())}, tmp_path / "images.safetensors")
    code = """
import sys
import tysirai, tysirai.nodes
assert not {"transformers", "timm"} & {*sys.modules}
from safetensors.torch import load_file, save_file
images = load_file(sys.argv[1] + "/images.safetensors")
model = tysirai.load("file://" + sys.argv[1] + "/saved")
save_file({"y": model(images=[images["0"], images["1"]])["cls:logits"].detach()}, sys.argv[2])
"""
    out = tmp_path / "out.safetensors"
    done = subprocess.run(
        [sys.executable, "-c", code, tmp_path.as_posix(), str(out)], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    with torch.no_grad():
        assert torch.equal(load_file(out)["y"], model(images=_images())["cls:logits"])


def test_a_repository_renamed_to_a_served_organization_is_refused(
    hub: FakeHub, tmp_path: Path
) -> None:
    from tysirai.hosts.filesystem import FilesystemHost

    (tmp_path / "store" / "ours").mkdir(parents=True)
    store = FilesystemHost("disk", str(tmp_path / "store"), cache=tmp_path / "disk")
    hub.id = "ours/Model"
    with pytest.raises(RefError, match="is now ours/Model"):
        tysirai.load(f"lab/Model@{NEW}", hosts=[store])
    assert "model.safetensors" not in hub.calls


def test_a_folder_named_like_a_commit_is_checked_as_a_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai import service

    asked: list[str] = []

    def check_model(name: str, **_: Any) -> Any:
        asked.append(name)
        raise OSError("no card")

    monkeypatch.setattr("tysirai.models.fidelity.check_model", check_model)
    (folder := tmp_path / f"model@{NEW}").mkdir()
    with pytest.raises(service.ServiceError, match="no card"):
        service.models_check(str(folder))
    with pytest.raises(service.ServiceError, match="no fidelity set"):
        service.models_check(f"lab/Model@{NEW}")
    assert asked == [str(folder)]


def test_a_served_organization_is_asked_only_there(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.hosts.filesystem import FilesystemHost

    (tmp_path / "store" / "lab").mkdir(parents=True)
    store = FilesystemHost("disk", str(tmp_path / "store"), cache=tmp_path / "disk")
    for name in ("lab/Model", "hf://lab/Model", "tysirai/CRNN-SRT", "TysirAI/CRNN-SRT"):
        with pytest.raises(NotFoundError):
            tysirai.load(name, hosts=[store])
    for name in (f"lab/Model@{NEW}", f"hf://tysirai/Model@{NEW}"):
        with pytest.raises(RefError, match="no commits"):
            tysirai.load(name, hosts=[store])
    assert hub.calls == []


def test_the_names_that_are_not_a_model(hub: FakeHub) -> None:
    with pytest.raises(NotFoundError, match="not on Hugging Face"):
        tysirai.load("lab/Modle")
    for version in ("main", "abc123"):
        with pytest.raises(RefError, match="full commit"):
            tysirai.load(f"lab/Model@{version}")
    with pytest.raises(ValueError, match="no overrides"):
        tysirai.load(f"lab/Model@{NEW}", overrides={"model.dtype": "float16"})
    with pytest.raises(ValueError, match="task must be one of"):
        tysirai.load(f"lab/Model@{NEW}", task="segmentation")
    hub.commits[NEW] = {**hub.commits[NEW], "config.json": b'{"schema": "graph/1", "nodes": {}}'}
    shutil.rmtree(outside.HuggingFaceRepositories().cache)
    with pytest.raises(HostError, match="not one of transformers or timm"):
        tysirai.load(f"lab/Model@{NEW}")


def _pickled(folder: Path, **more: Any) -> Path:
    """The same model with its weights in `pytorch_model.bin` only."""
    weights = load_file(folder / "model.safetensors")
    (folder / "model.safetensors").unlink()
    torch.save({**weights, **more}, folder / PICKLE)
    return folder


@pytest.mark.parametrize("task", ["classification", "features"])
@pytest.mark.parametrize("make", [_vit, _resnet, _swin, _timm])
def test_pickle_weights_give_the_same(tmp_path: Path, make: Any, task: str) -> None:
    safe = tysirai.load(_address(make(tmp_path / "safe")), task=task)
    folder = _pickled(make(tmp_path / "pickled"))
    before = sorted(folder.iterdir())
    model = tysirai.load(_address(folder), task=task)
    with torch.no_grad():
        wanted, found = safe(images=_images()), model(images=_images())
    assert wanted.keys() == found.keys()
    assert all(torch.equal(found[k], wanted[k]) for k in wanted)
    assert sorted(folder.iterdir()) == before  # nothing is written into the folder


def test_pickle_weights_of_a_repository(hub: FakeHub, tmp_path: Path) -> None:
    wanted = tysirai.load(f"lab/Model@{NEW}")
    folder = _pickled(_vit(tmp_path / "pickled"))
    hub.commits[OLD] = {p.name: p.read_bytes() for p in folder.iterdir()}
    model = tysirai.load(f"lab/Model@{OLD}")
    digest = hashlib.sha256((folder / PICKLE).read_bytes()).hexdigest()
    assert model.document.nodes["model"].args["source"]["files"] == {PICKLE: digest}
    again = GraphModel(model.document).eval()  # from the graph alone
    model.save_pretrained(tmp_path / "full", full=True)
    full = tysirai.load(_address(tmp_path / "full"))
    with torch.no_grad():
        logits = wanted(images=_images())["cls:logits"]
        for each in (model, again, full):
            assert torch.equal(each(images=_images())["cls:logits"], logits)


class _Runs:
    def __init__(self, path: Path) -> None:
        self.path = path

    def __reduce__(self) -> Any:
        return (Path.touch, (self.path,))


def test_a_pickle_file_that_would_run_code_is_refused(hub: FakeHub, tmp_path: Path) -> None:
    ran = tmp_path / "ran"
    folder = _pickled(_vit(tmp_path / "bad"), extra=_Runs(ran))
    with pytest.raises(OutsideModelError, match="imports that are not innocuous"):
        tysirai.load(_address(folder))
    hub.commits[NEW] = {p.name: p.read_bytes() for p in folder.iterdir()}
    with pytest.raises(OutsideModelError, match="imports that are not innocuous"):
        tysirai.load(f"lab/Model@{NEW}")
    assert not ran.exists()


def test_a_pickle_file_without_all_weights_is_an_error(tmp_path: Path) -> None:
    folder = _pickled(_vit(tmp_path / "model"))
    weights = torch.load(folder / PICKLE, weights_only=True)
    del weights["classifier.bias"]
    torch.save(weights, folder / PICKLE)
    with pytest.raises(OutsideModelError, match=r"no weights for \['classifier.bias'\]"):
        tysirai.load(_address(folder))


def test_a_vision_language_model_needs_safe_weights(hub: FakeHub) -> None:
    hub.commits[NEW] = {
        "config.json": b'{"model_type": "smolvlm"}', "chat_template.jinja": b"x", PICKLE: b"x",
    }  # fmt: skip
    with pytest.raises(OutsideModelError, match="for image models only"):
        tysirai.load(f"lab/Model@{NEW}")
    assert PICKLE not in hub.calls


@pytest.mark.parametrize(
    ("config", "task", "reason"),
    [
        ({"model_type": "bert"}, None, "neither classes nor one vector"),
        ({"model_type": "llama"}, "classification", "neither classes nor one vector"),
        # no classes in their files, and no single vector for an image alone (#1160)
        ({"model_type": "detr", "architectures": ["DetrForObjectDetection"]}, None, "neither"),
        (
            {"model_type": "segformer", "architectures": ["SegformerForSemanticSegmentation"]},
            None,
            "neither",
        ),
        ({"model_type": "siglip", "architectures": ["SiglipModel"]}, None, "neither"),
        ({"model_type": "segformer"}, "features", "neither"),
        ({"model_type": "vit"}, "classification", "does not fit this model"),
        ({"model_type": "smolvlm"}, None, "no chat template"),
        ({"model_type": "own-net", "auto_map": {}}, None, "code of its repository"),
        ({"model_type": "vit", "quantization_config": {"bits": 4}}, None, "quantized"),
        ({"architecture": "no_net"}, None, "does not know"),
        ({"nodes": {}}, None, "write hf://lab/Model@v1"),
    ],
)
def test_an_unsupported_model_is_refused_before_its_weights(
    hub: FakeHub, config: dict[str, Any], task: str | None, reason: str
) -> None:
    hub.commits[NEW] |= {"config.json": json.dumps(config).encode()}
    if config.get("model_type") != "vit":
        del hub.commits[NEW]["preprocessor_config.json"]
    for name in ("lab/Model", f"lab/Model@{NEW}"):
        with pytest.raises((HostError, OutsideModelError), match=reason):
            tysirai.load(name, task=task)
    assert "config.json" in hub.calls and "model.safetensors" not in hub.calls


@pytest.mark.parametrize(
    ("kind", "classes", "fits"),
    [
        ("vit", False, ["features"]),
        ("vit", True, ["classification", "features"]),
        ("resnet", False, ["features"]),
        ("swin", True, ["classification", "features"]),
        ("dinov2", False, ["features"]),
        ("siglip_vision_model", False, ["features"]),
        ("segformer", True, ["classification"]),
        ("siglip", True, ["classification"]),
    ],
)
def test_what_a_model_can_do_is_read_from_its_class(
    kind: str, classes: bool, fits: list[str]
) -> None:
    from tysirai.models.outside import _tasks

    named = ["NetForImageClassification" if classes else "NetModel"]
    assert _tasks("transformers", {"model_type": kind, "architectures": named}) == fits


def _change(folder: Path, name: str, **values: Any) -> None:
    path = folder / name
    found = json.loads(path.read_text(encoding="utf-8")) | values
    path.write_text(json.dumps(found), encoding="utf-8")


def test_code_of_a_repository_is_never_needed_nor_run(tmp_path: Path) -> None:
    folder = _vit(tmp_path / "model")
    (folder / "modeling.py").write_text("raise SystemExit('ran')", encoding="utf-8")
    _change(
        folder, "config.json",
        auto_map={"AutoModelForImageClassification": "modeling.Net", "AutoConfig": "modeling.C"},
    )  # fmt: skip
    _change(folder, "preprocessor_config.json", auto_map={"AutoImageProcessor": "modeling.P"})
    model = tysirai.load(_address(folder))  # the library supports it: its own class is used
    assert "auto_map" not in json.dumps(model.document.model_dump(mode="json"))
    _change(folder, "config.json", model_type="own-net")
    with pytest.raises(OutsideModelError, match=r"'own-net'.*code of its repository"):
        tysirai.load(_address(folder))


def test_folders_that_cannot_be_loaded(tmp_path: Path) -> None:
    folder = _vit(tmp_path / "model")
    (folder / "adapter_config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(OutsideModelError, match="adapter"):
        tysirai.load(_address(folder))
    (folder / "adapter_config.json").unlink()
    (folder / "preprocessor_config.json").unlink()
    with pytest.raises(OutsideModelError, match="preparation of the images is not known"):
        tysirai.load(_address(folder))
    (folder / "model.safetensors").unlink()
    with pytest.raises(HostError, match="no model\\.safetensors"):
        tysirai.load(_address(folder))
    bert = tmp_path / "bert"
    tf.BertConfig().save_pretrained(bert)
    assert is_outside(bert)
    net = _timm(tmp_path / "timm")
    _change(net, "config.json", model_args={"checkpoint_path": "x.pth"})
    with pytest.raises(ValueError, match="checkpoint_path"):
        tysirai.load(_address(net))
    _change(net, "config.json", architecture="hf-hub:lab/x", model_args={})
    with pytest.raises(OutsideModelError, match="does not know"):
        tysirai.load(_address(net))


def test_task_is_not_for_our_models(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text('{"schema": "graph/1", "nodes": {}}', encoding="utf-8")
    assert not is_outside(tmp_path)
    with pytest.raises(ValueError, match="one of ours"):
        tysirai.load(_address(tmp_path), task="features")


def test_other_settings_of_an_installed_version_are_refused() -> None:
    settings = tf.ViTImageProcessor(size={"height": 32, "width": 32}).to_dict()
    node = LibraryImages("transformers", {**settings, "size": {"height": 32, "width": 32}})
    assert node(images=_images())["pixels"].shape == (2, 3, 32, 32)
    wrong = {k: v for k, v in settings.items() if k != "image_mean"}
    with pytest.raises(ValueError, match="image_mean"):
        LibraryImages("transformers", wrong)(images=_images())


def test_the_names_of_the_classes_as_the_settings_have_them() -> None:
    names = {"1": "dog", "0": "tabby, tabby cat"}
    assert class_names("transformers", {"id2label": names}) == ["tabby, tabby cat", "dog"]
    assert class_names("transformers", {"id2label": {"0": "LABEL_0", "1": "LABEL_1"}}) is None
    assert class_names("transformers", {}) is None
    assert class_names("timm", {"num_classes": 1000}) is None


def test_get_gives_the_files_and_the_pinned_name(hub: FakeHub, tmp_path: Path) -> None:
    from tysirai import service

    got = service.models_get("lab/Model")
    assert (got["name"], got["host"], got["revision"]) == (f"lab/Model@{NEW}", "huggingface", NEW)
    assert (Path(got["folder"]) / "model.safetensors").is_file()
    assert len(got["warnings"]) == 1 and "has no commit" in got["warnings"][0]
    assert service.models_get(_address(tmp_path / "vit"))["name"] is None
    with pytest.raises(service.ServiceError, match="no fidelity set"):
        service.models_check(f"lab/Model@{NEW}")


def test_the_warning_names_the_line_of_the_caller(hub: FakeHub) -> None:
    with pytest.warns(UnpinnedVersionWarning) as caught:
        tysirai.load("lab/Model")
        tysirai.fetch("lab/Model")
    assert {w.filename for w in caught} == {__file__}


def test_a_stack_with_a_model_of_another_library(hub: FakeHub, tmp_path: Path) -> None:
    name = f"lab/Model@{NEW}"
    stack = tysirai.build(
        {
            "schema": "graph/1",
            "inputs": {"images": "image"},
            "nodes": {"vit": {"type": "graph", "source": name, "inputs": {"images": "images"}}},
            "outputs": {"cls:label": "vit:cls:label", "cls:logits": "vit:cls:logits"},
        }
    )
    with torch.no_grad():
        wanted = tysirai.load(name)(images=_images())["cls:logits"]
        assert torch.equal(stack(images=_images())["cls:logits"], wanted)
    assert stack.components == {"vit": name}
    stack.save_pretrained(tmp_path / "stack")
    again = tysirai.load(_address(tmp_path / "stack"))
    with torch.no_grad():
        assert torch.equal(again(images=_images())["cls:logits"], wanted)


def _card(folder: Path) -> dict[str, Any]:
    import yaml

    text = (folder / "tysirai_card.draft.yaml").read_text(encoding="utf-8")
    assert text.startswith("# A draft") and not (folder / "tysirai_card.yaml").exists()
    found: dict[str, Any] = yaml.safe_load(text)
    return found


@pytest.mark.parametrize("task", ["classification", "features"])
@pytest.mark.parametrize("full", [False, True])
def test_a_saved_model_gives_the_same(
    hub: FakeHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, full: bool, task: str
) -> None:
    from tysirai.hosts.filesystem import FilesystemHost
    from tysirai.models.cards import CardError, ModelCard, check_card

    model = tysirai.load(f"lab/Model@{NEW}", task=task)
    if full:  # what the repository does not say can be given before
        model.document.task = "image-classification"
    model.save_pretrained(tmp_path / "out", full=full)
    size = (tmp_path / "out" / "model.safetensors").stat().st_size
    assert (size > 1000) is full
    if full:  # the full form asks nobody
        monkeypatch.setattr(outside, "HuggingFaceRepositories", lambda: pytest.fail("asked"))
    again = tysirai.load(_address(tmp_path / "out"))
    with torch.no_grad():
        for name, value in model(images=_images()).items():
            assert torch.equal(again(images=_images())[name], value)
    card = _card(tmp_path / "out")
    assert card["licenses"] == {
        "code": "unknown", "weights": "apache-2.0", "training_data": "unknown",
    }  # fmt: skip
    assert card["lineage"]["original_weights"] == f"lab/Model at {NEW} (huggingface)"
    named = [{"repository": "lab/Model", "revision": NEW, "license": "apache-2.0"}]
    assert card.get("external", []) == ([] if full else named)
    store = FilesystemHost("disk", str(tmp_path / "store"), cache=tmp_path / "disk")
    with pytest.raises(ValueError, match="draft card"):
        store.publish(tmp_path / "out", "unknown/Model", "v1")
    (tmp_path / "out" / "tysirai_card.draft.yaml").unlink()
    ModelCard.parse(card, source="draft").save(tmp_path / "out")
    if full:
        assert check_card(tmp_path / "out").task == "image-classification"
        return
    with pytest.raises(CardError) as caught:  # nothing else is wrong
        check_card(tmp_path / "out")
    assert caught.value.errors == ["task: card says 'unknown', graph says None"]


def test_a_saved_model_refuses_changed_weights(hub: FakeHub, tmp_path: Path) -> None:
    from tysirai.core.model import IntegrityError as Changed
    from tysirai.hosts.integrity import IntegrityError

    model = tysirai.load(f"lab/Model@{NEW}")
    model.save_pretrained(tmp_path / "light")
    model.save_pretrained(tmp_path / "full", full=True)
    weights = tmp_path / "full" / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-1] + b"x")
    with pytest.raises(Changed):
        tysirai.load(_address(tmp_path / "full"))
    config = tmp_path / "light" / "config.json"
    digest = model.document.nodes["model"].args["source"]["files"]["model.safetensors"]
    graph = json.loads(config.read_text(encoding="utf-8").replace(digest, "0" * 64))
    from tysirai.core.model import GraphModel

    with pytest.raises(Exception, match="is not the file of this graph") as caught:
        GraphModel(graph)(images=_images())
    assert isinstance(caught.value.__cause__, IntegrityError)


def test_a_model_of_a_folder_is_saved_with_its_weights(tmp_path: Path) -> None:
    for name, make in (("vit", _vit), ("timm", _timm)):
        model = tysirai.load(_address(make(tmp_path / name)))
        out = model.save_pretrained(tmp_path / f"{name}-out")
        shutil.rmtree(tmp_path / name)
        again = tysirai.load(_address(out))
        with torch.no_grad():
            wanted = model(images=_images())["cls:logits"]
            assert torch.equal(again(images=_images())["cls:logits"], wanted)
        assert _card(out)["licenses"]["weights"] == "unknown"
        assert str(tmp_path.name) not in (out / "config.json").read_text(encoding="utf-8")


def test_other_names_of_the_weights_name_the_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.nodes import library

    monkeypatch.setattr(library, "installed", lambda name: f"{name} 4.0")
    out = tysirai.load(_address(_vit(tmp_path / "vit"))).save_pretrained(tmp_path / "out")
    monkeypatch.undo()
    tensors = load_file(out / "model.safetensors")
    tensors["nodes.model.net.other"] = tensors.pop(next(k for k in tensors if "classifier" in k))
    save_file(tensors, str(out / "model.safetensors"))
    import hashlib

    meta = json.loads((out / "tysirai.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256((out / "model.safetensors").read_bytes()).hexdigest()
    meta["files"]["model.safetensors"] = digest
    (out / "tysirai.json").write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(RuntimeError, match=r"saved with transformers 4\.0, and transformers"):
        tysirai.load(_address(out))


def test_the_save_command(hub: FakeHub, tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from tysirai.cli.main import app

    run = ["models", "save", f"lab/Model@{NEW}", str(tmp_path / "out"), "--task", "features"]
    done = CliRunner().invoke(app, [*run, "--full"])
    assert done.exit_code == 0, done.output
    assert "features" in tysirai.load(_address(tmp_path / "out")).document.outputs
    again = CliRunner().invoke(app, run)
    assert again.exit_code != 0 and "not an empty folder" in " ".join(again.output.split())


def test_a_node_that_cannot_hold_its_weights() -> None:
    from tysirai.core.node import Node

    with pytest.raises(ValueError, match="save without full=True"):
        Node().with_weights()
