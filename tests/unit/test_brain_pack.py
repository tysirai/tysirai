"""The brain pack: the probe recipes and the staging script (#586)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("timm")

import tysirai.packs.brain
import tysirai.packs.cxr  # noqa: F401  (the CLIP nodes)


def script(name: str = "brain_models") -> ModuleType:
    path = Path(__file__).parents[2] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_probe_recipes_train_on_folds_2_to_5_and_hold_out_patients() -> None:
    from importlib.resources import files

    from tysirai.train.probe import load_probe_recipe

    folder = files("tysirai.packs.brain") / "recipes"
    names = sorted(p.name for p in folder.iterdir())
    assert names == [f"{s}-figshare-v1.yaml" for s in sorted(script().RECIPES.values())]
    for name in names:
        recipe = load_probe_recipe(Path(str(folder / name)))
        assert [s.split for s in recipe.data.train] == ["fold2", "fold3", "fold4", "fold5"]
        assert not recipe.data.val  # fold 1 is the test fold of brain/figshare@v1
        assert recipe.holdout_group == "^([^/]+)/"  # the patient folder of the sample id
        assert (recipe.data.target, recipe.classes, recipe.select) == (
            "tumor", 3, "balanced_accuracy",
        )  # fmt: skip


def test_the_biomedclip_encoder_graph_publishes_tagged_features() -> None:
    from tysirai.core.graph import Graph

    graph = Graph.build(script().encoder_graph())  # raises GraphError on any problem
    assert graph is not None  # an untagged output would have raised


def test_probe_staging_takes_only_a_fit_of_a_brain_recipe() -> None:
    module = script()

    def record(splits: list[str], group: str | None = "^([^/]+)/", classes: int = 3) -> dict:
        data = {
            "train": [{"dataset": module.DATASET, "split": s} for s in splits],
            "val": [],
            "target": "tumor",
        }
        return {"recipe": {"data": data, "holdout_group": group, "classes": classes}}

    train = ["fold2", "fold3", "fold4", "fold5"]
    assert module.check_fit(record(train)) == 1  # the fold it is tested on
    assert module.check_fit(record(["fold1", "fold2", "fold4", "fold5"])) == 3
    for wrong in (
        record(module.SPLITS),  # no fold left to test on
        record(["fold2", "fold3", "fold4"]),
        record(train, group=None),  # holdout by slice, so patients cross it
        record(train, classes=4),
    ):
        with pytest.raises(SystemExit):
            module.check_fit(wrong)


def test_a_staged_probe_holds_the_head_and_not_the_encoder(tmp_path: Path) -> None:
    import torch
    from safetensors.torch import load_file, save_file

    state = {"nodes.enc.net.fc": torch.zeros(2), "nodes.probe.weight": torch.ones(3)}
    save_file(state, tmp_path / "model.safetensors")
    made = script().without_encoder(tmp_path, "RadImageNet-ResNet50")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["head.safetensors", "weight_map.yaml"]
    assert list(load_file(tmp_path / "head.safetensors")) == ["nodes.probe.weight"]
    assert "/resolve/" in made["sources"][0]["url"] and made["sources"][1]["file"]


def test_the_zero_shot_graph_scores_the_three_tumor_types_in_the_order_of_the_protocol() -> None:
    import tysirai.packs.histo  # noqa: F401  (histo.ZeroShot@1)
    from tysirai.core.graph import Graph
    from tysirai.packs.brain import TUMORS

    module = script("brain_biomedclip")
    Graph.build(module.graph())  # raises GraphError on any problem
    assert [c.removesuffix(" tumor") for c in module.CLASSES] == list(TUMORS)


def test_the_medgemma_graph_builds_with_the_protocol_classes() -> None:
    from tysirai.core.graph import Graph
    from tysirai.packs.brain import TUMORS

    module = script("brain_medgemma")
    Graph.build(module.graph())  # raises GraphError on any problem
    assert [c.removesuffix(" tumor") for c in module.CLASSES] == list(TUMORS)
    choices = module.graph(module.CLASSES[::-1])["nodes"]["score"]["args"]["choices"]
    assert choices == ["pituitary tumor", "glioma", "meningioma"]


def test_the_order_check_maps_the_options_back_to_the_classes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import argparse
    import json

    module = script("brain_medgemma")
    probs = {"a": ([0.7, 0.2, 0.1], 0), "b": ([0.1, 0.8, 0.1], 1), "c": ([0.2, 0.5, 0.3], 2)}
    order = [1, 2, 0]  # option A is class 1, B class 2, C class 0
    for name, permuted in (("first", [0, 1, 2]), ("second", order)):
        lines = [
            json.dumps({"sample_id": k, "label": y, "prediction": [p[c] for c in permuted]})
            for k, (p, y) in probs.items()
        ]
        (tmp_path / f"{name}.jsonl").write_text("\n".join(lines), encoding="utf-8")
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    module.cmd_order(argparse.Namespace(first=str(first), second=str(second), order="1,2,0"))
    out = capsys.readouterr().out
    assert "same class for 3 of 3 slices (100.0%)" in out
    assert "A. glioma, B. pituitary tumor, C. meningioma: balanced accuracy 0.6667" in out
    assert "predicted meningioma 1, glioma 2, pituitary tumor 0" in out
    with pytest.raises(SystemExit, match="once"):
        module.permutation("0,0,1")


def test_bdneuro_keeps_the_tumor_images_below_the_no_tumor_maxima() -> None:
    module = script("brain_bdneuro")

    def row(path: str, cls: str, plain: float, inliers: int) -> dict[str, str]:
        other = "0.9" if cls == "no_tumor" else "0.5"  # flip and equalized stay below the null
        return {"path": path, "class": cls, "plain": str(plain), "flip": other,
                "equalized": other, "inliers": str(inliers)}  # fmt: skip

    rows = [
        row("train/no_tumor/a.jpg", "no_tumor", 0.80, 20),
        row("train/no_tumor/b.jpg", "no_tumor", 0.60, 10),
        row("test/glioma/c.jpg", "glioma", 0.70, 5),  # kept: 0.70 <= 0.93 * 0.80
        row("test/glioma/d.jpg", "glioma", 0.75, 5),  # a copy: 0.75 > 0.744
        row("val/pituitary/e.jpg", "pituitary", 0.50, 19),  # a copy: 19 > 18.6
    ]
    kept, top = module.keep(rows)
    assert [r["path"] for r in kept] == ["test/glioma/c.jpg"]
    assert top["plain"] == 0.80 and top["inliers"] == 20
    with pytest.raises(SystemExit, match="no_tumor"):
        module.keep(rows[2:])


def test_the_bdneuro_reader_gives_rgb_images_and_the_class_of_the_folder(tmp_path: Path) -> None:
    from PIL import Image

    from tysirai.packs.brain import read_bdneuro

    for rel, mode in (("test/glioma/a.jpg", "L"), ("val/pituitary/b.jpg", "RGB"),
                      ("train/no_tumor/c.jpg", "L")):  # fmt: skip
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        Image.new(mode, (8, 6)).save(tmp_path / rel)
    rels = ["test/glioma/a.jpg", "val/pituitary/b.jpg", "train/no_tumor/c.jpg"]
    found = read_bdneuro(tmp_path, rels)
    assert sorted(found) == ["test/glioma/a.jpg", "val/pituitary/b.jpg"]
    assert found["test/glioma/a.jpg"]["tumor"] == 1 and found["val/pituitary/b.jpg"]["tumor"] == 2
    assert found["test/glioma/a.jpg"]["image"].mode == "RGB"
    assert found["test/glioma/a.jpg"]["image"].size == (8, 6)


def test_the_resnet_encoder_gives_the_pooled_features_of_torchvision() -> None:
    import torch
    import torchvision

    from tysirai.packs.brain.nodes import ResNetEncoder

    node = ResNetEncoder("resnet18").eval()
    reference = torchvision.models.resnet18(weights=None).eval()
    reference.load_state_dict({**reference.state_dict(), **node.net.state_dict()})
    pixels = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        expected = torch.nn.Sequential(*list(reference.children())[:9])(pixels).flatten(1)
        assert torch.equal(node(pixels=pixels)["features"], expected)
    with pytest.raises(ValueError, match="arch must be one of"):
        ResNetEncoder("vgg16")


def test_the_radimagenet_keys_are_renamed_to_torchvision(tmp_path: Path) -> None:
    import hashlib

    import torch
    import torchvision

    module = script()
    net = torchvision.models.resnet50(weights=None)
    backbone = torch.nn.Sequential(*list(net.children())[:9])
    state = {f"backbone.{k}": v for k, v in backbone.state_dict().items()}
    file = tmp_path / "ResNet50.pt"
    torch.save(state, file)
    module.RADIMAGENET_SHA256 = hashlib.sha256(file.read_bytes()).hexdigest()
    renamed = module.radimagenet_weights(file)
    net.fc = torch.nn.Identity()
    assert net.load_state_dict(renamed, strict=True)  # every key of the network, no other
    torch.save({**state, "fc.weight": torch.zeros(1)}, file)
    module.RADIMAGENET_SHA256 = hashlib.sha256(file.read_bytes()).hexdigest()
    with pytest.raises(SystemExit, match=r"unexpected key fc\.weight"):
        module.radimagenet_weights(file)
    with pytest.raises(SystemExit, match="SHA-256"):
        module.RADIMAGENET_SHA256 = "0" * 64
        module.radimagenet_weights(file)


def test_the_radimagenet_encoder_graph_builds() -> None:
    import tysirai.packs.histo  # noqa: F401  (histo.Preprocess@1)
    from tysirai.core.graph import Graph

    assert Graph.build(script().radimagenet_graph()) is not None


def test_the_siglip_node_reads_the_vision_tower_of_a_whole_siglip_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from safetensors.torch import save_file

    transformers = pytest.importorskip("transformers")
    from tysirai.packs.brain.nodes import HubSigLIPVision

    vision = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
              "num_attention_heads": 2, "image_size": 28, "patch_size": 14}  # fmt: skip
    text = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
            "num_attention_heads": 2, "vocab_size": 50, "max_position_embeddings": 8}  # fmt: skip
    config = transformers.SiglipConfig(text_config=text, vision_config=vision)
    reference = transformers.SiglipModel(config).eval()
    file = tmp_path / "model.safetensors"
    save_file({k: v.contiguous() for k, v in reference.state_dict().items()}, file)
    monkeypatch.setattr("tysirai.hosts.pinned.fetch_hub", lambda *a, **k: file)
    node = HubSigLIPVision("org/siglip", "0" * 40, "model.safetensors", "0" * 64, vision).eval()
    pixels = torch.rand(2, 3, 28, 28)
    with torch.no_grad():
        expected = reference.get_image_features(pixel_values=pixels)
        expected = getattr(expected, "pooler_output", expected)  # newer transformers
        assert torch.allclose(node(pixels=pixels)["features"], expected, atol=1e-6)
        normed = HubSigLIPVision("org/siglip", "0" * 40, "model.safetensors", "0" * 64, vision,
                                 normalize=True)(pixels=pixels)["features"]  # fmt: skip
        assert torch.allclose(normed.norm(dim=-1), torch.ones(2))
    for key in ("other.weight", "logit_scale_old"):
        save_file({key: torch.zeros(1)}, file)
        with pytest.raises(ValueError, match=f"unexpected key {key}"):
            HubSigLIPVision("org/siglip", "0" * 40, "model.safetensors", "0" * 64, vision).weights()
