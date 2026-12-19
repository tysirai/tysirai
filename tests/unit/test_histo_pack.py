"""The histopathology pack: the NCT-CRC-HE label reader and the encoder nodes."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from tysirai.data.loaders import _labels
from tysirai.packs.histo import NCT_CRC_CLASSES, read_nct_crc


def test_the_class_is_the_folder_of_the_image(tmp_path: Path) -> None:
    rels = [
        "NCT-CRC-HE-100K/ADI/ADI-AAAFLCLY.tif",
        "CRC-VAL-HE-7K/TUM/TUM-TCGA-AAAA.tif",
        "CRC-VAL-HE-7K/NORM/NORM-TCGA-BBBB.tif",
        "README.txt",
        "other/x.tif",
    ]
    found = read_nct_crc(tmp_path, rels)
    assert found == {
        rels[0]: {"tissue": 0},
        rels[1]: {"tissue": 8},
        rels[2]: {"tissue": NCT_CRC_CLASSES.index("NORM")},
    }
    assert len(NCT_CRC_CLASSES) == 9
    assert _labels("histo.nct_crc") is read_nct_crc


def test_the_dinov2_encoder_gives_class_and_mean_tokens() -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tysirai.core.model import GraphModel

    config = {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
              "patch_size": 14, "image_size": 28, "use_swiglu_ffn": True}  # fmt: skip
    graph = {
        "schema": "graph/1",
        "task": "medical/histopathology/embedding",
        "inputs": {"images": "image"},
        "nodes": {
            "pre": {"type": "histo.Preprocess@1", "args": {"size": 28},
                    "inputs": {"images": "images"}},
            "enc": {"type": "histo.DINOv2@1", "args": {"config": config},
                    "inputs": {"pixels": "pre:pixels"}},
        },
        "outputs": {"features": "enc:features"},
    }  # fmt: skip
    model = GraphModel(graph).eval()
    images = torch.randint(0, 256, (2, 3, 40, 32), dtype=torch.uint8)  # resized, then cropped
    with torch.inference_mode():
        features = model(images=images)["features"]
        net = model.executor.node("enc").net
        pixels = model.executor.node("pre")(images=images)["pixels"]
        tokens = net(pixel_values=pixels).last_hidden_state
    assert isinstance(net, transformers.Dinov2Model) and tuple(pixels.shape) == (2, 3, 28, 28)
    assert torch.allclose(features, torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], -1))
    assert tuple(features.shape) == (2, 64)


def test_the_probe_recipes_parse() -> None:
    from importlib.resources import files

    from tysirai.train.probe import load_probe_recipe

    folder = files("tysirai.packs.histo") / "recipes"
    for name, classes in (("midnight-crc-v1.yaml", 9), ("midnight-pcam-v1.yaml", 2)):
        recipe = load_probe_recipe(Path(str(folder / name)))
        assert recipe.classes == classes and recipe.features == "enc:features"


def test_staging_refuses_features_that_differ_or_are_not_finite() -> None:
    torch = pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location(
        "histo_midnight", Path(__file__).parents[2] / "scripts" / "histo_midnight.py"
    )
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    want = torch.zeros(2, 4)
    assert script.check_features(want + 1e-4, want) == pytest.approx(1e-4)
    for bad in (float("nan"), float("inf"), 1.0):
        ours = want.clone()
        ours[0, 0] = bad
        for pair in ((ours, want), (want, ours)):
            with pytest.raises(SystemExit):
                script.check_features(*pair)


def test_the_timm_encoder_pools_tokens_and_takes_only_listed_layers() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from tysirai.packs.histo.nodes import TimmViT

    small = {"img_size": 32, "patch_size": 16, "embed_dim": 32, "depth": 1, "num_heads": 2}
    virchow_like = {**small, "mlp_layer": "SwiGLUPacked", "act_layer": "SiLU", "reg_tokens": 2}
    pixels = torch.rand(2, 3, 32, 32)
    with torch.inference_mode():
        token = TimmViT("vit_small_patch16_224", small).eval()(pixels=pixels)["features"]
        both = TimmViT("vit_small_patch16_224", virchow_like, pool="token+mean").eval()
        tokens = both.net.forward_features(pixels)
        features = both(pixels=pixels)["features"]
    assert token.shape == (2, 32)
    assert features.shape == (2, 64)
    assert torch.allclose(features[:, 32:], tokens[:, 3:].mean(1))  # class + 2 registers skipped
    with pytest.raises(ValueError, match="mlp_layer"):
        TimmViT("vit_small_patch16_224", {**small, "mlp_layer": "os.system"})
    with pytest.raises(ValueError, match="pool"):
        TimmViT("vit_small_patch16_224", small, pool="mean")
    with pytest.raises(ValueError, match="checkpoint_path"):
        TimmViT("vit_small_patch16_224", {**small, "checkpoint_path": "weights.pth"})
    with pytest.raises(ValueError, match="architecture name"):
        TimmViT("hf-hub:someone/model", small)


def test_the_resnet_classifier_reorders_its_outputs() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from tysirai.packs.histo.nodes import ResNetClassifier

    torch.manual_seed(0)
    plain = ResNetClassifier("resnet18", 3).eval()
    moved = ResNetClassifier("resnet18", 3, order=[2, 0, 1]).eval()
    moved.load_state_dict(plain.state_dict())
    pixels = torch.rand(2, 3, 32, 32)
    with torch.inference_mode():
        a, b = plain(pixels=pixels), moved(pixels=pixels)
    assert torch.equal(b["logits"], a["logits"][:, [2, 0, 1]])
    assert torch.allclose(b["probs"].sum(-1), torch.ones(2))
    assert torch.equal(b["label"], b["logits"].argmax(-1))
    with pytest.raises(ValueError, match="arch"):
        ResNetClassifier("vgg16", 3)
    with pytest.raises(ValueError, match="order"):
        ResNetClassifier("resnet18", 3, order=[0, 0, 1])


def test_the_tiatoolbox_kather_order_maps_every_crc_class() -> None:
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location(
        "histo_tiatoolbox", Path(__file__).parents[2] / "scripts" / "histo_tiatoolbox.py"
    )
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert [script.TIA_KATHER[i] for i in script.order()] == list(NCT_CRC_CLASSES)


def test_the_zero_shot_head_scores_against_the_class_embeddings() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from tysirai.packs.histo.nodes import CLIPVision, Preprocess, ZeroShot

    head = ZeroShot(["a", "b", "c"], ["image of {c}"], embed_dim=4)
    head.text.copy_(torch.eye(3, 4))
    head.logit_scale.fill_(10.0)
    embeddings = torch.tensor([[0.0, 1.0, 0.0, 0.0]])
    out = head(embeddings=embeddings)
    assert torch.equal(out["logits"], torch.tensor([[0.0, 10.0, 0.0]]))
    assert out["label"].tolist() == [1] and torch.allclose(out["probs"].sum(-1), torch.ones(1))
    with pytest.raises(ValueError, match="template"):
        ZeroShot(["a"], ["no placeholder"])
    config = {"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1,
              "num_attention_heads": 2, "image_size": 32, "patch_size": 16}  # fmt: skip
    pixels = Preprocess(32, interpolation="bicubic")(
        images=torch.randint(0, 256, (2, 3, 40, 48), dtype=torch.uint8)
    )["pixels"]
    with torch.inference_mode():
        found = CLIPVision(config, projection_dim=8).eval()(pixels=pixels)["embeddings"]
    assert found.shape == (2, 8) and torch.allclose(found.norm(dim=-1), torch.ones(2))
    with pytest.raises(ValueError, match="interpolation"):
        Preprocess(32, interpolation="nearest")


def test_the_quiltnet_snapshot_must_hold_only_the_scanned_checkpoint(tmp_path):
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location(
        "histo_quiltnet", Path(__file__).parents[2] / "scripts" / "histo_quiltnet.py"
    )
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    scanned = []
    (tmp_path / "pytorch_model.bin").write_bytes(b"")
    script.checked(tmp_path, scanned.append)
    assert scanned == [tmp_path / "pytorch_model.bin"]
    (tmp_path / "pytorch_model.bin.index.json").write_text("{}")
    with pytest.raises(SystemExit, match="index"):
        script.checked(tmp_path, scanned.append)
    assert len(scanned) == 1
