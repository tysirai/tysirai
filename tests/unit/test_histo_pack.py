"""The histopathology pack: the NCT-CRC-HE label reader and the encoder nodes."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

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
    encoders = ("midnight", "hoptimus0", "virchow", "gigapath", "hibou-b", "hibou-l")
    for encoder in encoders:
        for data, classes in (("crc", 9), ("pcam", 2)):
            recipe = load_probe_recipe(Path(str(folder / f"{encoder}-{data}-v1.yaml")))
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


def _pinned_file(monkeypatch: pytest.MonkeyPatch, path: Path) -> list[tuple[str, ...]]:
    """`fetch_hub` returns `path`; the calls are recorded."""
    import tysirai.hosts.pinned

    calls: list[tuple[str, ...]] = []

    def fetch(repository: str, revision: str, file: str, sha256: str) -> Path:
        calls.append((repository, revision, file, sha256))
        return path

    monkeypatch.setattr(tysirai.hosts.pinned, "fetch_hub", fetch)
    return calls


def test_the_hub_timm_encoder_loads_pinned_weights_and_saves_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from safetensors.torch import save_file

    from tysirai.packs.histo.nodes import HubTimmViT, TimmViT

    small = {"img_size": 32, "patch_size": 16, "embed_dim": 32, "depth": 1, "num_heads": 2}
    plain = TimmViT("vit_small_patch16_224", small, pool="token+mean").eval()
    save_file(plain.net.state_dict(), str(tmp_path / "model.safetensors"))
    calls = _pinned_file(monkeypatch, tmp_path / "model.safetensors")
    commit, digest = "a" * 40, "b" * 64
    node = HubTimmViT(
        "someone/encoder",
        commit,
        "model.safetensors",
        digest,
        "vit_small_patch16_224",
        small,
        pool="token+mean",
    ).eval()
    assert calls == []  # nothing is fetched or built before the first batch
    pixels = torch.rand(2, 3, 32, 32)
    with torch.inference_mode():
        want = plain(pixels=pixels)["features"]
        got = node(pixels=pixels)["features"]
        node(pixels=pixels)
    assert torch.allclose(got, want)
    assert calls == [("someone/encoder", commit, "model.safetensors", digest)]  # built once
    assert node.state_dict() == {}  # the weights stay out of the model folder
    assert HubTimmViT.kind == "external" and HubTimmViT.fetches
    # a classifier file: its head is refused, unless drop_head leaves it out
    classifier = {**plain.net.state_dict(), "head.weight": torch.zeros(10, 32)}
    save_file({**classifier, "head.bias": torch.zeros(10)}, str(tmp_path / "model.safetensors"))
    args = ("someone/encoder", commit, "model.safetensors", digest, "vit_small_patch16_224", small)
    with pytest.raises(RuntimeError, match="head"), torch.inference_mode():
        HubTimmViT(*args, pool="token+mean").eval()(pixels=pixels)
    headless = HubTimmViT(*args, pool="token+mean", drop_head=True).eval()
    with torch.inference_mode():
        assert torch.allclose(headless(pixels=pixels)["features"], want)
    for bad, match in (
        ({"dtype": "int8"}, "dtype"),
        ({"file": "sub/model.bin"}, "file"),
        ({"file": "model.pt"}, "file"),
        ({"pool": "mean"}, "pool"),
        ({"args": {**small, "checkpoint_path": "w.pth"}}, "checkpoint_path"),
    ):
        kwargs = {
            "model": "someone/encoder",
            "revision": commit,
            "file": "model.safetensors",
            "sha256": digest,
            "arch": "vit_small_patch16_224",
            "args": small,
            **bad,
        }
        with pytest.raises(ValueError, match=match):
            HubTimmViT(**kwargs)


# shortcut: the CPU bfloat16 kernels of torch crash some Windows runners of CI with an illegal
# instruction (0xc000001d), depending on the CPU; checked on Linux, rerun on Windows when fixed
@pytest.mark.skipif(sys.platform == "win32", reason="CPU bfloat16 crashes some Windows runners")
def test_the_hub_timm_encoder_runs_under_autocast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    from safetensors.torch import save_file

    from tysirai.packs.histo.nodes import HubTimmViT, TimmViT

    small = {"img_size": 32, "patch_size": 16, "embed_dim": 32, "depth": 1, "num_heads": 2}
    plain = TimmViT("vit_small_patch16_224", small, pool="token+mean").eval()
    save_file(plain.net.state_dict(), str(tmp_path / "model.safetensors"))
    _pinned_file(monkeypatch, tmp_path / "model.safetensors")
    commit, digest = "a" * 40, "b" * 64
    pixels = torch.rand(2, 3, 32, 32)
    half = HubTimmViT(
        "someone/encoder",
        commit,
        "model.safetensors",
        digest,
        "vit_small_patch16_224",
        small,
        dtype="bfloat16",
    ).eval()
    with torch.inference_mode():
        autocast = half(pixels=pixels)["features"]
    assert autocast.dtype == torch.float32  # the features; the products ran in bfloat16
    assert all(p.dtype == torch.float32 for p in half.load().parameters())
    assert torch.allclose(autocast, plain(pixels=pixels)["features"][:, :32], atol=0.1)


def test_the_hub_dinov2_encoder_gives_the_pooled_class_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tysirai.packs.histo.nodes import HubDINOv2

    config = {
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": 64,
        "image_size": 28,
        "patch_size": 14,
        "num_register_tokens": 4,
        "use_swiglu_ffn": True,
    }
    torch.manual_seed(0)
    reference = transformers.Dinov2WithRegistersModel(
        transformers.Dinov2WithRegistersConfig(**config)
    ).eval()
    reference.save_pretrained(tmp_path / "snapshot")
    _pinned_file(monkeypatch, tmp_path / "snapshot" / "model.safetensors")
    node = HubDINOv2("someone/hibou", "a" * 40, "model.safetensors", "b" * 64, config).eval()
    pixels = torch.rand(2, 3, 28, 28)
    with torch.inference_mode():
        got = node(pixels=pixels)["features"]
        want = reference(pixel_values=pixels).pooler_output
    assert got.shape == (2, 32) and torch.allclose(got, want, atol=1e-6)
    assert node.state_dict() == {}
    assert sorted(p.name for p in (tmp_path / "snapshot").iterdir()) == [
        "config.json",
        "model.safetensors",
    ]  # the temporary folder next to the file is gone
    with pytest.raises(ValueError, match="safetensors"):
        HubDINOv2("someone/hibou", "a" * 40, "pytorch_model.bin", "b" * 64, config)
    wrong = {**config, "hidden_size": 64}
    with pytest.raises((ValueError, RuntimeError)):
        HubDINOv2("someone/hibou", "a" * 40, "model.safetensors", "b" * 64, wrong)(pixels=pixels)


def test_preprocess_2_resizes_and_crops_to_two_sizes() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from torchvision import transforms
    from torchvision.transforms.functional import to_pil_image

    from tysirai.packs.histo.nodes import Preprocess, PreprocessCrop

    images = torch.randint(0, 256, (2, 3, 48, 64), dtype=torch.uint8)
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    node = PreprocessCrop(40, 32, mean, std, interpolation="bicubic")
    got = node(images=images)["pixels"]
    mode = transforms.InterpolationMode.BICUBIC
    card = transforms.Compose(
        [
            transforms.Resize(40, interpolation=mode),
            transforms.CenterCrop(32),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    want = torch.stack([card(to_pil_image(image)) for image in images])
    assert got.shape == (2, 3, 32, 32) and torch.allclose(got, want, atol=1e-6)
    same = PreprocessCrop(32, 32)(images=images)["pixels"]
    assert torch.equal(same, Preprocess(32)(images=images)["pixels"])
    with pytest.raises(ValueError, match="resize"):
        PreprocessCrop(24, 32)


def test_the_hibou_reference_matches_transformers() -> None:
    """The reference of the staging script, on a small random network: transformers with the
    keys renamed to those of the Hibou checkpoints."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    spec = importlib.util.spec_from_file_location(
        "histo_gated", Path(__file__).parents[2] / "scripts" / "histo_gated.py"
    )
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    config = {
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "mlp_ratio": 4,
        "image_size": 28,
        "patch_size": 14,
        "num_register_tokens": 4,
        "use_swiglu_ffn": True,
        "layerscale_value": 0.5,
    }
    torch.manual_seed(0)
    model = transformers.Dinov2WithRegistersModel(
        transformers.Dinov2WithRegistersConfig(**config)
    ).eval()
    old: dict[str, torch.Tensor] = {}
    for key, value in model.state_dict().items():
        for new, was in (
            (".attention.q_proj.", ".attention.attention.query."),
            (".attention.k_proj.", ".attention.attention.key."),
            (".attention.v_proj.", ".attention.attention.value."),
            (".attention.o_proj.", ".attention.output.dense."),
            (".mlp.down_proj.", ".mlp.weights_out."),
        ):
            key = key.replace(new, was)
        old[key] = value
    for i in range(config["num_hidden_layers"]):  # weights_in is [gate; up]
        p = f"encoder.layer.{i}.mlp."
        for part in ("weight", "bias"):
            gate, up = old.pop(f"{p}gate_proj.{part}"), old.pop(f"{p}up_proj.{part}")
            old[f"{p}weights_in.{part}"] = torch.cat([gate, up])
    pixels = torch.rand(2, 3, 28, 28)
    with torch.inference_mode():
        want = model(pixel_values=pixels).pooler_output
        got = script.hibou_reference(old, pixels, heads=2)
    assert torch.allclose(got, want, atol=1e-5)


def test_the_probe_card_note_gives_the_primary_metric_and_its_interval() -> None:
    spec = importlib.util.spec_from_file_location(
        "histo_gated", Path(__file__).parents[2] / "scripts" / "histo_gated.py"
    )
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    row = {"accuracy": 0.9, "accuracy_interval": [0.88, 0.92], "auroc": 0.95}
    note = script.scores_note("pcam", {"datasets": {"PCam": row}})
    assert note == (
        "PCam (protocol histo/pcam@v1): accuracy 0.900 (95% interval 0.880 to 0.920), AUROC 0.950."
    )


def test_a_probe_is_staged_only_with_the_fit_of_its_recipe() -> None:
    spec = importlib.util.spec_from_file_location(
        "histo_gated", Path(__file__).parents[2] / "scripts" / "histo_gated.py"
    )
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    pcam, crc = "tysirai/PatchCamelyon-Cls@v1", "tysirai/NCT-CRC-HE-Cls@v1"

    def fit(dataset: str = pcam, classes: int = 2, train: str = "train", **recipe: Any) -> dict:
        val = [{"dataset": pcam, "split": "valid"}] if dataset == pcam else []
        data = {"train": [{"dataset": dataset, "split": train}], "val": val}
        data.update(recipe.pop("data", {}))
        return {"recipe": {"classes": classes, "data": data, **recipe}}

    def graph(repository: str = "histai/hibou-b") -> dict:
        return {"nodes": {"enc": {"args": {"model": repository}}}}

    script.check_fit(fit(), graph(), "Hibou-B", "pcam")
    script.check_fit(fit(holdout=0.1), graph(), "Hibou-B", "pcam")  # unused with val splits
    script.check_fit(fit(crc, 9, holdout=0.1), graph(), "Hibou-B", "crc")
    for record, repository, data in (
        (fit(), "histai/hibou-b", "crc"),  # another dataset
        (fit(crc, 2, holdout=0.1), "histai/hibou-b", "crc"),  # another class count
        (fit(crc, 9), "histai/hibou-b", "crc"),  # no holdout, unlike the note
        (fit(train="valid"), "histai/hibou-b", "pcam"),  # trained on the valid split
        (fit(data={"val": []}), "histai/hibou-b", "pcam"),  # C not chosen on valid
        (fit(), "histai/hibou-L", "pcam"),  # another encoder
    ):
        with pytest.raises(SystemExit):
            script.check_fit(record, graph(repository), "Hibou-B", data)
