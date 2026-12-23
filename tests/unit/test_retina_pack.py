"""The retina pack: the FLAIR and RETFound encoder nodes."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("torchvision")

import tysirai.packs.retina  # noqa: E402,F401  (registers the nodes)
from tysirai.packs.histo.nodes import TimmViT  # noqa: E402
from tysirai.packs.retina.nodes import FLAIRPreprocess, FLAIRVision, RETFound  # noqa: E402

SMALL = {"patch_size": 16, "embed_dim": 32, "depth": 1, "num_heads": 2}
COMMIT, DIGEST = "a" * 40, "b" * 64


def test_flair_preprocess_resizes_the_longer_side_and_pads_with_zeros() -> None:
    images = torch.full((2, 3, 60, 100), 255, dtype=torch.uint8)
    pixels = FLAIRPreprocess(size=50)(images=images)["pixels"]
    assert pixels.shape == (2, 3, 50, 50)
    assert torch.allclose(pixels[:, :, :30], torch.ones(2, 3, 30, 50))  # 60 x 100 to 30 x 50
    assert pixels[:, :, 30:].abs().max() == 0  # padded at the bottom


def test_flair_vision_gives_a_normalized_projection() -> None:
    node = FLAIRVision(dim=8).eval()
    with torch.inference_mode():
        features = node(pixels=torch.rand(2, 3, 64, 64))["features"]
    assert features.shape == (2, 8)
    assert torch.allclose(features.norm(dim=-1), torch.ones(2), atol=1e-5)


def _pinned(monkeypatch: pytest.MonkeyPatch, path: Path) -> list[str]:
    import tysirai.hosts.pinned

    files: list[str] = []

    def fetch(repository: str, revision: str, file: str, sha256: str) -> Path:
        files.append(file)
        return path

    monkeypatch.setattr(tysirai.hosts.pinned, "fetch_hub", fetch)
    return files


def _reference_pos_embed(saved: torch.Tensor, new: int) -> torch.Tensor:
    """`interpolate_pos_embed` of RETFound for one class token."""
    old = int((saved.shape[1] - 1) ** 0.5)
    grid = saved[:, 1:].reshape(-1, old, old, saved.shape[-1]).permute(0, 3, 1, 2)
    grid = torch.nn.functional.interpolate(
        grid, size=(new, new), mode="bicubic", align_corners=False
    )
    return torch.cat([saved[:, :1], grid.permute(0, 2, 3, 1).flatten(1, 2)], dim=1)


def test_retfound_mae_reads_the_checkpoint_as_the_fine_tuning_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # a pretraining checkpoint at 48 pixels (3 x 3 patches), with its MAE decoder, its last norm
    # and its training arguments; the network runs at 32 pixels (2 x 2) with the mean pooling
    pretrain = TimmViT("vit_small_patch16_224", {**SMALL, "img_size": 48}).net.state_dict()
    pretrain["decoder_embed.weight"] = torch.zeros(4, 32)
    pretrain["mask_token"] = torch.zeros(1, 1, 32)
    checkpoint = {"model": pretrain, "args": argparse.Namespace(lr=0.1), "epoch": 3}
    torch.save(checkpoint, tmp_path / "RETFound.pth")
    files = _pinned(monkeypatch, tmp_path / "RETFound.pth")
    args = {**SMALL, "img_size": 32, "global_pool": "avg"}
    node = RETFound(
        "someone/RETFound", COMMIT, "RETFound.pth", DIGEST, "vit_small_patch16_224", "model", args
    ).eval()
    assert files == []  # nothing is fetched before the first batch

    reference = TimmViT("vit_small_patch16_224", args).net.eval()
    expected = {k: v for k, v in pretrain.items() if k in reference.state_dict()}
    expected["pos_embed"] = _reference_pos_embed(pretrain["pos_embed"], 2)
    expected |= {k: v for k, v in reference.state_dict().items() if k.startswith("fc_norm.")}
    reference.load_state_dict(expected, strict=True)
    pixels = torch.rand(2, 3, 32, 32)
    with torch.inference_mode():
        got = node(pixels=pixels)["features"]
        want = reference.fc_norm(reference.forward_features(pixels)[:, 1:].mean(1))
    assert files == ["RETFound.pth"]
    assert torch.allclose(got, want, atol=1e-6)
    assert torch.equal(node.load().fc_norm.weight, torch.ones(32))  # as at fine-tuning start
    assert node.state_dict() == {}  # the weights stay out of the model folder


def test_retfound_dinov2_drops_the_backbone_prefix_and_the_heads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain = TimmViT("vit_small_patch16_224", {**SMALL, "img_size": 32}).eval()
    teacher = {f"backbone.{k}": v for k, v in plain.net.state_dict().items()}
    teacher["dino_head.mlp.0.weight"] = torch.zeros(4, 32)
    torch.save({"teacher": teacher}, tmp_path / "RETFound_dinov2.pth")
    _pinned(monkeypatch, tmp_path / "RETFound_dinov2.pth")
    node = RETFound(
        "someone/RETFound",
        COMMIT,
        "RETFound_dinov2.pth",
        DIGEST,
        "vit_small_patch16_224",
        "teacher",
        {**SMALL, "img_size": 32},
    ).eval()
    pixels = torch.rand(2, 3, 32, 32)
    with torch.inference_mode():
        assert torch.allclose(node(pixels=pixels)["features"], plain(pixels=pixels)["features"])

    del teacher["backbone.blocks.0.attn.qkv.weight"]
    torch.save({"teacher": teacher}, tmp_path / "RETFound_dinov2.pth")
    broken = RETFound(
        "someone/RETFound",
        COMMIT,
        "RETFound_dinov2.pth",
        DIGEST,
        "vit_small_patch16_224",
        "teacher",
        {**SMALL, "img_size": 32},
    )
    with pytest.raises(ValueError, match="qkv"):
        broken.load()


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        ({"file": "model.safetensors"}, "pth"),
        ({"key": "student"}, "key"),
        ({"dtype": "int8"}, "dtype"),
        ({"args": {"checkpoint_path": "w.pth"}}, "checkpoint_path"),
    ],
)
def test_retfound_refuses_bad_arguments(bad: dict[str, object], match: str) -> None:
    kwargs = {
        "model": "someone/RETFound",
        "revision": COMMIT,
        "file": "RETFound.pth",
        "sha256": DIGEST,
        "arch": "vit_small_patch16_224",
        "key": "model",
        **bad,
    }
    with pytest.raises(ValueError, match=match):
        RETFound(**kwargs)  # type: ignore[arg-type]


def test_the_staging_script_writes_valid_graphs() -> None:
    import importlib.util

    from tysirai.core.graph import Graph

    path = Path(__file__).parents[2] / "scripts" / "retina_encoders.py"
    spec = importlib.util.spec_from_file_location("retina_encoders", path)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    for name in script.MODELS:
        Graph.build(script.graph(name))  # raises GraphError on any problem
    images = script.synthetic_images()
    assert images.shape == (8, 3, 256, 320) and images.dtype == torch.uint8
    assert torch.equal(images, script.synthetic_images())  # seeded


def test_upstream_files_run_only_with_the_pinned_bytes(tmp_path: Path, monkeypatch) -> None:
    import hashlib
    import importlib.util

    path = Path(__file__).parents[2] / "scripts" / "retina_encoders.py"
    spec = importlib.util.spec_from_file_location("retina_encoders", path)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    source = b"VALUE = 41 + 1\n"
    (tmp_path / "up").mkdir()
    (tmp_path / "up" / "mod.py").write_bytes(source)
    pin = ("owner/repo", "0" * 40, "mod.py", hashlib.sha256(source).hexdigest())
    monkeypatch.setitem(script.UPSTREAM, "up/mod.py", pin)
    assert script._module(tmp_path, "up/mod.py", "up_mod").VALUE == 42
    (tmp_path / "up" / "mod.py").write_bytes(b"VALUE = 0\n")
    with pytest.raises(SystemExit) as refused:
        script._module(tmp_path, "up/mod.py", "up_mod")
    assert "up/mod.py" in str(refused.value) and str(tmp_path) not in str(refused.value)


def test_the_probe_recipes_parse_and_select_by_the_primary_of_their_protocol() -> None:
    from importlib.resources import files

    from tysirai.train.probe import load_probe_recipe

    folder = files("tysirai.packs.retina") / "recipes"
    protocols = {  # target, classes, select (the primary metric of the protocol)
        "idrid-dr": ("dr_grade", 5, "quadratic_kappa"),
        "idrid-dme": ("dme_grade", 3, "quadratic_kappa"),
        "rfmid-risk": ("disease_risk", 2, "auroc"),
        "rfmid": ("diseases", 28, "auroc_mean"),
    }
    encoders = ("retfound-mae", "retfound-dinov2", "flair", "urfound", "dinov2-vitl", "vitl-in21k")
    for encoder in encoders:
        for protocol, (target, classes, select) in protocols.items():
            recipe = load_probe_recipe(Path(str(folder / f"{encoder}-{protocol}-v1.yaml")))
            assert (recipe.data.target, recipe.classes, recipe.select) == (target, classes, select)
            assert all(s.split == "train" for s in recipe.data.train)  # never fitted on valid
    assert len(list(folder.iterdir())) == len(encoders) * len(protocols)


def test_probe_staging_takes_only_a_fit_of_its_recipe() -> None:
    """`check_fit` (#401): the splits, holdout and classes of the recipe, and the encoder graph."""
    import importlib.util

    path = Path(__file__).parents[2] / "scripts" / "retina_encoders.py"
    spec = importlib.util.spec_from_file_location("retina_encoders", path)
    assert spec is not None and spec.loader is not None
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    def record(val: list[str], holdout: float, classes: int, target: str = "diseases") -> dict:
        data: dict = {"train": [{"dataset": "tysirai/RFMiD-Cls@v1", "split": "train"}]}
        data["val"] = [{"dataset": "tysirai/RFMiD-Cls@v1", "split": s} for s in val]
        data |= {"media": "image", "target": target}
        return {"recipe": {"data": data, "holdout": holdout, "classes": classes}}

    fitted = script.graph("UrFound")
    script.check_fit(record(["valid"], 0.1, 28), fitted, "UrFound", "rfmid")
    wrongs = (
        record([], 0.1, 28),
        record(["valid"], 0.1, 2),
        record(["valid"], 0.1, 28, "disease_risk"),
    )
    for wrong in wrongs:
        with pytest.raises(SystemExit):
            script.check_fit(wrong, fitted, "UrFound", "rfmid")
    with pytest.raises(SystemExit, match="encoder"):  # a fit of another encoder
        script.check_fit(record(["valid"], 0.1, 28), script.graph("FLAIR"), "UrFound", "rfmid")
    # the overlap the boards flag: FLAIR and UrFound name the RFMiD images, RETFound does not
    named = {e: {t["dataset"] for t in script.PRETRAINED_ON.get(e, [])} for e in script.MODELS}
    assert "tysirai/RFMiD-Cls@v1" in named["FLAIR"] & named["UrFound"]
    assert not named["RETFound-MAE-CFP"] and not named["DINOv2-ViT-L"]
