"""Blink pack (#267): the math of the temporal nodes, the shapes of the video models on small
configurations, the baseline head against `VideoMAEForVideoClassification`, and the graphs of
the pack against its blueprint. No clip is used: the inputs are random tensors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from tysirai.core.graph import Graph, register_input_type, validate
from tysirai.core.taxonomy import taxonomy_record
from tysirai.core.types import Tensor
from tysirai.nodes.glue import Mean
from tysirai.nodes.heads import MLPHead
from tysirai.nodes.video import R3D18, TemporalTokens, VideoMAE, VideoMAEClassifierHead
from tysirai.packs.blink.nodes import TDM, TDMNonlinear, TemporalEncoder

transformers = pytest.importorskip("transformers")
GRAPHS = Path(__file__).parents[2] / "src" / "tysirai" / "packs" / "blink" / "graphs"
TINY = {"hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
        "intermediate_size": 64, "image_size": 32}  # fmt: skip


def test_tdm_adds_the_projected_differences_and_repeats_the_last() -> None:
    node = TDM(dim=2)
    with torch.no_grad():
        node.diff_proj.weight.copy_(torch.eye(2))
        node.diff_proj.bias.zero_()
    h = torch.tensor([[[0.0, 1.0], [1.0, 3.0], [4.0, 4.0]]])
    d = torch.tensor([[[1.0, 2.0], [3.0, 1.0], [3.0, 1.0]]])
    assert torch.equal(node(tokens=h)["tokens"], h + d)
    one = torch.ones(2, 1, 2)
    assert torch.equal(node(tokens=one)["tokens"], one)  # no difference with one step


def test_tdm2_adds_gelu_of_the_differences_through_two_layers() -> None:
    node = TDMNonlinear(dim=2)
    first, _, second = node.diff_mlp
    with torch.no_grad():
        for layer in (first, second):
            layer.weight.copy_(torch.eye(2))
            layer.bias.zero_()
        second.bias.fill_(0.5)
    h = torch.tensor([[[0.0, 1.0], [1.0, -1.0], [4.0, 4.0]]])
    d = torch.tensor([[[1.0, -2.0], [3.0, 5.0], [3.0, 5.0]]])
    out = node(tokens=h)["tokens"]
    assert torch.allclose(out, h + torch.nn.functional.gelu(d) + 0.5)
    assert out[0, 0, 1] != h[0, 0, 1] - 2.0 + 0.5  # not linear: GELU(-2) is not -2
    one = torch.ones(2, 1, 2)
    assert torch.equal(node(tokens=one)["tokens"], one)


def test_temporal_tokens_average_the_patches_of_each_step() -> None:
    tokens = torch.arange(2 * 8 * 3, dtype=torch.float32).view(2, 8, 3)  # 4 steps of 2 patches
    out = TemporalTokens(num_frames=8, tubelet_size=2)(tokens=tokens)["tokens"]
    assert out.shape == (2, 4, 3) and torch.equal(out[:, 1], tokens[:, 2:4].mean(dim=1))
    with pytest.raises(ValueError, match="not 4 steps"):
        TemporalTokens(num_frames=8, tubelet_size=2)(tokens=torch.zeros(1, 6, 3))
    with pytest.raises(ValueError, match="not a multiple"):
        TemporalTokens(num_frames=9, tubelet_size=2)


@pytest.mark.parametrize("frames", [16, 10])
def test_videomae_tokens_follow_the_clip_length(frames: int) -> None:
    node = VideoMAE(num_frames=frames, config=TINY).eval()
    assert node.net.layernorm is None  # mean pooling: the tokens are not normalized
    tokens = node(pixels=torch.randn(2, frames, 3, 32, 32))["tokens"]
    assert tokens.shape == (2, frames // 2 * 4, 32)  # 4 patches of 16 x 16 per tubelet
    steps = TemporalTokens(num_frames=frames)(tokens=tokens)["tokens"]
    assert steps.shape == (2, frames // 2, 32)
    for patch in (16, [16, 16]):  # transformers takes an int or a pair
        empty = VideoMAE(num_frames=frames, config={**TINY, "patch_size": patch})
        tokens = empty(pixels=torch.randn(0, frames, 3, 32, 32))["tokens"]  # no clip: no row
        assert tokens.shape == (0, frames // 2 * 4, 32)


def test_the_baseline_head_equals_videomae_for_video_classification() -> None:
    torch.manual_seed(0)
    config = transformers.VideoMAEConfig(**TINY, num_labels=2)
    reference = transformers.VideoMAEForVideoClassification(config).eval()
    backbone, head = VideoMAE(config=TINY).eval(), VideoMAEClassifierHead(dim=32).eval()
    backbone.net.load_state_dict(reference.videomae.state_dict())
    head.fc_norm.load_state_dict(reference.fc_norm.state_dict())
    head.classifier.load_state_dict(reference.classifier.state_dict())
    pixels = torch.randn(3, 16, 3, 32, 32)
    with torch.no_grad():
        want = reference(pixel_values=pixels).logits
        got = head(tokens=backbone(pixels=pixels)["tokens"])["logits"]
    assert (got - want).abs().max().item() < 1e-6


def test_heads_encoder_and_r3d18_shapes_and_sizes() -> None:
    mlp = MLPHead(in_features=768, hidden=384, num_classes=2, dropout=0.3)
    assert sum(p.numel() for p in mlp.parameters()) == 2 * 768 + 768 * 384 + 384 + 384 * 2 + 2
    assert mlp(features=torch.randn(4, 768))["logits"].shape == (4, 2)
    assert Mean()(values=torch.ones(2, 5, 3))["values"].shape == (2, 3)
    encoder = TemporalEncoder(dim=32, layers=2, heads=8, ffn=64).eval()
    assert encoder(tokens=torch.randn(2, 8, 32))["tokens"].shape == (2, 8, 32)
    pytest.importorskip("torchvision")
    from torchvision.models.video import r3d_18

    r3d = R3D18(num_classes=2).eval()
    base = sum(p.numel() for p in r3d_18(weights=None).parameters())
    assert sum(p.numel() for p in r3d.parameters()) == base - 512 * 400 - 400 + 512 * 2 + 2
    with torch.no_grad():
        out = r3d(pixels=torch.randn(1, 8, 3, 32, 32))
    assert out["logits"].shape == (1, 2)


@pytest.mark.parametrize("path", sorted(GRAPHS.glob("*.json")), ids=lambda p: p.stem)
def test_every_graph_is_valid_and_fits_the_blueprint(path: Path) -> None:
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert validate(doc) == []
    head = doc["outputs"]["cls:logits"].split(":")[0]
    assert doc["outputs"]["cls:probs"] == f"{head}:probs"  # the AUC protocols read probabilities
    record = taxonomy_record(Graph.build(doc))
    assert record.blueprint == "video/blink/classification@1" and not record.misfit


def test_r3d18_takes_three_channels_and_gives_its_classes() -> None:
    register_input_type("blinktest.rgb", Tensor("B", "T", 3, "H", "W", semantic="video"))
    doc = {
        "schema": "graph/1",
        "inputs": {"pixels": "blinktest.rgb"},
        "nodes": {"m": {"type": "video.R3D18@1", "args": {"num_classes": 2},
                        "inputs": {"pixels": "pixels"}}},
        "outputs": {"cls:logits": "m:logits"},
    }  # fmt: skip
    assert validate(doc) == []
