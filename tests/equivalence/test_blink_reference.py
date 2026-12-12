"""The blink graphs against the models of the reference code (#267), on the CPU in float32:
the same parameter count, and the same logits once the reference weights are copied into the
graph (VideoMAE-Base with random weights, the new layers from seed 0). 16 synthetic clips.

The reference code has no license yet, so it is not in this repository: set
TYSIRAI_BLINK_REFERENCE to the folder of its `blink_model.py`. R3D-18 is left out (the
reference loads its Kinetics weights from the network); its size is checked in the unit tests.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from tysirai.core.model import GraphModel

REFERENCE = os.environ.get("TYSIRAI_BLINK_REFERENCE")
GRAPHS = Path(__file__).parents[2] / "src" / "tysirai" / "packs" / "blink" / "graphs"
pytestmark = pytest.mark.skipif(not REFERENCE, reason="set TYSIRAI_BLINK_REFERENCE")

# graph: (kind, use_tdm, temporal_layers, num_frames)
CASES = {
    "videomae-baseline": ("baseline", False, 0, 16),
    "videomae-mlp": ("blink", False, 0, 16),
    "blinkvideomae-tdm": ("blink", True, 0, 16),
    "blinkvideomae-enc": ("blink", False, 2, 16),
    "blinkvideomae-tdm-enc": ("blink", True, 2, 16),
    "blinkvideomae-tdm-10": ("blink", True, 0, 10),
    "blinkvideomae-tdm-enc-10": ("blink", True, 2, 10),
}


@pytest.fixture(scope="module")
def backbone(tmp_path_factory: pytest.TempPathFactory) -> str:
    from transformers import VideoMAEConfig, VideoMAEModel

    folder = tmp_path_factory.mktemp("videomae-base")
    torch.manual_seed(1)
    VideoMAEModel(VideoMAEConfig()).save_pretrained(folder)  # random weights, the base shape
    return str(folder)


def reference(kind: str, tdm: bool, layers: int, frames: int, folder: str) -> Any:
    assert REFERENCE is not None
    sys.path.insert(0, REFERENCE)
    try:
        from blink_model import build_model
    finally:
        sys.path.remove(REFERENCE)
    torch.manual_seed(0)
    options = {} if kind == "baseline" else {
        "use_tdm": tdm, "temporal_layers": layers, "dropout": 0.3, "num_frames": frames
    }  # fmt: skip
    return build_model(kind, folder, **options).eval()


def copy(graph: GraphModel, model: Any, kind: str) -> None:
    node = graph.executor.node
    if kind == "baseline":
        node("backbone").net.load_state_dict(model.videomae.state_dict())
        node("head").fc_norm.load_state_dict(model.fc_norm.state_dict())
        node("head").classifier.load_state_dict(model.classifier.state_dict())
        return
    node("backbone").net.load_state_dict(model.backbone.state_dict())
    if model.diff_proj is not None:
        node("tdm").diff_proj.load_state_dict(model.diff_proj.state_dict())
    if model.temporal_encoder is not None:
        node("encoder").encoder.load_state_dict(model.temporal_encoder.state_dict())
    node("head").net.load_state_dict(model.classifier.state_dict())


@pytest.mark.parametrize("name", list(CASES))
def test_the_graph_equals_the_reference_model(name: str, backbone: str) -> None:
    kind, tdm, layers, frames = CASES[name]
    model = reference(kind, tdm, layers, frames, backbone)
    graph = GraphModel(str(GRAPHS / f"{name}.json")).eval()
    ours = sum(p.numel() for p in graph.parameters())
    theirs = sum(p.numel() for p in model.parameters())
    print(f"{name}: {ours} parameters, reference {theirs}")
    assert ours == theirs
    copy(graph, model, kind)
    generator = torch.Generator().manual_seed(0)
    clips = torch.randint(0, 256, (16, 13, 3, 32, 32), dtype=torch.uint8, generator=generator)
    with torch.no_grad():
        got = graph(clips=clips)["cls:logits"]
        sampled = graph.executor.node("sample")(video=clips)["video"]
        pixels = graph.executor.node("process")(video=sampled)["pixels"]
        want = model(pixel_values=pixels).logits
    gap = (got - want).abs().max().item()
    print(f"{name}: largest difference of the logits {gap:.2e}")
    assert gap < 1e-5
