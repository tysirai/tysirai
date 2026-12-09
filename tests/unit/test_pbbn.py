"""str.PBBN@1: the block structure of the paper and the output shape for text crops."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from torch import nn

from tysirai.packs.str.nodes.pbbn import PBBN, PyramidBottleneck


def _kernels(branch: nn.Sequential) -> list[tuple[int, int, tuple[int, int]]]:
    return [
        (m.kernel_size[0], m.out_channels, m.stride) for m in branch if isinstance(m, nn.Conv2d)
    ]


def test_branches_follow_fig_4_of_the_paper() -> None:
    block = PyramidBottleneck(8, 16, branches=4, stride=(2, 2))
    assert [_kernels(b) for b in block.branches] == [
        [(1, 16, (2, 2))],
        [(3, 16, (1, 1)), (1, 16, (2, 2))],
        [(5, 16, (1, 1)), (3, 16, (1, 1)), (1, 16, (2, 2))],
        [(7, 16, (1, 1)), (5, 16, (1, 1)), (3, 16, (1, 1)), (1, 16, (2, 2))],
    ]
    # the last convolution of a branch has batch norm and no ReLU
    assert all(isinstance(b[-1], nn.BatchNorm2d) for b in block.branches)


def test_text_strides_keep_the_width() -> None:
    net = PBBN(input_channel=1, pyramids=3, branches=2, strides=[[2, 2], [2, 1], [2, 1]]).eval()
    with torch.no_grad():
        features = net(images=torch.rand(2, 1, 32, 100))["features"]
    assert features.shape == (2, 256, 4, 50)


def test_pool_stride_halves_before_the_first_block() -> None:
    net = PBBN(pyramids=2, branches=2, strides=[[2, 1], [2, 1]], pool_stride=2).eval()
    with torch.no_grad():
        features = net(images=torch.rand(1, 1, 32, 100))["features"]
    assert features.shape == (1, 128, 4, 50)


def test_default_strides_halve_both_sides() -> None:
    net = PBBN(input_channel=3, pyramids=2, branches=2).eval()
    with torch.no_grad():
        features = net(images=torch.rand(1, 3, 96, 96))["features"]
    assert features.shape == (1, 128, 24, 24)


def test_one_stride_per_pyramid() -> None:
    with pytest.raises(ValueError, match="3 pyramids need 3 strides"):
        PBBN(pyramids=3, strides=[[2, 2]])


ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("head", ["ctc", "bilstm"])
def test_recipes_build_their_graph(head: str) -> None:
    pytest.importorskip("PIL.Image")
    from tysirai.core.model import GraphModel
    from tysirai.core.taxonomy import taxonomy_record
    from tysirai.train.recipe import Recipe

    recipe = Recipe.load(ROOT / f"src/tysirai/packs/str/recipes/pbbn-{head}-mjst-v1.yaml")
    model = GraphModel(ROOT / recipe.model).eval()
    node, _, port = recipe.loss.logits.partition(":")
    assert port in model.graph.nodes[node].cls.outputs
    with torch.no_grad():
        labels = model(images=torch.rand(2, 3, 32, 100))["text:labels"]
    assert len(labels) == 2
    record = taxonomy_record(model.graph)
    assert record.misfit == [] and record.blueprint == "text/str@1"
