"""PBBN: the 2D Pyramid Bottleneck Block Network, as a feature extractor of text crops.

Source: S. E. Bekhouche, I. Kajo, Y. Ruichek, F. Dornaika, "Spatiotemporal CNN with Pyramid
Bottleneck Blocks: Application to eye blinking detection", Neural Networks 152 (2022)
150-159, doi:10.1016/j.neunet.2022.04.010. Written from the paper (Section 3.3, Fig. 4); no
code was released.

Built on: torch.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import torch
from torch import nn

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor


def _conv(c_in: int, c_out: int, k: int, stride: Sequence[int] = (1, 1)) -> list[nn.Module]:
    return [
        nn.Conv2d(c_in, c_out, k, (stride[0], stride[1]), k // 2, bias=False),
        nn.BatchNorm2d(c_out),
    ]


class PyramidBottleneck(nn.Module):
    """One PB block: branch b (1 to `branches`) has convolutions of size 2b-1, 2b-3, ..., 3
    (each followed by batch norm and ReLU), then a 1x1 convolution with `stride` and batch
    norm. The branch outputs are added, then ReLU."""

    def __init__(self, c_in: int, c_out: int, branches: int, stride: Sequence[int]) -> None:
        super().__init__()
        paths = []
        for b in range(1, branches + 1):
            layers: list[nn.Module] = []
            c = c_in
            for k in range(2 * b - 1, 1, -2):
                layers += [*_conv(c, c_out, k), nn.ReLU(inplace=True)]
                c = c_out
            layers += _conv(c, c_out, 1, stride)
            paths.append(nn.Sequential(*layers))
        self.branches = nn.ModuleList(paths)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.branches[0](x)
        for branch in self.branches[1:]:
            out = out + branch(x)
        return self.relu(out)


@register_node("str.PBBN@1", roles={"backbone": "pbbn"})
class PBBN(Node):
    """The 2D PBBN without its classification head: a starting block (3x3 convolution with
    `channels` kernels, batch norm, ReLU, 3x3 max pooling with stride 1), then `pyramids` PB
    blocks of `branches` branches; block i has `channels * 2**i` kernels.

    `strides` gives the stride (height, width) of the last convolution of each block. The
    paper halves both sides in every block (`[2, 2]`); for text, the later blocks halve the
    height only, so that the width keeps one frame per position for CTC. `pool_stride` is the
    stride of the max pooling of the starting block: 1 in the paper; 2 halves both sides
    before the first block, whose large kernels otherwise run at the input size.

    Not in the paper: the convolutions have no bias, since batch norm follows each of them.
    """

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {
        "features": Tensor("B", "D", "h", "w", semantic="features")
    }
    sizes: ClassVar[dict[str, str]] = {"C": "input_channel"}

    def __init__(
        self,
        input_channel: int = 1,
        channels: int = 64,
        pyramids: int = 3,
        branches: int = 3,
        strides: Sequence[Sequence[int]] | None = None,
        pool_stride: int = 1,
    ) -> None:
        super().__init__()
        strides = [[2, 2]] * pyramids if strides is None else [list(s) for s in strides]
        if len(strides) != pyramids:
            raise ValueError(f"PBBN: {pyramids} pyramids need {pyramids} strides, not {strides}")
        self.start = nn.Sequential(
            *_conv(input_channel, channels, 3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, pool_stride, 1),
        )
        blocks = []
        c = channels
        for i, stride in enumerate(strides):
            blocks.append(PyramidBottleneck(c, channels * 2**i, branches, stride))
            c = channels * 2**i
        self.blocks = nn.Sequential(*blocks)
        self.output_channel = c

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"features": self.blocks(self.start(inputs["images"]))}
