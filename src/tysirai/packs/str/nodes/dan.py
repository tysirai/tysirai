"""DAN (decoupled attention network): the ResNet-45 backbone, the convolutional alignment
module (CAM) and the decoupled text decoder (DTD).

Source: DTR `models/resnet/resnet45.py` and `models/attention/` (Apache-2.0), from
Wang-Tianwei/Decoupled-attention-network (MIT, Copyright (c) 2019 wangtianwei).

Built on: torch (`nn.LSTM`, `nn.GRUCell`).
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any, ClassVar

import torch
from torch import nn

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import ELLIPSIS, Port, Tensor

Stride = int | Sequence[int]


def _stride(stride: Stride) -> int | tuple[int, int]:
    return stride if isinstance(stride, int) else (int(stride[0]), int(stride[1]))


def _pair(values: Sequence[int]) -> tuple[int, int]:
    return int(values[0]), int(values[1])


class BasicBlock(nn.Module):
    """Residual block of DAN: 1x1 convolution, then 3x3 with the stride."""

    def __init__(
        self, inplanes: int, planes: int, stride: Stride = 1, downsample: nn.Module | None = None
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, _stride(stride), 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        residual = x if self.downsample is None else self.downsample(x)
        return self.relu(out + residual)


@register_node("str.ResNet45Model@1", roles={"backbone": "resnet"}, method="dan")
class ResNet45Model(Node):
    """ResNet-45 of DAN: a 3x3 convolution and 5 stages of basic blocks `[3, 4, 6, 6, 3]` with
    32 to 512 channels; `strides` gives the stride of the first convolution and of each stage
    (an integer or a pair). With `compress_layer`, a last `(3, 1)` convolution to 256 channels
    (DAN's handwriting setting).

    With `return_multiscale`, the output is the list of feature maps after each stage that
    changed the spatial size, and the last one (as DAN's CAM reads them); otherwise the last
    feature map only. A stage with a stride other than the integer 1 always has a projection
    shortcut, as in DAN (a stride `[1, 1]` counts as other than 1).

    Source: DTR `ResNet45Model` (Apache-2.0), from Wang-Tianwei/Decoupled-attention-network
    (MIT).
    """

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", ELLIPSIS, semantic="features")}
    sizes: ClassVar[dict[str, str]] = {"C": "in_channels"}

    def __init__(
        self,
        strides: Sequence[Stride],
        compress_layer: bool = True,
        return_multiscale: bool = True,
        in_channels: int = 1,
    ) -> None:
        super().__init__()
        if len(strides) != 6:
            raise ValueError(f"ResNet45Model: strides must have 6 entries, got {len(strides)}")
        self.compress_layer = compress_layer
        self.return_multiscale = return_multiscale
        self.inplanes = 32
        self.conv1 = nn.Conv2d(in_channels, 32, 3, _stride(strides[0]), 1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(32, 3, strides[1])
        self.layer2 = self._make_layer(64, 4, strides[2])
        self.layer3 = self._make_layer(128, 6, strides[3])
        self.layer4 = self._make_layer(256, 6, strides[4])
        self.layer5 = self._make_layer(512, 3, strides[5])
        if compress_layer:
            self.layer6 = nn.Sequential(
                nn.Conv2d(512, 256, kernel_size=(3, 1), padding=(0, 0), stride=(1, 1)),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
            )

    def _make_layer(self, planes: int, blocks: int, stride: Stride) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=_stride(stride), bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [BasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        layers += [BasicBlock(planes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = self.relu(self.bn1(self.conv1(inputs["images"])))
        features = []
        size = x.shape[2:]
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4):
            x = layer(x)
            if x.shape[2:] != size:
                size = x.shape[2:]
                features.append(x)
        x = self.layer5(x)
        if self.compress_layer:
            if x.shape[2:] != size:
                features.append(x)
            x = self.layer6(x)
        features.append(x)
        return {"features": features if self.return_multiscale else features[-1]}


def _fpn_kernel(ratio: int) -> int:
    """Kernel of an `fpn` layer along an axis: 3 for a ratio of 1 or 2, 5 from 3 on."""
    return 3 if ratio <= 2 else 5


def _conv_bn_relu(
    c_in: int, c_out: int, kernel: Sequence[int], stride: Sequence[int], padding: Sequence[int]
) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, _pair(kernel), _pair(stride), _pair(padding)),
        nn.BatchNorm2d(c_out),
        nn.ReLU(True),
    )


@register_node("str.CAMModel@1", roles={"prediction": "decoupled"}, method="dan")
class CAMModel(Node):
    """Convolutional alignment module of DAN: predicts `maxT` attention maps from the
    multi-scale features of `ResNet45Model`.

    `scales` lists `[channels, height, width]` of each input feature map. The maps are merged
    from the first to the last scale (`fpn`), then a convolutional encoder (`convs`, `depth / 2`
    layers of `num_channels`) and a deconvolutional decoder with skip connections (`deconvs`)
    give `maxT` maps with a sigmoid, `(B, maxT, h, w)` at the size of the last scale.

    Each encoder layer halves an axis of the last scale whose size is at least
    `2^(depth/2 - i)`; the size must be even at every halving, so that the decoder restores
    the encoder sizes exactly (DAN's sizes, 8 x 32 with depth 8, are). Other sizes are
    rejected at construction. In `fpn`, the kernel is 1 for an axis of size 1, 3 for a ratio
    of 1 or 2, and 5 for a ratio of 3 or more.

    Source: DTR `CAMModel` (Apache-2.0), from Wang-Tianwei/Decoupled-attention-network (MIT).
    """

    inputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", ELLIPSIS)}
    outputs: ClassVar[dict[str, Port]] = {"attention": Tensor("B", "T", "h", "w")}
    sizes: ClassVar[dict[str, str]] = {"T": "maxT"}

    def __init__(
        self, scales: Sequence[Sequence[int]], maxT: int, depth: int, num_channels: int
    ) -> None:
        super().__init__()
        if depth % 2:
            raise ValueError(f"CAMModel: depth must be even, got {depth}")
        scales = [list(s) for s in scales]
        fpn = []
        for prev, cur in pairwise(scales):
            if prev[1] % cur[1] or prev[2] % cur[2]:
                raise ValueError(f"CAMModel: scale {cur} does not divide scale {prev}")
            r_h, r_w = prev[1] // cur[1], prev[2] // cur[2]
            k_h = 1 if prev[1] == 1 else _fpn_kernel(r_h)
            k_w = 1 if prev[2] == 1 else _fpn_kernel(r_w)
            fpn.append(
                _conv_bn_relu(
                    prev[0], cur[0], (k_h, k_w), (r_h, r_w), ((k_h - 1) // 2, (k_w - 1) // 2)
                )
            )
        self.fpn = nn.ModuleList(fpn)

        channels, h, w = scales[-1]
        half = depth // 2
        strides = [
            [2 if 2 ** (half - i) <= h else 1, 2 if 2 ** (half - i) <= w else 1]
            for i in range(half)
        ]
        for axis, (name, size) in enumerate((("height", h), ("width", w))):
            current = size
            for stride in strides:
                if stride[axis] == 2 and current % 2:
                    raise ValueError(
                        f"CAMModel: with depth {depth}, the {name} {size} of the last scale "
                        f"reaches the odd size {current} before a halving; the decoder can only "
                        "restore sizes that stay even at each halving (DAN uses 8 x 32)"
                    )
                current //= stride[axis]
        convs = [_conv_bn_relu(channels, num_channels, (3, 3), strides[0], (1, 1))]
        convs += [
            _conv_bn_relu(num_channels, num_channels, (3, 3), strides[i], (1, 1))
            for i in range(1, half)
        ]
        self.convs = nn.ModuleList(convs)

        def deconv(c_out: int, stride: list[int]) -> nn.ConvTranspose2d:
            kernel = (stride[0] ** 2, stride[1] ** 2)
            padding = (kernel[0] // 4, kernel[1] // 4)
            return nn.ConvTranspose2d(num_channels, c_out, kernel, _pair(stride), padding)

        deconvs: list[nn.Module] = [
            nn.Sequential(
                deconv(num_channels, strides[half - i]),
                nn.BatchNorm2d(num_channels),
                nn.ReLU(True),
            )
            for i in range(1, half)
        ]
        deconvs.append(nn.Sequential(deconv(maxT, strides[0]), nn.Sigmoid()))
        self.deconvs = nn.ModuleList(deconvs)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        features = inputs["features"]
        x = features[0]
        for i, layer in enumerate(self.fpn):
            x = layer(x) + features[i + 1]
        skips = []
        for conv in self.convs:
            x = conv(x)
            skips.append(x)
        for i, layer in enumerate(self.deconvs[:-1]):
            x = layer(x) + skips[len(skips) - 2 - i]
        return {"attention": self.deconvs[-1](x)}


@register_node("str.DTDModel@1", roles={"prediction": "decoupled"}, method="dan")
class DTDModel(Node):
    """Decoupled text decoder of DAN with greedy decoding, as DTR ran it at evaluation.

    The attention maps (normalised to sum 1) weight the last feature map of `ResNet45Model`
    (a list or a tensor) into `maxT` context vectors; a bidirectional LSTM (`pre_lstm`) runs
    over them, then a GRU cell (`rnn`) fed with the context and the embedding of the previous
    class decodes one class per step, from class 0, until every image has predicted class 0
    (the end) or `maxT` steps.

    Outputs, as DTR: `predictions`, the scores of the decoded steps of every image, packed
    image after image, `(sum of lengths, nclass)` (the first axis is not the batch); and
    `lengths`, the number of steps of each image, float32 `(B,)`, the end step included.
    `dropout` has no effect in inference. `nchannel` must be even (the bidirectional LSTM has
    `nchannel / 2` units per direction). The attention maps must be on the grid of the
    feature map.

    Source: DTR `DTDModel` (Apache-2.0), from Wang-Tianwei/Decoupled-attention-network (MIT).
    """

    inputs: ClassVar[dict[str, Port]] = {
        "features": Tensor("B", ELLIPSIS),
        "attention": Tensor("B", "T", "h", "w"),
    }
    outputs: ClassVar[dict[str, Port]] = {
        "predictions": Tensor("B", "K"),
        "lengths": Tensor("B", dtype="float32"),
    }
    sizes: ClassVar[dict[str, str]] = {"K": "nclass"}

    def __init__(self, nclass: int, nchannel: int, dropout: float = 0.3) -> None:
        super().__init__()
        if nchannel <= 0 or nchannel % 2:
            raise ValueError(f"DTDModel: nchannel must be even and positive, got {nchannel}")
        self.nclass = nclass
        self.nchannel = nchannel
        self.pre_lstm = nn.LSTM(nchannel, nchannel // 2, bidirectional=True)
        self.rnn = nn.GRUCell(nchannel * 2, nchannel)
        self.generator = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(nchannel, nclass))
        self.char_embeddings = nn.Parameter(torch.randn(nclass, nchannel))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        features = inputs["features"]
        feature: torch.Tensor = features[-1] if isinstance(features, list | tuple) else features
        A: torch.Tensor = inputs["attention"]
        nB, nC, nH, nW = feature.shape
        nT = A.shape[1]
        if A.dim() != 4 or tuple(A.shape[-2:]) != (nH, nW):
            raise ValueError(
                f"the attention maps {tuple(A.shape)} must be (B, T, {nH}, {nW}), the grid of "
                f"the features {tuple(feature.shape)}"
            )
        A = A / (A.reshape(nB, nT, -1).sum(2).view(nB, nT, 1, 1) + 1e-8)
        C = feature.reshape(nB, 1, nC, nH, nW) * A.reshape(nB, nT, 1, nH, nW)
        C = C.reshape(nB, nT, nC, -1).sum(3).transpose(1, 0)  # (T, B, C)
        C, _ = self.pre_lstm(C)

        scores = feature.new_zeros(nT, nB, self.nclass)
        hidden = feature.new_zeros(nB, self.nchannel)
        prev = self.char_embeddings.index_select(
            0, torch.zeros(nB, dtype=torch.long, device=feature.device)
        )
        lengths = [0] * nB
        step = 0
        while 0 in lengths and step < nT:
            hidden = self.rnn(torch.cat((C[step], prev), dim=1), hidden)
            out = self.generator(hidden)
            scores[step] = out
            best = out.topk(1)[1].squeeze(-1)
            for j, k in enumerate(best.tolist()):
                if lengths[j] == 0 and k == 0:
                    lengths[j] = step + 1
            prev = self.char_embeddings.index_select(0, best)
            step += 1
        lengths = [n or nT for n in lengths]
        packed = torch.cat([scores[:n, j] for j, n in enumerate(lengths)], dim=0)
        length = torch.tensor(lengths, dtype=torch.float32, device=feature.device)
        return {"predictions": packed, "lengths": length}
