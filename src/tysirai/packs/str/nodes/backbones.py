"""Convolutional feature extractors of the DTR STR models: CRNN's CNN, VGG and ResNet.

Sources:

- `CustomCNNv1`: DTR `models/custom/cnn_v1.py` (Apache-2.0), from meijieru/crnn.pytorch
  (MIT, Copyright (c) 2017 Jieru Mei).
- `VGGModel` and `ResNetModel` (variant `DTRB`): DTR `models/vgg.py` and `models/resnet/`
  (Apache-2.0), from clovaai/deep-text-recognition-benchmark (Apache-2.0, Copyright (c)
  2019-present NAVER Corp.).
- `ResNetModel` (variant `ASTER`): DTR `models/resnet/basic.py` (Apache-2.0), from
  ayumiymk/aster.pytorch (MIT, Copyright (c) 2019 Mingkun Yang); in `aster.py`.

Built on: torch, torchvision (`BasicBlock` of its ResNet).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

import torch
from torch import nn

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import ELLIPSIS, Port, Tensor

_IMAGE = Tensor("B", "C", "H", "W")
_FEATURES = Tensor("B", "D", "h", "w", semantic="features")


def _variant(name: str, variant: str) -> None:
    if variant != "DTRB":
        raise ValueError(f"{name}: variant {variant!r} is not supported; only 'DTRB' is ported")


@register_node("str.CustomCNNv1@1", roles={"backbone": "vgg"}, method="crnn")
class CustomCNNv1(Node):
    """The 7-layer CNN of CRNN: 512 output channels, height 32 reduced to 1.

    `nh` is accepted for compatibility with DTR configurations and is not used (as in DTR).

    Source: DTR `CustomCNNv1` (Apache-2.0), from meijieru/crnn.pytorch (MIT).
    """

    inputs: ClassVar[dict[str, Port]] = {"images": _IMAGE}
    outputs: ClassVar[dict[str, Port]] = {"features": _FEATURES}
    sizes: ClassVar[dict[str, str]] = {"C": "nc"}

    def __init__(self, nc: int, nh: int, leakyRelu: bool = False) -> None:
        super().__init__()
        ks = [3, 3, 3, 3, 3, 3, 2]
        ps = [1, 1, 1, 1, 1, 1, 0]
        ss = [1, 1, 1, 1, 1, 1, 1]
        nm = [64, 128, 256, 256, 512, 512, 512]
        cnn = nn.Sequential()

        def conv_relu(i: int, batch_norm: bool = False) -> None:
            n_in = nc if i == 0 else nm[i - 1]
            cnn.add_module(f"conv{i}", nn.Conv2d(n_in, nm[i], ks[i], ss[i], ps[i]))
            if batch_norm:
                cnn.add_module(f"batchnorm{i}", nn.BatchNorm2d(nm[i]))
            relu = nn.LeakyReLU(0.2, inplace=True) if leakyRelu else nn.ReLU(True)
            cnn.add_module(f"relu{i}", relu)

        conv_relu(0)
        cnn.add_module("pooling0", nn.MaxPool2d(2, 2))
        conv_relu(1)
        cnn.add_module("pooling1", nn.MaxPool2d(2, 2))
        conv_relu(2, True)
        conv_relu(3)
        cnn.add_module("pooling2", nn.MaxPool2d((2, 2), (2, 1), (0, 1)))
        conv_relu(4, True)
        conv_relu(5)
        cnn.add_module("pooling3", nn.MaxPool2d((2, 2), (2, 1), (0, 1)))
        conv_relu(6, True)
        self.cnn = cnn

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"features": self.cnn(inputs["images"])}


@register_node("str.VGGModel@1", roles={"backbone": "vgg"})
class VGGModel(Node):
    """VGG feature extractor of deep-text-recognition-benchmark (variant `DTRB`).

    Channels `output_channel / 8, / 4, / 2, output_channel`; height 32 reduced to 1.

    Source: DTR `VGGModel` (Apache-2.0), from clovaai/deep-text-recognition-benchmark
    (Apache-2.0).
    """

    inputs: ClassVar[dict[str, Port]] = {"images": _IMAGE}
    outputs: ClassVar[dict[str, Port]] = {"features": _FEATURES}
    sizes: ClassVar[dict[str, str]] = {"C": "input_channel", "D": "output_channel"}

    def __init__(self, variant: str, input_channel: int = 1, output_channel: int = 512) -> None:
        super().__init__()
        _variant("VGGModel", variant)
        oc = [output_channel // 8, output_channel // 4, output_channel // 2, output_channel]
        self.ConvNet = nn.Sequential(
            nn.Conv2d(input_channel, oc[0], 3, 1, 1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(oc[0], oc[1], 3, 1, 1),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(oc[1], oc[2], 3, 1, 1),
            nn.ReLU(True),
            nn.Conv2d(oc[2], oc[2], 3, 1, 1),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(oc[2], oc[3], 3, 1, 1, bias=False),
            nn.BatchNorm2d(oc[3]),
            nn.ReLU(True),
            nn.Conv2d(oc[3], oc[3], 3, 1, 1, bias=False),
            nn.BatchNorm2d(oc[3]),
            nn.ReLU(True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(oc[3], oc[3], 2, 1, 0),
            nn.ReLU(True),
        )

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"features": self.ConvNet(inputs["images"])}


class ResNet(nn.Module):
    """The ResNet of deep-text-recognition-benchmark, with torchvision's `BasicBlock`."""

    def __init__(self, input_channel: int, output_channel: int, layers: list[int]) -> None:
        super().__init__()
        from torchvision.models.resnet import BasicBlock

        self.block = BasicBlock
        oc = [output_channel // 4, output_channel // 2, output_channel, output_channel]
        self.inplanes = output_channel // 8
        self.conv0_1 = nn.Conv2d(input_channel, output_channel // 16, 3, 1, 1, bias=False)
        self.bn0_1 = nn.BatchNorm2d(output_channel // 16)
        self.conv0_2 = nn.Conv2d(output_channel // 16, self.inplanes, 3, 1, 1, bias=False)
        self.bn0_2 = nn.BatchNorm2d(self.inplanes)
        self.relu = nn.ReLU(inplace=True)

        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.layer1 = self._make_layer(oc[0], layers[0])
        self.conv1 = nn.Conv2d(oc[0], oc[0], 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(oc[0])

        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        self.layer2 = self._make_layer(oc[1], layers[1])
        self.conv2 = nn.Conv2d(oc[1], oc[1], 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(oc[1])

        self.maxpool3 = nn.MaxPool2d(kernel_size=2, stride=(2, 1), padding=(0, 1))
        self.layer3 = self._make_layer(oc[2], layers[2])
        self.conv3 = nn.Conv2d(oc[2], oc[2], 3, 1, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(oc[2])

        self.layer4 = self._make_layer(oc[3], layers[3])
        self.conv4_1 = nn.Conv2d(oc[3], oc[3], 2, stride=(2, 1), padding=(0, 1), bias=False)
        self.bn4_1 = nn.BatchNorm2d(oc[3])
        self.conv4_2 = nn.Conv2d(oc[3], oc[3], 2, stride=1, padding=0, bias=False)
        self.bn4_2 = nn.BatchNorm2d(oc[3])

    def _make_layer(self, planes: int, blocks: int) -> nn.Sequential:
        downsample = None
        if self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, kernel_size=1, stride=1, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [self.block(self.inplanes, planes, 1, downsample)]
        self.inplanes = planes
        layers += [self.block(planes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn0_1(self.conv0_1(x)))
        x = self.relu(self.bn0_2(self.conv0_2(x)))
        x = self.layer1(self.maxpool1(x))
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer2(self.maxpool2(x))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.layer3(self.maxpool3(x))
        x = self.relu(self.bn3(self.conv3(x)))
        x = self.layer4(x)
        x = self.relu(self.bn4_1(self.conv4_1(x)))
        x = self.relu(self.bn4_2(self.conv4_2(x)))
        return x


@register_node("str.ResNetModel@1", roles={"backbone": "resnet"})
class ResNetModel(Node):
    """ResNet feature extractor, in two of DTR's variants.

    - `DTRB`: the ResNet of deep-text-recognition-benchmark, basic blocks `[1, 2, 5, 3]`,
      height 32 reduced to 1; output `(B, output_channel, 1, w)`.
    - `ASTER`: the ResNet of ASTER (3 input channels, `input_channel` must be 3), the columns
      as a sequence, then a 2-layer bidirectional LSTM if `with_lstm`; output `(B, w, 512)`.
      `n_group` is accepted and not used (as in DTR and aster.pytorch).

    DTR's `FPN` variant is not ported. `output_channel` is used by `DTRB` only; `n_group` and
    `with_lstm` by `ASTER` only.

    Sources: DTR `ResNetModel` (Apache-2.0); `DTRB` from clovaai/deep-text-recognition-benchmark
    (Apache-2.0), `ASTER` from ayumiymk/aster.pytorch (MIT).
    """

    inputs: ClassVar[dict[str, Port]] = {"images": _IMAGE}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", ELLIPSIS, semantic="features")}
    sizes: ClassVar[dict[str, str]] = {"C": "input_channel"}

    @classmethod
    def roles_for(cls, args: Mapping[str, Any]) -> dict[str, str]:
        """ASTER with `with_lstm` also runs the sequence stage, a BiLSTM."""
        lstm = args.get("variant") == "ASTER" and bool(args.get("with_lstm", False))
        return {"sequence": "bilstm"} if lstm else {}

    def __init__(
        self,
        variant: str,
        input_channel: int = 1,
        output_channel: int = 512,
        n_group: int = 1,
        with_lstm: bool = False,
    ) -> None:
        super().__init__()
        self.variant = variant
        self.ConvNet: nn.Module
        if variant == "DTRB":
            self.ConvNet = ResNet(input_channel, output_channel, [1, 2, 5, 3])
        elif variant == "ASTER":
            if input_channel != 3:
                raise ValueError(
                    f"ResNetModel: variant 'ASTER' takes 3 channels, got {input_channel}"
                )
            from tysirai.packs.str.nodes.aster import ResNetASTER

            self.ConvNet = ResNetASTER(with_lstm=with_lstm, n_group=n_group)
        else:
            raise ValueError(
                f"ResNetModel: variant {variant!r} is not supported; only 'DTRB' and 'ASTER' "
                "are ported"
            )

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"features": self.ConvNet(inputs["images"])}
