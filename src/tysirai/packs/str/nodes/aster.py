"""ASTER: TPS rectification with its STN head, the ResNet backbone, and the attention decoder.

Source: DTR `models/transformation/aster_tps.py`, `models/resnet/basic.py` (`ResNet_ASTER`)
and `models/attn.py` (variant `ASTER`), Apache-2.0, from ayumiymk/aster.pytorch (MIT,
Copyright (c) 2019 Mingkun Yang).

Built on: torch (`grid_sample`, `nn.GRU`, `nn.LSTM`), numpy (the fixed TPS matrices).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.packs.str.nodes.transformation import GridGenerator

STN_INPUT_SIZE = (32, 64)
"""The STN head of ASTER sees the image resized to this size (height, width)."""


def _conv_bn_relu(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, 1, 1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)
    )


class ASTERSTNHead(nn.Module):
    """Predicts the `F` control points of the input image, in [0, 1]."""

    def __init__(self, in_planes: int, num_ctrlpoints: int) -> None:
        super().__init__()
        self.num_ctrlpoints = num_ctrlpoints
        pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.stn_convnet = nn.Sequential(
            _conv_bn_relu(in_planes, 32),
            pool,
            _conv_bn_relu(32, 64),
            pool,
            _conv_bn_relu(64, 128),
            pool,
            _conv_bn_relu(128, 256),
            pool,
            _conv_bn_relu(256, 256),
            pool,
            _conv_bn_relu(256, 256),
        )
        self.stn_fc1 = nn.Sequential(
            nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True)
        )
        self.stn_fc2 = nn.Linear(512, num_ctrlpoints * 2)
        # Initialised to the identity: zero weights, the control points (margin 0.01) as bias.
        half = num_ctrlpoints // 2
        x = np.linspace(0.01, 0.99, half)
        top = np.stack([x, np.full(half, 0.01)], axis=1)
        bottom = np.stack([x, np.full(half, 0.99)], axis=1)
        points = np.concatenate([top, bottom], axis=0).astype(np.float32)
        nn.init.zeros_(self.stn_fc2.weight)
        with torch.no_grad():
            self.stn_fc2.bias.copy_(torch.from_numpy(points).view(-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stn_convnet(x)
        features = self.stn_fc1(x.view(x.size(0), -1))
        return self.stn_fc2(0.1 * features).view(-1, self.num_ctrlpoints, 2)


class ASTERGridGenerator(nn.Module):
    """Sampling grid of the rectified image from the control points, in [-1, 1].

    The fixed matrices are the same as those of `TPSModel` (`inv_delta_C`, `P_hat`), stored
    under ASTER's names `inverse_kernel` and `target_coordinate_repr`, with
    `padding_matrix` and `target_control_points`; all four are buffers saved with the
    weights, as in DTR.

    `padding_matrix` is the right-hand side of the three affine constraints of the TPS
    system and is zero, as in aster.pytorch and in the checkpoint `Bekhouche/ASTER-STR`.
    DTR initialised it to `[[0, 0], [1, 0], [0, 1]]`, which shifts the grid of a model built
    without a checkpoint; with the checkpoint loaded, DTR computed with zeros too.
    """

    def __init__(self, F: int, I_r_size: Sequence[int]) -> None:
        super().__init__()
        self.I_r_height, self.I_r_width = int(I_r_size[0]), int(I_r_size[1])
        tps = GridGenerator(F, (self.I_r_height, self.I_r_width))
        C = GridGenerator._build_C(F)
        inv_delta_C: torch.Tensor = tps.inv_delta_C  # type: ignore[assignment]
        P_hat: torch.Tensor = tps.P_hat  # type: ignore[assignment]
        self.register_buffer("inverse_kernel", inv_delta_C.clone())
        self.register_buffer("target_coordinate_repr", P_hat.clone())
        self.register_buffer("padding_matrix", torch.zeros(3, 2))
        self.register_buffer("target_control_points", torch.tensor(C).float())

    def build_P_prime(self, batch_C_prime: torch.Tensor) -> torch.Tensor:
        batch_size = batch_C_prime.size(0)
        padding: torch.Tensor = self.padding_matrix  # type: ignore[assignment]
        kernel: torch.Tensor = self.inverse_kernel  # type: ignore[assignment]
        target: torch.Tensor = self.target_coordinate_repr  # type: ignore[assignment]
        Y = torch.cat([batch_C_prime, padding.expand(batch_size, 3, 2)], 1)
        source = torch.matmul(target, torch.matmul(kernel, Y))
        grid = source.view(-1, self.I_r_height, self.I_r_width, 2).clamp(0, 1)
        return 2.0 * grid - 1.0


@register_node("str.ASTERTPSModel@1", roles={"transformation": "tps"}, method="aster")
class ASTERTPSModel(Node):
    """TPS rectification of ASTER: the STN head sees the image resized (bilinear, corners
    aligned) to 32 x 64 and predicts `F` control points in [0, 1]; the image is sampled on the
    TPS grid to the size `I_r_size` (height, width). `I_size` is accepted for compatibility
    with DTR configurations and is not used (as in DTR).

    Source: DTR `ASTERTPSModel` (Apache-2.0), from ayumiymk/aster.pytorch (MIT).
    """

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H_r", "W_r")}
    sizes: ClassVar[dict[str, str]] = {"C": "I_channel_num"}

    def __init__(
        self,
        F: int = 20,
        I_size: Sequence[int] = (32, 128),
        I_r_size: Sequence[int] = (32, 100),
        I_channel_num: int = 1,
    ) -> None:
        super().__init__()
        self.F = F
        self.I_size = tuple(I_size)
        self.I_r_size = (int(I_r_size[0]), int(I_r_size[1]))
        self.I_channel_num = I_channel_num
        self.LocalizationNetwork = ASTERSTNHead(I_channel_num, F)
        self.GridGenerator = ASTERGridGenerator(F, self.I_r_size)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        batch_I: torch.Tensor = inputs["images"]
        small = functional.interpolate(batch_I, STN_INPUT_SIZE, mode="bilinear", align_corners=True)
        grid = self.GridGenerator.build_P_prime(self.LocalizationNetwork(small))
        out = functional.grid_sample(batch_I, grid, padding_mode="border", align_corners=True)
        return {"images": out}


def _conv1x1(c_in: int, c_out: int, stride: Any = 1) -> nn.Conv2d:
    return nn.Conv2d(c_in, c_out, kernel_size=1, stride=stride, bias=False)


class AsterBlock(nn.Module):
    """Residual block of ASTER: 1x1 convolution (with the stride), then 3x3."""

    def __init__(
        self, inplanes: int, planes: int, stride: Any = 1, downsample: nn.Module | None = None
    ) -> None:
        super().__init__()
        self.conv1 = _conv1x1(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        residual = x if self.downsample is None else self.downsample(x)
        return self.relu(out + residual)


class ResNetASTER(nn.Module):
    """The ResNet of ASTER: 3 input channels, 5 stages to height 1, the columns as a
    sequence `(B, W, 512)`, then optionally a 2-layer bidirectional LSTM of 256 units."""

    def __init__(self, with_lstm: bool = False, n_group: int = 1) -> None:
        super().__init__()
        self.with_lstm = with_lstm
        self.n_group = n_group  # stored, not used (as in DTR and aster.pytorch)
        self.layer0 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.inplanes = 32
        self.layer1 = self._make_layer(32, 3, [2, 2])
        self.layer2 = self._make_layer(64, 4, [2, 2])
        self.layer3 = self._make_layer(128, 6, [2, 1])
        self.layer4 = self._make_layer(256, 6, [2, 1])
        self.layer5 = self._make_layer(512, 3, [2, 1])
        if with_lstm:
            self.rnn = nn.LSTM(512, 256, bidirectional=True, num_layers=2, batch_first=True)

    def _make_layer(self, planes: int, blocks: int, stride: list[int]) -> nn.Sequential:
        downsample = None
        if stride != [1, 1] or self.inplanes != planes:
            downsample = nn.Sequential(
                _conv1x1(self.inplanes, planes, stride), nn.BatchNorm2d(planes)
            )
        layers = [AsterBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        layers += [AsterBlock(planes, planes) for _ in range(1, blocks)]
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer0(x)
        for layer in (self.layer1, self.layer2, self.layer3, self.layer4, self.layer5):
            x = layer(x)
        features = x.squeeze(2).transpose(2, 1)
        if self.with_lstm:
            features, _ = self.rnn(features)
        return features


class AttentionUnit(nn.Module):
    """Additive attention of ASTER over the feature sequence."""

    def __init__(self, sDim: int, xDim: int, attDim: int) -> None:
        super().__init__()
        self.sEmbed = nn.Linear(sDim, attDim)
        self.xEmbed = nn.Linear(xDim, attDim)
        self.wEmbed = nn.Linear(attDim, 1)

    def forward(self, x: torch.Tensor, sPrev: torch.Tensor) -> torch.Tensor:
        x_proj = self.xEmbed(x)  # (B, T, att)
        s_proj = self.sEmbed(sPrev.squeeze(0)).unsqueeze(1)  # (B, 1, att)
        scores = self.wEmbed(torch.tanh(s_proj + x_proj)).squeeze(2)  # (B, T)
        return functional.softmax(scores, dim=1)


class DecoderUnit(nn.Module):
    """One decoding step of ASTER: attention, then a GRU fed with the embedding of the
    previous class and the context; `fc` gives the class scores."""

    def __init__(self, sDim: int, xDim: int, yDim: int, attDim: int) -> None:
        super().__init__()
        self.attention_unit = AttentionUnit(sDim, xDim, attDim)
        self.tgt_embedding = nn.Embedding(yDim + 1, attDim)  # the last index is <BOS>
        self.gru = nn.GRU(input_size=xDim + attDim, hidden_size=sDim, batch_first=True)
        self.fc = nn.Linear(sDim, yDim)

    def forward(
        self, x: torch.Tensor, sPrev: torch.Tensor, yPrev: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alpha = self.attention_unit(x, sPrev)
        context = torch.bmm(alpha.unsqueeze(1), x).squeeze(1)
        step = torch.cat([self.tgt_embedding(yPrev), context], 1).unsqueeze(1)
        output, state = self.gru(step, sPrev)
        return self.fc(output.squeeze(1)), state


class ASTERAttentionDecoder(nn.Module):
    """DTR's `TextRecognitionAttentionModel` with variant `ASTER`, in inference."""

    def __init__(
        self, input_size: int, hidden_size: int, num_classes: int, attention_dim: int
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.decoder = DecoderUnit(hidden_size, input_size, num_classes, attention_dim)


@register_node(
    "str.ASTERSequenceModelingWrapper@1", roles={"prediction": "attention"}, method="aster"
)
class ASTERSequenceModelingWrapper(Node):
    """ASTER's attention decoder with greedy decoding, as DTR ran it at evaluation.

    `model` is DTR's nested module configuration: `{"type": "...TextRecognitionAttentionModel",
    "config": {"args": {...}}}` with `variant` `ASTER`, `input_size`, `hidden_size`,
    `num_classes`, `attention_dim` (default `hidden_size`) and `max_length` (25). Decoding
    starts from the class `num_classes` (`<BOS>`) and runs `max_length + 1` steps; each step
    feeds its best class to the next. Outputs the probabilities (softmax) of every step,
    `(B, max_length + 1, num_classes)`. DTR always ran 26 steps (its `batch_max_length`,
    25, not `max_length`); both are 25 in the ASTER configuration.

    Source: DTR `ASTERSequenceModelingWrapper` and `TextRecognitionAttentionModel`
    (Apache-2.0), from ayumiymk/aster.pytorch (MIT).
    """

    inputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "T", "D")}
    outputs: ClassVar[dict[str, Port]] = {"probabilities": Tensor("B", "S", "K")}

    def __init__(self, model: Mapping[str, Any]) -> None:
        super().__init__()
        kind = str(model.get("type", ""))
        args = dict(model.get("config", {}).get("args", {}))
        if not kind.endswith("TextRecognitionAttentionModel") or args.get("variant") != "ASTER":
            raise ValueError(
                "ASTERSequenceModelingWrapper: model must be a TextRecognitionAttentionModel "
                f"with variant 'ASTER', got {kind!r} with variant {args.get('variant')!r}"
            )
        known = {"variant", "input_size", "hidden_size", "num_classes", "attention_dim"}
        unknown = sorted(set(args) - known - {"max_length"})
        if unknown:
            raise ValueError(f"ASTERSequenceModelingWrapper: unknown model arguments {unknown}")
        hidden = int(args["hidden_size"])
        self.max_length = int(args.get("max_length", 25))
        self.model = ASTERAttentionDecoder(
            int(args["input_size"]),
            hidden,
            int(args["num_classes"]),
            int(args.get("attention_dim") or hidden),
        )

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x: torch.Tensor = inputs["features"]
        batch_size = x.size(0)
        hidden = x.new_zeros(1, batch_size, self.model.hidden_size)
        y_prev = torch.full(
            (batch_size,), self.model.num_classes, dtype=torch.long, device=x.device
        )
        steps = []
        for _ in range(self.max_length + 1):
            output, hidden = self.model.decoder(x, hidden, y_prev)
            probs = functional.softmax(output, dim=1)
            steps.append(probs)
            y_prev = probs.max(1)[1]
        return {"probabilities": torch.stack(steps, dim=1)}
