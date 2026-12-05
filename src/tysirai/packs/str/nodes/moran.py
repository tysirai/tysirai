"""MORAN: the multi-object rectification network (MORN) and the attention-based sequence
recognition network (ASRN).

Source: DTR `models/custom/morrn.py`, `models/custom/asrn.py` and `models/custom/cnn_asrn.py`
(Apache-2.0), from Canjie-Luo/MORAN_v2 (MIT, Copyright (c) 2019 Canjie Luo).

Built on: torch (`grid_sample`, `nn.LSTM`, `nn.GRUCell`).
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch import nn
from torch.nn import functional

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor

MORN_MIN_SIZE = 16
"""Smallest `targetH` and `targetW` of MORN: its offset network pools by 2 three times, then
with a 2 x 2 window."""
ASRN_HEIGHTS = (16, 32)
"""`imgH` values of ASRN whose ResNet features have height 1."""


class MORN(nn.Module):
    """Predicts vertical offsets of a sampling grid and samples the rectified image."""

    def __init__(self, nc: int, targetH: int, targetW: int) -> None:
        super().__init__()
        self.targetH = targetH
        self.targetW = targetW
        self.cnn = nn.Sequential(
            nn.MaxPool2d(2, 2),
            nn.Conv2d(nc, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 16, 3, 1, 1), nn.BatchNorm2d(16), nn.ReLU(True),
            nn.Conv2d(16, 1, 3, 1, 1), nn.BatchNorm2d(1),
        )  # fmt: skip
        self.pool = nn.MaxPool2d(2, 1)
        self.register_buffer("h_list", torch.arange(targetH) * 2.0 / (targetH - 1) - 1)
        self.register_buffer("w_list", torch.arange(targetW) * 2.0 / (targetW - 1) - 1)

    def _offsets(self, x: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
        offsets = self.cnn(x)
        pooled = self.pool(functional.relu(offsets)) - self.pool(functional.relu(-offsets))
        return functional.grid_sample(pooled, grid, align_corners=False).permute(0, 2, 3, 1)

    def forward(self, x: torch.Tensor, enhance: int) -> torch.Tensor:
        h_list: torch.Tensor = self.h_list  # type: ignore[assignment]
        w_list: torch.Tensor = self.w_list  # type: ignore[assignment]
        h_list, w_list = h_list.to(x), w_list.to(x)
        grid = torch.stack(torch.meshgrid(w_list, h_list, indexing="ij"), dim=-1)
        grid = grid.transpose(0, 1).unsqueeze(0).expand(x.size(0), -1, -1, -1)
        grid_x = grid[:, :, :, 0].unsqueeze(3)
        grid_y = grid[:, :, :, 1].unsqueeze(3)

        small = functional.interpolate(
            x, size=(self.targetH, self.targetW), mode="bilinear", align_corners=False
        )
        offsets = self._offsets(small, grid).contiguous()
        rectified = functional.grid_sample(
            x, torch.cat([grid_x, grid_y + offsets], 3), align_corners=False
        )
        for _ in range(enhance):
            offsets = offsets + self._offsets(rectified, grid).contiguous()
            rectified = functional.grid_sample(
                x, torch.cat([grid_x, grid_y + offsets], 3), align_corners=False
            )
        return rectified


@register_node("str.CustomMORNModel@1", roles={"transformation": "morn"}, method="moran")
class CustomMORNModel(Node):
    """MORN rectification in MORAN's test mode: the image resized to `targetH x targetW`
    gives vertical offsets of the sampling grid, the input is sampled there, and each of
    `enhance` refinement passes adds the offsets predicted on the rectified image. The output
    has the size `targetH x targetW`; both must be at least 16.

    Differences from DTR: DTR ran MORN in its training mode at evaluation too: with
    probability 1/2 it returned the input resized to the target size, otherwise one
    rectification pass without refinement. That output is random and is not ported. This node
    runs MORAN's test mode with `enhance` refinement passes. The default, `enhance=0`,
    computes exactly the rectifying branch of DTR, so the converted DTR graph gives the
    deterministic part of what DTR computed; `enhance=1` is MORAN's own default.

    Source: DTR `CustomMORNModel` (Apache-2.0), from Canjie-Luo/MORAN_v2 (MIT).
    """

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H_r", "W_r")}
    sizes: ClassVar[dict[str, str]] = {"C": "nc", "H_r": "targetH", "W_r": "targetW"}

    def __init__(self, nc: int, targetH: int, targetW: int, enhance: int = 0) -> None:
        super().__init__()
        if enhance < 0:
            raise ValueError(f"CustomMORNModel: enhance must be 0 or more, got {enhance}")
        if targetH < MORN_MIN_SIZE or targetW < MORN_MIN_SIZE:
            raise ValueError(
                f"CustomMORNModel: targetH and targetW must be at least {MORN_MIN_SIZE} (three "
                f"poolings by 2, then a pooling of size 2), got {targetH} x {targetW}"
            )
        self.enhance = enhance
        self.morn = MORN(nc, targetH, targetW)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"images": self.morn(inputs["images"], self.enhance)}


class ResidualBlock(nn.Module):
    """Residual block of ASRN's ResNet; a stride above 1 gives a 3x3 projection shortcut."""

    def __init__(self, c_in: int, c_out: int, stride: int | tuple[int, int]) -> None:
        super().__init__()
        first = stride[0] if isinstance(stride, tuple) else stride
        self.downsample = None
        if first > 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, stride, 1), nn.BatchNorm2d(c_out, momentum=0.01)
            )
            self.conv1 = nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, stride, 1), nn.BatchNorm2d(c_out, momentum=0.01)
            )
        else:
            self.conv1 = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride, 0), nn.BatchNorm2d(c_out, momentum=0.01)
            )
        self.conv2 = nn.Sequential(
            nn.Conv2d(c_out, c_out, 3, 1, 1), nn.BatchNorm2d(c_out, momentum=0.01)
        )
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x))
        residual = x if self.downsample is None else self.downsample(x)
        return self.relu(residual + out)


class ResNet(nn.Module):
    """ASRN's ResNet: height 32 reduced to 1, 512 channels."""

    def __init__(self, c_in: int) -> None:
        super().__init__()
        self.block0 = nn.Sequential(nn.Conv2d(c_in, 32, 3, 1, 1), nn.BatchNorm2d(32, momentum=0.01))
        self.block1 = self._make_layer(32, 32, 2, 3)
        self.block2 = self._make_layer(32, 64, 2, 4)
        self.block3 = self._make_layer(64, 128, (2, 1), 6)
        self.block4 = self._make_layer(128, 256, (2, 1), 6)
        self.block5 = self._make_layer(256, 512, (2, 1), 3)

    @staticmethod
    def _make_layer(
        c_in: int, c_out: int, stride: int | tuple[int, int], repeat: int
    ) -> nn.Sequential:
        layers = [ResidualBlock(c_in, c_out, stride)]
        layers += [ResidualBlock(c_out, c_out, 1) for _ in range(repeat - 1)]
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in (self.block0, self.block1, self.block2, self.block3, self.block4):
            x = block(x)
        return self.block5(x)


class BidirectionalLSTM(nn.Module):
    """A bidirectional LSTM over `(T, B, D)` and a linear projection (`embedding`)."""

    def __init__(self, nIn: int, nHidden: int, nOut: int) -> None:
        super().__init__()
        self.rnn = nn.LSTM(nIn, nHidden, bidirectional=True)
        self.embedding = nn.Linear(nHidden * 2, nOut)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        recurrent, _ = self.rnn(x)
        return self.embedding(recurrent)


class AttentionCell(nn.Module):
    """One step of ASRN: additive attention over `(T, B, C)`, then a GRU cell."""

    def __init__(self, input_size: int, hidden_size: int, num_embeddings: int) -> None:
        super().__init__()
        self.i2h = nn.Linear(input_size, hidden_size, bias=False)
        self.h2h = nn.Linear(hidden_size, hidden_size)
        self.score = nn.Linear(hidden_size, 1, bias=False)
        self.rnn = nn.GRUCell(input_size + num_embeddings, hidden_size)

    def forward(
        self,
        prev_hidden: torch.Tensor,
        feats: torch.Tensor,
        feats_proj: torch.Tensor,
        embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """One step; `feats_proj` is `i2h(feats)`, computed once per decoding."""
        scores = self.score(torch.tanh(feats_proj + self.h2h(prev_hidden).unsqueeze(0)))
        alpha = functional.softmax(scores.squeeze(2), dim=0)  # (T, B)
        context = (feats * alpha.unsqueeze(2)).sum(0)
        return self.rnn(torch.cat([context, embeddings], 1), prev_hidden)


class Attention(nn.Module):
    """ASRN's attention decoder; `char_embeddings[0]` is the start, `[k + 1]` the class `k`."""

    def __init__(
        self, input_size: int, hidden_size: int, num_classes: int, num_embeddings: int
    ) -> None:
        super().__init__()
        self.attention_cell = AttentionCell(input_size, hidden_size, num_embeddings)
        self.hidden_size = hidden_size
        self.generator = nn.Linear(hidden_size, num_classes)
        self.char_embeddings = nn.Parameter(torch.randn(num_classes + 1, num_embeddings))

    def decode(self, feats: torch.Tensor, steps: int) -> torch.Tensor:
        """Greedy decoding for `steps` steps; scores `(B, steps, num_classes)`."""
        batch_size = feats.size(1)
        hidden = feats.new_zeros(batch_size, self.hidden_size)
        previous = torch.zeros(batch_size, dtype=torch.long, device=feats.device)
        feats_proj = self.attention_cell.i2h(feats)
        out = []
        for _ in range(steps):
            embeddings = self.char_embeddings.index_select(0, previous)
            hidden = self.attention_cell(hidden, feats, feats_proj, embeddings)
            scores = self.generator(hidden)
            out.append(scores)
            previous = scores.max(1)[1] + 1
        return torch.stack(out, dim=1)


class ASRN(nn.Module):
    def __init__(self, nc: int, nclass: int, nh: int, BidirDecoder: bool) -> None:
        super().__init__()
        self.cnn = ResNet(nc)
        self.rnn = nn.Sequential(BidirectionalLSTM(512, nh, nh), BidirectionalLSTM(nh, nh, nh))
        self.BidirDecoder = BidirDecoder
        if BidirDecoder:
            self.attentionL2R = Attention(nh, nh, nclass, 256)
            self.attentionR2L = Attention(nh, nh, nclass, 256)
        else:
            self.attention = Attention(nh, nh, nclass, 256)


@register_node(
    "str.CustomASRNModel@1",
    roles={"backbone": "resnet", "sequence": "bilstm", "prediction": "attention"},
    method="moran",
)
class CustomASRNModel(Node):
    """ASRN of MORAN with greedy decoding, as DTR ran it at evaluation: ResNet features of
    height 1, two bidirectional LSTMs, and an attention decoder (GRU cell, class embeddings)
    run for `max_length` steps (DTR: always 20). With `BidirDecoder`, only the left-to-right
    decoder is run; the weights of the right-to-left one are kept to load checkpoints.

    Output: the scores of every step, `(B, max_length, nclass)`. DTR returned the same
    values packed image after image, `(B * max_length, nclass)`; the batch axis is kept here so
    that `AttentionTokenizerModel` can check that each image has its own `max_length` steps.
    `imgH` must be 16 or 32 (the heights whose ResNet features have height 1), and
    `max_length` positive.

    Source: DTR `CustomASRNModel` (Apache-2.0), from Canjie-Luo/MORAN_v2 (MIT).
    """

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", "S", "K")}
    sizes: ClassVar[dict[str, str]] = {"C": "nc", "S": "max_length", "K": "nclass"}

    def __init__(
        self,
        imgH: int,
        nc: int,
        nclass: int,
        nh: int,
        BidirDecoder: bool = False,
        max_length: int = 20,
    ) -> None:
        super().__init__()
        if imgH not in ASRN_HEIGHTS:
            raise ValueError(f"CustomASRNModel: imgH must be one of {ASRN_HEIGHTS}, got {imgH}")
        if max_length <= 0:
            raise ValueError(f"CustomASRNModel: max_length must be positive, got {max_length}")
        self.max_length = max_length
        self.asrn = ASRN(nc, nclass, nh, BidirDecoder)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        features = self.asrn.cnn(inputs["images"])
        if features.size(2) != 1:
            raise ValueError(f"the height of the ResNet features must be 1, got {features.size(2)}")
        feats = self.asrn.rnn(features.squeeze(2).permute(2, 0, 1))  # (T, B, nh)
        decoder = self.asrn.attentionL2R if self.asrn.BidirDecoder else self.asrn.attention
        return {"logits": decoder.decode(feats, self.max_length)}
