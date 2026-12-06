"""Thin-plate spline (TPS) rectification of deep-text-recognition-benchmark.

Source: DTR `models/transformation/tps.py` (Apache-2.0), from
clovaai/deep-text-recognition-benchmark (Apache-2.0, Copyright (c) 2019-present NAVER Corp.).

Built on: torch (`grid_sample`), numpy (the fixed TPS matrices).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
import torch
from torch import nn
from torch.nn import functional

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor


class LocalizationNetwork(nn.Module):
    """Predicts the `F` fiducial points `C'` of the input image, in [-1, 1]."""

    def __init__(self, F: int, I_channel_num: int) -> None:
        super().__init__()
        self.F = F
        self.conv = nn.Sequential(
            nn.Conv2d(I_channel_num, 64, 3, 1, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, 1, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, 1, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(256, 512, 3, 1, 1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.localization_fc1 = nn.Sequential(nn.Linear(512, 256), nn.ReLU(True))
        self.localization_fc2 = nn.Linear(256, F * 2)
        # Initialised to the identity transformation: zero weights, the fiducial points as bias.
        nn.init.zeros_(self.localization_fc2.weight)
        half = F // 2
        x = np.linspace(-1.0, 1.0, half)
        top = np.stack([x, np.linspace(0.0, -1.0, num=half)], axis=1)
        bottom = np.stack([x, np.linspace(1.0, 0.0, num=half)], axis=1)
        bias = np.concatenate([top, bottom], axis=0)
        with torch.no_grad():
            self.localization_fc2.bias.copy_(torch.tensor(bias, dtype=torch.float32).view(-1))

    def forward(self, batch_I: torch.Tensor) -> torch.Tensor:
        batch_size = batch_I.size(0)
        features = self.conv(batch_I).view(batch_size, -1)
        return self.localization_fc2(self.localization_fc1(features)).view(batch_size, self.F, 2)


class GridGenerator(nn.Module):
    """Sampling grid `P'` of the rectified image from the fiducial points `C'`.

    `inv_delta_C` and `P_hat` are fixed and computed in float64 with numpy, then stored as
    float32 buffers (saved with the weights, as in DTR).
    """

    def __init__(self, F: int, I_r_size: Sequence[int]) -> None:
        super().__init__()
        self.eps = 1e-6
        self.I_r_height, self.I_r_width = int(I_r_size[0]), int(I_r_size[1])
        self.F = F
        C = self._build_C(F)
        P = self._build_P(self.I_r_width, self.I_r_height)
        inv_delta_C = torch.tensor(self._build_inv_delta_C(F, C)).float()
        P_hat = torch.tensor(self._build_P_hat(F, C, P)).float()
        self.register_buffer("inv_delta_C", inv_delta_C)
        self.register_buffer("P_hat", P_hat)

    @staticmethod
    def _build_C(F: int) -> np.ndarray:
        x = np.linspace(-1.0, 1.0, F // 2)
        top = np.stack([x, -1 * np.ones(F // 2)], axis=1)
        bottom = np.stack([x, np.ones(F // 2)], axis=1)
        return np.concatenate([top, bottom], axis=0)

    @staticmethod
    def _build_inv_delta_C(F: int, C: np.ndarray) -> np.ndarray:
        hat_C = np.zeros((F, F), dtype=float)
        for i in range(F):
            for j in range(i, F):
                r = np.linalg.norm(C[i] - C[j])
                hat_C[i, j] = r
                hat_C[j, i] = r
        np.fill_diagonal(hat_C, 1)
        hat_C = (hat_C**2) * np.log(hat_C)
        delta_C = np.concatenate(
            [
                np.concatenate([np.ones((F, 1)), C, hat_C], axis=1),
                np.concatenate([np.zeros((2, 3)), np.transpose(C)], axis=1),
                np.concatenate([np.zeros((1, 3)), np.ones((1, F))], axis=1),
            ],
            axis=0,
        )
        return np.linalg.inv(delta_C)

    @staticmethod
    def _build_P(I_r_width: int, I_r_height: int) -> np.ndarray:
        grid_x = (np.arange(-I_r_width, I_r_width, 2) + 1.0) / I_r_width
        grid_y = (np.arange(-I_r_height, I_r_height, 2) + 1.0) / I_r_height
        P = np.stack(np.meshgrid(grid_x, grid_y), axis=2)
        return P.reshape([-1, 2])

    def _build_P_hat(self, F: int, C: np.ndarray, P: np.ndarray) -> np.ndarray:
        n = P.shape[0]
        P_diff = np.tile(np.expand_dims(P, axis=1), (1, F, 1)) - np.expand_dims(C, axis=0)
        rbf_norm = np.linalg.norm(P_diff, ord=2, axis=2, keepdims=False)
        rbf = np.multiply(np.square(rbf_norm), np.log(rbf_norm + self.eps))
        return np.concatenate([np.ones((n, 1)), P, rbf], axis=1)

    def build_P_prime(self, batch_C_prime: torch.Tensor) -> torch.Tensor:
        batch_size = batch_C_prime.size(0)
        inv_delta_C: torch.Tensor = self.inv_delta_C  # type: ignore[assignment]
        P_hat: torch.Tensor = self.P_hat  # type: ignore[assignment]
        zeros = batch_C_prime.new_zeros(batch_size, 3, 2)
        batch_T = torch.bmm(
            inv_delta_C.repeat(batch_size, 1, 1), torch.cat((batch_C_prime, zeros), dim=1)
        )
        return torch.bmm(P_hat.repeat(batch_size, 1, 1), batch_T)


@register_node("str.TPSModel@1", roles={"transformation": "tps"})
class TPSModel(Node):
    """TPS spatial transformer network (RARE), as in deep-text-recognition-benchmark.

    `F` fiducial points; the output has the size `I_r_size` (height, width) and the channels
    of the input. `I_size` is accepted for compatibility with DTR configurations and is not
    used (as in DTR). DTR's `ASTER` variant is not ported.

    Source: DTR `TPSModel` (Apache-2.0), from clovaai/deep-text-recognition-benchmark
    (Apache-2.0).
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
        self.LocalizationNetwork = LocalizationNetwork(F, I_channel_num)
        self.GridGenerator = GridGenerator(F, self.I_r_size)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        batch_I: torch.Tensor = inputs["images"]
        batch_C_prime = self.LocalizationNetwork(batch_I)
        P_prime = self.GridGenerator.build_P_prime(batch_C_prime)
        grid = P_prime.reshape([P_prime.size(0), self.I_r_size[0], self.I_r_size[1], 2])
        out = functional.grid_sample(batch_I, grid, padding_mode="border", align_corners=True)
        return {"images": out}
