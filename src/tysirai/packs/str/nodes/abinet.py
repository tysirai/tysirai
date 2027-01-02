"""ABINet: a vision model, a bidirectional cloze language model and a gated fusion, applied
iteratively.

Written here from the ABINet paper (Fang et al., "Read Like Humans: Autonomous,
Bidirectional and Iterative Language Modeling for Scene Text Recognition", CVPR 2021,
arXiv:2103.06495) and the parameter names and shapes of the ABINet checkpoint of the PARSeq
release (baudm/parseq v1.0.0). The ABINet sources of that release are under the license of
FangShancheng/ABINet, which is for non-commercial purposes, so they are not ported: the
remaining details were fixed by running the original model as a black box and comparing the
outputs of its modules (`scripts/str_original.py`, runner `abinet`). Section 3 of
docs/packs/str/index.md describes the method.

1. Vision model: a ResNet of 45 layers (stem and five stages of blocks of a 1x1 and a 3x3
   convolution), three Transformer encoder layers over its 8 x 32 features with a sinusoidal
   position encoding, and position attention: the queries are the encoded reading positions,
   the keys a small U-Net of the features, the values the features.
2. Language model (BCN): the character probabilities are projected to features; four layers of
   attention from the encoded reading positions to those features, where no position sees its
   own character and the positions after the predicted length are hidden.
3. Fusion: a gate `sigmoid(W [F_v, F_l])` mixes the vision and language features.

At test time the vision prediction is refined `iter_size` times: language model on the
softmax of the last prediction, then fusion with the vision features.

Built on: torch (`nn.TransformerEncoderLayer`, `nn.MultiheadAttention`).
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

import torch
from torch import Tensor as T
from torch import nn

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor


def position_table(length: int, d_model: int) -> T:
    """Sinusoidal position encoding `(length, 1, d_model)`: `sin` at even features, `cos` at
    odd ones, of `p / 10000^(2i / d)`."""
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    rate = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    table = torch.zeros(length, d_model)
    table[:, 0::2] = torch.sin(position * rate)
    table[:, 1::2] = torch.cos(position * rate)
    return table.unsqueeze(1)


class PositionEncoding(nn.Module):
    """Adds the stored table to a sequence-first input `(L, B, E)`."""

    def __init__(self, length: int, d_model: int) -> None:
        super().__init__()
        self.register_buffer("pe", position_table(length, d_model))

    def forward(self, x: T) -> T:
        pe: T = self.pe  # type: ignore[assignment]
        return x + pe[: x.shape[0]]


class Block(nn.Module):
    """A residual block of a 1x1 and a 3x3 convolution."""

    def __init__(self, inplanes: int, planes: int, stride: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample: nn.Module | None = None
        if stride != 1 or inplanes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes, 1, stride, bias=False), nn.BatchNorm2d(planes)
            )

    def forward(self, x: T) -> T:
        out = torch.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        shortcut = x if self.downsample is None else self.downsample(x)
        return torch.relu(out + shortcut)


class ResNet45(nn.Module):
    """Stem (3x3, 32 channels) and five stages of 3, 4, 6, 6, 3 blocks with 32 to 512 channels;
    the first and third stages halve the size: `(B, 3, 32, 128)` to `(B, 512, 8, 32)`."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        inplanes = 32
        for i, (planes, blocks, stride) in enumerate(
            [(32, 3, 2), (64, 4, 1), (128, 6, 2), (256, 6, 1), (512, 3, 1)], start=1
        ):
            layer = [Block(inplanes, planes, stride)]
            layer += [Block(planes, planes, 1) for _ in range(blocks - 1)]
            setattr(self, f"layer{i}", nn.Sequential(*layer))
            inplanes = planes

    def forward(self, x: T) -> T:
        x = torch.relu(self.bn1(self.conv1(x)))
        for i in range(1, 6):
            x = getattr(self, f"layer{i}")(x)
        return x


class Backbone(nn.Module):
    """ResNet45, then Transformer encoder layers over the flattened features."""

    def __init__(self, d_model: int, nhead: int, d_inner: int, layers: int) -> None:
        super().__init__()
        self.resnet = ResNet45()
        self.pos_encoder = PositionEncoding(8 * 32, d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_inner, dropout=0.0)
        self.transformer = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, images: T) -> T:
        f = self.resnet(images)
        b, c, h, w = f.shape
        seq = self.pos_encoder(f.flatten(2).permute(2, 0, 1))
        return self.transformer(seq).permute(1, 2, 0).reshape(b, c, h, w)


def _conv(cin: int, cout: int, stride: tuple[int, int]) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)
    )


class _Upsample(nn.Module):
    """Nearest upsampling to a fixed size (holds no parameters, so the indices of the
    decoder blocks match the checkpoint)."""

    def __init__(self, size: tuple[int, int]) -> None:
        super().__init__()
        self.size = size

    def forward(self, x: T) -> T:
        return nn.functional.interpolate(x, size=self.size, mode="nearest")


class PositionAttention(nn.Module):
    """Position attention: queries from the reading positions, keys from a U-Net of four
    down and four up blocks over the features, values the features."""

    def __init__(self, max_length: int, d_model: int, channels: int = 64) -> None:
        super().__init__()
        strides = [(1, 2), (2, 2), (2, 2), (2, 2)]
        self.k_encoder = nn.Sequential(
            *[_conv(d_model if i == 0 else channels, channels, s) for i, s in enumerate(strides)]
        )
        sizes = [(2, 4), (4, 8), (8, 16), (8, 32)]
        self.k_decoder = nn.Sequential(
            *[
                nn.Sequential(
                    _Upsample(size), *_conv(channels, d_model if i == 3 else channels, (1, 1))
                )
                for i, size in enumerate(sizes)
            ]
        )
        self.pos_encoder = PositionEncoding(max_length, d_model)
        self.project = nn.Linear(d_model, d_model)
        self.max_length = max_length

    def forward(self, x: T) -> tuple[T, T]:
        b, c, h, w = x.shape
        k, skips = x, []
        for block in self.k_encoder:
            k = block(k)
            skips.append(k)
        for i, block in enumerate(self.k_decoder):
            k = block(k)
            if i < len(self.k_decoder) - 1:
                k = k + skips[-2 - i]
        zeros = x.new_zeros(self.max_length, b, c)
        q = self.project(self.pos_encoder(zeros).transpose(0, 1))
        scores = torch.softmax(torch.bmm(q, k.flatten(2)) / c**0.5, dim=-1)
        features = torch.bmm(scores, x.flatten(2).transpose(1, 2))
        return features, scores.view(b, -1, h, w)


class Vision(nn.Module):
    def __init__(self, max_length: int, num_classes: int, d_model: int, nhead: int,
                 d_inner: int, layers: int) -> None:  # fmt: skip
        super().__init__()
        self.backbone = Backbone(d_model, nhead, d_inner, layers)
        self.attention = PositionAttention(max_length, d_model)
        self.cls = nn.Linear(d_model, num_classes)

    def forward(self, images: T) -> tuple[T, T]:
        features, _ = self.attention(self.backbone(images))
        return features, self.cls(features)


class LanguageLayer(nn.Module):
    """Attention from the queries to the character features (no self-attention), then a
    feed-forward block; each followed by a residual and a LayerNorm (post-norm)."""

    def __init__(self, d_model: int, nhead: int, d_inner: int) -> None:
        super().__init__()
        self.multihead_attn = nn.MultiheadAttention(d_model, nhead)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_inner)
        self.linear2 = nn.Linear(d_inner, d_model)
        self.norm3 = nn.LayerNorm(d_model)

    def forward(self, q: T, memory: T, mask: T, padding: T) -> T:
        att = self.multihead_attn(
            q, memory, memory, attn_mask=mask, key_padding_mask=padding, need_weights=False
        )[0]
        q = self.norm2(q + att)
        return self.norm3(q + self.linear2(torch.relu(self.linear1(q))))


class _Layers(nn.Module):
    def __init__(self, layers: int, d_model: int, nhead: int, d_inner: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(LanguageLayer(d_model, nhead, d_inner) for _ in range(layers))


class Language(nn.Module):
    """The bidirectional cloze network (BCN)."""

    def __init__(self, max_length: int, num_classes: int, d_model: int, nhead: int,
                 d_inner: int, layers: int) -> None:  # fmt: skip
        super().__init__()
        self.proj = nn.Linear(num_classes, d_model, bias=False)
        self.token_encoder = PositionEncoding(max_length, d_model)
        self.pos_encoder = PositionEncoding(max_length, d_model)
        self.model = _Layers(layers, d_model, nhead, d_inner)
        self.cls = nn.Linear(d_model, num_classes)
        self.max_length = max_length

    def forward(self, probs: T, lengths: T) -> tuple[T, T]:
        b, n = probs.shape[0], self.max_length
        memory = self.token_encoder(self.proj(probs).transpose(0, 1))
        padding = torch.arange(n, device=probs.device)[None] >= lengths[:, None]
        # a float mask, so the padding (bool) and the location mask are of the same kind
        padding_f = torch.zeros(b, n, device=probs.device).masked_fill(padding, float("-inf"))
        # not `fill_diagonal_`, which has no ONNX operator
        diagonal = torch.eye(n, dtype=torch.bool, device=probs.device)
        location = torch.zeros(n, n, device=probs.device).masked_fill(diagonal, float("-inf"))
        q = self.pos_encoder(probs.new_zeros(n, b, memory.shape[-1]))
        for layer in self.model.layers:
            q = layer(q, memory, location, padding_f)
        features = q.transpose(0, 1)
        return features, self.cls(features)


class Alignment(nn.Module):
    """The gated fusion of the language and vision features."""

    def __init__(self, num_classes: int, d_model: int) -> None:
        super().__init__()
        self.w_att = nn.Linear(2 * d_model, d_model)
        self.cls = nn.Linear(d_model, num_classes)

    def forward(self, language: T, vision: T) -> T:
        gate = torch.sigmoid(self.w_att(torch.cat([language, vision], dim=2)))
        return self.cls(gate * vision + (1 - gate) * language)


@register_node(
    "str.ABINetModel@1",
    roles={"backbone": "resnet", "sequence": "transformer_encoder", "prediction": "parallel_lm"},
    method="abinet",
)
class ABINetModel(Node):
    """ABINet: images `(B, 3, 32, 128)` in [-1, 1] to the logits of the last fusion
    `(B, max_length, num_classes)`. The defaults are the ABINet of the PARSeq release (95
    classes: the end, class 0, and 94 characters, read with `str.PARSeqTokenizer@1`)."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", "T", "K")}

    def __init__(
        self,
        num_classes: int = 95,
        max_length: int = 26,
        d_model: int = 512,
        nhead: int = 8,
        d_inner: int = 2048,
        vision_layers: int = 3,
        language_layers: int = 4,
        iter_size: int = 3,
        eos_id: int = 0,
    ) -> None:
        super().__init__()
        if iter_size < 0 or max_length < 2:
            raise ValueError("iter_size must be >= 0 and max_length >= 2")
        if d_model != 512:  # the ResNet of the vision model gives 512 channels
            raise ValueError("d_model must be 512, the width of the ResNet")
        self.vision = Vision(max_length, num_classes, d_model, nhead, d_inner, vision_layers)
        self.language = Language(max_length, num_classes, d_model, nhead, d_inner, language_layers)
        self.alignment = Alignment(num_classes, d_model)
        self.iter_size, self.max_length, self.eos_id = iter_size, max_length, eos_id

    def lengths(self, logits: T) -> T:
        """The position of the first end plus one; the full length when there is none."""
        end = logits.argmax(-1) == self.eos_id
        first = (end.cumsum(-1) == 1) & end
        return torch.where(end.any(-1), first.int().argmax(-1) + 1, logits.shape[1])

    def forward(self, **inputs: Any) -> dict[str, Any]:
        features, logits = self.vision(inputs["images"])
        for _ in range(self.iter_size):
            lengths = self.lengths(logits).clamp(2, self.max_length)
            language, _ = self.language(torch.softmax(logits, dim=-1), lengths)
            logits = self.alignment(language, features)
        return {"logits": logits}
