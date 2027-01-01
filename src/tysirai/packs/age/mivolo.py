"""MiVOLO, the multi-input age and gender transformer of Kuprashevich and Tolstykh, as an age node.

The network is ported from WildChlamydia/MiVOLO (Apache-2.0, `mivolo/model/mivolo_model.py` and
`mivolo/model/cross_bottleneck_attn.py`, commit 37475e3f): a VOLO of timm whose patch embedding
reads a face crop and a person crop with two stems and fuses them with a cross bottleneck
attention. Only the forward pass of inference is kept.

`age.MiVOLO@1` loads the weights of a repository at a pinned commit (`iitolstykh/mivolo_v2`,
CC BY-NC 4.0: non-commercial use only) and keeps them out of the graph, so the model folder of
TysirAI holds no copy of them. It gets the aligned face crops of the protocol prefix; the
person crop is left out, given as the zero image that the original preprocessing uses for a
missing crop.

Preprocessing as the original `prepare_classification_images`: each face is resized to the
input size (a square crop needs no letterbox padding) with OpenCV's bilinear `resize`, scaled
to [0, 1] and normalized with the ImageNet mean and standard deviation.

Built on: timm (VOLO, PosEmbedRel, Mlp), torch, OpenCV, safetensors, huggingface_hub.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch
from torch import nn

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.hosts.pinned import fetch_hub

__all__ = ["MIVOLO_REPOSITORY", "MIVOLO_REVISION", "CrossBottleneckAttn", "MiVOLO", "MiVOLONet"]

MIVOLO_REPOSITORY = "iitolstykh/mivolo_v2"
MIVOLO_REVISION = "e8bdd8aec21ae468cbfe73b41f52550105ad8fbf"
MIVOLO_SHA256 = "96efb47051c038ebeec74b73b4253c5fd000433e5afcab7deee0bd8f3fa7bf18"
"""Of `model.safetensors` at that commit. Here and not an argument of the node, so the released
graphs stay as they are; the file of another repository or commit is not checked."""
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
VARIANTS: dict[str, dict[str, Any]] = {
    "mivolo_d1_384": {
        "layers": (4, 4, 8, 2),
        "embed_dims": (192, 384, 384, 384),
        "num_heads": (6, 12, 12, 12),
        "img_size": 384,
    }
}


class CrossBottleneckAttn(nn.Module):
    """Attention of the face tokens to the person tokens and back, then a norm and an MLP."""

    def __init__(self, dim: int, dim_out: int, feat_size: tuple[int, int], num_heads: int = 1):
        super().__init__()
        from timm.layers import Mlp, make_divisible
        from timm.layers.bottleneck_attn import PosEmbedRel

        self.num_heads = num_heads
        self.dim_head_qk = make_divisible(dim_out, divisor=8) // num_heads
        self.dim_head_v = dim_out // num_heads
        self.dim_out_qk = num_heads * self.dim_head_qk
        self.dim_out_v = num_heads * self.dim_head_v
        self.scale = self.dim_head_qk**-0.5
        self.qkv_f = nn.Conv2d(dim, self.dim_out_qk * 2 + self.dim_out_v, 1, bias=False)
        self.qkv_p = nn.Conv2d(dim, self.dim_out_qk * 2 + self.dim_out_v, 1, bias=False)
        self.pos_embed = PosEmbedRel(feat_size, dim_head=self.dim_head_qk, scale=self.scale)
        self.norm = nn.LayerNorm([self.dim_out_v * 2, *feat_size])
        self.mlp = Mlp(
            in_features=self.dim_out_v * 2,
            hidden_features=dim * 4,
            act_layer=nn.GELU,
            out_features=dim_out,
            use_conv=True,
        )

    def _qkv(self, x: torch.Tensor, conv: nn.Module) -> tuple[torch.Tensor, ...]:
        b = x.shape[0]
        q, k, v = torch.split(conv(x), [self.dim_out_qk, self.dim_out_qk, self.dim_out_v], dim=1)
        q = q.reshape(b * self.num_heads, self.dim_head_qk, -1).transpose(-1, -2)
        k = k.reshape(b * self.num_heads, self.dim_head_qk, -1)
        v = v.reshape(b * self.num_heads, self.dim_head_v, -1).transpose(-1, -2)
        return q, k, v

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, shape: Any) -> Any:
        b, _, h, w = shape
        attn = ((q @ k) * self.scale + self.pos_embed(q)).softmax(dim=-1)
        return (attn @ v).transpose(-1, -2).reshape(b, self.dim_out_v, h, w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        half = x.shape[1] // 2
        q_f, k_f, v_f = self._qkv(x[:, :half], self.qkv_f)
        q_p, k_p, v_p = self._qkv(x[:, half:], self.qkv_p)
        out_f = self._attend(q_f, k_p, v_p, x.shape)  # person to face
        out_p = self._attend(q_p, k_f, v_f, x.shape)  # face to person
        return self.mlp(self.norm(torch.cat((out_f, out_p), dim=1)))


def _stem(in_chans: int, hidden: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i, (kernel, stride) in enumerate([(7, 2), (3, 1), (3, 1)]):
        conv = nn.Conv2d(
            in_chans if i == 0 else hidden, hidden, kernel, stride, kernel // 2, bias=False
        )
        layers += [conv, nn.BatchNorm2d(hidden), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class _PatchEmbed(nn.Module):
    """Two stems and projections (face, person), fused by the cross bottleneck attention."""

    def __init__(self, img_size: int, patch_size: int, hidden_dim: int, embed_dim: int):
        super().__init__()
        self.conv1 = _stem(3, hidden_dim)
        self.conv2 = _stem(3, hidden_dim)
        step = patch_size // 2  # the stems have stride 2
        self.proj1 = nn.Conv2d(hidden_dim, embed_dim, kernel_size=step, stride=step)
        self.proj2 = nn.Conv2d(hidden_dim, embed_dim, kernel_size=step, stride=step)
        side = ((img_size + 1) // 2) // step
        self.map = CrossBottleneckAttn(embed_dim, embed_dim, feat_size=(side, side))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        faces = self.proj1(self.conv1(x[:, :3]))
        persons = self.proj2(self.conv2(x[:, 3:]))
        return self.map(torch.cat([faces, persons], dim=1))


def _volo() -> type[nn.Module]:
    from timm.models.volo import VOLO

    return VOLO


class MiVOLONet(nn.Module):
    """The MiVOLO network (6 input channels: face then person); outputs the head values."""

    def __init__(self, variant: str = "mivolo_d1_384", num_classes: int = 3) -> None:
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; known: {sorted(VARIANTS)}")
        spec = VARIANTS[variant]
        net = _volo()(
            layers=list(spec["layers"]),
            img_size=spec["img_size"],
            in_chans=3,
            num_classes=num_classes,
            embed_dims=list(spec["embed_dims"]),
            num_heads=list(spec["num_heads"]),
        )
        net.patch_embed = _PatchEmbed(spec["img_size"], 8, 64, spec["embed_dims"][0])
        self.net = net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        net: Any = self.net
        x = net.patch_embed(x).permute(0, 2, 3, 1)  # B, H, W, C
        x = net.forward_tokens(x)
        if net.post_network is not None:
            x = net.forward_cls(x)
        x = net.norm(x)
        out = net.head(x[:, 0])
        if net.aux_head is not None:  # token labeling: the best token of each class
            out = out + 0.5 * net.aux_head(x[:, 1:]).max(1)[0]
        return out


@register_node("age.MiVOLO@1", roles={"backbone": "vit", "head": "regression"}, method="mivolo")
class MiVOLO(Node):
    """Age in years from aligned face crops, with the weights of a MiVOLO repository.

    `model` and `revision` name the repository and its commit (full SHA); `config` holds the
    age scale of that checkpoint (`min_age`, `max_age`, `avg_age`, `num_classes_gender`).
    `dtype` is the dtype of the network on the device.
    """

    fetches: ClassVar[bool] = True  # loads files of a repository by itself
    kind: ClassVar[str] = "external"
    anchor: torch.Tensor
    inputs: ClassVar[dict[str, Port]] = {"faces": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"years": Tensor("B", semantic="age.real")}
    rowwise: ClassVar[bool] = True  # eval mode: each face on its own (a BATCH link may group)

    def __init__(
        self,
        model: str = MIVOLO_REPOSITORY,
        revision: str = MIVOLO_REVISION,
        variant: str = "mivolo_d1_384",
        min_age: float = 0.0,
        max_age: float = 122.0,
        avg_age: float = 61.0,
        num_classes_gender: int = 2,
        dtype: str = "float32",
    ) -> None:
        super().__init__()
        if not _COMMIT.match(revision):
            raise ValueError(f"revision must be a full commit SHA, got {revision!r}")
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; known: {sorted(VARIANTS)}")
        if dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError(f"unknown dtype {dtype!r}")
        self.model_id, self.revision, self.variant = model, revision, variant
        self.min_age, self.max_age, self.avg_age = min_age, max_age, avg_age
        self.num_classes_gender = num_classes_gender
        self.dtype = dtype
        self.register_buffer("anchor", torch.empty(0), persistent=False)  # follows .to(device)
        self._loaded: MiVOLONet | None = None  # kept out of the modules: not saved

    def load(self) -> MiVOLONet:
        """The network with the weights of the repository, built once, on the node's device."""
        if self._loaded is None:
            from huggingface_hub import hf_hub_download
            from safetensors.torch import load_file

            path: str | Path
            if (self.model_id, self.revision) == (MIVOLO_REPOSITORY, MIVOLO_REVISION):
                path = fetch_hub(self.model_id, self.revision, "model.safetensors", MIVOLO_SHA256)
            else:
                path = hf_hub_download(self.model_id, "model.safetensors", revision=self.revision)
            weights = load_file(path)
            prefix = "mivolo.model."
            state = {
                k[len(prefix) :]: v.float() for k, v in weights.items() if k.startswith(prefix)
            }
            with torch.inference_mode(False):
                net = MiVOLONet(self.variant, num_classes=self.num_classes_gender + 1)
                net.net.load_state_dict(state, strict=True)
            # not a submodule: the weights stay out of the state dict and the model folder
            object.__setattr__(self, "_loaded", net.eval())
        loaded = self._loaded
        assert loaded is not None
        dtype = getattr(torch, self.dtype)
        first = next(loaded.parameters())
        if first.device != self.anchor.device or first.dtype != dtype:
            loaded.to(self.anchor.device, dtype)
        return loaded

    def external_size(self) -> dict[str, int]:
        net = self.load()
        return {
            "parameters": sum(p.numel() for p in net.parameters()),
            "weights_bytes": sum(t.numel() * t.element_size() for t in net.state_dict().values()),
        }

    def preprocess(self, faces: torch.Tensor) -> torch.Tensor:
        """Face crops (B, 3, H, W) uint8 RGB to the 6-channel input: the faces resized and
        normalized, then the normalized zero image for the missing person crop."""
        import cv2

        size = VARIANTS[self.variant]["img_size"]
        mean = np.array(MEAN, dtype=np.float64)
        std = np.array(STD, dtype=np.float64)
        out = []
        for face in faces:
            img = face.permute(1, 2, 0).cpu().numpy()
            if img.shape[:2] != (size, size):
                h, w = img.shape[:2]
                r = min(size / h, size / w)
                new = round(w * r), round(h * r)
                img = cv2.resize(img, new, interpolation=cv2.INTER_LINEAR)
                dw, dh = (size - new[0]) / 2, (size - new[1]) / 2
                top, bottom = round(dh - 0.1), round(dh + 0.1)
                left, right = round(dw - 0.1), round(dw + 0.1)
                img = cv2.copyMakeBorder(
                    img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0)
                )
            arr = ((img / 255.0 - mean) / std).astype(np.float32).transpose(2, 0, 1)
            out.append(torch.from_numpy(np.ascontiguousarray(arr)))
        x = torch.stack(out)
        person = ((torch.zeros(3, size, size) - torch.tensor(MEAN)[:, None, None])
                  / torch.tensor(STD)[:, None, None])  # fmt: skip
        return torch.cat([x, person.expand(len(out), -1, -1, -1)], dim=1)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        if len(inputs["faces"]) == 0:  # a frame without a face (face.EveryFace@1)
            return {"years": torch.zeros(0, device=self.anchor.device)}
        net = self.load()
        x = self.preprocess(inputs["faces"]).to(self.anchor.device, getattr(torch, self.dtype))
        raw = net(x)[:, self.num_classes_gender :].float()
        years = raw[:, 0] * (self.max_age - self.min_age) + self.avg_age
        return {"years": years}
