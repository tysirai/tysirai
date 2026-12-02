"""LMIM: the ViT encoder of the LMIM STR model.

This module is written here, not ported. DTR's `MAEEncoderModel` follows the encoder of
facebookresearch/mae (CC BY-NC 4.0, non-commercial) as used by zhangyifei01/LMIM (no
license); neither is copied. The encoder is the standard ViT encoder (Dosovitskiy et al.,
"An Image is Worth 16x16 Words", ICLR 2021) built from timm's `PatchEmbed` and `Block`
(Apache-2.0), with a class token and a fixed 2D sine-cosine position embedding computed with
timm. The parameter names follow the published checkpoint `Bekhouche/LMIM-STR`.

Built on: torch, timm (`PatchEmbed`, `Block`, `build_sincos2d_pos_embed`).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import Any, ClassVar

import torch
from torch import nn

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor


def _timm() -> Any:
    """timm's vision transformer parts, imported on first use."""
    try:
        from timm.layers import pos_embed_sincos
        from timm.models import vision_transformer
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("str.MAEEncoderModel needs timm: pip install 'tysirai[vision]'") from exc
    return vision_transformer, pos_embed_sincos


def sincos_pos_embed(embed_dim: int, grid: tuple[int, int]) -> torch.Tensor:
    """Fixed 2D sine-cosine position embedding `(1, 1 + h * w, embed_dim)`, zero for the class
    token. Patches are in row order; the features are `[sin x, cos x, sin y, cos y]`, each a
    quarter of `embed_dim`, with the frequencies `1 / 10000^(i / (embed_dim / 4))`, which is
    the layout of the LMIM checkpoint. Computed with timm, whose layout is
    `[sin y, sin x, cos y, cos x]`."""
    if embed_dim % 4:
        raise ValueError(f"embed_dim must be a multiple of 4, got {embed_dim}")
    _, pos = _timm()
    table = pos.build_sincos2d_pos_embed(list(grid), dim=embed_dim, temperature=10000.0)
    sin_y, sin_x, cos_y, cos_x = table.chunk(4, dim=1)
    table = torch.cat([sin_x, cos_x, sin_y, cos_y], dim=1)
    return torch.cat([table.new_zeros(1, embed_dim), table], dim=0).unsqueeze(0)


@register_node("str.MAEEncoderModel@1")
class MAEEncoderModel(Node):
    """ViT encoder: patches of `patch_size` embedded to `embed_dim` (`patch_embed`), plus the
    fixed position embedding (`pos_embed`, saved with the weights); a class token
    (`cls_token` plus its position) in front; `depth` transformer blocks (`num_heads`,
    `mlp_ratio`, biased qkv); a final layer normalization of epsilon `norm_layer_eps`.

    Outputs `features (B, 1 + h * w, embed_dim)`, the class token first. `mask` and
    `ids_restore` belong to masked pre-training and are always `None` in inference (as in
    DTR, which never masked at evaluation); random masking is not ported.

    Written from the ViT definition with timm, not copied from MAE or LMIM (see the module
    docstring).
    """

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", "C", "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {
        "features": Tensor("B", "T", "D", semantic="features"),
        "mask": Tensor("B", "T", optional=True),
        "ids_restore": Tensor("B", "T", optional=True),
    }
    sizes: ClassVar[dict[str, str]] = {"C": "in_chans", "D": "embed_dim"}

    def __init__(
        self,
        img_size: Sequence[int] = (32, 128),
        patch_size: int = 4,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        norm_layer_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        vit, _ = _timm()
        size = (int(img_size[0]), int(img_size[1]))
        norm_layer = partial(nn.LayerNorm, eps=norm_layer_eps)
        self.patch_embed = vit.PatchEmbed(size, patch_size, in_chans, embed_dim)
        grid = (size[0] // patch_size, size[1] // patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(sincos_pos_embed(embed_dim, grid), requires_grad=False)
        self.blocks = nn.ModuleList(
            vit.Block(embed_dim, num_heads, mlp_ratio, qkv_bias=True, norm_layer=norm_layer)
            for _ in range(depth)
        )
        self.norm = norm_layer(embed_dim)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = self.patch_embed(inputs["images"]) + self.pos_embed[:, 1:, :]
        cls = (self.cls_token + self.pos_embed[:, :1, :]).expand(x.shape[0], -1, -1)
        x = torch.cat((cls, x), dim=1)
        for block in self.blocks:
            x = block(x)
        return {"features": self.norm(x), "mask": None, "ids_restore": None}
