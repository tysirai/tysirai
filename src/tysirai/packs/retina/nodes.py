"""Nodes of the retina pack: the encoders of color fundus photographs (#400).

1. `retina.FLAIRPreprocess@1`: images `(B, 3, H, W)` uint8 to the input of FLAIR (Silva-Rodriguez
   et al., Medical Image Analysis 2025): intensities in [0, 1], the longer side resized to `size`
   (bilinear, with antialiasing), then zeros padded to the right and the bottom up to
   `size x size`. No mean or standard deviation, as `FLAIRModel.preprocess_image` of the
   original code.
2. `retina.FLAIRVision@1`: the image encoder of FLAIR, a torchvision ResNet-50 without its
   classifier (2048 features), L2 normalized, a linear projection without bias to `dim`, L2
   normalized again. The weights are in the graph. The text encoder is left out.
3. `retina.RETFound@1`: a timm vision transformer with the weights of a RETFound checkpoint
   (Zhou et al., Nature 2023) in a Hub repository at a commit, checked against its SHA-256 and
   kept out of the graph: the weights are CC BY-NC 4.0, and the repositories are gated. UrFound
   (Yu et al., MICCAI 2024; MIT) saves its checkpoint in the same format and uses the same node.
   The checkpoint is read as the fine-tuning code of RETFound reads it (`main_finetune.py`): the
   state dict under `key` (`model` for the MAE checkpoints, `teacher` for DINOv2), the prefix
   `backbone.` removed, the keys `mlp.w12` and `mlp.w3` renamed to `mlp.fc1` and `mlp.fc2`, the
   position embedding interpolated (bicubic) to the grid of the network, the keys the network
   has not (the MAE decoder, the DINO heads) left out. The pooling is the one of the timm
   arguments: `global_pool: avg` is the mean of the patch tokens, then `fc_norm` (RETFound MAE
   with `global_pool`; the checkpoint has no `fc_norm`, so it keeps its initial values, weight
   one and bias zero, as at the start of fine-tuning); the default is the class token after the
   last norm (RETFound DINOv2).

Built on: torchvision (ResNet-50, resize), timm (the vision transformers), huggingface_hub
(through `tysirai.hosts.pinned`), torch.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor
from tysirai.nodes.hub import MAX_BIN, HubEncoder, timm_kwargs, timm_vit

__all__ = ["FLAIRPreprocess", "FLAIRVision", "RETFound"]


@register_node("retina.FLAIRPreprocess@1")
class FLAIRPreprocess(Node):
    """Images `(B, 3, H, W)` uint8 to pixels `(B, 3, size, size)` in [0, 1], zero padded."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "S", "S")}

    def __init__(self, size: int = 512) -> None:
        super().__init__()
        self.size = size

    def forward(self, **inputs: Any) -> dict[str, Any]:
        from torchvision.transforms import functional as F

        images = inputs["images"].float().div(255)
        height, width = images.shape[-2:]
        scale = max(height, width) / self.size
        # int() as the original code: the shorter side is rounded down
        resized = F.resize(images, [int(height / scale), int(width / scale)], antialias=True)
        pad = (0, self.size - resized.shape[-1], 0, self.size - resized.shape[-2])
        return {"pixels": torch.nn.functional.pad(resized, pad)}


@register_node("retina.FLAIRVision@1", roles={"backbone": "resnet"})
class FLAIRVision(Node):
    """The FLAIR image encoder; `features` is the normalized projected embedding `(B, dim)`."""

    inputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "F", semantic="features")}

    def __init__(self, dim: int = 512) -> None:
        super().__init__()
        from torchvision.models import resnet50

        self.net = resnet50(weights=None)
        self.net.fc = torch.nn.Identity()
        self.projection = torch.nn.Linear(2048, dim, bias=False)

    def forward(self, **inputs: Any) -> dict[str, Any]:
        x = torch.nn.functional.normalize(self.net(inputs["pixels"]), dim=-1)
        return {"features": torch.nn.functional.normalize(self.projection(x), dim=-1)}


_KEYS = ("model", "teacher")


@register_node("retina.RETFound@1", roles={"backbone": "vit"})
class RETFound(HubEncoder):
    """A timm vision transformer (`arch`, `args`) with the weights of the RETFound checkpoint
    `file` (`.pth`) of the Hub repository `model` at `revision`, under `key` of the checkpoint;
    `sha256` is the SHA-256 of the file. The features are float32 whatever the `dtype` of the
    autocast."""

    def __init__(
        self,
        model: str,
        revision: str,
        file: str,
        sha256: str,
        arch: str,
        key: str,
        args: dict[str, Any] | None = None,
        dtype: str = "float32",
    ) -> None:
        if not file.endswith(".pth"):
            raise ValueError(f"file must be a RETFound .pth checkpoint, not {file!r}")
        if key not in _KEYS:
            raise ValueError(f"key must be one of {list(_KEYS)}, not {key!r}")
        # HubEncoder takes .bin or .safetensors: a .pth is the same pickle format as .bin
        super().__init__(model, revision, file[: -len(".pth")] + ".bin", sha256, dtype)
        self.file, self.key = file, key
        self.arch, self.args = arch, dict(args or {})
        timm_kwargs(arch, self.args)  # checks the arguments now; the network is built by load

    def weights(self) -> dict[str, torch.Tensor]:
        """The state dict under `key`; the training arguments saved with the MAE checkpoints
        (`argparse.Namespace`) are read as empty stand-ins, never run."""
        from tysirai.hosts.pinned import fetch_hub
        from tysirai.models.safety import load_checkpoint

        path = fetch_hub(self.model_id, self.revision, self.file, self.sha256)
        return load_checkpoint(path, key=self.key, module=True, max_bytes=MAX_BIN)

    def original(self) -> dict[str, torch.Tensor]:
        return self.weights()

    def changes(
        self, original: dict[str, torch.Tensor]
    ) -> dict[str, tuple[str, Callable[[torch.Tensor], torch.Tensor]]]:
        net: Any = self.load()
        wanted = net.pos_embed.detach()
        name = next(k for k in original if _renamed(k) == "pos_embed")
        if original[name].shape == wanted.shape:
            return {}
        extra = int(wanted.shape[1] - net.patch_embed.num_patches)
        return {"pos_embed": (name, lambda saved: _pos_embed(saved, wanted, extra))}

    def build(self, weights: Any) -> torch.nn.Module:
        net = timm_vit(self.arch, self.args)
        net.load_state_dict(_converted(weights, net), strict=True)
        return net

    def forward(self, **inputs: Any) -> dict[str, Any]:
        net = self.load()
        with self.autocast():
            features = net(inputs["pixels"].to(self.anchor.device))  # num_classes=0: pooled
        return {"features": features.float()}


def _renamed(key: str) -> str:
    return (
        key.replace("backbone.", "").replace("mlp.w12.", "mlp.fc1.").replace("mlp.w3.", "mlp.fc2.")
    )


def _converted(weights: dict[str, torch.Tensor], net: torch.nn.Module) -> dict[str, torch.Tensor]:
    """The checkpoint keys of RETFound as the state dict of `net`, as `main_finetune.py`."""
    renamed = {_renamed(k): v for k, v in weights.items()}
    state = net.state_dict()
    out = {k: v for k, v in renamed.items() if k in state}
    missing = sorted(set(state) - set(out))
    if any(not k.startswith("fc_norm.") for k in missing):
        raise ValueError(f"the checkpoint has not the weights {missing} of the network")
    out.update({k: state[k] for k in missing})  # fc_norm: its initial values, as fine-tuning
    extra = state["pos_embed"].shape[1] - net.patch_embed.num_patches  # type: ignore[union-attr]
    out["pos_embed"] = _pos_embed(out["pos_embed"], state["pos_embed"], int(extra))
    return out


def _pos_embed(saved: torch.Tensor, wanted: torch.Tensor, extra: int) -> torch.Tensor:
    """`saved` interpolated to the shape of `wanted`, as `interpolate_pos_embed` of RETFound:
    the `extra` tokens (the class token) kept, the square grid resized bicubic without aligned
    corners."""
    if saved.shape == wanted.shape:
        return saved
    old, new = int((saved.shape[1] - extra) ** 0.5), int((wanted.shape[1] - extra) ** 0.5)
    if old * old + extra != saved.shape[1] or new * new + extra != wanted.shape[1]:
        raise ValueError(f"cannot resize the position embedding {tuple(saved.shape)}")
    grid = saved[:, extra:].reshape(1, old, old, -1).permute(0, 3, 1, 2)
    grid = torch.nn.functional.interpolate(
        grid.float(), size=(new, new), mode="bicubic", align_corners=False
    )
    return torch.cat([saved[:, :extra], grid.permute(0, 2, 3, 1).flatten(1, 2)], dim=1)
