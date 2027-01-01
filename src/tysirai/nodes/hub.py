"""Encoders shared by packs: timm vision transformers built from checked arguments, and the
base of an encoder whose weights are one pinned file of a Hub repository (used by the histo and
retina packs).

1. `timm_vit` builds a timm vision transformer without weights from an architecture name and
   the arguments of a timm `VisionTransformer`; `timm_kwargs` checks those arguments (no path,
   no Hub name, layers from a fixed set only), so a graph cannot import other code through them.
2. `pooled` gives the class token, or the class token and the mean of the patch tokens.
3. `HubEncoder` fetches the file at a commit, checks its SHA-256 and keeps it out of the graph.

Built on: timm, huggingface_hub (through `tysirai.hosts.pinned`), torch.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.types import Port, Tensor

__all__ = ["DTYPES", "MAX_BIN", "HubEncoder", "check_pool", "pooled", "timm_kwargs", "timm_vit"]


def _layers() -> dict[str, Any]:
    from timm.layers import SwiGLUPacked

    return {"SwiGLUPacked": SwiGLUPacked, "SiLU": torch.nn.SiLU, "GELU": torch.nn.GELU}


def check_pool(pool: str) -> str:
    if pool not in ("token", "token+mean"):
        raise ValueError(f"pool must be 'token' or 'token+mean', not {pool!r}")
    return pool


def timm_vit(model: str, args: dict[str, Any] | None) -> torch.nn.Module:
    """A timm vision transformer without weights, from an architecture name and the arguments
    of a timm `VisionTransformer` (the layer arguments name one of `_layers()`)."""
    import timm

    net: torch.nn.Module = timm.create_model(
        model, pretrained=False, num_classes=0, **timm_kwargs(model, args)
    )
    return net


def timm_kwargs(model: str, args: dict[str, Any] | None) -> dict[str, Any]:
    """The checked arguments of `timm_vit`, with the layers named by `args` resolved."""
    try:
        import timm  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("the timm encoders need timm: tysirai[vision]") from exc

    from inspect import signature

    from timm.models.vision_transformer import VisionTransformer

    if ":" in model:  # hf-hub:, local-dir: and the like fetch a config or weights
        raise ValueError(f"model must be a timm architecture name, not {model!r}")
    kwargs = dict(args or {})
    known = set(signature(VisionTransformer.__init__).parameters) - {"self"}
    if unknown := sorted(set(kwargs) - known):  # checkpoint_path and the like load files
        raise ValueError(f"args takes the arguments of a timm VisionTransformer, not {unknown}")
    layers = _layers()
    for key in ("mlp_layer", "act_layer"):
        if key in kwargs:
            if kwargs[key] not in layers:
                raise ValueError(f"{key} must be one of {sorted(layers)}, not {kwargs[key]!r}")
            kwargs[key] = layers[kwargs[key]]
    return kwargs


def pooled(net: torch.nn.Module, pixels: torch.Tensor, pool: str) -> torch.Tensor:
    tokens = net.forward_features(pixels)  # type: ignore[operator]
    if pool == "token":
        return tokens[:, 0]
    start = int(getattr(net, "num_prefix_tokens", 1))
    return torch.cat([tokens[:, 0], tokens[:, start:].mean(1)], dim=-1)


DTYPES = ("float32", "float16", "bfloat16")
MAX_BIN = 5 << 30  # the pickle checkpoints of H-optimus-0 and Prov-GigaPath are 4.5 GB


class HubEncoder(Node):
    """An encoder whose weights are one file of a Hub repository at a commit, checked against
    its SHA-256 and kept out of the graph: the model folder of TysirAI holds no copy of them,
    and a gated repository stays gated (each user accepts its terms on the Hub).

    `dtype` is the dtype of `torch.autocast` around the forward pass (`float16` or
    `bfloat16`: matrix products in that dtype, norms and softmax in float32, as the README of
    H-optimus-0 recommends), or `float32` for no autocast. The weights stay float32."""

    kind: ClassVar[str] = "external"
    fetches: ClassVar[bool] = True  # loads files of a repository by itself
    anchor: torch.Tensor
    inputs: ClassVar[dict[str, Port]] = {"pixels": Tensor("B", 3, "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"features": Tensor("B", "F", semantic="features")}

    def __init__(self, model: str, revision: str, file: str, sha256: str, dtype: str) -> None:
        super().__init__()
        if dtype not in DTYPES:
            raise ValueError(f"dtype must be one of {list(DTYPES)}, not {dtype!r}")
        if "/" in file or "\\" in file or not file.endswith((".safetensors", ".bin")):
            raise ValueError(f"file must be a .safetensors or .bin file at the top, not {file!r}")
        self.model_id, self.revision, self.file = model, revision, file
        self.sha256, self.dtype = sha256, dtype
        self.register_buffer("anchor", torch.empty(0), persistent=False)  # follows .to(device)
        self._loaded: torch.nn.Module | None = None  # kept out of the modules: not saved

    def build(self, weights: Any) -> torch.nn.Module:  # pragma: no cover - abstract
        """The network with `weights`, the result of `weights()`."""
        raise NotImplementedError

    def weights(self) -> dict[str, torch.Tensor]:
        """The state dict of the pinned file, read by the shared checkpoint loader (for a
        `.bin` file: its torch version gate and its pickle scan)."""
        from tysirai.hosts.pinned import fetch_hub
        from tysirai.models.safety import load_checkpoint

        path = fetch_hub(self.model_id, self.revision, self.file, self.sha256)
        return load_checkpoint(path, max_bytes=MAX_BIN)

    def original(self) -> dict[str, torch.Tensor]:
        """The tensors of the pinned file as it has them, under their names in it."""
        from tysirai.hosts.pinned import fetch_hub
        from tysirai.models.safety import load_checkpoint

        path = fetch_hub(self.model_id, self.revision, self.file, self.sha256)
        return load_checkpoint(path, max_bytes=MAX_BIN)

    def changes(
        self, original: dict[str, torch.Tensor]
    ) -> dict[str, tuple[str, Callable[[torch.Tensor], torch.Tensor]]]:
        """The tensors of the network that `build` computes from one of the file: the name in the
        network, the name in the file and the function. A tensor with another name or dtype is
        none of them."""
        return {}

    def load(self) -> torch.nn.Module:
        """The network with the pinned weights, built once, on the node's device."""
        if self._loaded is None:
            with torch.inference_mode(False):
                net = self.build(self.weights())
            object.__setattr__(self, "_loaded", net.float().eval())
        loaded = self._loaded
        assert loaded is not None
        if next(loaded.parameters()).device != self.anchor.device:
            loaded.to(self.anchor.device)
        return loaded

    def autocast(self) -> Any:
        """`torch.autocast` in `dtype` on the node's device, off for `float32`."""
        dtype = getattr(torch, self.dtype)
        return torch.autocast(
            self.anchor.device.type, dtype=dtype, enabled=dtype is not torch.float32
        )

    def external_size(self) -> dict[str, int]:
        net = self.load()
        return {
            "parameters": sum(p.numel() for p in net.parameters()),
            "weights_bytes": sum(t.numel() * t.element_size() for t in net.state_dict().values()),
        }
