"""Face image quality and face recognition (face demo, step D6; TYSIR.md decisions 41 and 42).

`face.EDifFIQA@1` scores the quality of an aligned 112 x 112 face (eDifFIQA(T), Babnik et
al., IEEE TBIOM 2024), with the ONNX file of the OpenCV Zoo (CC BY 4.0) through OpenCV.

`face.AdaFace@1` gives the embedding of an aligned 112 x 112 face with an IResNet of CVLface
(AdaFace, Kim et al., CVPR 2022). The network is ported from CVLface
(`models/iresnet/model.py`, MIT) and loads `model.safetensors` of the model repository at a
pinned commit; the pickle files of the repository are never read. The weights are trained on
WebFace4M and are for non-commercial research only (decision 42).

`face.Gallery@1` and `face.Gallery@2` match embeddings to a gallery given at run time
(`set_gallery`). Without a gallery it matches nothing: identity is an output only when a
gallery is supplied (Appendix A.8, item 7). The gallery is never saved with the model.
`set_gallery` replaces the names and the embeddings in one assignment, so a call running in
another thread (the stream executor) sees the old gallery or the new one, never a mix.

Built on: OpenCV (opencv-python-headless), safetensors, huggingface_hub, torch.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch
from torch import nn

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, register_tag
from tysirai.hosts.pinned import fetch_hub, fetch_pinned
from tysirai.packs.face.nodes import YUNET_REPOSITORY, YUNET_REVISION

QUALITY = register_tag("face.quality")
GENERATION = register_tag("id.gallery")

EDIFFIQA_FILE = "models/face_image_quality_assessment_ediffiqa/ediffiqa_tiny_jun2024.onnx"
EDIFFIQA_SHA256 = "9426c899cc0f01665240cb7d9e7f98e18e24e456c178326c771a43da289bfc6a"
"""eDifFIQA(T) of opencv/opencv_zoo (CC BY 4.0), 7,272,678 bytes, at the commit of YuNet."""

ADAFACE_REPOSITORY = "minchul/cvlface_adaface_ir101_webface4m"
ADAFACE_REVISION = "f2b38d9e24bfe301490d8dd081d8924b102333dd"
ADAFACE_SHA256 = "21adb6220e8799a0e658f16946df9649c7269f432fe9810a7b9c4ad1241080a8"
"""AdaFace IR-101 trained on WebFace4M (CVLface), `model.safetensors`, 260,980,552 bytes."""

UNITS = {18: (2, 2, 2, 2), 50: (3, 4, 14, 3), 100: (3, 13, 30, 3)}
"""Units per stage of the IResNets of CVLface (`get_blocks`); IR-101 has 100 layers there."""

_FACES = Tensor("B", 3, 112, 112, dtype="uint8", semantic="face")
_EMBEDDING = Tensor("B", "D", semantic="face.embedding")

__all__ = [
    "ADAFACE_REPOSITORY",
    "ADAFACE_REVISION",
    "ADAFACE_SHA256",
    "EDIFFIQA_FILE",
    "EDIFFIQA_SHA256",
    "QUALITY",
    "AdaFace",
    "EDifFIQA",
    "Gallery",
    "IResNet",
]


def _unit_input(faces: torch.Tensor) -> torch.Tensor:
    """uint8 RGB faces to floats in [-1, 1] (mean 0.5, std 0.5), as both models expect."""
    return faces.float() / 127.5 - 1.0


@register_node("face.EDifFIQA@1")
class EDifFIQA(Node):
    """The quality of each aligned face; higher is better (above 0.5 for most LFW images,
    per the OpenCV Zoo)."""

    kind: ClassVar[str] = "external"
    fetches: ClassVar[bool] = True  # loads files of a repository by itself
    inputs: ClassVar[dict[str, Port]] = {"faces": _FACES}
    outputs: ClassVar[dict[str, Port]] = {"quality": Tensor("B", semantic=QUALITY)}

    def __init__(
        self,
        model: str = YUNET_REPOSITORY,
        revision: str = YUNET_REVISION,
        file: str = EDIFFIQA_FILE,
        sha256: str = EDIFFIQA_SHA256,
    ) -> None:
        super().__init__()
        self.model_id, self.revision, self.file, self.sha256 = model, revision, file, sha256
        self._net: Any = None

    def weights(self) -> Path:
        return fetch_pinned(self.model_id, self.revision, self.file, self.sha256)

    def external_size(self) -> dict[str, int]:
        return {"parameters": 0, "weights_bytes": self.weights().stat().st_size}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        faces = inputs["faces"]
        if len(faces) == 0:
            return {"quality": torch.zeros(0)}
        if self._net is None:
            import cv2

            self._net = cv2.dnn.readNetFromONNX(str(self.weights()))
        blob = _unit_input(faces.detach().cpu()).numpy().astype(np.float32)
        out = []
        for one in blob:  # the ONNX file has a batch of one
            self._net.setInput(one[None])
            out.append(float(np.asarray(self._net.forward()).reshape(-1)[0]))
        return {"quality": torch.tensor(out)}


class _Unit(nn.Module):
    """`BasicBlockIR` of CVLface: pre-activation residual unit with PReLU."""

    def __init__(self, cin: int, depth: int, stride: int) -> None:
        super().__init__()
        self.shortcut_layer: nn.Module = (
            nn.MaxPool2d(1, stride)
            if cin == depth
            else nn.Sequential(nn.Conv2d(cin, depth, 1, stride, bias=False), nn.BatchNorm2d(depth))
        )
        self.res_layer = nn.Sequential(
            nn.BatchNorm2d(cin),
            nn.Conv2d(cin, depth, 3, 1, 1, bias=False),
            nn.BatchNorm2d(depth),
            nn.PReLU(depth),
            nn.Conv2d(depth, depth, 3, stride, 1, bias=False),
            nn.BatchNorm2d(depth),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res_layer(x) + self.shortcut_layer(x)


class IResNet(nn.Module):
    """The IResNet `Backbone` of CVLface (mode `ir`, 112 x 112 input), with the same module
    names, so that its state dict loads unchanged."""

    def __init__(self, layers: int = 100, dim: int = 512) -> None:
        super().__init__()
        if layers not in UNITS:
            raise ValueError(f"layers must be one of {sorted(UNITS)}, got {layers}")
        self.input_layer = nn.Sequential(
            nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.PReLU(64)
        )
        units: list[nn.Module] = []
        cin = 64
        for depth, n in zip((64, 128, 256, 512), UNITS[layers], strict=True):
            units += [_Unit(cin, depth, 2)] + [_Unit(depth, depth, 1) for _ in range(n - 1)]
            cin = depth
        self.body = nn.Sequential(*units)
        self.output_layer = nn.Sequential(
            nn.BatchNorm2d(512),
            nn.Dropout(0.4),
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, dim),
            nn.BatchNorm1d(dim, affine=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output_layer(self.body(self.input_layer(x)))


@register_node("face.AdaFace@1")
class AdaFace(Node):
    """The unit-length embedding of each aligned face, with the weights of a CVLface
    repository at a commit (`model.safetensors` only)."""

    kind: ClassVar[str] = "external"
    fetches: ClassVar[bool] = True  # loads files of a repository by itself
    anchor: torch.Tensor
    inputs: ClassVar[dict[str, Port]] = {"faces": _FACES}
    outputs: ClassVar[dict[str, Port]] = {"embedding": _EMBEDDING}

    def __init__(
        self,
        model: str = ADAFACE_REPOSITORY,
        revision: str = ADAFACE_REVISION,
        sha256: str = ADAFACE_SHA256,
        layers: int = 100,
    ) -> None:
        super().__init__()
        if layers not in UNITS:
            raise ValueError(f"layers must be one of {sorted(UNITS)}, got {layers}")
        self.model_id, self.revision, self.sha256, self.layers = model, revision, sha256, layers
        self.register_buffer("anchor", torch.empty(0), persistent=False)  # follows .to(device)
        self._loaded: IResNet | None = None  # kept out of the modules: not saved

    def load(self) -> IResNet:
        """The network with the weights of the repository, built once, on the node's device."""
        if self._loaded is None:
            from safetensors.torch import load_file

            weights = load_file(fetch_hub(self.model_id, self.revision, "model.safetensors",
                                          self.sha256))  # fmt: skip
            prefix = "model.net."
            state = {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
            with torch.inference_mode(False):
                net = IResNet(self.layers)
                net.load_state_dict(state, strict=True)
            object.__setattr__(self, "_loaded", net.eval())
        loaded = self._loaded
        assert loaded is not None
        if next(loaded.parameters()).device != self.anchor.device:
            loaded.to(self.anchor.device)
        return loaded

    def external_size(self) -> dict[str, int]:
        net = self.load()
        return {
            "parameters": sum(p.numel() for p in net.parameters()),
            "weights_bytes": sum(t.numel() * t.element_size() for t in net.state_dict().values()),
        }

    def forward(self, **inputs: Any) -> dict[str, Any]:
        faces = inputs["faces"]
        if len(faces) == 0:
            return {"embedding": torch.zeros(0, 512, device=self.anchor.device)}
        net = self.load()
        x = _unit_input(faces.to(self.anchor.device))
        return {"embedding": nn.functional.normalize(net(x).float(), dim=1)}


@register_node("face.Gallery@1")
class Gallery(Node):
    """The gallery entry closest to each embedding (cosine similarity), or -1 when the best
    similarity is below `threshold` or no gallery is set."""

    inputs: ClassVar[dict[str, Port]] = {"embedding": _EMBEDDING}
    outputs: ClassVar[dict[str, Port]] = {
        "identity": Tensor("B", dtype="int64", semantic="id.label"),
        "similarity": Tensor("B", semantic="id.score"),
    }

    def __init__(self, threshold: float = 0.3) -> None:
        super().__init__()
        self.threshold = threshold
        # plain attributes, never in the state dict; names, rows and the gallery number are
        # replaced together by set_gallery, so a call sees one gallery
        self._entries: tuple[list[str], torch.Tensor, int] = ([], torch.zeros(0, 0), 0)

    def set_gallery(self, names: Sequence[str], embeddings: torch.Tensor) -> None:
        """Replace the gallery: one name per row of unit-length `embeddings`. An empty list
        removes it."""
        if len(names) != len(embeddings):
            raise ValueError("one name per embedding")
        gallery = nn.functional.normalize(embeddings.detach().float(), dim=1)
        self._entries = (list(names), gallery, self._entries[2] + 1)

    @property
    def names(self) -> list[str]:
        return self._entries[0]

    def _match(self, embedding: torch.Tensor, skip_zero_rows: bool) -> dict[str, Any]:
        n = len(embedding)
        names, gallery, number = self._entries  # one gallery for the whole call
        used = torch.full((n,), number, dtype=torch.int64)
        active = (
            gallery.norm(dim=1) > 0
            if skip_zero_rows
            else torch.ones(len(gallery), dtype=torch.bool)
        )
        if not names or n == 0 or not bool(active.any()):
            return {"identity": torch.full((n,), -1, dtype=torch.int64),
                    "similarity": torch.zeros(n), "gallery": used}  # fmt: skip
        sims = embedding @ gallery.to(embedding.device).T
        sims[:, ~active.to(sims.device)] = float("-inf")
        best, index = sims.max(dim=1)
        index = torch.where(best >= self.threshold, index, torch.full_like(index, -1))
        return {"identity": index.cpu(), "similarity": best.cpu(), "gallery": used}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        out = self._match(inputs["embedding"].float(), skip_zero_rows=False)
        return {"identity": out["identity"], "similarity": out["similarity"]}


@register_node("face.Gallery@2")
class GalleryNumbered(Gallery):
    """`face.Gallery@1`, and a row of zeros (a person removed by a later gallery) never matches.
    `gallery` is the number of the gallery that gave each result: 0 before the first
    `set_gallery`, then 1, 2, ... (one more per call)."""

    outputs: ClassVar[dict[str, Port]] = {
        **Gallery.outputs,
        "gallery": Tensor("B", dtype="int64", semantic=GENERATION),
    }

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return self._match(inputs["embedding"].float(), skip_zero_rows=True)
