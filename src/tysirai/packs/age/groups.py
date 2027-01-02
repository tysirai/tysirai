"""Age groups from an image classifier of the Hugging Face Hub, as an age node.

`age.ImageClassifier@1` loads an image classification model and its image processor from a
repository at a pinned commit (for example `dima806/fairface_age_image_detection`, a ViT-B/16
fine-tuned on FairFace, 9 age groups) and keeps the weights out of the graph, so the model folder
of TysirAI holds no copy of them. It gets the aligned face crops of the protocol prefix, runs the
processor of the repository on them (resize, rescale, normalize, as the model was trained), and
gives the index of the most probable class. The classes of the model must be those of the
protocol (`classes` of a `face/age/group` protocol); the card says which they are.

Built on: transformers (AutoImageProcessor, AutoModelForImageClassification), torch.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor

__all__ = ["ImageClassifier"]

_COMMIT = re.compile(r"^[0-9a-f]{40}$")


@register_node("age.ImageClassifier@1", roles={"backbone": "vit", "head": "classification"})
class ImageClassifier(Node):
    """Class of age (index) from aligned face crops, with an image classifier of a repository.

    `model` and `revision` name the repository and its commit (full SHA). `labels` are the class
    names of the model in index order, checked against the configuration of the repository when
    it is loaded. `dtype` is the dtype of the network on the device.
    """

    fetches: ClassVar[bool] = True  # loads files of a repository by itself
    kind: ClassVar[str] = "external"
    anchor: torch.Tensor
    inputs: ClassVar[dict[str, Port]] = {"faces": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"group": Tensor("B", semantic="age.group")}

    def __init__(
        self, model: str, revision: str, labels: list[str], dtype: str = "float32"
    ) -> None:
        super().__init__()
        if not _COMMIT.match(revision):
            raise ValueError(f"revision must be a full commit SHA, got {revision!r}")
        if dtype not in ("float32", "float16", "bfloat16"):
            raise ValueError(f"unknown dtype {dtype!r}")
        if not labels:
            raise ValueError("labels must name the classes of the model")
        self.model_id, self.revision, self.labels, self.dtype = model, revision, list(labels), dtype
        self.register_buffer("anchor", torch.empty(0), persistent=False)  # follows .to(device)
        self._loaded: tuple[Any, Any] | None = None  # kept out of the modules: not saved

    def load(self) -> tuple[Any, Any]:
        """The processor and the network of the repository, loaded once, on the node's device."""
        if self._loaded is None:
            if Path(self.model_id).exists():
                # transformers reads a local folder before the Hub, and ignores `revision` then
                raise ValueError(
                    f"{self.model_id!r} is a local path; age.ImageClassifier loads a repository "
                    "at a pinned commit only, so that the graph identifies the weights"
                )
            from transformers import AutoImageProcessor, AutoModelForImageClassification

            processor = AutoImageProcessor.from_pretrained(self.model_id, revision=self.revision)
            with torch.inference_mode(False):
                net = AutoModelForImageClassification.from_pretrained(
                    self.model_id, revision=self.revision, use_kernels=False
                )
            names = [net.config.id2label[i] for i in range(net.config.num_labels)]
            if names != self.labels:
                raise ValueError(f"{self.model_id}: the classes are {names}, not {self.labels}")
            # not a submodule: the weights stay out of the state dict and the model folder
            object.__setattr__(self, "_loaded", (processor, net.eval()))
        loaded = self._loaded
        assert loaded is not None
        net = loaded[1]
        dtype = getattr(torch, self.dtype)
        first = next(net.parameters())
        if first.device != self.anchor.device or first.dtype != dtype:
            net.to(self.anchor.device, dtype)
        return loaded

    def external_size(self) -> dict[str, int]:
        net = self.load()[1]
        return {
            "parameters": sum(p.numel() for p in net.parameters()),
            "weights_bytes": sum(t.numel() * t.element_size() for t in net.state_dict().values()),
        }

    def forward(self, **inputs: Any) -> dict[str, Any]:
        if len(inputs["faces"]) == 0:  # a frame without a face (face.EveryFace@1)
            return {"group": torch.zeros(0, device=self.anchor.device)}
        processor, net = self.load()
        faces = [f.permute(1, 2, 0).cpu().numpy() for f in inputs["faces"]]  # HWC uint8 RGB
        x = processor(images=faces, return_tensors="pt")["pixel_values"]
        logits = net(pixel_values=x.to(self.anchor.device, getattr(torch, self.dtype))).logits
        return {"group": logits.float().argmax(-1).float()}
