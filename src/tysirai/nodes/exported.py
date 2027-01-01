"""Networks in the format of another program: `onnx.Network@1` and `tflite.Network@1`.

The build of a model for ONNX Runtime or TensorFlow Lite (`backends/onnx/`, `backends/tflite/`)
is the graph of its PyTorch build with one of these nodes in place of the network. The network is
a file of the node (`Node.save_files`), not a tensor of the state dict.

Built on: onnxruntime; ai-edge-litert.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch

from tysirai.core.model import check_node_file
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import ELLIPSIS, Port, Tensor

Runner = Callable[[np.ndarray], list[np.ndarray]]


class ExportedNetwork(Node):
    """A network in a file: one tensor in, one or more out, on the CPU.

    `file` is its path in the model folder and `input` the name of its input. `outputs` gives for
    each output port the `name` in the file, and the `dims` after the batch, the `dtype`, the
    `semantic` tag and `optional` of the port that it stands for.
    """

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", ELLIPSIS)}

    def __init__(self, file: str, input: str, outputs: dict[str, dict[str, Any]]) -> None:
        super().__init__()
        self.file, self.names = file, [input, *(o["name"] for o in outputs.values())]
        self.ports = list(outputs)
        self.wanted = frozenset(outputs)
        self._data: bytes | None = None
        self._run: Runner | None = None

    @classmethod
    def outputs_for(cls, args: Mapping[str, Any]) -> dict[str, Port]:
        given = args.get("outputs")
        if not isinstance(given, Mapping) or not given:
            raise ValueError(f"{cls.__name__} needs `outputs`, its output ports")
        ports: dict[str, Port] = {}
        for port, o in given.items():
            ports[port] = Tensor(
                "B",
                *o.get("dims", ()),
                dtype=o.get("dtype"),
                semantic=o.get("semantic"),
                optional=o.get("optional", False),
            )
        return ports

    def save_files(self, folder: Path) -> list[str]:
        if self._data is None:
            raise RuntimeError(f"{self.file} was not loaded: there is no network to save")
        check_node_file(folder, self.file)
        (folder / self.file).parent.mkdir(parents=True, exist_ok=True)
        (folder / self.file).write_bytes(self._data)
        return [self.file]

    def load_files(self, folder: Path) -> None:
        check_node_file(folder, self.file)
        self._data, self._run = (folder / self.file).read_bytes(), None

    def runner(self, data: bytes) -> Runner:  # pragma: no cover - abstract
        raise NotImplementedError

    def forward(self, **inputs: Any) -> dict[str, Any]:
        if self._data is None:
            raise RuntimeError(f"{self.file} is not loaded: load the model from its folder")
        if self._run is None:
            self._run = self.runner(self._data)
        x: torch.Tensor = inputs["x"]
        outs = self._run(x.detach().cpu().numpy())
        found = zip(self.ports, outs, strict=True)
        return {port: torch.from_numpy(out).to(x.device) for port, out in found}


@register_node("onnx.Network@1")
class OnnxNetwork(ExportedNetwork):
    """An ONNX file, run with ONNX Runtime on the CPU (`pip install 'tysirai[onnx]'`)."""

    def runner(self, data: bytes) -> Runner:
        from tysirai.models.export import onnx_runner

        return onnx_runner(data, self.names)


@register_node("tflite.Network@1")
class TFLiteNetwork(ExportedNetwork):
    """A TensorFlow Lite file, run with LiteRT, one sample at a time: its batch has the size 1
    (`pip install 'tysirai[tflite]'`)."""

    def runner(self, data: bytes) -> Runner:
        from tysirai.models.export import tflite_runner

        return tflite_runner(data, self.names)
