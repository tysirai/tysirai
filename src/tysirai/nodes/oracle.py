"""`eval.Oracle@1`: a component of a stack replaced by the ground truth, for error attribution.

A stack slot filled with `oracle:<public output>=<field>` (several pairs separated by commas,
for example `oracle:face:boxes=box`) becomes an `eval.Oracle@1` node when the stack is composed
(`tysirai.core.compose`). Its outputs have the port types of the same outputs of the default
component of the slot, so the rest of the stack is checked as before, and their values are the
fields of the evaluation samples (the true boxes of the faces). The difference between the
scores with the component and with its oracle is the error that the component causes.

The evaluator gives the fields of the samples of each model call (`feed`, then `select`); out
of an evaluation, an oracle has no values and the run fails. The values go to the thread that
selected them only: a call of the same model from another thread fails instead of taking them.

Built on: torch.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import torch

from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor


@register_node("eval.Oracle@1")
class Oracle(Node):
    """The fields of the evaluation samples as outputs (see the module docstring). `outputs`
    maps each output to its field and its port type (`field`, `dims`, `dtype`, `semantic`, and
    `ragged` for items of different sizes)."""

    inputs: ClassVar[dict[str, Port]] = {}
    outputs: ClassVar[dict[str, Port]] = {}

    def __init__(self, outputs: Mapping[str, Mapping[str, Any]]) -> None:
        super().__init__()
        self.fields = {name: spec["field"] for name, spec in outputs.items()}
        self.dtypes = {name: spec.get("dtype") or "float32" for name, spec in outputs.items()}
        self.lists = {name for name, spec in outputs.items() if spec.get("ragged")}
        self.rows: dict[str, Sequence[Any]] | None = None
        self.values: dict[str, Any] | None = None
        self.owner: int | None = None
        """The thread that selected `values`."""

    @classmethod
    def outputs_for(cls, args: Mapping[str, Any]) -> dict[str, Port]:
        outputs = args.get("outputs")
        if not isinstance(outputs, Mapping) or not outputs:
            raise ValueError("eval.Oracle@1 needs `outputs`: {name: {field, dims, ...}}")
        return {
            name: Tensor(
                *spec["dims"],
                dtype=spec.get("dtype"),
                semantic=spec.get("semantic"),
                ragged=spec.get("ragged", False),
            )
            for name, spec in outputs.items()
        }

    def forward(self, **inputs: Any) -> dict[str, Any]:
        if self.values is None or self.owner != threading.get_ident():
            raise RuntimeError(
                "an oracle gives the ground truth of an evaluation: run the stack with "
                "`tysirai.evaluate`, or fill the slot with a model"
            )
        values, self.values = self.values, None  # one call: no truth left for a later one
        return dict(values)


def oracles(model: torch.nn.Module) -> list[Oracle]:
    return [m for m in model.modules() if isinstance(m, Oracle)]


def fields(model: torch.nn.Module) -> set[str]:
    """The sample fields that the oracles of `model` read."""
    return {f for node in oracles(model) for f in node.fields.values()}


def feed(model: torch.nn.Module, rows: Mapping[str, Sequence[Any]] | None) -> None:
    """Give the oracles the fields of a batch of samples (None: forget them)."""
    for node in oracles(model):
        node.rows = None if rows is None else {n: rows[f] for n, f in node.fields.items()}
        node.values = node.owner = None


def select(model: torch.nn.Module, indices: Sequence[int], device: torch.device) -> None:
    """The values of the samples `indices` of the batch, for the next model call."""
    for node in oracles(model):
        if node.rows is None:
            continue
        node.values = {}
        for name, column in node.rows.items():
            dtype, rows = getattr(torch, node.dtypes[name]), [column[i] for i in indices]
            if name in node.lists:
                node.values[name] = [torch.as_tensor(r, dtype=dtype).to(device) for r in rows]
            else:
                node.values[name] = torch.as_tensor(rows, dtype=dtype).to(device)
        node.owner = threading.get_ident()
