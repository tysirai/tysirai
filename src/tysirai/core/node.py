"""Node base class.

A node is a `torch.nn.Module` that declares its ports as class attributes. The graph
configuration only instantiates nodes and binds their inputs; it never declares ports.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar

import torch
from torch import nn

from tysirai.core.types import ELLIPSIS, Port, Tensor, check_unit

KINDS: frozenset[str] = frozenset({"module", "split", "merge", "loop", "graph", "external"})


class Node(nn.Module):
    """Base class of all nodes.

    Subclasses declare:

    - `inputs` and `outputs`: port name to port type (`Tensor`, `Text`, `Chat`);
    - `unit`: the unit of work counted by `B`, or `None` to inherit it from the inputs;
    - `kind`: one of `module`, `split`, `merge`, `loop`, `graph`, `external`;
    - `sizes`: symbolic dimension to the constructor argument that gives its size,
      for example `{"D": "in_features"}`;
    - `ragged`: input ports that also accept a list of per-item tensors of different shapes
      (a batch of images of different sizes), because the node handles each item on its own. An
      output of such a list is marked on its port, `Tensor("B", "N", ragged=True)`;
    - `keeps_frames`: input port of clips to the constructor argument N of the frames it keeps
      of each clip of T: those at `linspace(0, T - 1, N)` rounded down, or all when T < N. The
      reader of a dataset may then leave the other frames out (`Graph.frames_kept`). Not inherited;
    - `rowwise`: row i of every output depends on row i of the inputs only, with as many rows,
      so a `BATCH` link may run it on the rows of several items at once (stream executor);
    - for a `split` node, `unit` is the unit of its outputs (for example `face`): its inputs
      are at the unit of the items it splits; a `merge` node gives its outputs the unit of
      its input `parent` and gathers the child rows back into that layout;
    - `outputs_for(args)`: output ports that depend on the arguments (by default `outputs`);
    - `save_files(folder)` and `load_files(folder)`: files of the node in the model folder, for
      what is no tensor of the state dict (a network in the format of another framework);
    - `roles_for(args)`: taxonomy roles that depend on the arguments, added to the roles given
      at registration (for example a stage that only some configurations run).

    `forward` takes the bound inputs as keyword arguments and returns a dict of outputs.
    Optional outputs should be computed only when their name is in `self.wanted`.
    """

    inputs: ClassVar[dict[str, Port]] = {}
    outputs: ClassVar[dict[str, Port]] = {}
    unit: ClassVar[str | None] = None
    kind: ClassVar[str] = "module"
    sizes: ClassVar[dict[str, str]] = {}
    ragged: ClassVar[frozenset[str]] = frozenset()
    keeps_frames: ClassVar[dict[str, str]] = {}
    rowwise: ClassVar[bool] = False
    fetches: ClassVar[bool] = False
    """The node loads files by itself (weights, a tokenizer) from a repository named by its
    arguments or its code, not from the model folder."""
    parent: ClassVar[str | None] = None
    """`merge` nodes: the input at the unit the outputs go back to."""
    item_inputs: ClassVar[frozenset[str]] = frozenset()
    """Inputs at the unit of the parent items, left out of the unit of a node that reads child
    rows (`face.ByteTrack@1` reads the per-image `valid` beside the faces)."""

    def __init__(self) -> None:
        super().__init__()
        self.wanted: frozenset[str] = frozenset(self.outputs)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        check_unit(cls.unit)
        if cls.kind not in KINDS:
            raise ValueError(f"{cls.__name__}: unknown node kind {cls.kind!r}")
        if cls.kind == "split" and cls.unit is None:
            raise ValueError(f"{cls.__name__}: a split node declares the unit of its outputs")
        if cls.kind == "merge" and cls.parent not in cls.inputs:
            raise ValueError(f"{cls.__name__}: a merge node names its input `parent`")
        if marked := [k for k, p in cls.inputs.items() if getattr(p, "ragged", False)]:
            raise ValueError(
                f"{cls.__name__}: name the inputs {marked} in `ragged`; the mark on a port is for "
                "outputs"
            )
        if not cls.item_inputs <= set(cls.inputs):
            raise ValueError(f"{cls.__name__}: `item_inputs` are not all inputs")

    @classmethod
    def outputs_for(cls, args: Mapping[str, Any]) -> dict[str, Port]:
        """The output ports of a node with these arguments."""
        return cls.outputs

    @classmethod
    def roles_for(cls, args: Mapping[str, Any]) -> dict[str, str]:
        """Taxonomy roles (role to family) that these arguments add to the registered ones."""
        return {}

    @classmethod
    def resolve_sizes(cls, args: Mapping[str, Any]) -> dict[str, int]:
        """Integer sizes of symbolic dimensions, taken from the constructor arguments."""
        out: dict[str, int] = {}
        for symbol, arg in cls.sizes.items():
            value = args.get(arg)
            if isinstance(value, int) and not isinstance(value, bool):
                out[symbol] = value
        return out

    def save_files(self, folder: Path) -> list[str]:
        """Write the files of this node into `folder` and return their names, relative to it and
        with `/` (`params/weights.npz`). Two nodes of a graph must use different names, so take
        them from an argument."""
        return []

    def load_files(self, folder: Path) -> None:
        """Read the files that `save_files` wrote, after the weights. Their checksums are checked
        before. Read them whole: the folder can be a temporary one."""

    def with_weights(self) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        """For a node that `fetches`: the arguments to change so that its weights are in the model
        folder, and its state with them. A node that cannot do it is an error."""
        raise ValueError("this node reads its files from their repository: save without full=True")

    def save_all_files(self, folder: Path) -> list[str]:
        """As `save_files`, for a model that is saved with the weights of `with_weights`."""
        return self.save_files(folder)

    def forward(self, **inputs: Any) -> dict[str, Any]:  # pragma: no cover - abstract
        raise NotImplementedError


def has_files(node: Node) -> bool:
    """Whether the class of `node` keeps files of its own beside the weights."""
    return type(node).save_files is not Node.save_files


def copy_node(source: Node, target: Node) -> None:
    """Give `target` the weights and the files of `source`, a node of the same type."""
    target.load_state_dict(source.state_dict())
    if has_files(source):
        with tempfile.TemporaryDirectory() as folder:
            source.save_files(Path(folder))
            target.load_files(Path(folder))


class ModuleNode(Node):
    """Wraps a plain `torch.nn.Module` with the default signature: input `x`, output `out`.

    The shapes of a plain module are unknown until it runs, so both ports accept any rank.
    `infer_output_dims` gives the output shape by a dry run on the `meta` device.
    """

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", ELLIPSIS)}
    outputs: ClassVar[dict[str, Port]] = {"out": Tensor("B", ELLIPSIS)}

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"out": self.module(inputs["x"])}


def infer_output_dims(
    build: Callable[[], nn.Module], input_dims: tuple[int, ...], batch: int = 2
) -> tuple[int, ...]:
    """Output shape (without the batch dimension) of a module, by a dry run on `meta`.

    `build` is called with `meta` as the default device and the probe input is a `meta`
    tensor, so a meta-compatible factory allocates no memory. The default device does not
    override an explicit `device=` argument and does not stop a factory from downloading or
    loading weights: `build` must be meta-compatible. `input_dims` excludes the batch
    dimension. The output must keep the batch axis (same first dimension as the probe).
    """
    with torch.device("meta"):
        module = build()
        x = torch.empty((batch, *input_dims), device="meta")
        with torch.no_grad():
            y = module(x)
    if not isinstance(y, torch.Tensor):
        raise TypeError(f"dry run returned {type(y).__name__}, expected a tensor")
    if y.dim() == 0 or y.shape[0] != batch:
        raise ValueError(
            f"dry run returned shape {tuple(y.shape)}; the output must keep the batch axis "
            f"of the probe (first dimension {batch})"
        )
    return tuple(int(d) for d in y.shape[1:])
