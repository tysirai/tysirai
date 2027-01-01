"""`layers.json`: every operation of the network of a model, for a person who builds the model
again in another framework (`tysirai export MODEL --to layers`).

`describe` writes the operations of a network from `torch.export`, and `run` builds the network
again from that description and the weights alone. The export compares the two on the fidelity
set, so a file that misses something is never written.

The names are those of PyTorch without their endings (`OPERATIONS`; the table with what each one
computes is in `docs/reference/layers.md`). An operation outside the table keeps its full PyTorch
name and has `listed: false`.

Built on: torch.export.
"""

from __future__ import annotations

import contextlib
import itertools
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from importlib import metadata
from typing import TYPE_CHECKING, Any

import torch
from torch import fx, nn

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping

    from tysirai.core.executor import Executor

__all__ = [
    "FILE",
    "OPERATIONS",
    "SCHEMA",
    "Description",
    "LayersError",
    "blocks",
    "describe",
    "run",
]

SCHEMA = "layers/1"
FILE = "layers.json"
CONSTANTS = "layers.safetensors"
HUB, ORIGINAL = "hub-", "original-"
"""The short name of a weights file of another repository: with the name of the node that reads it,
or with a number for the original files of a rebuild model."""
SMALL = 64
"""A constant of more values goes to `CONSTANTS`."""


class LayersError(ValueError):
    """A network that cannot be written as a list of operations."""


@dataclass(frozen=True)
class _Op:
    """How `run` computes an operation of the table: `aten`, the function of PyTorch, `names`,
    the arguments that have another name in the file, and `fixed`, the arguments that the file
    leaves out since they do not change the result of a trained model."""

    aten: str
    names: dict[str, str] = field(default_factory=dict)
    fixed: dict[str, Any] = field(default_factory=dict)


_NO_CUDNN = {"cudnn_enabled": False}
_ALIKE = (
    "linear embedding relu gelu silu pad sigmoid tanh softmax max_pool2d avg_pool2d "
    "adaptive_avg_pool2d upsample_nearest2d upsample_bilinear2d add sub mul div matmul einsum "
    "clamp mean max argmax cumsum eq ge any where masked_fill reshape permute "
    "transpose squeeze unsqueeze expand slice select unbind stack zeros full arange conv2d"
)
_RNN = {"train": False, "dropout": 0.0}
OPERATIONS: dict[str, _Op] = {
    **{name: _Op(name) for name in _ALIKE.split()},
    "layer_norm": _Op("layer_norm", fixed={"cudnn_enable": False}),
    "batch_norm": _Op("batch_norm", fixed={"training": False, "momentum": 0.0, **_NO_CUDNN}),
    "group_norm": _Op("group_norm", fixed=_NO_CUDNN),
    "lstm": _Op("lstm", fixed=_RNN),
    "gru": _Op("gru", fixed=_RNN),
    "attention": _Op("scaled_dot_product_attention", fixed={"dropout_p": 0.0}),
    "upsample_bicubic2d": _Op("upsample_bicubic2d"),
    "to": _Op("_to_copy"),
    "grid_sample": _Op("grid_sampler"),
    "vector_norm": _Op("linalg_vector_norm"),
    "split": _Op("split_with_sizes"),
    "concat": _Op("cat"),
    "and": _Op("__and__"),
}
_RENAMED = {op.aten: name for name, op in OPERATIONS.items()} | {
    "bitwise_and": "and", "_native_batch_norm_legit_no_training": "batch_norm",
    "bmm": "matmul", "clamp_min": "clamp", "clamp_max": "clamp", "expand_as": "expand",
    "to": "to", "split": "split", "chunk": "split", "numpy_T": "permute", "concat": "concat",
    **dict.fromkeys(("view", "flatten", "unflatten", "_unsafe_view", "view_as"), "reshape"),
    **dict.fromkeys(("zeros_like", "new_zeros"), "zeros"),
    **dict.fromkeys(("full_like", "new_full", "ones", "ones_like", "new_ones"), "full"),
}  # fmt: skip
"""The name of an operation of PyTorch, without its ending, to ours."""
_NOTHING = {"dropout", "clone", "contiguous", "alias", "detach", "lift_fresh_copy", "identity"}
"""They change nothing in evaluation mode: left out and counted."""
_CHECKS = {"_assert_tensor_metadata", "sym_constrain_range_for_size", "_assert_scalar"}
_UNSEEN = {
    "cudnn_enabled", "cudnn_enable", "layout", "device", "pin_memory", "memory_format", "generator",
    "non_blocking",
}  # fmt: skip
"""Arguments about where and how a value is computed, not about what it is."""


@dataclass(frozen=True)
class Change:
    """A tensor that the network does not hold as the weights file has it: `make` computes it
    from the tensor `source` that `ref` names."""

    ref: str
    source: torch.Tensor
    make: Callable[[torch.Tensor], torch.Tensor]


@dataclass
class Description:
    """The parts of `layers.json` that come from the network, and its large constants."""

    inputs: list[dict[str, Any]]
    outputs: list[dict[str, Any]]
    operations: list[dict[str, Any]]
    constants: dict[str, dict[str, Any]]
    left_out: dict[str, int]
    packages: dict[str, str]
    """The libraries that the layers come from, with their versions."""
    tensors: dict[str, torch.Tensor]
    """The constants that go to `CONSTANTS`."""
    batch: bool
    """True when the batch may have any size."""


def describe(
    net: nn.Module,
    x: torch.Tensor,
    saved: Mapping[str, str],
    executor: Executor,
    changes: Mapping[str, Change] | None = None,
) -> Description:
    """The operations of `net`, a module that takes `x` and gives a tuple of tensors. `saved`
    gives the place of each parameter and buffer that is saved, as `file:name`. `changes` has
    those that are computed at loading: these operations come first."""
    known: list[Any] = [executor.node(name) for name in executor.keys]
    nodes = [node for node in known if hasattr(node, "autocast")]
    half = [node for node in nodes if node.dtype != "float32"]
    # an autocast of float32 has no effect, and PyTorch loses the modules inside it
    with _autocast_off([node for node in nodes if node not in half]):
        program, batch = _program(net, x)
    if half:
        with _autocast_off(nodes):
            _take_places(program, _program(net, x)[0])
    writer = _Writer(saved, executor, batch)
    for target, change in (changes or {}).items():
        writer.change(target, change)
    return writer.write(program)


def _program(net: nn.Module, x: torch.Tensor) -> tuple[torch.export.ExportedProgram, bool]:
    """The exported program without operations in place, with a batch of any size if it can be."""
    any_batch = ({0: torch.export.Dim("batch", min=2)},)
    with torch.no_grad():
        try:
            program = torch.export.export(net, (x,), dynamic_shapes=any_batch, strict=False)
            batch = True
        except Exception:  # a network that fixes the batch: the shapes then say its size
            try:
                program, batch = torch.export.export(net, (x,), strict=False), False
            except Exception as exc:
                said = (str(exc).strip() or type(exc).__name__).splitlines()[0]
                raise LayersError(f"torch.export failed: {said}") from exc
        return program.run_decompositions({}), batch


@contextlib.contextmanager
def _autocast_off(nodes: list[Any]) -> Iterator[None]:
    for node in nodes:
        object.__setattr__(node, "autocast", contextlib.nullcontext)
    try:
        yield
    finally:
        for node in nodes:
            del node.__dict__["autocast"]


def _take_places(
    program: torch.export.ExportedProgram, plain: torch.export.ExportedProgram
) -> None:
    """Give the operations of `program` the modules of `plain`, the same network without
    autocast: PyTorch loses them inside an autocast. Without its conversions the operations are
    the same ones; where they are not, `from` names the node alone."""

    def steps(given: torch.export.ExportedProgram) -> list[fx.Node]:
        calls = [n for n in given.graph.nodes if n.op == "call_function"]
        return [n for n in calls if "_to_copy" not in str(n.target)]

    ours, theirs = steps(program), steps(plain)
    if [str(n.target) for n in ours] != [str(n.target) for n in theirs]:
        return
    for node, other in zip(ours, theirs, strict=True):
        node.meta["nn_module_stack"] = other.meta.get("nn_module_stack")
    for node in reversed(program.graph.nodes):
        if "_to_copy" in str(node.target) and node.users:  # a conversion is for what reads it
            node.meta["nn_module_stack"] = next(iter(node.users)).meta.get("nn_module_stack")


class _Writer:
    def __init__(
        self,
        saved: Mapping[str, str],
        executor: Executor,
        batch: bool,
    ) -> None:
        self.saved, self.batch = dict(saved), batch
        self.loading: dict[str, Any] | None = None
        """The place of the tensor that is changed at loading, while its operations are read."""
        self.nodes = {key: name for name, key in executor.keys.items()}
        self.refs: dict[str, str] = {}
        """Name of a node of the program to what the file calls its value."""
        self.symbol: Any = None
        self.operations: list[dict[str, Any]] = []
        self.constants: dict[str, dict[str, Any]] = {}
        self.tensors: dict[str, torch.Tensor] = {}
        self.left_out: Counter[str] = Counter()
        self.named: Counter[str] = Counter()
        self.packages: set[str] = set()

    def change(self, target: str, change: Change) -> None:
        """The operations that make the tensor `target` of the network at loading."""

        class Make(nn.Module):
            def forward(self, saved: torch.Tensor) -> tuple[torch.Tensor]:
                return (change.make(saved),)

        with torch.no_grad():
            program = torch.export.export(Make(), (change.source,), strict=False)
            program = program.run_decompositions({})
        node, _, path = target.removeprefix("executor.nodes.").partition(".")
        self.loading = {
            "node": self.nodes[node],
            "path": path.removeprefix("network."),
            "class": None,
        }
        _, outputs = self._walk(program, change.ref)
        self.saved[target], self.loading = outputs[0]["name"], None

    def write(self, program: torch.export.ExportedProgram) -> Description:
        inputs, outputs = self._walk(program)
        found = {}
        for package in sorted(self.packages):
            try:
                found[package] = metadata.version(package)
            except metadata.PackageNotFoundError:
                continue
        return Description(
            inputs, outputs, self.operations, self.constants, dict(self.left_out), found,
            self.tensors, self.batch,
        )  # fmt: skip

    def _walk(
        self, program: torch.export.ExportedProgram, source: str | None = None
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Read the operations of `program`; its inputs and outputs. `source` is the place of
        its input, when it is no input of the network."""
        self.refs = {}
        signature = program.graph_signature
        specs = {s.arg.name: s for s in signature.input_specs if hasattr(s.arg, "name")}
        inputs, outputs = [], []
        for node in program.graph.nodes:
            if node.op == "placeholder":
                spec = specs[node.name]
                if spec.kind.name == "USER_INPUT" and source is not None:
                    self.refs[node.name] = source
                elif spec.kind.name == "USER_INPUT":
                    value = node.meta["val"]
                    if self.batch:
                        self.symbol = value.shape[0].node.expr
                    self.refs[node.name] = node.name
                    inputs.append({"name": node.name, **self._value(value)})
                elif node.users:
                    self.refs[node.name] = self._held(program, spec, node.name)
            elif node.op == "call_function":
                self._call(node)
            elif node.op == "output":
                for given in node.args[0]:
                    outputs.append(
                        {"name": self.refs[given.name], **self._value(given.meta["val"])}
                    )
        return inputs, outputs

    def _held(self, program: torch.export.ExportedProgram, spec: Any, name: str) -> str:
        """The reference of a weight, or of a tensor that the weights file does not have."""
        if spec.target in self.saved:
            return self.saved[spec.target]
        held = {**program.constants, **program.state_dict}
        if spec.target not in held:
            raise LayersError(f"{spec.target}: a value of the network that cannot be written")
        return self._constant(name, held[spec.target])

    def _constant(self, name: str, value: Any) -> str:
        if not isinstance(value, torch.Tensor):
            raise LayersError(f"{name}: a constant of type {type(value).__name__}")
        value = value.detach().cpu()
        if name in self.constants:  # each change at loading is a program that counts from 0
            name = next(n for i in itertools.count(1) if (n := f"{name}-{i}") not in self.constants)
        entry: dict[str, Any] = self._value(value)
        if value.numel() <= SMALL:
            entry["values"] = _plain(value.tolist())
        elif bool((value == value.flatten()[0]).all()):  # the first values of a normalization
            entry["fill"] = _plain(value.flatten()[0].item())
        else:
            self.tensors[name] = value.clone().contiguous()
        self.constants[name] = entry
        return f"constants:{name}"

    def _size(self, value: Any) -> int | str:
        """A size as a number, or as `batch` or `26*batch`."""
        if not isinstance(value, torch.SymInt):
            return int(value)
        expr = value.node.expr
        if expr.is_Integer:
            return int(expr)
        times = expr / self.symbol if self.symbol is not None else None
        if times is None or not times.is_Integer:
            raise LayersError(f"a size of the network is {expr}, no multiple of the batch")
        return "batch" if int(times) == 1 else f"{int(times)}*batch"

    def _value(self, value: Any) -> dict[str, Any]:
        """Shape and dtype of a tensor, or lists of them for several outputs."""
        if isinstance(value, (tuple, list)):
            parts = [self._value(v) for v in value]
            return {k: [p[k] for p in parts] for k in ("shape", "dtype")}
        if not isinstance(value, torch.Tensor):
            raise LayersError(f"a value of type {type(value).__name__} in the network")
        dtype = str(value.dtype).removeprefix("torch.")
        return {"shape": [self._size(s) for s in value.shape], "dtype": dtype}

    def _call(self, node: fx.Node) -> None:
        value = node.meta.get("val")
        if isinstance(value, (torch.SymInt, torch.SymBool, torch.SymFloat, int, float, bool)):
            return  # a size: written as a number where it is used
        target = node.target
        if getattr(target, "__name__", "") == "getitem":
            given, index = node.args
            assert isinstance(given, fx.Node)
            ref = self.refs[given.name]
            done = next((o for o in reversed(self.operations) if o["name"] == ref), None)
            single = done is not None and not isinstance(done["dtype"], list)
            self.refs[node.name] = ref if single else f"{ref}:{index}"
            return
        if not isinstance(target, torch._ops.OpOverload) or target.namespace != "aten":
            raise LayersError(f"{node.name}: {target} is no operation of PyTorch")
        name = target._schema.name.removeprefix("aten::")
        if name in _CHECKS:
            return
        args = self._arguments(node, target)
        same = name in ("to", "_to_copy") and value.dtype == node.args[0].meta["val"].dtype  # type: ignore
        if name in _NOTHING or same:
            self.left_out[name] += 1
            self.refs[node.name] = args["input"]
            return
        op = _RENAMED.get(name)
        if op is not None:
            args = self._normal(op, name, args, node)
        weights, inputs, settings = {}, [], {}
        for key, given in args.items():
            refs = [r for r in given if r is not None] if _is_refs(given) else [given]
            if refs and all(isinstance(r, _Ref) for r in refs):
                if all(r.held for r in refs):
                    weights[key] = _names(given)
                else:
                    inputs.append(_names(given))
            else:
                settings[key] = _plain(given)
        title = op or name
        self.named[title] += 1
        if self.named[title] > 1:
            title = f"{title}_{self.named[title] - 1}"
        self.refs[node.name] = title
        if op == "batch_norm":  # the internal operation gives three values, the layer one
            assert value is not None
            value = value[0]
        self.operations.append({
            "name": title,
            "op": op or f"aten.{name}.{target._overloadname or 'default'}",
            **({} if op else {"listed": False}),
            "inputs": inputs,
            **({"weights": weights} if weights else {}),
            "settings": settings,
            **self._value(value),
            "from": self.loading or self._place(node),
            **({"at_loading": True} if self.loading else {}),
        })  # fmt: skip

    def _arguments(self, node: fx.Node, target: torch._ops.OpOverload) -> dict[str, Any]:
        """Every argument of a call by its name, those left out with their default value."""
        out = {}
        for i, arg in enumerate(target._schema.arguments):
            if arg.name in _UNSEEN:
                continue
            if i < len(node.args) and not arg.kwarg_only:
                given = node.args[i]
            else:
                given = node.kwargs.get(arg.name, arg.default_value)
            out["input" if arg.name == "self" else arg.name] = self._argument(given)
        return out

    def _argument(self, given: Any) -> Any:
        if isinstance(given, fx.Node):
            value = given.meta.get("val")
            if isinstance(value, (torch.SymInt, int)):
                return self._size(value)
            if given.name not in self.refs:
                raise LayersError(f"{given.name}: a number that depends on the input")
            return _Ref(self.refs[given.name])
        if isinstance(given, (list, tuple)):
            return [self._argument(g) for g in given]
        if isinstance(given, torch.SymInt):
            return self._size(given)
        return given

    def _normal(self, op: str, name: str, args: dict[str, Any], node: fx.Node) -> dict[str, Any]:
        """The arguments of `name` as those of our `op`."""
        x, value = args.get("input"), node.meta["val"]
        if op in ("reshape", "expand"):
            key = "shape" if op == "reshape" else "size"
            return {"input": x, key: self._value(value)["shape"]}
        if op == "to":
            return {"input": x, "dtype": self._value(value)["dtype"]}
        if op in ("zeros", "full"):
            made = self._value(value)
            fill = {"fill_value": args.get("fill_value", 1)} if op == "full" else {}
            return {"size": made["shape"], **fill, "dtype": made["dtype"]}
        if op == "arange":
            made = self._value(value)
            kept = {k: v for k, v in args.items() if k != "dtype"}
            return {"start": 0, "step": 1, **kept, "dtype": made["dtype"]}
        if op == "split":
            dim = args["dim"]
            return {"input": x, "split_sizes": [s[dim] for s in self._value(value)["shape"]],
                    "dim": dim}  # fmt: skip
        if op == "clamp":
            return {"input": x, "min": args.get("min"), "max": args.get("max")}
        if name == "bmm":
            return {"input": x, "other": args["mat2"]}
        if name == "numpy_T":
            return {"input": x, "dims": list(reversed(range(value.dim())))}
        return {k: v for k, v in args.items() if k not in OPERATIONS[op].fixed}

    def _place(self, node: fx.Node) -> dict[str, Any] | None:
        """The node of the graph, the module inside it and its class."""
        for path, cls in reversed(list((node.meta.get("nn_module_stack") or {}).values())):
            found = re.match(r"executor\.nodes\.([^.@]+)(?:\.([^@]*))?", path)
            if found is None:
                continue
            kind = cls if isinstance(cls, str) else f"{cls.__module__}.{cls.__qualname__}"
            package = kind.partition(".")[0]
            if package not in ("torch", "tysirai"):
                self.packages.add(package)
            path = (found[2] or "").removeprefix("network").removeprefix(".")
            kind = re.sub(r"^torch\.nn\.modules\.\w+\.", "torch.nn.", kind)
            return {"node": self.nodes[found[1]], "path": path, "class": kind}
        return None


class _Ref(str):
    """A reference to a value of the file, apart from a setting that is a text."""

    __slots__ = ()

    @property
    def held(self) -> bool:
        return self.startswith(("main:", "constants:", HUB, ORIGINAL))


def _is_refs(given: Any) -> bool:
    return isinstance(given, list) and any(isinstance(g, _Ref) for g in given)


def _names(given: Any) -> Any:
    return [None if g is None else str(g) for g in given] if isinstance(given, list) else str(given)


def _plain(value: Any) -> Any:
    """A setting as JSON: a dtype as its name, a value that is not finite as a text."""
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, torch.dtype):
        return str(value).removeprefix("torch.")
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise LayersError(f"a setting of type {type(value).__name__}")


def run(
    document: Mapping[str, Any], weights: Mapping[str, Mapping[str, torch.Tensor]], x: torch.Tensor
) -> list[torch.Tensor]:
    """The outputs of the network of `document` (the content of `layers.json`) for `x`, computed
    from the document and `weights` alone: the tensors of each file that it names, by name
    (`constants` for those of `layers.safetensors`)."""
    batch = x.shape[0]
    values: dict[str, Any] = {document["inputs"][0]["name"]: x}
    for name, entry in document["constants"].items():
        if "values" in entry:
            dtype = getattr(torch, entry["dtype"])
            given = torch.tensor(_numbers(entry["values"], batch), dtype=dtype)
            values[f"constants:{name}"] = given.reshape(entry["shape"])
        elif "fill" in entry:
            dtype = getattr(torch, entry["dtype"])
            fill = _numbers(entry["fill"], batch)
            values[f"constants:{name}"] = torch.full(entry["shape"], fill, dtype=dtype)
    read_as = {k: v.get("read_as") for k, v in document.get("weights", {}).items()}

    def tensor(ref: Any) -> Any:
        if isinstance(ref, list):
            return [tensor(r) for r in ref]
        if ref is None or ref in values:
            return None if ref is None else values[ref]
        file, _, name = ref.partition(":")
        if file not in weights:
            return values[file][int(name)]
        given = weights[file][name]
        wanted = read_as.get(file)
        return given.to(getattr(torch, wanted)) if wanted and given.is_floating_point() else given

    with torch.no_grad():
        for step in document["operations"]:
            try:
                values[step["name"]] = _compute(step, tensor, batch)
            except Exception as exc:
                raise LayersError(f"operation {step['name']} ({step['op']}): {exc}") from exc
    return [tensor(out["name"]) for out in document["outputs"]]


def _compute(step: Mapping[str, Any], tensor: Any, batch: int) -> Any:
    settings, held = step["settings"], step.get("weights", {})
    if step.get("listed", True):
        op = OPERATIONS[step["op"]]
        function, fixed = getattr(torch.ops.aten, op.aten), op.fixed
    else:
        _, name, overload = step["op"].split(".")
        if not step["inputs"] and not held:  # an operation that reads no value could read a file
            raise LayersError("an operation outside the table must read a value")
        function, fixed = getattr(getattr(torch.ops.aten, name), overload), {}
    given = {**{k: _numbers(v, batch, k) for k, v in settings.items()},
             **{k: tensor(v) for k, v in held.items()}, **fixed}  # fmt: skip
    if "input" in given:
        given["self"] = given.pop("input")
    # the arguments that the file does not name are its inputs, in the order of PyTorch
    overloads = (
        [function] if isinstance(function, torch._ops.OpOverload)
        else [getattr(function, o) for o in function.overloads()]
    )  # fmt: skip
    problems = []
    for one in overloads:
        arguments = one._schema.arguments
        if set(given) - {a.name for a in arguments}:
            continue
        free = [a.name for a in arguments if a.name not in given and "Tensor" in str(a.type)]
        named = {**given, **dict(zip(free, map(tensor, step["inputs"]), strict=False))}
        if len(free) < len(step["inputs"]):
            continue
        positional = []
        for arg in arguments:
            if arg.kwarg_only or arg.name not in named:
                break
            positional.append(named.pop(arg.name))
        try:
            return one(*positional, **named)
        except (RuntimeError, TypeError) as exc:  # the arguments are those of another overload
            problems.append(str(exc).splitlines()[0])
    raise LayersError("; ".join(problems) or "no function of PyTorch takes these arguments")


def _numbers(value: Any, batch: int, name: str = "") -> Any:
    """A setting of the file as an argument: `batch`, a dtype and infinities have their value."""
    if isinstance(value, list):
        return [_numbers(v, batch) for v in value]
    if not isinstance(value, str):
        return value
    if name == "dtype":
        return getattr(torch, value)
    if value in ("inf", "-inf", "nan"):
        return float(value)
    if found := re.fullmatch(r"(?:(\d+)\*)?batch", value):
        return int(found[1] or 1) * batch
    return value


def blocks(executor: Executor, nodes: list[str]) -> Iterator[tuple[str, nn.Module]]:
    """The blocks inside `nodes`: the direct members of each outermost list of layers, with
    their names (`node.path`, with the path that `from` has in the file)."""

    def inside(module: nn.Module, path: str) -> Iterator[tuple[str, nn.Module]]:
        for name, child in module.named_children():
            if isinstance(module, (nn.ModuleList, nn.Sequential)):
                yield f"{path}.{name}", child
            else:
                yield from inside(child, f"{path}.{name}")

    for name in nodes:
        for path, block in inside(executor.node(name), name):
            yield path.replace(f"{name}.network.", f"{name}.", 1), block
