"""Reference executor.

Runs `module` and `external` nodes in topological order on one device; an `external` node
(text generation) calls its engine in-process. Its outputs define what a graph
computes; faster executors must reproduce them.

Built on: torch.
"""

from __future__ import annotations

import contextlib
import itertools
import warnings
from collections.abc import Callable, Iterable, Mapping
from contextlib import nullcontext
from typing import Any, cast

import torch
from torch import nn

from tysirai.core.graph import Graph, GraphError
from tysirai.core.node import Node
from tysirai.core.types import ELLIPSIS, Port, Tensor

RUNNABLE = frozenset({"module", "external", "split", "merge"})
"""Node kinds the reference executor runs (a split or a merge runs on the whole batch, as a
module); `loop` and `graph` come later."""

UNUSED_SETTINGS = ("deterministic", "devices", "nodes", "taps")
"""The settings of the `runtime` section that no executor reads yet."""


class ExecutionError(RuntimeError):
    """A node failed or returned something other than its declared outputs."""


class NodeOutOfMemoryError(ExecutionError, torch.OutOfMemoryError):
    """A node ran out of device memory: caught as either of the two."""


class Executor(nn.Module):
    """Executes a validated graph. Node modules live in a `ModuleDict`, so `state_dict`,
    `.to()` and `torch.compile` work as for any module.

    Nodes whose outputs nobody consumes are not built and not run. Optional outputs are
    requested from a node only if something consumes them; `extra_outputs` adds producer keys
    (`node:port`) that `run` should return too, for debugging.
    """

    def __init__(
        self,
        graph: Graph,
        *,
        extra_outputs: Iterable[str] = (),
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.graph = graph
        self.extra_outputs = list(extra_outputs)
        for key in self.extra_outputs:
            node, _, port = key.partition(":")
            if node not in graph.nodes or port not in graph.nodes[node].outputs:
                raise ValueError(f"unknown producer key {key!r}")
        wanted = graph.wanted_outputs(self.extra_outputs)
        self.order = [n for n in graph.order if wanted[n]]
        unsupported = [n for n in self.order if graph.nodes[n].cls.kind not in RUNNABLE]
        if unsupported:
            kinds = {n: graph.nodes[n].cls.kind for n in unsupported}
            raise NotImplementedError(
                f"the reference executor runs {sorted(RUNNABLE)} nodes only in this version; "
                f"got {kinds}"
            )
        runtime = graph.document.runtime
        if unused := [k for k in UNUSED_SETTINGS if runtime is not None and getattr(runtime, k)]:
            # of this line (`stacklevel=1`): a graph that is built twice in a run gives it once
            name = f" {graph.document.task!r}" if graph.document.task else ""  # a stack has several
            warnings.warn(
                f"the runtime settings {', '.join(unused)} of the graph{name} have no effect: this "
                "version checks them, but does not use them",
                UserWarning,
                stacklevel=1,
            )
        self.nodes = nn.ModuleDict()
        self.devices: dict[str, torch.device] = {}
        """Node to the device its inputs are moved to before it runs (set by `place`)."""
        self.check_ports = False
        """Check the rank and the dtype of each tensor that goes into or out of a node against
        its declared port (`evaluate` turns it on)."""
        self.stand_ins: dict[str, Callable[[dict[str, Any]], None]] = {}
        """Node to what `step` calls on the values in its place: an exported network
        (`tysirai.models.export.load_export`)."""
        self.keys = module_keys(self.order)
        """Graph node name to its key in `nodes` (the same name unless it clashes)."""
        with torch.device(device) if device is not None else nullcontext():
            for name in self.order:
                bound = graph.nodes[name]
                try:
                    module = bound.node_type.build(bound.args, bound.build)  # type: ignore[arg-type]
                except (TypeError, ValueError) as exc:  # a value the constructor refuses
                    raise GraphError(
                        [f"nodes.{name} ({bound.node_type.name}): cannot be built: {exc}"]
                    ) from exc
                except Exception as exc:  # other errors keep their type, with the node named
                    exc.add_note(f"while building node {name!r} ({bound.node_type.name})")
                    raise
                module.wanted = wanted[name]
                # not `self.nodes[key] = module`, which refuses a name that a newer torch gives to
                # an attribute of its own: the names of the weights would then change with torch
                self.nodes._modules[self.keys[name]] = module
        self.release = self._release()
        """Node to the values `run` drops after it: those it reads last, and its outputs
        that nothing reads."""
        read = {ref for name in self.order for ref in self.graph.nodes[name].inputs.values()}
        self.unread = [n for n in self.graph.document.inputs if n not in read]
        """Graph inputs that no built node reads (a public output names a `node:port`, never
        an input): `run` drops them before the first node."""

    def _release(self) -> dict[str, list[str]]:
        kept = {*self.graph.document.outputs.values(), *self.extra_outputs}
        last: dict[str, str] = {}
        for name in self.order:
            bound = self.graph.nodes[name]
            for port in bound.outputs:
                last[f"{name}:{port}"] = name
            for ref in bound.inputs.values():
                last[ref] = name
        release: dict[str, list[str]] = {name: [] for name in self.order}
        for ref, name in last.items():
            if ref not in kept:
                release[name].append(ref)
        return release

    def _load_from_state_dict(self, state_dict: dict[str, Any], prefix: str, *args: Any) -> None:
        """Read also the weights of a node under the other form of its key: until v0.1.9 the
        reserved names were those of the installed torch."""
        for name, key in self.keys.items():
            other = f"{name}_node" if key == name else name
            old, new = f"{prefix}nodes.{other}.", f"{prefix}nodes.{key}."
            if other in self.keys.values() or any(k.startswith(new) for k in state_dict):
                continue
            for k in [k for k in state_dict if k.startswith(old)]:
                state_dict[new + k.removeprefix(old)] = state_dict.pop(k)
        super()._load_from_state_dict(state_dict, prefix, *args)

    def node(self, name: str) -> Node:
        """The built module of a graph node, by its name in the graph."""
        return cast(Node, self.nodes[self.keys[name]])

    def place(
        self, placement: Mapping[str, torch.device | str], default: torch.device | str | None = None
    ) -> None:
        """Put nodes on devices (`runtime.placement`): each key is a node, or a component of
        a stack, whose inlined nodes are named `<component>__<node>`; the longest matching key
        wins, and the other nodes go to `default` when it is given. From then on the inputs
        of a placed node, and of every node with weights or buffers, are moved to its device
        before it runs, in eager and stream mode alike."""

        def keys(name: str) -> list[str]:
            return [k for k in placement if name == k or name.startswith(f"{k}__")]

        named = {k for name in self.graph.nodes for k in keys(name)}  # unused nodes count too
        unknown = sorted(set(placement) - named)
        if unknown:
            raise ValueError(f"placement: no node or component named {unknown}")
        for wanted in {*placement.values(), *([default] if default is not None else [])}:
            try:  # an unavailable device fails here, before any run
                torch.empty(0, device=wanted)
            except AssertionError as exc:  # a PyTorch built without this backend
                raise RuntimeError(f"placement: {wanted} is not available: {exc}") from exc
        moved: list[tuple[str, torch.device | None, torch.device | None]] = []
        try:
            for name in self.order:
                found = keys(name)
                target = placement[max(found, key=len)] if found else default
                if target is None:
                    continue
                node = self.node(name)
                # recorded before the move: a failed move can leave part of the node moved
                moved.append((name, self.devices.get(name), _held_on(node)))
                device = torch.device(target)
                node.to(device)
                self.devices[name] = device
        except BaseException:  # a move failed (out of memory): the model stays as it was
            for name, entry, before in reversed(moved):
                if before is not None:
                    with contextlib.suppress(Exception):  # restore the others all the same
                        self.node(name).to(before)
                if entry is None:
                    self.devices.pop(name, None)
                else:
                    self.devices[name] = entry
            raise

    def forward(self, **inputs: Any) -> dict[str, Any]:
        """Run the graph; return the public outputs."""
        return self.run(inputs)["outputs"]

    def run(self, inputs: dict[str, Any]) -> dict[str, Any]:
        """Run the graph; return `{"outputs": public outputs, "values": extra outputs}`.

        An input may be left out when all that reads it ends at optional ports (the texts of an
        image and text model): the nodes before such a port are skipped, and an optional output
        that its node does not give then is left out of the public outputs. It is an error when
        another node or an extra output needs it."""
        missing = set(self.graph.document.inputs) - set(inputs)
        unknown = set(inputs) - set(self.graph.document.inputs)
        skipped = self._skipped(missing) if missing else frozenset()
        if skipped is None or unknown:
            raise ExecutionError(f"inputs: missing {sorted(missing)}, unknown {sorted(unknown)}")
        values: dict[str, Any] = dict(inputs)
        for ref in self.unread:
            values.pop(ref, None)
        for name in self.order:
            if name not in skipped:
                self.step(name, values)
            for ref in self.release[name]:
                values.pop(ref, None)
        outputs = {
            public: values[ref]
            for public, ref in self.graph.document.outputs.items()
            if ref in values or not missing
        }
        if absent := [key for key in self.extra_outputs if key not in values]:
            raise ExecutionError(f"{absent} cannot be given without the inputs {sorted(missing)}")
        extra = {key: values[key] for key in self.extra_outputs}
        return {"outputs": outputs, "values": extra}

    def _skipped(self, missing: set[str]) -> frozenset[str] | None:
        """The nodes that cannot run without the inputs `missing`, or None when something that is
        needed depends on them."""
        if missing & set(self.unread):
            return None
        kept = {*self.graph.document.outputs.values(), *self.extra_outputs}
        absent: set[str] = set(missing)
        skipped: set[str] = set()
        for name in self.order:
            bound = self.graph.nodes[name]
            lost = {port for port, ref in bound.inputs.items() if ref in absent}
            if not lost:
                continue
            if all(bound.cls.inputs[port].optional for port in lost):
                if lost == set(bound.inputs):
                    return None  # nothing is left for this node
                continue
            made = {f"{name}:{port}" for port in bound.outputs}
            if made & kept or name in self.stand_ins:
                return None
            skipped.add(name)
            absent |= made
        return frozenset(skipped)

    def step(self, name: str, values: dict[str, Any]) -> None:
        """Run one node on `values` (input names and `node:port` keys) and add its outputs."""
        if name in self.stand_ins:
            self.stand_ins[name](values)
            return
        node = self.node(name)
        bound = self.graph.nodes[name]
        for port, ref in bound.inputs.items():
            if ref not in values and not bound.cls.inputs[port].optional:
                raise ExecutionError(
                    f"node {name!r} needs {ref!r} for its input {port!r}, and it has no value: an "
                    "input of the graph was left out"
                )
        kwargs = {port: values[ref] for port, ref in bound.inputs.items() if ref in values}
        if self.devices:  # a transfer at the link; what a node holds wins after a later `.to()`
            device = _held_on(node) or self.devices.get(name)
            if device is not None:
                kwargs = {port: _moved(value, device) for port, value in kwargs.items()}
        if self.check_ports:
            _check_values(
                name, bound.node_type.name, "input", bound.cls.inputs, kwargs, bound.cls.ragged
            )
        try:
            result = node(**kwargs)
        except Exception as exc:
            where = f"node {name!r} ({bound.node_type.name})"
            memory = isinstance(exc, torch.OutOfMemoryError)
            error = NodeOutOfMemoryError if memory else ExecutionError
            raise error(f"{where} failed: {exc}") from exc
        if not isinstance(result, dict):
            raise ExecutionError(f"node {name!r} returned {type(result).__name__}, not a dict")
        for port in node.wanted:
            if port not in result:
                if bound.outputs[port].optional and len(kwargs) < len(bound.inputs):
                    continue  # it belongs to an input that was left out
                raise ExecutionError(f"node {name!r} did not return output {port!r}")
        if self.check_ports:
            _check_values(name, bound.node_type.name, "output", bound.outputs, result)
        for port, value in result.items():
            values[f"{name}:{port}"] = value


def _held_on(node: nn.Module) -> torch.device | None:
    """The device of the weights of a node, or of its buffers; `None` for a node without them."""
    held = next(itertools.chain(node.parameters(), node.buffers()), None)
    return None if held is None else held.device


def _family(dtype: torch.dtype | str) -> str:
    """float, int, uint8, bool or complex: a port declares its family, not its width, so a half
    precision or an autocast run fits a float32 port. `uint8` holds pixels, not indexes."""
    dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    if dtype == torch.bool:
        return "bool"
    if dtype == torch.uint8:
        return "uint8"
    if dtype.is_complex:
        return "complex"
    return "float" if dtype.is_floating_point else "int"


def _check_values(
    name: str,
    kind: str,
    side: str,
    ports: Mapping[str, Port],
    values: Mapping[str, Any],
    lists: frozenset[str] = frozenset(),
) -> None:
    """Raise `ExecutionError` for a tensor whose rank or dtype does not fit its declared port, also
    for each item of a `ragged` output. An input in `Node.ragged` may have a list, which is not
    checked; other values (texts) are not checked either."""
    for port, value in values.items():
        spec = ports.get(port)
        if not isinstance(spec, Tensor):
            continue
        where = f"node {name!r} ({kind}): {side} {port!r}"
        if isinstance(value, torch.Tensor):
            if not _fits(spec, value):
                raise ExecutionError(f"{where} is declared {spec.describe()}, got {_got(value)}")
        elif not isinstance(value, (list, tuple)) or port in lists:
            continue
        elif spec.ragged:
            for i, item in enumerate(value):
                if not isinstance(item, torch.Tensor):
                    got = type(item).__name__
                elif _fits(spec, item, item=True):
                    continue
                else:
                    got = _got(item)
                raise ExecutionError(
                    f"{where} is declared {spec.describe()}, got {got} for item {i}"
                )
        elif value and all(isinstance(item, torch.Tensor) for item in value):
            warnings.warn(
                f"{where} is a list of tensors, and its port is declared for one tensor. An output "
                "with items of different sizes needs `ragged=True` on its port, and an input that "
                "takes them needs `Node.ragged`. This is an error from v0.3.0",
                UserWarning,
                stacklevel=1,  # of this line: once per node and port
            )


def _fits(spec: Tensor, value: torch.Tensor, *, item: bool = False) -> bool:
    """Whether the rank and the dtype of `value` are those of the port; for an `item` of a ragged
    output, whose shape is that of the port without `B`, its dimensions with a number too."""
    dims = spec.dims[1:] if item else spec.dims
    if ELLIPSIS in dims:
        fits = value.dim() >= len(dims) - 1
    else:
        fits = value.dim() == len(dims)
        if fits and item:
            fits = all(d == n for d, n in zip(dims, value.shape, strict=True) if isinstance(d, int))
    return fits and (spec.dtype is None or _family(spec.dtype) == _family(value.dtype))


def _got(value: torch.Tensor) -> str:
    return f"shape {tuple(value.shape)}, {str(value.dtype).removeprefix('torch.')}"


def _moved(value: Any, device: torch.device) -> Any:
    """`value` with its tensors on `device` (also inside lists, tuples and dicts)."""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, (list, tuple)):
        return type(value)(_moved(v, device) for v in value)
    if isinstance(value, dict):
        return {k: _moved(v, device) for k, v in value.items()}
    return value


RESERVED = frozenset(
    """
    T_destination _apply _backward_hooks _backward_pre_hooks _buffers _call_impl
    _compiled_call_impl _forward_hooks _forward_hooks_always_called _forward_hooks_with_kwargs
    _forward_pre_hooks _forward_pre_hooks_with_kwargs _get_backward_hooks
    _get_backward_pre_hooks _get_name _is_full_backward_hook _load_from_state_dict
    _load_state_dict_post_hooks _load_state_dict_pre_hooks _maybe_warn_non_full_backward_hook
    _modules _named_members _non_persistent_buffers_set _parameters
    _register_load_state_dict_pre_hook _register_state_dict_hook _replicate_for_data_parallel
    _save_to_state_dict _slow_forward _state_dict_hooks _state_dict_pre_hooks _version
    _wrapped_call_impl add_module apply bfloat16 buffers call_super_init children clear
    compile cpu cuda double dump_patches eval extra_repr float forward get_buffer
    get_extra_state get_parameter get_submodule half ipu items keys load_state_dict modules
    mtia named_buffers named_children named_modules named_parameters parameters pop
    register_backward_hook register_buffer register_forward_hook register_forward_pre_hook
    register_full_backward_hook register_full_backward_pre_hook
    register_load_state_dict_post_hook register_load_state_dict_pre_hook register_module
    register_parameter register_state_dict_post_hook register_state_dict_pre_hook
    requires_grad_ set_extra_state set_submodule share_memory state_dict to to_empty train
    training type update values xpu zero_grad
    """.split()  # noqa: SIM905  (one name per line would take 90 lines)
)
"""The attributes of `nn.ModuleDict` in torch 2.9. The list is fixed, since the names of the weights
in `model.safetensors` depend on it: a new version of torch must not change them."""


def module_keys(names: list[str]) -> dict[str, str]:
    """The key of each node in the names of the weights (`nodes.<key>.*`): the node name, unless
    it is `RESERVED` (`training`, `forward`, ...); these get a `_node` suffix that is kept
    unique."""
    keys: dict[str, str] = {}
    used = set(names)
    for name in names:
        key = name
        while key in RESERVED or (key != name and key in used):
            key += "_node"
        keys[name] = key
        used.add(key)
    return keys
