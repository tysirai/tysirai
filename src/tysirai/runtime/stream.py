"""Stream executor.

The nodes of a graph are grouped into executors, one thread each (by default one executor per
node). Inside an executor, nodes run in topological order with direct values; between
executors, values go through links with the policy of the producer key in the `runtime`
section (`FIFO` by default). Items carry the sequence number of their input, so a node that
reads two paths, one of which dropped items, gets values of the same input.

The nodes are built by the reference executor, so on lossless links `run` yields the outputs of
`Executor.forward`, input by input and in order.

An executor that reads a `BATCH` key gathers several items, concatenates their values along the
first dimension (tensors, or lists), runs its nodes once, and splits each output back per item
by the sizes of the inputs, so the items go on with their own sequence numbers. Its other
streaming keys are joined to the items of the batch by their numbers; a CONSTANT key gives
one value per batch, not one per row.

Built on: torch (through the reference executor), threading, queue.
"""

from __future__ import annotations

import contextlib
import queue
import threading
import warnings
from collections.abc import Generator, Iterable, Iterator, Mapping
from typing import Any

import torch

from tysirai.core.executor import ExecutionError, Executor
from tysirai.core.graph import Graph
from tysirai.core.schema.runtime import EdgeSpec
from tysirai.runtime.control import SetParam
from tysirai.runtime.links import END, Closed, Link, pin

__all__ = ["StreamExecutor"]

JOIN_SECONDS = 5.0
"""How long the end of a run waits for each of its threads."""


class StreamExecutor:
    """Runs a validated graph on a stream of inputs.

    `executors` maps an executor name to its node names; nodes not listed get an executor of
    their own. An executor may read only from earlier executors.
    """

    def __init__(
        self,
        graph: Graph | Executor,
        *,
        executors: dict[str, list[str]] | None = None,
        device: torch.device | str | None = None,
        edges: Mapping[str, EdgeSpec] | None = None,
    ) -> None:
        if isinstance(graph, Executor):  # the nodes of a loaded model, with its weights
            self.eager, graph = graph, graph.graph
        else:
            self.eager = Executor(graph, device=device)
        self.graph = graph
        order = self.eager.order
        groups = {k: list(v) for k, v in (executors or {}).items()}
        owner: dict[str, str] = {}
        if "" in groups:
            raise ValueError("the executor name '' is reserved for the caller")
        for group, names in groups.items():
            for name in names:
                if name not in order or name in owner:
                    raise ValueError(f"executor {group!r}: unknown or repeated node {name!r}")
                owner[name] = group
        for name in order:
            if name not in owner:
                group = name
                while group in groups:  # never replace an executor named by the caller
                    group += "_"
                groups[group] = [name]
                owner[name] = group
        rank = {g: min(order.index(n) for n in names) for g, names in groups.items()}
        self.groups = {
            g: sorted(groups[g], key=order.index) for g in sorted(groups, key=rank.__getitem__)
        }
        self.owner = owner
        self.reads: dict[str, list[str]] = {}
        """Executor (or `""` for the caller) to the keys it reads from outside."""
        for group, names in self.groups.items():
            keys: list[str] = []
            for name in names:
                for ref in graph.nodes[name].inputs.values():
                    producer = ref.partition(":")[0] if ":" in ref else None
                    if producer in names or ref in keys:
                        continue
                    if producer is not None and rank[owner[producer]] > rank[group]:
                        raise ValueError(f"executor {group!r} reads {ref!r} of a later executor")
                    keys.append(ref)
            self.reads[group] = keys
        self.reads[""] = sorted(set(graph.document.outputs.values()))
        runtime = graph.document.runtime
        given = {**(runtime.edges if runtime is not None else {}), **(edges or {})}
        self.edges = {k: spec.model_copy() for k, spec in given.items()}  # checked = what runs
        self.threads: list[threading.Thread] = []  # those of the last run
        merged = {  # keys a merge that runs joins by item: the rows and the parent mask
            ref for name in self.eager.order if graph.nodes[name].cls.kind == "merge"
            for ref in graph.nodes[name].inputs.values()
        }  # fmt: skip
        for key in {k for keys in self.reads.values() for k in keys}:
            producer = key.partition(":")[0] if ":" in key else None
            # rows only matter to a merge: without one, a LIFO on rows drops them as before
            unit = graph.units.get(producer) if producer else graph.input_port(key)[1]
            rows = bool(merged and unit)
            if self._policy(key) in ("LIFO", "CONSTANT") and (rows or key in merged):
                # a dropped or repeated value gives a merge the rows or the mask of another item
                raise ValueError(
                    f"the {self._policy(key)} key {key!r} carries rows of a split or is read by "
                    "a merge; drop whole items before the split instead"
                )
            readers = [g or "the graph outputs" for g, keys in self.reads.items() if key in keys]
            if self._policy(key) == "LIFO" and len(readers) > 1:
                # each reader would drop other items, and a join of their paths waits for an
                # item that one of them dropped: the run stalls and can deadlock
                fix = (
                    "put its readers in the executor of its producer, or make it FIFO"
                    if "the graph outputs" in readers  # the outputs cannot join an executor
                    else "put its readers in one executor"
                )
                raise ValueError(
                    f"the LIFO key {key!r} is read by {len(readers)} executors {readers}; {fix}"
                )
        for group, keys in self.reads.items():
            batched = [k for k in keys if self._policy(k) == "BATCH"]
            if batched and not group:
                raise ValueError(f"the graph outputs cannot read the BATCH key {batched[0]!r}")
            if len(batched) > 1:
                raise ValueError(
                    f"executor {group!r} reads the BATCH keys {batched}; an executor batches "
                    "one key, the others are joined to its items"
                )
            per_item = [n for n in self.groups.get(group, []) if not self.eager.node(n).rowwise]
            if batched and per_item:
                raise ValueError(
                    f"executor {group!r} reads the BATCH key {batched[0]!r}, but its nodes "
                    f"{per_item} are not rowwise (Node.rowwise): their rows could mix items"
                )
            size = self._batch_size(group)
            for key in keys if size else []:
                spec = self.edges.get(key)
                if spec and spec.policy in ("FIFO", "BROADCAST") and spec.max and spec.max < size:
                    warnings.warn(
                        f"the {spec.policy} key {key!r} (max {spec.max}) is joined to the BATCH "
                        f"key {batched[0]!r} (max {size}): it can fill before a batch is "
                        f"complete, and each batch then waits for its timeout; give it a max of "
                        f"{2 * size}, or none",
                        RuntimeWarning,
                        stacklevel=2,
                    )
        if all(self._policy(k) == "CONSTANT" for k in self.reads[""]):
            raise ValueError("the graph outputs must read at least one non-CONSTANT link")
        read = {key for keys in self.reads.values() for key in keys}
        for group, keys in self.reads.items():
            if not group or any(self._policy(k) != "CONSTANT" for k in keys):
                continue
            # no streaming input: the executor runs once per value of its constants (once if
            # it reads none), so its outputs have no item numbers to join on
            produced = self._outputs(group) & read
            streamed = sorted(k for k in produced if self._policy(k) != "CONSTANT")
            if streamed:
                raise ValueError(
                    f"executor {group!r} reads no streaming key, so it runs once per value of "
                    f"its constants; the keys {streamed} that others read from it must be CONSTANT"
                )
        self.links: dict[str, dict[str, Link]] = {}
        self.active = threading.Event()
        """Set while a run is open; `links` stays after it, for the statistics."""
        self._swapping = threading.Lock()  # one swap at a time: all readers get the same value
        self._owner: Any = None  # the run that set `active`
        self._control: dict[str, queue.SimpleQueue[SetParam]] = {}

    def _outputs(self, group: str) -> set[str]:
        """The keys that the nodes of `group` give (read by others or not)."""
        return {f"{n}:{port}" for n in self.groups[group] for port in self.eager.node(n).wanted}

    def _policy(self, key: str) -> str:
        spec = self.edges.get(key)
        return spec.policy if spec is not None else "FIFO"

    def set_param(self, node: str, name: str, value: Any) -> None:
        """Set an attribute of a built node; its executor applies it before its next step."""
        if node not in self.owner or not hasattr(self.eager.node(node), name):
            raise ValueError(f"node {node!r} has no parameter {name!r}")
        self._control.setdefault(self.owner[node], queue.SimpleQueue()).put(
            SetParam(node, name, value)
        )

    def swap_constant(self, key: str, value: Any) -> None:
        """Replace the value of the `CONSTANT` link `key` in the current run: every executor
        that reads it gets `value` from its next step, and later values of the producer are
        ignored until the run ends (a gallery swapped while the stream runs, for example)."""
        if self._policy(key) != "CONSTANT":
            raise ValueError(f"{key!r} is not a CONSTANT link")
        links = [links[key] for links in self.links.values() if key in links]
        if not links or not self.active.is_set():  # links of an ended run are never read
            raise ValueError(f"no running stream reads {key!r}")

        def check(current: Any) -> None:
            # the rows may change (a gallery of other size); what each row is may not
            if (
                isinstance(current, torch.Tensor)
                and isinstance(value, torch.Tensor)
                and (
                    value.ndim != current.ndim  # a scalar for a vector, for example
                    or value.shape[1:] != current.shape[1:]
                    or value.dtype != current.dtype
                )
            ):
                raise ValueError(
                    f"{key!r}: a value of shape (N, {', '.join(map(str, current.shape[1:]))}) "
                    f"and {current.dtype} is expected, got {tuple(value.shape)} {value.dtype}"
                )

        # checked against the value each link holds, all of them under their locks; an early
        # swap waits for the first value of the producer
        with self._swapping:
            pin(links, value, check)

    def dropped(self) -> dict[str, int]:
        """Items dropped by the `LIFO` links of the current run, per producer key."""
        out: dict[str, int] = {}
        for links in self.links.values():
            for key, link in links.items():
                if link.policy == "LIFO":
                    out[key] = out.get(key, 0) + link.dropped
        return out

    def batched(self) -> dict[str, dict[str, float]]:
        """The `BATCH` links of the current run, per producer key: the number of batches, the
        items in them, the largest batch, the groups of items of one size that ran (as many as
        the batches when all sizes are equal) and the milliseconds the batches waited in all."""
        out: dict[str, dict[str, float]] = {}
        for links in self.links.values():
            for key, link in links.items():
                if link.policy == "BATCH":  # summed over the executors that read the key
                    stats = out.setdefault(
                        key,
                        {"batches": 0, "items": 0, "largest": 0, "groups": 0, "waited_ms": 0.0},
                    )
                    stats["batches"] += link.batches
                    stats["items"] += link.batched
                    stats["largest"] = max(stats["largest"], link.largest)
                    stats["groups"] += link.groups
                    stats["waited_ms"] += 1000 * link.waited
        return out

    def run(self, inputs: Iterable[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        """Yield the public outputs of each input that reaches the end of the graph."""
        indexed = self.run_indexed(inputs)
        try:
            for _, outputs in indexed:
                yield outputs
        finally:
            # a caller that stops early closes this generator; the run's cleanup (threads
            # joined, late errors warned) must run now, not when the garbage collector finds it
            indexed.close()

    def run_indexed(
        self, inputs: Iterable[dict[str, Any]]
    ) -> Generator[tuple[int, dict[str, Any]]]:
        """As `run`, with the number of the input of each output (counted from 0); an input
        dropped by a `LIFO` link gives no output.

        `inputs` is read in a thread of its own. When the stream stops while that thread is
        blocked in `next(inputs)` (a camera that waits for a frame), the thread ends at its
        next item, not before; a source that can block for long should time out by itself.
        """
        run = _Run(
            {
                group: {key: self._link(key, group) for key in keys}
                for group, keys in self.reads.items()
            }
        )
        self.links = run.links  # for `dropped`; the threads of this run use `run` only
        self.active.set()
        self._owner = run  # a run closed later than a newer one does not end its swaps
        threads = [threading.Thread(target=self._source, args=(run, inputs), daemon=True)]
        threads += [
            threading.Thread(target=self._executor, args=(run, group), name=group, daemon=True)
            for group in self.groups
        ]
        self.threads = threads  # so that a caller can wait for a failed run to stop
        ended: int | None = None
        try:
            for thread in threads:  # inside the try: a failed start still closes the run
                thread.start()
            while True:
                try:
                    got = _gather(run.links[""])
                except Closed:
                    break
                if got is None:
                    ended = len(run.errors)  # later errors come after the last output
                    break
                seq, values = got
                outputs = self.graph.document.outputs.items()
                yield seq, {public: values[ref] for public, ref in outputs}
        finally:
            if self._owner is run:
                self.active.clear()
            # errors after the outputs ended, or after the caller closed the run early, are
            # warnings: they come once nothing is given any more
            cut = len(run.errors) if ended is None else ended
            run.close()
            for thread in threads:
                if thread.ident is not None:  # started
                    thread.join(timeout=JOIN_SECONDS)
            # a refresh of constants can outlive the last output: what it does then is
            # reported, but does not turn a finished run into a failure
            running = [t.name for t in threads[1:] if t.is_alive()]
            if running:
                warnings.warn(
                    f"stream: the executors {running} still ran {JOIN_SECONDS:g} s after the "
                    "end of the run; an error they raise now is not reported",
                    RuntimeWarning,
                    stacklevel=2,
                )
            for late in run.errors[cut:]:
                warnings.warn(
                    f"stream: an executor failed after the end of the run: {late}",
                    RuntimeWarning,
                    stacklevel=2,
                )
        errors = run.errors[:cut]
        if errors:
            error = errors[0]
            if isinstance(error, ExecutionError):
                raise error
            raise ExecutionError(f"stream failed: {error}") from error

    def _batch_size(self, group: str) -> int:
        """The largest batch of the `BATCH` key that `group` reads; 0 without one."""
        key = next((k for k in self.reads[group] if self._policy(k) == "BATCH"), None)
        return Link("BATCH", self.edges[key].max).size if key is not None else 0

    def _link(self, key: str, group: str) -> Link:
        spec = self.edges.get(key)
        link = Link(spec.policy, spec.max, spec.timeout_ms) if spec is not None else Link()
        if link.policy == "FIFO" and (spec is None or spec.max is None):
            # joined to a batch: it holds as much as the BATCH link, or it fills first, stops
            # their common producer and the batch waits for its timeout
            link.size = max(link.size, 2 * self._batch_size(group))
        return link

    def _source(self, run: _Run, inputs: Iterable[dict[str, Any]]) -> None:
        names = set(self.graph.document.inputs)
        try:
            with run.modes():
                for seq, item in enumerate(inputs):
                    if set(item) != names:
                        missing, unknown = sorted(names - set(item)), sorted(set(item) - names)
                        raise ExecutionError(f"inputs: missing {missing}, unknown {unknown}")
                    run.send(names, seq, item)
                run.finish(names)
        except Closed:
            pass
        except BaseException as exc:
            run.fail(exc)

    def _executor(self, run: _Run, group: str) -> None:
        names = self.groups[group]
        outputs = self._outputs(group) & {key for keys in self.reads.values() for key in keys}
        control = self._control.setdefault(group, queue.SimpleQueue())
        links = run.links[group]
        batch = next((k for k, link in links.items() if link.policy == "BATCH"), None)
        if all(link.policy == "CONSTANT" for link in links.values()):
            self._constant_executor(run, group, outputs)
            return
        ahead: dict[str, Any] = {}  # the items of the joined links read past a batch
        try:
            with run.modes():
                while True:
                    many: list[_Group] = []
                    if batch is None:
                        one = _gather(links)
                        if one is None:
                            break
                        seq, values = one
                    else:
                        gathered = _gather_batch(links, batch, ahead)
                        constants: dict[str, Any] = {}  # one value for the whole batch
                        if gathered is None or not _constants(links, constants):
                            break
                        many = gathered
                    while not control.empty():
                        message = control.get()
                        setattr(self.eager.node(message.node), message.name, message.value)
                    if batch is None:
                        for name in names:
                            self.eager.step(name, values)
                        run.send(outputs, seq, values)
                        continue
                    done: dict[int, dict[str, Any]] = {}
                    for seqs, sizes, merged in many:
                        values = {**merged, **constants}
                        for name in names:
                            self.eager.step(name, values)
                        parts = {key: _split(key, values[key], sizes) for key in outputs}
                        for i, seq in enumerate(seqs):
                            done[seq] = {key: part[i] for key, part in parts.items()}
                    for seq in sorted(done):  # the groups mix the order of the items
                        run.send(outputs, seq, done[seq])
                run.finish(outputs)
        except Closed:
            pass
        except BaseException as exc:
            run.fail(exc)

    def _constant_executor(self, run: _Run, group: str, outputs: set[str]) -> None:
        """An executor without a streaming input: its nodes run on the first values of its
        constants, then each time one of them is put again; without inputs, once."""
        links = run.links[group]
        control = self._control.setdefault(group, queue.SimpleQueue())
        changed = threading.Event()
        for link in links.values():
            link.changed = changed  # set before the first read: no new value is missed
        try:
            with run.modes():
                seq, last = 0, None
                while True:
                    changed.clear()  # before the read: a put during it shows on the next wait
                    values: dict[str, Any] = {}
                    if not _constants(links, values):
                        break
                    if last is None or any(values[k] is not last[k] for k in values):
                        while not control.empty():
                            message = control.get()
                            setattr(self.eager.node(message.node), message.name, message.value)
                        for name in self.groups[group]:
                            self.eager.step(name, values)
                        run.send(outputs, seq, values)
                        seq, last = seq + 1, values
                    if not links:
                        break
                    changed.wait()
            run.finish(outputs)
        except Closed:
            pass
        except BaseException as exc:
            run.fail(exc)


class _Run:
    """The links, errors and autograd modes of one call of `run`, shared by its threads only,
    so a thread of a stopped run never writes into a later run."""

    def __init__(self, links: dict[str, dict[str, Link]]) -> None:
        self.links = links
        self.errors: list[BaseException] = []
        self.grad = torch.is_grad_enabled()  # thread-local in torch: the workers copy them
        self.inference = torch.is_inference_mode_enabled()

    def modes(self) -> contextlib.ExitStack:
        stack = contextlib.ExitStack()
        stack.enter_context(torch.inference_mode(self.inference))
        stack.enter_context(torch.set_grad_enabled(self.grad))
        return stack

    def consumers(self, key: str) -> list[Link]:
        return [links[key] for links in self.links.values() if key in links]

    def close(self) -> None:
        for links in self.links.values():
            for link in links.values():
                link.close()

    def fail(self, error: BaseException) -> None:
        self.errors.append(error)
        self.close()

    def send(self, keys: Iterable[str], seq: int, values: dict[str, Any]) -> None:
        for key in keys:
            for link in self.consumers(key):
                link.put((seq, values[key]))

    def finish(self, keys: Iterable[str]) -> None:
        for key in keys:
            for link in self.consumers(key):
                link.put(END)


_Group = tuple[list[int], list[int], dict[str, Any]]
"""Items that run together: their sequence numbers, their sizes along the first dimension and
the merged values."""


def _gather_batch(links: dict[str, Link], key: str, ahead: dict[str, Any]) -> list[_Group] | None:
    """The items of one batch of the `BATCH` link `key`, in groups whose values have the same
    shape after the first dimension; `None` at the end of the stream.

    The other streaming links are joined item by item: each gives its item of the same
    number, read past older ones; an item that another path dropped is left out of the batch
    (`ahead` keeps the newer item read meanwhile). Their values are merged in the same way
    and must have the rows of the batch key, item by item."""
    joined = [k for k, link in links.items() if k != key and link.policy != "CONSTANT"]
    while True:
        items = links[key].get_batch()
        if items[0] is END:
            return None
        rows: list[tuple[int, dict[str, Any]]] = []
        for seq, value in items:
            row: dict[str, Any] | None = {key: value}
            for k in joined:
                item = ahead.pop(k, None) or links[k].get()
                while item is not END and item[0] < seq:
                    item = links[k].get()
                if item is END:
                    return None
                if item[0] > seq:  # this path dropped the item
                    ahead[k] = item
                    row = None
                elif row is not None:  # still read the other links, or a full one blocks
                    row[k] = item[1]
            if row is not None:
                rows.append((seq, row))
        if rows:
            break
    keys = [key, *joined]
    sizes: list[int] = []
    for k in keys:
        _check_kinds(k, [row[k] for _, row in rows])
        rowed = [len(row[k]) for _, row in rows]
        if k == key:
            sizes = rowed
        elif rowed != sizes:
            raise ExecutionError(
                f"BATCH {key!r}: the joined key {k!r} has {rowed} rows per item, not {sizes}; "
                "rowwise nodes would mix items"
            )
    alike: dict[tuple[Any, ...], list[tuple[int, dict[str, Any]]]] = {}
    for seq, row in rows:
        shapes = tuple(v.shape[1:] if isinstance(v, torch.Tensor) else None for v in row.values())
        alike.setdefault(shapes, []).append((seq, row))
    links[key].groups += len(alike)
    return [
        (
            [seq for seq, _ in group],
            [len(row[key]) for _, row in group],
            {k: _merge([row[k] for _, row in group]) for k in keys},
        )
        for group in alike.values()
    ]


def _merge(parts: list[Any]) -> Any:
    """The values of the items of a group, merged along the first dimension."""
    if isinstance(parts[0], torch.Tensor):
        return torch.cat(parts)
    return [x for v in parts for x in v]


def _check_kinds(key: str, parts: list[Any]) -> None:
    """The values of a batch must be lists, or tensors of one dtype on one device."""
    if all(isinstance(v, torch.Tensor) and v.dim() > 0 for v in parts):
        kinds = sorted({f"{v.dtype} on {v.device}" for v in parts})
        if len(kinds) > 1:  # `cat` would promote a dtype
            raise ExecutionError(f"BATCH {key!r}: items of {kinds} cannot be batched")
        return
    if all(isinstance(v, list) for v in parts):
        return
    names = sorted({type(v).__name__ for v in parts})
    raise ExecutionError(f"BATCH {key!r}: only tensors and lists are batched, got {names}")


def _split(key: str, value: Any, sizes: list[int]) -> list[Any]:
    """An output of a batch, back per item: its first dimension must be the batch's."""
    total = sum(sizes)
    if isinstance(value, torch.Tensor) and value.dim() > 0 and len(value) == total:
        return list(torch.split(value, sizes))
    if isinstance(value, list) and len(value) == total:
        ends = [sum(sizes[: i + 1]) for i in range(len(sizes))]
        return [list(value[end - n : end]) for end, n in zip(ends, sizes, strict=True)]
    raise ExecutionError(
        f"BATCH: the output {key!r} cannot be split back per item: its first dimension is not "
        f"the {total} rows of the batch"
    )


def _gather(links: dict[str, Link]) -> tuple[int, dict[str, Any]] | None:
    """One value per link, all of the same input; `None` at the end of the stream.

    Links that dropped items are ahead: the others skip their older items to catch up.
    """
    streams = {k: link for k, link in links.items() if link.policy != "CONSTANT"}
    items = {k: link.get() for k, link in streams.items()}
    while True:
        if any(item is END for item in items.values()):
            return None
        top = max(item[0] for item in items.values())
        behind = [k for k, item in items.items() if item[0] < top]
        if not behind:
            break
        for k in behind:
            items[k] = streams[k].get()
    values = {k: item[1] for k, item in items.items()}
    return (top, values) if _constants(links, values) else None


def _constants(links: dict[str, Link], values: dict[str, Any]) -> bool:
    """Adds the current value of each CONSTANT link to `values`; `False` at the end of the
    stream. A batch gets one value, as is: its rowwise nodes read it for every row."""
    for k, link in links.items():
        if link.policy == "CONSTANT":
            item = link.get()
            if item is END:
                return False
            values[k] = item[1]
    return True
