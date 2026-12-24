"""Serve mode (#241): one graph for many clients at once.

`Server(model)` runs the stream executor (`tysirai.runtime.stream`) on a queue of requests. A
request is one item of the stream: `submit(inputs)` returns a future with the outputs of that
request, and `infer(inputs)` waits for them. A `BATCH` link before a node (Section 7.1 of the
graph format) gathers the items of several requests, runs the node once, and splits its outputs
back per request, so a GPU node runs batches across clients.

1. Placement: `runtime.placement` of the graph, with `place` on top, as `tysirai run` does.
2. Limits: at most `max_pending` requests are in the server (queued, running, or cancelled
   but still queued); `submit` waits for a free place up to `wait` seconds, then raises
   `Busy`. A `timeout` bounds the whole request, the wait for a place included: a request
   that has not started when it expires fails with `TimeoutError` and is not run; a result
   that comes later is dropped and the request fails the same way.
3. Every request gets its own answer: `LIFO` links, which drop items, and `CONSTANT` links,
   which give the value of one request to the next ones, are refused. Result tensors are
   copied per request, so a result shares no memory with another request's.
4. `submit` checks each input against its input port and the input ports of the nodes that
   read it (a tensor, or a list of tensors where the graph accepts ragged items; its number
   of dimensions, its fixed sizes and its dtype; text as a list of strings; a chat as a list
   of conversations, each a list of messages with a `role`) and refuses a malformed request
   with `ValueError`, before it enters the stream. A node error fails the requests in the
   stream at that time, each with its own `ExecutionError` that names no other request (the
   error itself goes to the log of this module); the server waits for the threads of that
   stream to stop, then starts a new stream for the next requests. The items of a failed
   batch are not retried one by one: a retry would run a stateful node twice on the same
   items, and the node threads of the stream have stopped by then. A result that cannot be
   copied fails its request only. If the server thread stops on another error, the server
   closes and fails every request left.
5. The graph runs in inference mode and the model is put in evaluation mode (`eval`): a
   server computes no gradients, dropout is off and batch normalization uses its running
   statistics, so the answer to one request does not depend on the others in its batch.
6. The serving configuration is checked before the placement changes the model.
7. The callbacks of a future run on the server thread, after the place of the request is
   freed (a callback may submit again, without waiting: at capacity it gets `Busy`): keep
   them short, and never wait in one for another request of the same server. `close` also wakes
   the clients waiting for a place.
8. One graph serves every client: a node that keeps state across items (a tracker) sees the
   requests of all clients as one stream. Serve such a graph to one client. After an
   `ExecutionError`, its state may or may not include the failed request: to retry a request
   on a clean state, build the model again and serve the new model (a new server on the same
   model keeps the state of its nodes).
9. Input lists are copied at `submit` (shallow); input tensors are not: the graph may read
   them until the future of the request is done, even after a `TimeoutError`, and a tensor
   changed before then is not the one `submit` checked. Do not change or refill an input
   buffer before then; `infer` does not give that future, so use `submit` when a buffer is
   reused. On a GPU, a done future
   means the work was queued on the stream of the server: before a read of an output or a
   write of an input on another CUDA stream, synchronize (`tysirai.devices.synchronize`).
   An input made on another CUDA stream must be ready (synchronized) before `submit`. A
   request that ends in `TimeoutError` may have run: a stateful node may include it.

Built on: the stream executor, threading, queue, concurrent.futures.
"""

from __future__ import annotations

import itertools
import logging
import queue
import threading
import time
from collections.abc import Iterator, Mapping
from concurrent.futures import Future, InvalidStateError
from typing import Any

import torch

from tysirai.core.executor import ExecutionError
from tysirai.core.schema.runtime import EdgeSpec
from tysirai.core.types import ELLIPSIS, Chat, Port, Tensor, Text
from tysirai.runtime.stream import StreamExecutor

__all__ = ["Busy", "Server"]

log = logging.getLogger(__name__)


class Busy(RuntimeError):
    """The queue of the server is full."""


class _Request:
    __slots__ = ("deadline", "future", "held", "inputs")

    def __init__(self, inputs: dict[str, Any], deadline: float | None) -> None:
        self.inputs, self.deadline = inputs, deadline
        self.future: Future[dict[str, Any]] = Future()
        self.held = True  # its place in the server, freed once when the server settles it

    def late(self) -> bool:
        return self.deadline is not None and time.monotonic() > self.deadline

    def left(self) -> float | None:
        """Seconds until the deadline (None: no deadline)."""
        return None if self.deadline is None else max(0.0, self.deadline - time.monotonic())


def _owned(value: Any) -> Any:
    """`value` with every tensor copied, in dicts, lists and tuples too: the outputs split from
    a batch are views of the whole batch."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {k: _owned(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(_owned(v) for v in value)
    return value


def _check_input(name: str, port: Port, ragged: bool, value: Any) -> None:
    """Raise `ValueError` if `value` does not fit the graph input `name` of type `port`."""
    if isinstance(port, Text):
        if not isinstance(value, list | tuple) or not all(isinstance(v, str) for v in value):
            raise ValueError(f"input {name!r}: expected a list of strings")
        return
    if isinstance(port, Chat):
        if not isinstance(value, list) or not all(
            isinstance(chat, list)
            and all(isinstance(m, dict) and isinstance(m.get("role"), str) for m in chat)
            for chat in value
        ):
            raise ValueError(f"input {name!r}: expected a list of chats (lists of messages)")
        return
    if not isinstance(port, Tensor):
        return  # a port kind that a plugin adds: its nodes check it
    if ragged and isinstance(value, list):
        for item in value:  # each item without the batch dimension
            _check_tensor(name, port, port.dims[1:], item)
    else:
        _check_tensor(name, port, port.dims, value)
    # an empty batch would fail in a node, inside the stream that other requests share
    if port.dims[:1] == ("B",) and len(value) == 0:
        raise ValueError(f"input {name!r}: expected at least one item, got an empty batch")


def _check_tensor(name: str, port: Tensor, dims: tuple[Any, ...], value: Any) -> None:
    if not isinstance(value, torch.Tensor):
        raise ValueError(f"input {name!r}: expected a tensor, got {type(value).__name__}")
    # a fixed size (an int) must match, a named one may be any size; `...` takes the rest
    cut = dims.index(ELLIPSIS) if ELLIPSIS in dims else len(dims)
    head, tail = dims[:cut], dims[cut + 1 :]
    shape = tuple(value.shape)
    rank = len(head) + len(tail)
    fits = len(shape) >= rank if cut < len(dims) else len(shape) == rank
    sizes = (*shape[: len(head)], *(shape[len(shape) - len(tail) :] if tail else ()))
    fits = fits and all(
        not isinstance(d, int) or n == d for n, d in zip(sizes, (*head, *tail), strict=True)
    )
    if not fits:
        raise ValueError(
            f"input {name!r}: expected {port.describe()}, got shape {tuple(value.shape)}"
        )
    if port.dtype is not None and value.dtype != getattr(torch, port.dtype):
        raise ValueError(f"input {name!r}: expected dtype {port.dtype}, got {value.dtype}")


_STOP = object()


class Server:
    """Serves a built model (`tysirai.build`) to concurrent clients; see the module docstring.

    `executors` and `edges` are those of `StreamExecutor`. Use it as a context manager, or call
    `close`.
    """

    def __init__(
        self,
        model: Any,
        *,
        device: torch.device | str | None = None,
        place: Mapping[str, str] | None = None,
        executors: dict[str, list[str]] | None = None,
        edges: Mapping[str, EdgeSpec] | None = None,
        max_pending: int = 64,
    ) -> None:
        from tysirai.devices import as_device

        if max_pending < 1:
            raise ValueError("max_pending must be at least 1")
        self.stream = StreamExecutor(model.executor, executors=executors, edges=edges)
        # the stream copied the edge specs: the policies checked here are those every run uses
        for policy, why in (("LIFO", "drop items"), ("CONSTANT", "share one request's value")):
            keys = sorted(k for k, spec in self.stream.edges.items() if spec.policy == policy)
            if keys:
                raise ValueError(f"serve mode answers each request: the {policy} keys {keys} {why}")
        if device is not None:  # an alias (`cuda`), or a backend that a plugin registers
            device = as_device(device)
        runtime = model.document.runtime
        placement = {**(runtime.placement if runtime is not None else {}), **(place or {})}
        if placement:  # each node straight to its device, as `tysirai run`
            model.executor.place({k: as_device(v) for k, v in placement.items()}, default=device)
        elif device is not None:
            model.to(device)
        model.eval()  # dropout and batch normalization would mix the requests of a batch
        self.names = set(model.document.inputs)
        graph, built = model.graph, set(model.executor.order)
        self.ports: dict[str, list[tuple[Port, bool]]] = {}
        """Each graph input to its port and the input ports of the nodes that read it, with
        whether each takes a list of ragged items."""
        for name in self.names:
            self.ports[name] = [(graph.input_port(name)[0], graph.accepts_ragged(name))]
            for reader in sorted(graph.consumers.get(name, ())):
                node, _, port = reader.partition(".")
                if node in built:
                    cls = graph.nodes[node].cls
                    self.ports[name].append((cls.inputs[port], port in cls.ragged))
        self._queue: queue.Queue[Any] = queue.Queue()
        self._places = threading.BoundedSemaphore(max_pending)  # requests not answered yet
        self.max_pending = max_pending
        self._closed = threading.Event()
        self._admit = threading.Lock()  # a request is queued before the stop marker, or refused
        self._carry: list[Any] = []  # requests taken from the queue by a stream that ended
        self._started: dict[int, _Request] = {}  # the running stream's requests, by `seq`
        self._done = threading.Event()  # set: the running stream's source takes no more
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def submit(
        self,
        inputs: dict[str, Any],
        *,
        timeout: float | None = None,
        wait: float | None = None,
    ) -> Future[dict[str, Any]]:
        """Queue a request; its future gives its outputs. `timeout` (seconds) bounds the whole
        request, the wait for a place included; `wait` bounds the wait for a place in the queue
        (None: as long as needed)."""
        if self._closed.is_set():
            raise RuntimeError("the server is closed")
        if set(inputs) != self.names:  # refused here, so it never fails other requests
            missing, unknown = sorted(self.names - set(inputs)), sorted(set(inputs) - self.names)
            raise ValueError(f"inputs: missing {missing}, unknown {unknown}")
        for name, value in inputs.items():
            for port, ragged in self.ports[name]:
                _check_input(name, port, ragged, value)
        # lists are copied, so a list changed after `submit` is not the one checked, and a
        # tuple of strings becomes a list, the only sequence a `BATCH` link merges; tensors
        # are not copied (memory): see item 9
        inputs = {k: list(v) if isinstance(v, list | tuple) else v for k, v in inputs.items()}
        request = _Request(inputs, None if timeout is None else time.monotonic() + timeout)
        if threading.current_thread() in (self._thread, *self.stream.threads):
            wait = 0  # a callback: waiting would block the thread that frees the places
        left = request.left()
        limit = left if wait is None else wait if left is None else min(wait, left)
        if not self._acquire(limit):
            if wait is not None and (left is None or wait < left):
                raise Busy(f"{self.max_pending} requests are in the server; try again later")
            raise TimeoutError("the request timed out waiting for a place")
        with self._admit:
            if self._closed.is_set():
                self._places.release()
                raise RuntimeError("the server is closed")
            self._queue.put(request)
        return request.future

    def _acquire(self, limit: float | None) -> bool:
        """A place within `limit` seconds (None: no limit); a close wakes the wait."""
        end = None if limit is None else time.monotonic() + limit
        while True:
            step = 0.05 if end is None else max(0.0, min(0.05, end - time.monotonic()))
            if self._places.acquire(timeout=step):
                return True
            if self._closed.is_set():
                raise RuntimeError("the server is closed")
            if end is not None and time.monotonic() >= end:
                return False

    def _settle(
        self, request: _Request, result: Any = None, error: BaseException | None = None
    ) -> None:
        """Free the place of a request, then answer it (unless its client cancelled it). The
        place is freed first, so the callbacks of the future can submit again."""
        if request.held:
            request.held = False
            self._places.release()
        try:  # its client may cancel a queued request at any time
            if error is not None:
                request.future.set_exception(error)
            else:
                request.future.set_result(result)
        except InvalidStateError:
            pass  # cancelled or answered already

    def infer(self, inputs: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        """The outputs of one request (waits for them); `timeout` bounds the whole request."""
        deadline = None if timeout is None else time.monotonic() + timeout
        future = self.submit(inputs, timeout=timeout)
        return future.result(None if deadline is None else max(0.0, deadline - time.monotonic()))

    def batched(self) -> dict[str, dict[str, float]]:
        """The batch counters of the `BATCH` links (`StreamExecutor.batched`)."""
        return self.stream.batched()

    def close(self) -> None:
        """Answer the requests already queued, then stop."""
        with self._admit:
            if not self._closed.is_set():
                self._closed.set()
                self._queue.put(_STOP)
        self._thread.join()

    def __enter__(self) -> Server:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _serve(self) -> None:
        try:
            with torch.inference_mode():  # the stream copies the modes of this thread
                self._serve_requests()
        except BaseException as exc:  # no request may wait for a thread that has stopped
            log.exception("the server thread stopped")
            with self._admit:
                self._closed.set()
            self._done.set()
            for thread in self.stream.threads:  # answer running requests once no node reads them
                if thread.ident is not None and thread is not threading.current_thread():
                    thread.join()
            left = [*self._started.values(), *self._carry]
            while True:
                try:
                    left.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            for request in left:
                if isinstance(request, _Request):
                    self._settle(request, error=RuntimeError(f"the server stopped ({exc!r})"))
            raise

    def _serve_requests(self) -> None:
        stopped = [False]
        while not stopped[0]:
            started = self._started = {}  # by `seq`, the number of the item in the stream
            done = self._done = threading.Event()  # set: the source takes no more requests
            items = self.stream.run_indexed(self._requests(started, stopped, done))
            try:
                for seq, outputs in items:
                    request = started[seq]
                    late = TimeoutError("the request timed out")
                    if request.late():
                        self._settle(request, error=late)
                    else:
                        try:
                            result = _owned(outputs)
                        except Exception as exc:  # out of memory: this request fails, not the rest
                            error = RuntimeError(f"the result could not be copied ({exc})")
                            self._settle(request, error=error)
                        else:  # the copy may have taken the rest of its time
                            self._settle(
                                request, error=late if request.late() else None, result=result
                            )
                    del started[seq]
            except ExecutionError as exc:  # fail this stream's requests; serve the next ones
                done.set()
                for thread in self.stream.threads:  # no old call may overlap the next stream
                    thread.join()
                log.error("a stream failed: %s", exc)  # it may name other requests' values
                for request in started.values():
                    error = ExecutionError("a node failed while this request was in the stream")
                    self._settle(request, error=error)
                started.clear()
            finally:
                done.set()
                items.close()  # closes the run on any error, so its node threads stop

    def _requests(
        self, started: dict[int, _Request], stopped: list[bool], done: threading.Event
    ) -> Iterator[dict[str, Any]]:
        links = [link for group in self.stream.links.values() for link in group.values()]
        numbers = itertools.count()

        def ended() -> bool:  # this stream failed (its links close) or was left
            return done.is_set() or any(link.closed for link in links)

        while not ended():
            if self._carry:
                request = self._carry.pop(0)
            else:
                try:
                    request = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
            if ended():  # taken by the source of a stream that ended: the next one runs it
                self._carry.insert(0, request)
                return
            if request is _STOP:
                stopped[0] = True
                return
            if not request.future.set_running_or_notify_cancel():
                self._settle(request)  # cancelled by its client: its place is free
                continue
            if request.late():
                self._settle(request, error=TimeoutError("the request timed out in the queue"))
                continue
            started[next(numbers)] = request
            yield request.inputs
