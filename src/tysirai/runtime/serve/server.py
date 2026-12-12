"""Serve mode (TYSIR.md 7.1; #241): one graph for many clients at once.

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
4. A node error fails the requests in the stream at that time, each with its own
   `ExecutionError` that names no other request (the error itself goes to the log of this
   module); the server waits for the threads of that stream to stop, then starts a new
   stream for the next requests. A result that cannot be copied fails its request only. If
   the server thread stops on another error, the server closes and fails every request left.
5. The graph runs in inference mode: a server computes no gradients.
6. The serving configuration is checked before the placement changes the model.
7. The callbacks of a future run on the server thread: keep them short, and never wait in
   one for another request of the same server.
8. One graph serves every client: a node that keeps state across items (a tracker) sees the
   requests of all clients as one stream. Serve such a graph to one client.

Built on: the stream executor, threading, queue, concurrent.futures.
"""

from __future__ import annotations

import itertools
import logging
import queue
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import Future
from typing import Any

import torch

from tysirai.core.executor import ExecutionError
from tysirai.core.schema.runtime import EdgeSpec
from tysirai.runtime.stream import StreamExecutor

__all__ = ["Busy", "Server"]

log = logging.getLogger(__name__)


class Busy(RuntimeError):
    """The queue of the server is full."""


class _Request:
    __slots__ = ("deadline", "future", "inputs")

    def __init__(self, inputs: dict[str, Any], deadline: float | None) -> None:
        self.inputs, self.deadline = inputs, deadline
        self.future: Future[dict[str, Any]] = Future()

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
        for policy, why in (("LIFO", "drop items"), ("CONSTANT", "share one request's value")):
            keys = sorted(k for k, spec in self.stream.edges.items() if spec.policy == policy)
            if keys:
                raise ValueError(f"serve mode answers each request: the {policy} keys {keys} {why}")
        runtime = model.document.runtime
        placement = {**(runtime.placement if runtime is not None else {}), **(place or {})}
        if placement:  # each node straight to its device, as `tysirai run`
            model.executor.place({k: as_device(v) for k, v in placement.items()}, default=device)
        elif device is not None:
            model.to(device)
        self.names = set(model.document.inputs)
        self._queue: queue.Queue[Any] = queue.Queue()
        self._places = threading.BoundedSemaphore(max_pending)  # requests not answered yet
        self.max_pending = max_pending
        self._closed = threading.Event()
        self._admit = threading.Lock()  # a request is queued before the stop marker, or refused
        self._carry: list[Any] = []  # requests taken from the queue by a stream that ended
        self._started: dict[int, _Request] = {}  # the running stream's requests, by `seq`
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
        request = _Request(dict(inputs), None if timeout is None else time.monotonic() + timeout)
        left = request.left()
        limit = left if wait is None else wait if left is None else min(wait, left)
        if not self._places.acquire(timeout=limit):
            if wait is not None and (left is None or wait < left):
                raise Busy(f"{self.max_pending} requests are in the server; try again later")
            raise TimeoutError("the request timed out waiting for a place")
        with self._admit:
            if self._closed.is_set():
                self._places.release()
                raise RuntimeError("the server is closed")
            self._queue.put(request)
        return request.future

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
            left = [*self._started.values(), *self._carry]
            while True:
                try:
                    left.append(self._queue.get_nowait())
                except queue.Empty:
                    break
            for request in left:
                if isinstance(request, _Request) and not request.future.done():
                    error = RuntimeError(f"the server stopped ({type(exc).__name__})")
                    request.future.set_exception(error)
            raise

    def _serve_requests(self) -> None:
        stopped = [False]
        while not stopped[0]:
            started = self._started = {}  # by `seq`, the number of the item in the stream
            done = threading.Event()  # the source of a failed stream takes no more requests
            try:
                source = self._requests(started, stopped, done)
                for seq, outputs in self.stream.run_indexed(source):
                    request = started[seq]
                    if request.late():
                        request.future.set_exception(TimeoutError("the request timed out"))
                    else:
                        try:
                            result = _owned(outputs)
                        except Exception as exc:  # out of memory: this request fails, not the rest
                            error = RuntimeError(f"the result could not be copied ({exc})")
                            request.future.set_exception(error)
                        else:
                            request.future.set_result(result)
                    del started[seq]
            except ExecutionError as exc:  # fail this stream's requests; serve the next ones
                done.set()
                for thread in self.stream.threads:  # no old call may overlap the next stream
                    thread.join()
                log.error("a stream failed: %s", exc)  # it may name other requests' values
                for request in started.values():
                    if not request.future.done():
                        error = ExecutionError("a node failed while this request was in the stream")
                        request.future.set_exception(error)
                started.clear()
            finally:
                done.set()

    def _requests(
        self, started: dict[int, _Request], stopped: list[bool], done: threading.Event
    ) -> Iterator[dict[str, Any]]:
        links = [link for group in self.stream.links.values() for link in group.values()]
        numbers = itertools.count()
        release: Callable[[Any], None] = lambda _: self._places.release()  # noqa: E731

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
            # its place is freed once it has left the queue and has an answer (now, if cancelled)
            request.future.add_done_callback(release)
            if not request.future.set_running_or_notify_cancel():
                continue  # cancelled by its client
            if request.late():
                request.future.set_exception(TimeoutError("the request timed out in the queue"))
                continue
            started[next(numbers)] = request
            yield request.inputs
