"""Serve mode (TYSIR.md 7.1; #241): one graph for many clients at once.

`Server(model)` runs the stream executor (`tysirai.runtime.stream`) on a queue of requests. A
request is one item of the stream: `submit(inputs)` returns a future with the outputs of that
request, and `infer(inputs)` waits for them. A `BATCH` link before a node (Section 7.1 of the
graph format) gathers the items of several requests, runs the node once, and splits its outputs
back per request, so a GPU node runs batches across clients.

1. Placement: `runtime.placement` of the graph, with `place` on top, as `tysirai run` does.
2. Limits: at most `max_pending` requests are in the server (queued or running); `submit`
   waits for a free place up to `wait` seconds, then raises `Busy`. A request with a
   `timeout` that has not started when it expires fails with `TimeoutError` and is not run; a
   result that comes later than the timeout is dropped and the request fails the same way.
3. Every request gets an answer: `LIFO` links, which drop items, are refused.
4. A node error fails the requests in the stream at that time; the server then starts a new
   stream for the next requests.
5. The graph runs in inference mode: a server computes no gradients.

Built on: the stream executor, threading, queue, concurrent.futures.
"""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Iterator, Mapping
from concurrent.futures import Future
from typing import Any

import torch

from tysirai.core.executor import ExecutionError
from tysirai.core.schema.runtime import EdgeSpec
from tysirai.runtime.stream import StreamExecutor

__all__ = ["Busy", "Server"]


class Busy(RuntimeError):
    """The queue of the server is full."""


class _Request:
    __slots__ = ("deadline", "future", "inputs")

    def __init__(self, inputs: dict[str, Any], deadline: float | None) -> None:
        self.inputs, self.deadline = inputs, deadline
        self.future: Future[dict[str, Any]] = Future()

    def late(self) -> bool:
        return self.deadline is not None and time.monotonic() > self.deadline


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
        runtime = model.document.runtime
        placement = {**(runtime.placement if runtime is not None else {}), **(place or {})}
        if placement:  # each node straight to its device, as `tysirai run`
            model.executor.place({k: as_device(v) for k, v in placement.items()}, default=device)
        elif device is not None:
            model.to(device)
        self.stream = StreamExecutor(model.executor, executors=executors, edges=edges)
        lifo = sorted(k for k, spec in self.stream.edges.items() if spec.policy == "LIFO")
        if lifo:
            raise ValueError(f"serve mode answers every request: the LIFO keys {lifo} drop items")
        self.names = set(model.document.inputs)
        self._queue: queue.Queue[Any] = queue.Queue()
        self._places = threading.BoundedSemaphore(max_pending)  # requests not answered yet
        self.max_pending = max_pending
        self._closed = threading.Event()
        self._carry: list[Any] = []  # requests taken from the queue by a stream that ended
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
        request; `wait` bounds the wait for a place in the queue (None: wait as long as needed)."""
        if self._closed.is_set():
            raise RuntimeError("the server is closed")
        if set(inputs) != self.names:  # refused here, so it never fails other requests
            missing, unknown = sorted(self.names - set(inputs)), sorted(set(inputs) - self.names)
            raise ValueError(f"inputs: missing {missing}, unknown {unknown}")
        deadline = None if timeout is None else time.monotonic() + timeout
        if not self._places.acquire(timeout=wait):
            raise Busy(f"{self.max_pending} requests are in the server; try again later")
        request = _Request(dict(inputs), deadline)
        request.future.add_done_callback(lambda _: self._places.release())
        self._queue.put(request)
        return request.future

    def infer(self, inputs: dict[str, Any], *, timeout: float | None = None) -> dict[str, Any]:
        """The outputs of one request (waits for them)."""
        return self.submit(inputs, timeout=timeout).result(timeout)

    def batched(self) -> dict[str, dict[str, float]]:
        """The batch counters of the `BATCH` links (`StreamExecutor.batched`)."""
        return self.stream.batched()

    def close(self) -> None:
        """Answer the requests already queued, then stop."""
        if not self._closed.is_set():
            self._closed.set()
            self._queue.put(_STOP)
        self._thread.join()

    def __enter__(self) -> Server:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _serve(self) -> None:
        with torch.inference_mode():  # the stream copies the modes of this thread
            self._serve_requests()

    def _serve_requests(self) -> None:
        stopped = [False]
        while not stopped[0]:
            started: list[_Request] = []  # in stream order: the output `seq` is its index
            done = threading.Event()  # the source of a failed stream takes no more requests
            try:
                source = self._requests(started, stopped, done)
                for seq, outputs in self.stream.run_indexed(source):
                    request = started[seq]
                    if request.late():
                        request.future.set_exception(TimeoutError("the request timed out"))
                    else:
                        request.future.set_result(outputs)
            except ExecutionError as exc:  # fail this stream's requests; serve the next ones
                for request in started:
                    if not request.future.done():
                        request.future.set_exception(exc)
            finally:
                done.set()

    def _requests(
        self, started: list[_Request], stopped: list[bool], done: threading.Event
    ) -> Iterator[dict[str, Any]]:
        links = [link for group in self.stream.links.values() for link in group.values()]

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
                continue  # cancelled by its client
            if request.late():
                request.future.set_exception(TimeoutError("the request timed out in the queue"))
                continue
            started.append(request)
            yield request.inputs
