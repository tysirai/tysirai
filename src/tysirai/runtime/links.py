"""Link policies of the stream executor.

A link is a bounded buffer between a producer key and one consumer. `FIFO` is lossless with
back-pressure, `LIFO` keeps the newest items and counts what it drops, `CONSTANT` holds the last
value. `BROADCAST` is a `FIFO` link per consumer, so every consumer reads every item. `BATCH`
is lossless as `FIFO`; its reader takes up to `max` items at once with `get_batch`, when `max`
are ready or `timeout_ms` has passed since the first one. Waiting uses a condition variable,
never polling.

Built on: threading, collections, time.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any

END = object()
"""End-of-stream marker, passed on by every executor."""

POLICIES = ("FIFO", "LIFO", "CONSTANT", "BROADCAST", "BATCH")


class Closed(Exception):
    """The stream stopped: a waiting `put` or `get` returns through this exception."""


class Link:
    """A buffer of `(seq, value)` items (or `END`) with one link policy."""

    def __init__(
        self,
        policy: str = "FIFO",
        size: int | None = None,
        timeout_ms: int | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if policy not in POLICIES:
            raise ValueError(f"unknown link policy {policy!r}; expected one of {POLICIES}")
        self.policy = "FIFO" if policy == "BROADCAST" else policy
        self.size = size or (1 if policy == "LIFO" else 8)
        """The capacity, and for `BATCH` the largest batch (the link holds two batches)."""
        self.timeout = (10 if timeout_ms is None else timeout_ms) / 1000
        self.clock = clock
        self.items: deque[Any] = deque()
        self.arrived: deque[float] = deque()
        """`BATCH`: the clock time each item came (as `items`)."""
        self.dropped = 0
        self.batches = 0
        """`BATCH`: the batches given, their items in all and the largest one."""
        self.batched = 0
        self.largest = 0
        self.groups = 0
        """`BATCH`: the runs of the nodes, one per size of the items in each batch."""
        self.waited = 0.0
        """`BATCH`: the seconds the batches waited after their first item, in all."""
        self.closed = False
        self.pinned = False
        """`CONSTANT`: a swapped value, kept against later values of the producer."""
        self.changed: threading.Event | None = None
        """Set when a value is put or the link closes (read by an executor of constants)."""
        self._cond = threading.Condition()

    def put(self, item: Any) -> None:
        with self._cond:
            if self.policy == "BATCH":
                self._cond.wait_for(lambda: self.closed or len(self.items) < 2 * self.size)
            elif self.policy == "FIFO":
                self._cond.wait_for(lambda: self.closed or len(self.items) < self.size)
            elif self.policy == "CONSTANT":
                if self.closed:
                    raise Closed
                if (item is END or self.pinned) and self.items:
                    return  # the last (or swapped) value stays readable
                self.items.clear()
            elif len(self.items) >= self.size and item is not END:
                self.items.popleft()
                self.dropped += 1
            if self.closed:
                raise Closed
            self.items.append(item)
            if self.policy == "BATCH":
                self.arrived.append(self.clock())
            self._cond.notify_all()
            if self.changed is not None:
                self.changed.set()

    def get(self) -> Any:
        with self._cond:
            self._cond.wait_for(lambda: self.closed or bool(self.items))
            if self.closed:
                raise Closed
            if self.policy == "CONSTANT":
                return self.items[-1]
            if self.policy == "LIFO":
                end = self.items[-1] is END and len(self.items) > 1
                if end:
                    self.items.pop()  # the newest item is read before the end
                item = self.items.pop()
                self.dropped += len(self.items)
                self.items.clear()
                if end:
                    self.items.append(END)
            else:
                item = self.items.popleft()
            self._cond.notify_all()
            return item

    def get_batch(self) -> list[Any]:
        """`BATCH`: up to `size` items, given when `size` are ready or `timeout` seconds after
        the first one came; `[END]` at the end of the stream (an `END` waits for the next
        call, so the items before it come first)."""
        with self._cond:
            self._cond.wait_for(lambda: self.closed or bool(self.items))
            first = self.arrived[0] if self.arrived else self.clock()
            while not self.closed and len(self.items) < self.size and END not in self.items:
                left = first + self.timeout - self.clock()
                if left <= 0:
                    break
                self._cond.wait(left)
            if self.closed:
                raise Closed
            if self.items[0] is END:
                return [END]
            batch: list[Any] = []
            while self.items and len(batch) < self.size and self.items[0] is not END:
                batch.append(self.items.popleft())
                self.arrived.popleft()
            self.batches += 1
            self.batched += len(batch)
            self.largest = max(self.largest, len(batch))
            self.waited += self.clock() - first
            self._cond.notify_all()
            return batch

    def close(self) -> None:
        with self._cond:
            self.closed = True
            self._cond.notify_all()
            if self.changed is not None:
                self.changed.set()


def pin(links: list[Link], value: Any, check: Callable[[Any], None] | None = None) -> None:
    """`CONSTANT` links: hold `value` from now on in all of them, whatever their producer sends
    next. Each waits for its first value; then, holding the locks of all the links, `check` is
    given the current value of each and may refuse `value` by raising, before any is pinned:
    all the links are pinned, or none."""
    for link in links:
        if link.policy != "CONSTANT":
            raise ValueError(f"only a CONSTANT link is swapped, not a {link.policy} link")
    for link in links:
        with link._cond:
            link._cond.wait_for(lambda link=link: link.closed or bool(link.items))  # type: ignore[misc]
    with contextlib.ExitStack() as held:  # the producer cannot change a value between checks
        for link in links:
            held.enter_context(link._cond)
        for link in links:
            if link.closed or link.items[-1] is END:
                raise ValueError("the stream has ended")
            if check is not None:
                check(link.items[-1][1])
        for link in links:
            link.items.clear()
            link.items.append((0, value))  # readers take the value, not the number
            link.pinned = True
            link._cond.notify_all()
            if link.changed is not None:  # an executor of constants runs again with it
                link.changed.set()
