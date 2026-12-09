"""Link policies of the stream executor (TYSIR.md 7.4).

A link is a bounded buffer between a producer key and one consumer. `FIFO` is lossless with
back-pressure, `LIFO` keeps the newest items and counts what it drops, `CONSTANT` holds the last
value. `BROADCAST` is a `FIFO` link per consumer, so every consumer reads every item. Waiting uses
a condition variable, never polling.

Built on: threading, collections.
"""

from __future__ import annotations

import threading
from collections import deque
from typing import Any

END = object()
"""End-of-stream marker, passed on by every executor."""

POLICIES = ("FIFO", "LIFO", "CONSTANT", "BROADCAST")


class Closed(Exception):
    """The stream stopped: a waiting `put` or `get` returns through this exception."""


class Link:
    """A buffer of `(seq, value)` items (or `END`) with one link policy."""

    def __init__(self, policy: str = "FIFO", size: int | None = None) -> None:
        if policy not in POLICIES:
            # shortcut: BATCH is not implemented, add it when a GPU node needs batching in stream
            raise NotImplementedError(f"the stream executor has no {policy} links yet")
        self.policy = "FIFO" if policy == "BROADCAST" else policy
        self.size = size or (1 if policy == "LIFO" else 8)
        self.items: deque[Any] = deque()
        self.dropped = 0
        self.closed = False
        self._cond = threading.Condition()

    def put(self, item: Any) -> None:
        with self._cond:
            if self.policy == "FIFO":
                self._cond.wait_for(lambda: self.closed or len(self.items) < self.size)
            elif self.policy == "CONSTANT":
                if item is END and self.items:
                    return  # the last value stays readable after the end
                self.items.clear()
            elif len(self.items) >= self.size and item is not END:
                self.items.popleft()
                self.dropped += 1
            if self.closed:
                raise Closed
            self.items.append(item)
            self._cond.notify_all()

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

    def close(self) -> None:
        with self._cond:
            self.closed = True
            self._cond.notify_all()
