"""End on a signal as on a normal exit, so that the `finally` blocks run.

Python ends at once on SIGTERM (`kill`, a container or a scheduler that stops a job) and on
SIGHUP (a closed terminal). The command line and the jobs call `exit_on_signals` when they
start; `import tysirai` changes no signal. A loop that can save its work first (the trainer)
keeps the signal until then (`kept`).

Built on: signal (standard library).
"""

from __future__ import annotations

import os
import signal
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

_may_wait = False  # the process lets `kept` wait
_kept: list[int] | None = None  # the list of the `kept` block that runs now


def exit_on_signals(*names: str, wait: bool = False) -> None:
    """Turn the signals `names` (default: SIGTERM and SIGHUP) into `SystemExit` with the usual
    code, 128 + the number. A signal that is ignored (`nohup`) or handled already is left as it
    is, and so is a name that this system does not have. With `wait`, a `kept` block may end its
    work first; without it (a job, which is killed soon after a cancel), no block waits."""
    global _may_wait
    if threading.current_thread() is not threading.main_thread():
        return  # Python sets handlers in the main thread only
    _may_wait = _may_wait or wait
    owner, last = os.getpid(), float("-inf")

    def end(number: int, frame: object) -> None:
        nonlocal last
        if os.getpid() != owner:  # a forked worker (a data loader) ends as before
            signal.signal(number, signal.SIG_DFL)
            signal.raise_signal(number)
        now = time.monotonic()
        if now - last > 2:  # a closed terminal can send two: the second must not stop the cleanup
            last = now
            if _kept is not None and not _kept:  # a later signal ends the process at once
                _kept.append(number)
                return
            raise SystemExit(128 + number)

    for name in names or ("SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        if number is not None and signal.getsignal(number) is signal.SIG_DFL:
            signal.signal(number, end)


@contextmanager
def kept() -> Iterator[list[int]]:
    """Keep the first signal of `exit_on_signals` in the list given, instead of an exit, so a
    loop can save its work; the caller then raises `SystemExit(128 + number)`."""
    global _kept
    numbers: list[int] = []
    _kept = numbers if _may_wait else None
    try:
        yield numbers
    finally:
        _kept = None
