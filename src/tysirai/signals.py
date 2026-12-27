"""End on a signal as on a normal exit, so that the `finally` blocks run.

Python ends at once on SIGTERM (`kill`, a container or a scheduler that stops a job) and on
SIGHUP (a closed terminal). The command line and the jobs call `exit_on_signals` when they
start; `import tysirai` changes no signal.

Built on: signal (standard library).
"""

from __future__ import annotations

import os
import signal
import threading
import time


def exit_on_signals(*names: str) -> None:
    """Turn the signals `names` (default: SIGTERM and SIGHUP) into `SystemExit` with the usual
    code, 128 + the number. A signal that is ignored (`nohup`) or handled already is left as it
    is, and so is a name that this system does not have."""
    if threading.current_thread() is not threading.main_thread():
        return  # Python sets handlers in the main thread only
    owner, last = os.getpid(), float("-inf")

    def end(number: int, frame: object) -> None:
        nonlocal last
        if os.getpid() != owner:  # a forked worker (a data loader) ends as before
            signal.signal(number, signal.SIG_DFL)
            signal.raise_signal(number)
        now = time.monotonic()
        if now - last > 2:  # a closed terminal can send two: the second must not stop the cleanup
            last = now
            raise SystemExit(128 + number)

    for name in names or ("SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        if number is not None and signal.getsignal(number) is signal.SIG_DFL:
            signal.signal(number, end)
