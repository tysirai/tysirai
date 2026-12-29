"""Files that another program holds for a moment.

On Windows a file or a folder cannot be renamed while any program has it, or a file in it, open.
A virus scanner or a search indexer opens every new file, exactly when it is moved into place.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

__all__ = ["replace", "retried"]


def retried(action: Callable[[], Any], seconds: float) -> Any:
    """Run `action`, again after growing pauses on `PermissionError`. No attempt starts later
    than `seconds` after the first one, the time of the attempts included."""
    wait, end = 0.02, time.monotonic() + seconds
    while True:
        try:
            return action()
        except PermissionError:
            left = end - time.monotonic()
            if left <= 0:
                raise
            time.sleep(min(wait, left))
            wait = min(2 * wait, 1.0)


def replace(source: str | Path, target: str | Path, seconds: float = 3.0) -> None:
    """`os.replace`, tried again for up to `seconds` while it is not permitted. A folder that is
    already at `target` refuses at once: another process was first."""

    def move() -> bool:
        try:
            os.replace(source, target)
        except PermissionError:
            if os.path.isdir(target):
                return False
            raise
        return True

    if not retried(move, seconds):
        os.replace(source, target)  # raises the error of the system
