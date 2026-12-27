"""The attempts of a training, in `attempts.jsonl` of its output folder: how each one ended.

An attempt writes one line when it starts (`started`, `code`) and one when it ends:

1. `finished`: the time; `state`: `done`, `stopped` (`stop_after`), `cancelled` (Ctrl+C or a
   signal) or `failed`;
2. `from_step` and `step`: the step it started from and its last finished step;
3. for a failure, `error`: the type of the exception, its first line and its `category`
   (`category`). The traceback goes to `error.txt`.

A process that is killed writes no end, so its attempt is read as `unknown`. Both files stay on
the machine; `published` gives the attempts for `train.json`, which is published, without the
text of an error (it can hold a local path).

Built on: json.
"""

from __future__ import annotations

import contextlib
import json
import traceback
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tysirai.hosts.names import redact_text

__all__ = ["ERROR_FILE", "FILE", "Attempt", "category", "published", "read"]

FILE = "attempts.jsonl"
ERROR_FILE = "error.txt"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def category(exc: BaseException) -> str:
    """Whether the same training can pass when it is tried again: `invalid` (no: the recipe, the
    data or a loss that is not finite), `transient` (a host that cannot be reached), else
    `unexpected`."""
    from pydantic import ValidationError

    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.catalog.tiers import CatalogError
    from tysirai.core.model import UntrustedCodeError
    from tysirai.data.loaders import DataNotFoundError
    from tysirai.hosts.base import HostError, NotFoundError
    from tysirai.train.losses import LossError
    from tysirai.train.trainer import TrainingError

    if isinstance(
        exc,
        TrainingError | LossError | ValidationError | CatalogError | DataNotFoundError
        | UntrustedCodeError,
    ):  # fmt: skip
        return "invalid"
    if isinstance(exc, NotFoundError):  # the Hub also answers so when it limits the requests
        return "unexpected"
    if isinstance(exc, HostError | CatalogUnavailableError | ConnectionError | TimeoutError):
        return "transient"
    return "unexpected"


def read(out: Path) -> list[dict[str, Any]]:
    """The attempts of the output folder `out`, each with its end; `state` is `unknown` for one
    without an end. A line cut by a crash is skipped."""
    found: list[dict[str, Any]] = []
    try:
        lines = (out / FILE).read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return []
    for line in lines:
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "started" in value:
            found.append({**value, "state": "unknown"})
        elif found:
            found[-1] |= value
    return found


def published(out: Path, step: int) -> list[dict[str, Any]]:
    """The attempts for the `train.json` of a training that is complete at `step`: the last one
    is done, and an error is its type only."""
    attempts = read(out)
    if attempts:
        attempts[-1] |= {"state": "done", "step": step}
    return [
        {**a, "error": a["error"]["type"]} if isinstance(a.get("error"), dict) else a
        for a in attempts
    ]


class Attempt:
    """One attempt. It records nothing until `start`, which only the main process calls."""

    def __init__(self) -> None:
        self.out: Path | None = None
        self.from_step = self.step = 0
        self.state = "done"

    def start(self, out: Path, code: dict[str, Any]) -> None:
        self.out = out
        self._write({"started": _now(), "code": code})

    def begin(self, step: int) -> None:
        """The step the training starts from: 0, or that of the checkpoint."""
        self.from_step = self.step = step

    def _write(self, record: dict[str, Any]) -> None:
        assert self.out is not None
        file = self.out / FILE
        # a line cut by a crash must not swallow this one
        cut = file.is_file() and not file.read_bytes().endswith(b"\n") and file.stat().st_size
        with file.open("a", encoding="utf-8", newline="\n") as f:
            f.write(("\n" if cut else "") + json.dumps(record) + "\n")

    def end(self, exc: BaseException | None = None) -> None:
        """Record the end; a record that cannot be written never hides the error of the run."""
        if self.out is None:
            return
        record: dict[str, Any] = {
            "finished": _now(), "state": self.state,
            "from_step": self.from_step, "step": self.step,
        }  # fmt: skip
        if isinstance(exc, KeyboardInterrupt | SystemExit):  # Ctrl+C, SIGTERM, SIGHUP
            record["state"] = "cancelled"
        elif exc is not None:
            text = redact_text(str(exc)).strip()
            record["state"] = "failed"
            record["error"] = {
                "type": type(exc).__name__,
                "message": text.splitlines()[0] if text else "",
                "category": category(exc),
            }
        with contextlib.suppress(OSError):
            self._write(record)
            if record["state"] == "failed":
                with (self.out / ERROR_FILE).open("a", encoding="utf-8", newline="\n") as f:
                    full = "".join(traceback.format_exception(exc))
                    f.write(f"{record['finished']}\n{redact_text(full)}\n")
