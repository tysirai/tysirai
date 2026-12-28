"""Jobs: the long service functions, each in its own process (#495).

1. A job is a folder `<home>/jobs/<id>/` (`TYSIRAI_HOME`) with `job.json` (kind, arguments,
   state, result or error) and `log.txt` (the progress lines and everything the function
   prints). `start` writes the folder and starts `python -m tysirai.jobs FOLDER`.
2. A job runs in its own process: training, fidelity checks and evaluations change the state of
   the whole process (torch seeds and deterministic mode, Accelerate, warnings), so two jobs
   never share one. The jobs run one at a time (a lock in `<home>/jobs/`); the others wait as
   `queued`.
3. States: `queued`, `running`, `done`, `failed`, `cancelled`. The state is read from the
   folder, so it survives a restart of the HTTP API. A job whose process ended without writing
   its end (killed, out of memory) is read as `failed`.
4. `cancel` ends the process of a job that is queued or running; an evaluation keeps the
   batches it saved and resumes from them when it is started again (#460).
5. A `run` with `stream: true` is a stream session: it does not wait for the other jobs (it
   may run for hours, from a camera), `command` gives it the live commands of `tysirai run
   --stream` (`pause`, `resume`, `cancel`, `set NODE.ARG VALUE`, `swap KEY VALUE`, pack
   commands) through `commands.txt` in its folder, and their answers go to its log.

Built on: filelock, subprocess, the service functions.
"""

from __future__ import annotations

import contextlib
import inspect
import json
import os
import signal
import subprocess
import sys
import time
import traceback
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout

from tysirai import service
from tysirai.service import NotFoundError, UsageError
from tysirai.signals import exit_on_signals

KINDS: dict[str, tuple[str, ...]] = {
    "evaluate": ("samples",),
    "benchmark_latency": (),
    "export": ("out",),
    "train": ("recipe", "out"),
    "sample": ("out",),
    "run": ("pipeline",),
    "run_image": ("image",),
    "doctor": ("stack",),
    "models_get": (),
    "models_rebuild": ("originals",),
    "models_check": ("weights",),
    "data_scan": ("paths",),
    "data_overlap": ("out",),
    "data_make": ("source", "out"),
    "runs_merge": ("source",),
    "runs_score": (),
    "catalog_refresh": (),
    "leaderboard_build": ("out", "runs"),
    "report": ("spec", "out", "runs"),
    "compare": ("latex", "runs"),
    "score_file": ("path",),
    "sweep": ("path", "out"),
    "evaluate_checkpoints": ("out",),
}
"""The service functions run as jobs, with the arguments that are paths (a path or a list)."""
PROGRESS = ("evaluate", "export", "train", "sample", "sweep", "evaluate_checkpoints")
"""The functions that take a `progress` callback; their lines go to the log."""
MAX_WAITING = 16
"""Jobs queued or running at once; `start` refuses more."""
LOG_TAIL = 200
"""Lines of the log given by `get`."""
UPLOAD = "upload"
"""The file in the folder of a job that came with its request; deleted when the job ends."""
START_GRACE = 120
"""Seconds a queued job may take to start its process (imports) before it is read as failed."""
ACTIVE = ("queued", "running")


def root() -> Path:
    from tysirai.hosts.config import home

    return home() / "jobs"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


_ATTEMPTS = 10


def _retried(action: Callable[[], Any]) -> Any:
    """Run `action`, again for up to 0.2 s on `PermissionError`: on Windows a file cannot be
    opened while another process replaces it, nor replaced while another process reads it, for
    the moment of the other call. A file refused for longer is refused, so a listing of many
    such files does not stall."""
    for attempt in range(_ATTEMPTS):
        try:
            return action()
        except PermissionError:
            if attempt == _ATTEMPTS - 1:
                raise
            time.sleep(0.02)
    raise AssertionError("unreachable")


def _read(folder: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads(
        _retried(lambda: (folder / "job.json").read_text(encoding="utf-8"))
    )
    return data


def _write(folder: Path, job: dict[str, Any]) -> None:
    part = folder / "job.json.part"
    part.write_text(json.dumps(job, indent=2, default=str), encoding="utf-8")
    _retried(lambda: part.replace(folder / "job.json"))  # a reader never sees half a file


def _update(
    folder: Path, change: Callable[[dict[str, Any]], dict[str, Any] | None]
) -> dict[str, Any]:
    """Change the record of a job under its state lock: `change` gets the record as it is now
    and gives the new one, or `None` to keep it; returns the record kept. Every change after the
    start goes through here, so the worker, a cancel and a reader never write over each other."""
    with FileLock(str(folder / "state.lock")):
        job = _read(folder)
        new = change(job)
        if new is not None:
            _write(folder, new)
            if new["state"] not in ACTIVE:
                with contextlib.suppress(OSError):
                    (folder / UPLOAD).unlink(missing_ok=True)
        return new if new is not None else job


def _alive(folder: Path) -> bool:
    """Whether the process of a job runs: it holds the lock of its folder while it lives, and
    the system frees the lock when the process ends."""
    try:
        with FileLock(str(folder / "alive.lock"), timeout=0):
            return False
    except Timeout:
        return True


def _check(kind: str, args: dict[str, Any]) -> None:
    if kind not in KINDS:
        raise UsageError(f"kind: expected one of {', '.join(KINDS)}, got {kind!r}")
    if "stream" in args and not isinstance(args["stream"], bool):
        raise UsageError("stream: expected true or false")
    if "progress" in args or "commands" in args or "stop" in args:
        raise UsageError("progress, commands and stop are given by the job, not as arguments")
    if args.get("trust_code"):  # as over MCP: a client never makes the server run named code
        raise UsageError("trust_code: not over the HTTP API; use the command line")
    for name in KINDS[kind]:
        value = args.get(name)
        if not (value is None or isinstance(value, str) or _strings(value)):
            raise UsageError(f"{name}: expected a path or a list of paths")
    try:
        inspect.signature(getattr(service, kind)).bind(**args)
    except TypeError as exc:
        raise UsageError(f"{kind}: {exc}") from exc


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(v, str) for v in value)


def start(
    kind: str,
    args: dict[str, Any] | None = None,
    slots: int = 1,
    upload: tuple[str, bytes] | None = None,
) -> dict[str, Any]:
    """Start a job of `kind` with the keyword arguments of its service function; returns the
    job as `get` gives it. At most `slots` jobs run at once (one GPU job at a time by default);
    the others wait. `upload` is an argument given as the bytes of its file: they are kept in
    the folder of the job until it ends."""
    if slots < 1:
        raise UsageError("slots: at least 1")
    args = dict(args or {})
    if upload is not None:
        args[upload[0]] = UPLOAD
    _check(kind, args)
    base = root()
    base.mkdir(parents=True, exist_ok=True, mode=0o700)  # the arguments may hold a credential
    with FileLock(str(base / "start.lock")):
        waiting = [j for j in list_jobs() if j["state"] in ACTIVE]
        if len(waiting) >= MAX_WAITING:
            raise UsageError(f"{len(waiting)} jobs wait or run already; at most {MAX_WAITING}")
        job_id = f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        folder = base / job_id
        folder.mkdir(mode=0o700)
        if upload is not None:
            (folder / UPLOAD).write_bytes(upload[1])
            args[upload[0]] = str(folder / UPLOAD)
        job: dict[str, Any] = {"id": job_id, "kind": kind, "args": args, "slots": slots}
        job.update(state="queued", created=_now())
        _write(folder, job)
    try:
        with open(folder / "log.txt", "ab") as log:
            flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)  # Windows only
            process = subprocess.Popen(  # nosemgrep: a fixed argument list, no shell
                [sys.executable, "-m", "tysirai.jobs", str(folder)],
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=flags,
                start_new_session=sys.platform != "win32",  # it outlives the API that started it
            )
    except OSError as exc:
        reason = f"cannot start: {exc}"
        _update(folder, lambda j: {**j, "state": "failed", "error": reason})
        raise service.ServiceError(f"job {job_id} cannot start: {exc}") from exc
    # its own file: job.json is written by the process of the job from now on
    (folder / "pid").write_text(str(process.pid), encoding="ascii")
    return get(job_id)


def _folder(job_id: str) -> Path:
    # a plain name of a folder of the jobs: no path reaches out
    plain = job_id not in ("", ".", "..") and Path(job_id).name == job_id and "\\" not in job_id
    if not plain or not (root() / job_id).is_dir():
        raise NotFoundError(f"no job {job_id}")
    return root() / job_id


def get(job_id: str, log: bool = True) -> dict[str, Any]:
    """A job: its record, its state, and the last lines of its log (if `log`)."""
    folder = _folder(job_id)
    job = _read(folder)
    if job["state"] in ACTIVE and not _alive(folder):
        time.sleep(0.2)  # the end of a job is written just before its process ends
        job = _read(folder)
        created = datetime.fromisoformat(job["created"])
        late = (datetime.now(UTC) - created).total_seconds() > START_GRACE
        ended = job["state"] == "running" or (job["state"] == "queued" and late)
        if ended and not _alive(folder):  # written, so a cancel never signals an ended process
            job = _update(folder, _ended)
    if not log:
        return job
    tail: deque[str] = deque(maxlen=LOG_TAIL)
    count = 0
    if (folder / "log.txt").is_file():
        with open(folder / "log.txt", encoding="utf-8", errors="replace") as lines:
            for line in lines:  # line by line: a long log is never held whole
                tail.append(line.rstrip("\n"))
                count += 1
    return {**job, "log": list(tail), "log_lines": count}


def _ended(job: dict[str, Any]) -> dict[str, Any] | None:
    """The record of a job whose process is gone: cancelled if a cancel ended it."""
    if job["state"] not in ACTIVE:
        return None  # its end was written meanwhile
    if job.get("cancelling"):
        return {**job, "state": "cancelled", "finished": _now()}
    return {**job, "state": "failed", "error": "the process of the job ended"}


def list_jobs() -> list[dict[str, Any]]:
    """The jobs, newest first, without their logs."""
    base = root()
    if not base.is_dir():
        return []
    found = []
    for folder in sorted((p for p in base.iterdir() if p.is_dir()), reverse=True):
        try:
            found.append(get(folder.name, log=False))
        except (OSError, ValueError, KeyError):
            continue  # a folder being written
    return found


def cancel(job_id: str) -> dict[str, Any]:
    """End the process of a job that is queued or running, with the processes it started."""
    folder = _folder(job_id)
    job = get(job_id, log=False)  # a job whose process ended is failed here, and written so
    if job["state"] not in ACTIVE:
        raise UsageError(f"job {job_id} is {job['state']}: nothing to cancel")

    def mark(job: dict[str, Any]) -> dict[str, Any] | None:
        if job["state"] == "queued":  # a process that starts later reads this and ends
            return {**job, "state": "cancelled", "finished": _now()}
        return {**job, "cancelling": True} if job["state"] == "running" else None

    _update(folder, mark)
    pid = None
    for attempt in range(100):  # the process frees its lock when it ends
        if not _alive(folder):
            break
        if pid is None and (folder / "pid").is_file():  # alive: the number is its own
            with contextlib.suppress(OSError, ValueError):  # it ended meanwhile
                pid = int((folder / "pid").read_text(encoding="ascii"))
                _end_tree(pid)
        elif pid is not None and attempt == 50:  # still there after 5 s: no more asking
            with contextlib.suppress(OSError):
                _end_tree(pid, force=True)
        time.sleep(0.1)
    else:
        raise service.ServiceError(f"job {job_id} did not end in 10 s; cancel it again")
    if pid is not None:  # a child that outlived its parent, in the group of the job
        with contextlib.suppress(OSError):
            _end_tree(pid, force=True)
    _update(
        folder,
        lambda j: {**j, "state": "cancelled", "finished": _now()} if j["state"] in ACTIVE else None,
    )
    return get(job_id)


def _streaming(job: dict[str, Any]) -> bool:
    return job["kind"] == "run" and bool(job["args"].get("stream"))


def command(job_id: str, line: str) -> dict[str, Any]:
    """Give a live command to a running stream session; its answer comes in the log."""
    folder = _folder(job_id)
    job = _read(folder)
    if not _streaming(job):
        raise UsageError(f"job {job_id} is not a stream session (run with stream: true)")
    if job["state"] != "running" or not _alive(folder):
        raise UsageError(f"job {job_id} is {job['state']}: it takes no command")
    if not line.strip() or "\n" in line.strip() or "\r" in line:
        raise UsageError("give one command line")
    with open(folder / "commands.txt", "a", encoding="utf-8") as commands:
        commands.write(line.strip() + "\n")
    return {"id": job_id, "sent": line.strip()}


def _follow(path: Path) -> Iterator[str]:
    """The lines added to a file, as they come; it never ends (the run ends the reader)."""
    path.touch()
    with open(path, encoding="utf-8") as lines:
        part = ""
        while True:
            chunk = lines.readline()
            if not chunk:
                time.sleep(0.2)
                continue
            part += chunk
            if part.endswith("\n"):  # a line written in two pieces is given whole
                yield part
                part = ""


def _end_tree(pid: int, force: bool = False) -> None:
    """End a job process and the processes it started (a converter, a data loader); `force`
    ends those that do not stop when asked."""
    if sys.platform == "win32":  # taskkill /F ends the tree at once
        subprocess.run(  # nosemgrep: a fixed argument list, no shell
            ["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, check=False
        )
    else:  # its own session: the group has the number of the job
        os.killpg(pid, signal.SIGKILL if force else signal.SIGTERM)


def _paths(value: Any) -> Any:
    if isinstance(value, list):
        return [Path(v) for v in value]
    return None if value is None else Path(value)


@contextlib.contextmanager
def _turn(base: Path, slots: int) -> Iterator[None]:
    """One of `slots` places to run (`queue.lock`, `queue-1.lock`, ...): wait until one is free."""
    names = ["queue.lock"] + [f"queue-{i}.lock" for i in range(1, slots)]
    while True:
        for name in names:
            lock = FileLock(str(base / name))
            try:
                lock.acquire(timeout=0)
            except Timeout:
                continue
            try:
                yield
            finally:
                lock.release()
            return
        time.sleep(0.5)


def work(folder: Path) -> None:
    """The process of one job: wait for the turn, run the function, write the end."""
    with FileLock(str(folder / "alive.lock")):
        job = _read(folder)
        # a stream session does not wait for the other jobs, nor do they for it
        turn = (
            contextlib.nullcontext()
            if _streaming(job)
            else _turn(folder.parent, int(job.get("slots", 1)))
        )
        with turn:  # at most `slots` jobs at a time
            started = _update(
                folder,
                lambda j: (
                    {**j, "state": "running", "started": _now()} if j["state"] == "queued" else None
                ),
            )
            if started["state"] != "running":
                return  # cancelled while it waited
            kind, args = job["kind"], dict(job["args"])
            try:
                for name in KINDS[kind]:
                    if name in args:
                        args[name] = _paths(args[name])
                if kind in PROGRESS:
                    args["progress"] = lambda line: print(line, flush=True)
                if _streaming(job):
                    args["commands"] = _follow(folder / "commands.txt")
                if kind in ("evaluate", "sample") and isinstance(args.get("shard"), list):
                    args["shard"] = tuple(args["shard"])
                result = getattr(service, kind)(**args)
            except service.ServiceError as exc:
                end = {"state": "failed", "error": str(exc), "problems": exc.problems}
            except Exception as exc:  # every failure ends the job with its message
                traceback.print_exc()
                end = {"state": "failed", "error": f"{type(exc).__name__}: {exc}"}
            else:
                end = {"state": "done", "result": result}
            _update(  # not if a cancel ended it meanwhile
                folder,
                lambda j: {**j, **end, "finished": _now()} if j["state"] == "running" else None,
            )


if __name__ == "__main__":
    exit_on_signals()  # a cancel sends SIGTERM, and SIGKILL 5 s later: nothing waits
    work(Path(sys.argv[1]))
