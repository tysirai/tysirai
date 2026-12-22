"""Jobs (TYSIR.md decision 62, #495): a service function in its own process, its state in its
folder, one job at a time, cancel."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from filelock import FileLock

from tysirai import jobs
from tysirai.service import NotFoundError, UsageError


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "home"
    monkeypatch.setenv("TYSIRAI_HOME", str(folder))
    src = str(Path(jobs.__file__).resolve().parents[1])  # the job process imports this code
    monkeypatch.setenv("PYTHONPATH", src)
    return folder


def wait(job_id: str, states: tuple[str, ...], seconds: float = 120) -> dict:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        job = jobs.get(job_id)
        if job["state"] in states:
            return job
        time.sleep(0.5)
    raise AssertionError(f"job {job_id} is still {jobs.get(job_id)['state']}")


def test_a_job_runs_its_function_in_its_own_process() -> None:
    job = jobs.start("catalog_refresh")
    assert job["state"] in ("queued", "running", "done")
    done = wait(job["id"], ("done", "failed"))
    assert done["state"] == "done" and done["result"], done
    pid = int((jobs.root() / job["id"] / "pid").read_text(encoding="ascii"))
    assert pid != os.getpid()  # not the process of the API
    assert [j["id"] for j in jobs.list_jobs()] == [job["id"]]


def test_a_failed_function_gives_its_message() -> None:
    job = jobs.start("models_get", {"name": "not a name"})
    failed = wait(job["id"], ("done", "failed"))
    assert failed["state"] == "failed" and failed["error"]


def test_a_wrong_job_is_refused_before_it_starts() -> None:
    with pytest.raises(UsageError, match="kind"):
        jobs.start("delete_everything")
    with pytest.raises(UsageError, match="models_get"):
        jobs.start("models_get", {"nmae": "x"})
    with pytest.raises(UsageError, match="stream"):
        jobs.start("run", {"pipeline": "p.yaml", "stream": True})
    with pytest.raises(UsageError, match="source"):
        jobs.start("runs_merge", {"source": 42})
    with pytest.raises(UsageError, match="progress"):
        jobs.start("evaluate", {"name": "a", "protocol": "b", "progress": "x"})
    with pytest.raises(NotFoundError):
        jobs.get("../outside")
    assert jobs.list_jobs() == []


def test_one_job_at_a_time_and_cancel(home: Path) -> None:
    (home / "jobs").mkdir(parents=True)
    with FileLock(str(home / "jobs" / "queue.lock")):  # another job runs
        job = jobs.start("catalog_refresh")
        deadline = time.monotonic() + 60
        while not jobs._alive(jobs.root() / job["id"]):  # its process waits for the queue
            assert time.monotonic() < deadline, "the process of the job did not start"
            time.sleep(0.2)
        assert jobs.get(job["id"])["state"] == "queued"
        cancelled = jobs.cancel(job["id"])
        assert not jobs._alive(jobs.root() / job["id"])  # ended while the queue is still taken
    assert cancelled["state"] == "cancelled"
    time.sleep(1)
    assert jobs.get(job["id"])["state"] == "cancelled"  # the process did not run it after all
    with pytest.raises(UsageError, match="nothing to cancel"):
        jobs.cancel(job["id"])


def test_a_process_ended_by_a_cancel_is_cancelled_not_failed(home: Path) -> None:
    folder = home / "jobs" / "c1"
    folder.mkdir(parents=True)
    created = jobs._now()
    jobs._write(folder, {"id": "c1", "kind": "evaluate", "args": {}, "state": "running",
                         "created": created, "cancelling": True})  # fmt: skip
    assert jobs.get("c1")["state"] == "cancelled"  # no process holds its lock
    jobs._write(folder, {"id": "c1", "kind": "evaluate", "args": {}, "state": "running",
                         "created": created})  # fmt: skip
    assert jobs.get("c1")["state"] == "failed"
