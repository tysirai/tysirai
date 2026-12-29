"""Jobs (#495): a service function in its own process, its state in its
folder, one job at a time, cancel."""

from __future__ import annotations

import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from filelock import FileLock

from tysirai import jobs, service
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
    with pytest.raises(UsageError, match="source"):
        jobs.start("runs_merge", {"source": 42})
    with pytest.raises(UsageError, match="progress"):
        jobs.start("evaluate", {"name": "a", "protocol": "b", "progress": "x"})
    with pytest.raises(UsageError, match="stream"):
        jobs.start("run", {"pipeline": "p.yaml", "stream": "false"})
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


def test_a_stream_session_takes_live_commands(monkeypatch: pytest.MonkeyPatch, home: Path) -> None:
    import threading

    from tysirai import service

    heard: list[str] = []

    def fake_run(pipeline: Path, *, stream: bool = False, commands=None, **_: object) -> dict:
        assert stream is True  # the session runs in stream mode
        for line in commands:  # as the pipeline reads them
            heard.append(line.strip())
            if line.strip() == "cancel":
                break
        return {"read": 0, "processed": 0, "skipped": 0, "paused": 0}

    monkeypatch.setattr(service, "run", fake_run)
    folder = home / "jobs" / "s1"
    folder.mkdir(parents=True)
    job = {"id": "s1", "kind": "run", "args": {"pipeline": "p.yaml", "stream": True}}
    jobs._write(folder, {**job, "state": "queued", "created": jobs._now()})
    (home / "jobs").joinpath("queue.lock").touch()
    with FileLock(str(home / "jobs" / "queue.lock")):  # another job runs: a session does not wait
        worker = threading.Thread(target=jobs.work, args=(folder,))
        worker.start()
        deadline = time.monotonic() + 10
        while jobs._read(folder)["state"] != "running" and time.monotonic() < deadline:
            time.sleep(0.05)
        jobs.command("s1", "pause")
        jobs.command("s1", "set video.camera 1")
        jobs.command("s1", "cancel")
        worker.join(10)
    assert heard == ["pause", "set video.camera 1", "cancel"]
    assert jobs._read(folder)["state"] == "done"
    with pytest.raises(UsageError, match="takes no command"):
        jobs.command("s1", "resume")


def test_commands_go_only_to_stream_sessions(home: Path) -> None:
    folder = home / "jobs" / "e1"
    folder.mkdir(parents=True)
    job = {"id": "e1", "kind": "evaluate", "args": {}, "state": "running", "created": jobs._now()}
    jobs._write(folder, job)
    with pytest.raises(UsageError, match="not a stream session"):
        jobs.command("e1", "pause")
    folder = home / "jobs" / "s2"
    folder.mkdir(parents=True)
    job = {"id": "s2", "kind": "run", "args": {"stream": True}, "state": "running"}
    jobs._write(folder, {**job, "created": jobs._now()})
    with pytest.raises(UsageError, match="takes no command"):  # no live process
        jobs.command("s2", "pause")
    with FileLock(str(folder / "alive.lock")), pytest.raises(UsageError, match="one command line"):
        jobs.command("s2", "pause\nresume")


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


def test_a_job_gives_the_result_of_its_service_function(tmp_path: Path) -> None:
    source = tmp_path / "other-store"
    source.mkdir()
    job = jobs.start("runs_merge", {"source": str(source)})
    done = wait(job["id"], ("done", "failed"))
    assert done["state"] == "done" and done["result"] == service.runs_merge(source), done


def test_two_slots_run_two_jobs_at_once(home: Path) -> None:
    (home / "jobs").mkdir(parents=True)
    with FileLock(str(home / "jobs" / "queue.lock")):  # one slot is taken
        job = jobs.start("catalog_refresh", slots=2)
        assert wait(job["id"], ("done", "failed"))["state"] == "done"  # it took the other
    with pytest.raises(UsageError, match="slots"):
        jobs.start("catalog_refresh", slots=0)


def test_a_file_held_by_another_process_is_tried_again(monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai import files

    waits: list[float] = []
    spent = [0.0]  # by the attempts
    clock = SimpleNamespace(sleep=waits.append, monotonic=lambda: sum(waits) + spent[0])
    monkeypatch.setattr(files, "time", clock)
    calls = []

    def held() -> str:
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("held")
        return "read"

    assert files.retried(held, 0.2) == "read" and len(calls) == 3

    calls.clear()

    def always() -> str:
        calls.append(1)
        raise PermissionError("held")

    with pytest.raises(PermissionError):
        files.retried(always, 0.2)
    assert len(calls) == 5 and sum(waits[2:]) == pytest.approx(0.2)

    starts = []

    def slow() -> None:
        starts.append(clock.monotonic())
        spent[0] += 0.08
        raise PermissionError("held")

    with pytest.raises(PermissionError):
        files.retried(slow, 0.2)
    assert len(starts) == 3 and starts[-1] - starts[0] <= 0.2 + 1e-9  # the attempts count too


def test_an_uploaded_file_is_deleted_when_its_job_ends(home: Path) -> None:
    args = {"document": {"inputs": {"images": "image"}}}
    failed = jobs.start("run_image", args, upload=("image", b"not an image"))
    failed = wait(failed["id"], ("done", "failed"))
    assert failed["state"] == "failed" and failed["error"]
    with FileLock(str(home / "jobs" / "queue.lock")):  # another job runs
        waiting = jobs.start("run_image", args, upload=("image", b"photo"))
        kept = Path(waiting["args"]["image"])
        assert kept.read_bytes() == b"photo" and kept.parent.name == waiting["id"]
        assert jobs.cancel(waiting["id"])["state"] == "cancelled"
    assert list((home / "jobs").rglob("upload")) == []
