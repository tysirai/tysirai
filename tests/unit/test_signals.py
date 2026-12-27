"""Signals: a command ended by SIGTERM or SIGHUP runs its cleanup."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading

import pytest

from tysirai import signals
from tysirai.signals import exit_on_signals

CODE = """
import os, signal, sys, time
from tysirai.signals import exit_on_signals
{before}
exit_on_signals()
try:
    print("ready", flush=True)
    {body}
finally:
    time.sleep(0.5)  # a second signal comes meanwhile
    print("closed", flush=True)
"""
posix = pytest.mark.skipif(os.name != "posix", reason="POSIX signals")


def _start(body: str = "time.sleep(60)", before: str = "") -> subprocess.Popen[str]:
    code = CODE.format(body=body, before=before)
    process = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert process.stdout is not None and process.stdout.readline() == "ready\n"
    return process


def _rest(process: subprocess.Popen[str]) -> str:
    """The output after `ready`; `communicate` would lose what `readline` read ahead."""
    assert process.stdout is not None
    out = process.stdout.read()
    process.wait(30)
    return out


@posix
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_a_signal_runs_the_cleanup_once(name: str) -> None:
    number = getattr(signal, name)
    with _start() as process:
        process.send_signal(number)
        threading.Timer(0.2, process.send_signal, [number]).start()
        out = _rest(process)
    assert out == "closed\n" and process.returncode == 128 + number


@posix
def test_nohup_is_kept() -> None:
    before = "signal.signal(signal.SIGHUP, signal.SIG_IGN)"
    with _start("os.kill(os.getpid(), signal.SIGHUP); print('alive', flush=True)", before) as p:
        assert _rest(p) == "alive\nclosed\n" and p.returncode == 0


@posix
def test_a_forked_worker_ends_as_before() -> None:
    body = (
        "pid = os.fork(); "
        "pid or time.sleep(60); "
        "time.sleep(0.2); os.kill(pid, signal.SIGTERM); "
        "print(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]), flush=True)"
    )
    with _start(body) as process:
        assert _rest(process) == "-15\nclosed\n"


def test_only_a_default_signal_in_the_main_thread_is_changed() -> None:
    before = signal.getsignal(signal.SIGTERM)
    try:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        thread = threading.Thread(target=exit_on_signals)
        thread.start()
        thread.join()
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
        exit_on_signals("SIGTERM", "SIGNOSUCH")
        ours = signal.getsignal(signal.SIGTERM)
        assert callable(ours)
        exit_on_signals()
        assert signal.getsignal(signal.SIGTERM) is ours
        with pytest.raises(SystemExit) as err:
            signal.raise_signal(signal.SIGTERM)
        assert err.value.code == 143
    finally:
        signal.signal(signal.SIGTERM, before)


@pytest.mark.parametrize("wait", [True, False])
def test_a_kept_signal_waits_only_if_the_process_allows_it(
    wait: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]
    monkeypatch.setattr(signals, "_may_wait", False)
    monkeypatch.setattr(signals.time, "monotonic", lambda: now[0])
    before = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        exit_on_signals(wait=wait)
        with pytest.raises(SystemExit) as err, signals.kept() as asked:
            signal.raise_signal(signal.SIGTERM)
            assert wait and asked == [signal.SIGTERM]  # not reached without `wait`
            signal.raise_signal(signal.SIGTERM)  # the second of a closed terminal
            now[0] = 3.0
            signal.raise_signal(signal.SIGTERM)  # asked again: at once
        assert err.value.code == 143
        now[0] = 6.0
        with pytest.raises(SystemExit):  # outside a block, as before
            signal.raise_signal(signal.SIGTERM)
    finally:
        signal.signal(signal.SIGTERM, before)
