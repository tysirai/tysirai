"""The environment of a run: library versions and hardware, without any local path or name,
and the code: the git commit of a checkout, and whether its source was changed (#469).

Built on: importlib.metadata, platform, subprocess (git), torch.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
from functools import cache
from importlib.metadata import PackageNotFoundError, requires, version
from pathlib import Path
from typing import Any

__all__ = ["code", "dependencies", "environment", "packages", "run_codes"]

LIBRARIES = ("tysirai", "torch", "torchvision", "pillow", "timm", "datasets", "rapidfuzz", "numpy")


def _version(name: str) -> str | None:
    if name == "tysirai":  # the code that runs, not an old editable install (#418)
        from tysirai import __version__

        return __version__
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def dependencies() -> dict[str, str]:
    """Version of every direct dependency of tysirai (core and extras) that is installed,
    by its name in `pyproject.toml` (#546)."""
    from packaging.requirements import Requirement

    try:
        names = {Requirement(r).name for r in requires("tysirai") or ()}
    except PackageNotFoundError:  # the source tree run without an install
        return {}
    found = {name: _version(name) for name in sorted(names)}
    return {name: v for name, v in found.items() if v is not None}


@cache
def _closure() -> tuple[tuple[str, str], ...]:
    from importlib.metadata import distributions

    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name

    installed: dict[str, tuple[str, list[str]]] = {}  # one pass over sys.path, first one wins
    for dist in distributions():
        name = dist.metadata["Name"]
        if name and (key := canonicalize_name(name)) not in installed:
            installed[key] = (dist.version, list(dist.requires or ()))
    found: dict[str, str] = {}
    todo = ["tysirai"]
    while todo:
        name = canonicalize_name(todo.pop())
        if name in found or name not in installed:  # not installed: an unused extra or marker
            continue
        found[name], wanted = installed[name]
        for text in wanted:
            try:
                todo.append(Requirement(text).name)
            except InvalidRequirement:
                continue
    found.pop("tysirai", None)  # its version is in `libraries`
    return tuple(sorted(found.items()))


def packages() -> dict[str, str]:
    """Version of every installed package that tysirai depends on, directly or not, through
    its core and extras (#697). Only these: a package of the user, which may be private, is not
    named. Read once per process."""
    return dict(_closure())


def environment(device: str) -> dict[str, Any]:
    """Python, library versions, operating system, CPU and the device used. `libraries` is the
    short list of earlier records; `dependencies` has every installed direct dependency, and
    `packages` every installed package that tysirai depends on, directly or not."""
    import torch

    record: dict[str, Any] = {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "libraries": {name: _version(name) for name in LIBRARIES},
        "dependencies": dependencies(),
        "packages": packages(),
        "device": device,
    }
    if torch.device(device).type != "cpu":
        from tysirai.devices import device_name, runtime

        record["gpu"] = device_name(device)  # any accelerator: NVIDIA, AMD, Ascend, ...
        record.update(runtime(device))  # cuda, hip, xpu or torch_npu
    return record


def code() -> dict[str, Any]:
    """The code that runs: `commit` and `dirty` (a changed source of the package) when it runs
    from a git checkout, both `None` for an installed wheel. Read at each call: a long process
    can see its checkout change."""
    package = Path(__file__).resolve().parents[1]
    git = shutil.which("git")
    if git is None or not any((p / ".git").exists() for p in package.parents):
        return {"commit": None, "dirty": None}

    def ask(*args: str) -> str | None:
        try:
            done = subprocess.run(  # nosemgrep: a fixed argument list, no shell
                # no fsmonitor: a command set in the config of the checkout would run
                [git, "-C", str(package), "-c", "core.fsmonitor=false", *args],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    if ask("ls-files", "--error-unmatch", "__init__.py") is None:
        return {"commit": None, "dirty": None}  # a wheel installed inside another checkout
    commit = ask("rev-parse", "HEAD")
    changes = ask("status", "--porcelain", "--", ".")  # an untracked source file is a change too
    return {"commit": commit, "dirty": None if changes is None else bool(changes)}


def run_codes(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The `code` of each shard of a run record, or of the run itself (one piece, or older)."""
    shards = [s.get("code") or {} for s in record.get("shards") or []]
    return shards or [record.get("code") or {}]
