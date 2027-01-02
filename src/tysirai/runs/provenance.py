"""The environment of a run: library versions and hardware, without any local path or name,
and the code: the git commit of a checkout, whether its source was changed (#469), and the hash
of the sources (#838).

Built on: hashlib, importlib.metadata, platform, subprocess (git), torch.
"""

from __future__ import annotations

import hashlib
import platform
import shutil
import subprocess
from functools import cache
from importlib.metadata import PackageNotFoundError, requires, version
from pathlib import Path
from typing import Any

__all__ = [
    "autocast",
    "code",
    "dependencies",
    "environment",
    "packages",
    "precision",
    "run_codes",
    "run_parts",
    "sources_hash",
]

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
    `packages` every installed package that tysirai depends on, directly or not.
    `weights_from_folders`, only when there are any, names the files that this process read from
    the folders of the setting `weights`: the repository, the commit and the path in it."""
    import torch

    from tysirai.hosts.pinned import from_folders

    record: dict[str, Any] = {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "libraries": {name: _version(name) for name in LIBRARIES},
        "dependencies": dependencies(),
        "packages": packages(),
        "device": device,
        **({"weights_from_folders": sorted(from_folders)} if from_folders else {}),
    }
    if torch.device(device).type != "cpu":
        from tysirai.devices import device_name, runtime

        record["gpu"] = device_name(device)  # any accelerator: NVIDIA, AMD, Ascend, ...
        record.update(runtime(device))  # cuda, hip, xpu or torch_npu
    return record


def _dtype(dtype: Any) -> str:
    return str(dtype).removeprefix("torch.")


def autocast(device: str) -> str | None:
    """The dtype of the `torch.autocast` this thread runs under on `device`; `None` without."""
    import torch

    kind = torch.device(device).type
    return _dtype(torch.get_autocast_dtype(kind)) if torch.is_autocast_enabled(kind) else None


def precision(model: Any, device: str) -> dict[str, Any]:
    """What changes predictions and is not in the run id (#787): `dtype`, the dtypes of the
    parameters of `model` and the `dtype` argument of the nodes that load their own weights
    (else of its floating-point buffers), and `autocast`."""
    found = {_dtype(p.dtype) for p in model.parameters()}
    found |= {  # an ONNX detector has a size and no `dtype`
        str(m.dtype) for m in model.modules() if hasattr(m, "external_size") and hasattr(m, "dtype")
    }
    found = found or {_dtype(b.dtype) for b in model.buffers() if b.is_floating_point()}
    return {"dtype": sorted(found), "autocast": autocast(device)}


def sources_hash(file: Path) -> str:
    """SHA-256 of the Python files of the package of `file`, or of a single-file module."""
    root = file.parent
    files = root.rglob("*.py") if file.name == "__init__.py" else [file]
    h = hashlib.sha256()
    for rel, path in sorted((p.relative_to(root).as_posix(), p) for p in files):
        h.update(f"{rel}\0{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    return h.hexdigest()


def code() -> dict[str, Any]:
    """The code that runs: `commit` and `dirty` (a changed source of the package) when it runs
    from a git checkout, both `None` for an installed wheel; `sources`, the hash of its Python
    files, which tells two edits of one commit apart (#838). Read at each call: a long process
    can see its checkout change."""
    package = Path(__file__).resolve().parents[1]
    sources = sources_hash(package / "__init__.py")
    git = shutil.which("git")
    if git is None or not any((p / ".git").exists() for p in package.parents):
        return {"commit": None, "dirty": None, "sources": sources}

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
        # a wheel installed inside another checkout
        return {"commit": None, "dirty": None, "sources": sources}
    commit = ask("rev-parse", "HEAD")
    changes = ask("status", "--porcelain", "--", ".")  # an untracked source file is a change too
    dirty = None if changes is None else bool(changes)
    return {"commit": commit, "dirty": dirty, "sources": sources}


def run_parts(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The parts of a run record that have their own `settings`, `environment` and `code`: its
    shards or its attempts, or the record itself (one piece, or older)."""
    return record.get("shards") or record.get("attempts") or [record]


def run_codes(record: dict[str, Any]) -> list[dict[str, Any]]:
    """The `code` of each part of a run record (`run_parts`)."""
    return [part.get("code") or {} for part in run_parts(record)]


def code_key(part: dict[str, Any]) -> list[Any]:
    """What tells the code of two parts of a run apart: the sources, not the commit, since most
    commits do not touch the package (a record without `sources` has its commit only)."""
    made = part.get("code") or {}
    return [made.get("sources") or made.get("commit"), made.get("dirty"), part.get("plugins") or []]
