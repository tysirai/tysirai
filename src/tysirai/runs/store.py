"""Run store: one folder per evaluation run, named by a content hash of what was evaluated.

A run is identified by the hash of its identity: the model (its graph and the bytes of its
weights), the protocol (name, version and content), the data (each card's SHA-256, version, and
the SHA-256 of the files of each split), the evaluation limit, and the framework version. The
same identity always gives the same run, wherever it is made. The machine, the device and the
batch size are recorded in `run.json` but are not part of the hash.

    <store>/<id>/run.json                 identity, provenance, environment, files
    <store>/<id>/metrics.json             scores per dataset and averages
    <store>/<id>/predictions/<name>.jsonl sample_id, prediction, label

A run is written in `<store>/.partial/<id>/` and moved to `<store>/<id>/` when complete, so a
folder at `<store>/<id>/` is always a complete run. `run.json` lists the SHA-256 of every other
file of the run. Runs hold no local path, so they can be copied between machines
(`merge_runs`) and published.

The store is `TYSIRAI_RUNS`, or `<TYSIRAI_HOME>/runs`.

Built on: hashlib, json.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from filelock import FileLock

from tysirai.hosts.config import home
from tysirai.hosts.integrity import sha256_file

__all__ = [
    "RUN_FILE",
    "RUN_SCHEMA",
    "MergeReport",
    "Run",
    "RunError",
    "RunStore",
    "canonical_hash",
    "merge_runs",
    "run_id",
]

RUN_FILE = "run.json"
RUN_SCHEMA = "run/1"
ID_LENGTH = 16
"""Hex characters of the identity hash used as folder name."""


class RunError(RuntimeError):
    """A run folder is incomplete or does not match its record."""


def canonical_hash(value: Any) -> str:
    """SHA-256 of a JSON value written with sorted keys and no spaces."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run_id(identity: dict[str, Any]) -> str:
    """The id of a run: the first characters of the hash of its identity."""
    return canonical_hash(identity)[:ID_LENGTH]


@dataclass
class Run:
    """A complete run in a store."""

    id: str
    path: Path
    record: dict[str, Any]
    metrics: dict[str, Any]
    reused: bool = False
    """`True` when the run existed before the call that returned it."""

    def predictions(self, name: str) -> list[dict[str, Any]]:
        """The prediction records of one dataset of the protocol."""
        path = self.path / "predictions" / f"{name}.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _files(folder: Path) -> dict[str, str]:
    """SHA-256 of every file of a run folder but `run.json`, by relative POSIX path.

    A run holds only regular files and folders: a symbolic link (which could point outside the
    run) makes the run invalid.
    """
    links = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_symlink())
    if links:
        raise RunError(f"{folder.name}: symbolic links are not allowed in a run: {links}")
    return {
        p.relative_to(folder).as_posix(): sha256_file(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != RUN_FILE
    }


def check_run(folder: Path) -> dict[str, Any]:
    """The record of a complete run folder, after checking every file it lists."""
    path = folder / RUN_FILE
    if not path.is_file():
        raise RunError(f"{folder.name}: no {RUN_FILE}")
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RunError(f"{folder.name}: {RUN_FILE} cannot be read: {exc}") from None
    if (
        not isinstance(record, dict)
        or record.get("run") != RUN_SCHEMA
        or record.get("status") != "complete"
        or not isinstance(record.get("identity"), dict)
        or not isinstance(record.get("files"), dict)
        or "metrics.json" not in record["files"]
    ):
        raise RunError(f"{folder.name}: not a complete {RUN_SCHEMA} run")
    if run_id(record["identity"]) != folder.name or record.get("id") != folder.name:
        raise RunError(f"{folder.name}: the folder name does not match the identity of the run")
    actual = _files(folder)
    if actual != record.get("files"):
        changed = sorted(set(actual.items()) ^ set(record.get("files", {}).items()))
        raise RunError(
            f"{folder.name}: files differ from the record: {sorted({k for k, _ in changed})}"
        )
    return record


class RunStore:
    """A folder of runs."""

    def __init__(self, root: Path | None = None) -> None:
        if root is None:
            env = os.environ.get("TYSIRAI_RUNS")
            root = Path(env).expanduser() if env else home() / "runs"
        self.root = Path(root)

    def path(self, rid: str) -> Path:
        return self.root / rid

    def get(self, rid: str) -> Run | None:
        """The complete run `rid`, checked, or `None` if the store does not have it."""
        folder = self.path(rid)
        if not folder.is_dir():
            return None
        record = check_run(folder)
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        return Run(rid, folder, record, metrics, reused=True)

    def ids(self) -> list[str]:
        """Ids of the run folders of the store (complete runs only)."""
        if not self.root.is_dir():
            return []
        return sorted(
            p.name for p in self.root.iterdir() if p.is_dir() and not p.name.startswith(".")
        )

    def lock(self, rid: str) -> FileLock:
        """An exclusive lock for making run `rid`, so two processes never share its work folder."""
        folder = self.root / ".partial"
        folder.mkdir(parents=True, exist_ok=True)
        return FileLock(str(folder / f"{rid}.lock"))

    def partial(self, rid: str) -> Path:
        """The work folder of a run being made (kept between attempts, so a run can resume)."""
        folder = self.root / ".partial" / rid
        (folder / "predictions").mkdir(parents=True, exist_ok=True)
        return folder

    def complete(self, rid: str, record: dict[str, Any]) -> Run:
        """Finish the run of `partial(rid)`: write `run.json`, then move the folder in place."""
        work = self.root / ".partial" / rid
        record = {**record, "id": rid, "status": "complete", "files": _files(work)}
        write_json(work / RUN_FILE, record)
        target = self.path(rid)
        if target.exists():  # made meanwhile (for example merged): reuse it if it is usable
            run = self.get(rid)  # raises RunError if not; the work folder is then kept
            assert run is not None
            shutil.rmtree(work, ignore_errors=True)
            return run
        os.replace(work, target)
        run = self.get(rid)
        assert run is not None
        run.reused = False
        return run


def write_json(path: Path, value: Any) -> None:
    """Write JSON through a temporary file, with LF line ends."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(
            json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


@dataclass
class MergeReport:
    """What `merge_runs` did with each run of the source."""

    copied: list[str] = field(default_factory=list)
    same: list[str] = field(default_factory=list)
    """Runs the target already had, with the same files."""
    conflicts: list[str] = field(default_factory=list)
    """Runs the target has with the same id but other files: reported, never overwritten."""
    invalid: list[str] = field(default_factory=list)
    """Source folders that are not complete runs matching their record."""


def merge_runs(source: RunStore, target: RunStore) -> MergeReport:
    """Copy the complete runs of `source` into `target`, checking every file."""
    report = MergeReport()
    target.root.mkdir(parents=True, exist_ok=True)
    for rid in source.ids():
        folder = source.path(rid)
        try:
            record = check_run(folder)
        except RunError:
            report.invalid.append(rid)
            continue
        existing = target.path(rid)
        with target.lock(rid):  # the same lock as an evaluation of that run id
            if existing.exists():
                try:
                    mine = check_run(existing)
                except RunError:
                    report.conflicts.append(rid)
                    continue
                same = mine["files"] == record["files"]
                (report.same if same else report.conflicts).append(rid)
                continue
            tmp = target.root / ".partial" / f"merge-{uuid.uuid4().hex}"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copytree(folder, tmp)
                check_run_files(tmp, record)
                os.replace(tmp, existing)
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                raise
        report.copied.append(rid)
    return report


def check_run_files(folder: Path, record: dict[str, Any]) -> None:
    """Check that the files of a copied run are those of its record."""
    if _files(folder) != record["files"]:
        raise RunError(f"{record['id']}: the copy differs from the source")
