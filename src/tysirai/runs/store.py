"""Run store: one folder per evaluation run, named by a content hash of what was evaluated.

A run is identified by the hash of its identity: the model (its graph and the bytes of its
weights), the protocol (name, version and content), the data (each card's SHA-256, version, and
the SHA-256 of the files of each split), the evaluation limit, and the framework version. The
same identity always gives the same run, wherever it is made. The machine, the device and the
batch size are recorded in `run.json` but are not part of the hash.

    <store>/<id>/run.json                 identity, provenance, environment, files
    <store>/<id>/metrics.json             scores per dataset and averages
    <store>/<id>/predictions/<name>.jsonl sample_id, prediction, label
    <store>/<id>/models/<hash>.json       another model that reused the run (`add_model`)

The model name and card are not part of the identity: the same weights published under another
name or version give the same run. When a run is reused under another model, the evaluator
adds the name and provenance of that model to `models/`; `Run.models` lists the model of
`run.json` first, then these. `models/` is outside the files that `run.json` lists, so adding a
model changes neither the run nor its id.

A run is written in `<store>/.partial/<id>/` and moved to `<store>/<id>/` when complete, so a
folder at `<store>/<id>/` is always a complete run. `run.json` lists the SHA-256 of every other
file of the run. Runs hold no local path, so they can be copied between machines
(`merge_runs`) and published.

The store is `TYSIRAI_RUNS`, or `<TYSIRAI_HOME>/runs`.

Built on: hashlib, json.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from filelock import FileLock, Timeout

from tysirai.files import replace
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
MODELS_DIR = "models"
"""Folder of the models that reused a run, outside the files of `run.json`."""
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
    extra_models: list[dict[str, Any]] = field(default_factory=list)
    """The models that reused the run under another name or provenance (`models/`)."""

    @property
    def models(self) -> list[dict[str, Any]]:
        """The `model` section of `run.json`, then those of the models that reused the run."""
        return [self.record.get("model") or {}, *self.extra_models]

    def predictions(self, name: str) -> list[dict[str, Any]]:
        """The prediction records of one dataset of the protocol."""
        path = self.path / "predictions" / f"{name}.jsonl"
        # at \n only: splitlines() also cuts at U+2028 inside a text (#808)
        text = path.read_text(encoding="utf-8")
        return [json.loads(line) for line in text.split("\n") if line.strip()]


def _files(folder: Path) -> dict[str, str]:
    """SHA-256 of every file of a run folder but `run.json`, by relative POSIX path.

    A run holds only regular files and folders: a symbolic link (which could point outside the
    run) makes the run invalid.
    """
    links = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_symlink())
    if links:
        raise RunError(f"{folder.name}: symbolic links are not allowed in a run: {links}")
    return {
        rel: sha256_file(p)
        for p in sorted(folder.rglob("*"))
        if p.is_file()
        and (rel := p.relative_to(folder).as_posix()) != RUN_FILE
        and not rel.startswith(f"{MODELS_DIR}/")
    }


def _extra_models(folder: Path) -> list[dict[str, Any]]:
    """The model sections of `models/`, in file order; an unreadable file is skipped."""
    found = []
    for path in sorted((folder / MODELS_DIR).glob("*.json")):
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(value, dict) and isinstance(value.get("name"), str):
            found.append(value)
    return found


# the records checked in this process, by folder: the stat of each file when it was checked.
# It guards against accidents within one process, not against a writer that restores the size
# and time of a changed file; a new process hashes every file again.
_CHECKED_MAX = 4096
_CHECKED: dict[Path, tuple[tuple[tuple[str, int, int, bool], ...], dict[str, Any]]] = {}


def _stat_key(folder: Path) -> tuple[tuple[str, int, int, bool], ...]:
    """Path, size, modification time and link flag of every entry of a folder, in path order."""
    out = []
    for p in sorted(folder.rglob("*")):
        st = p.lstat()
        out.append((p.relative_to(folder).as_posix(), st.st_size, st.st_mtime_ns, p.is_symlink()))
    return tuple(out)


def check_run(folder: Path) -> dict[str, Any]:
    """The record of a complete run folder, after checking every file it lists. A folder
    checked before in this process, whose files have the same size and modification time, is
    not hashed again."""
    where = folder.absolute()  # not resolved: a link of another name is checked under its name
    key = _stat_key(folder) if folder.is_dir() else ()
    cached = _CHECKED.get(where)
    if cached is not None and cached[0] == key:
        return copy.deepcopy(cached[1])
    record = _check_run(folder)
    if len(_CHECKED) >= _CHECKED_MAX:  # shortcut: drop all at the bound, use an LRU if it matters
        _CHECKED.clear()
    _CHECKED[where] = (key, copy.deepcopy(record))
    return record


def _check_run(folder: Path) -> dict[str, Any]:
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
        if not folder.resolve().is_relative_to(self.root.resolve()):  # a link to a folder outside
            raise RunError(f"{rid}: the run folder is outside the run store")
        record = check_run(folder)
        metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
        return Run(rid, folder, record, metrics, reused=True, extra_models=_extra_models(folder))

    def add_model(self, run: Run, model: dict[str, Any]) -> None:
        """Record that `model` (a `model` section: name, provenance) reused `run`, unless the
        run already lists it or the model has no name. A store that cannot be written (read
        only) keeps the run as it is: the result stays valid, without the record."""
        if not isinstance(model.get("name"), str) or model in run.models:
            return
        folder = run.path / MODELS_DIR
        try:
            folder.mkdir(exist_ok=True)
            write_json(folder / f"{canonical_hash(model)[:ID_LENGTH]}.json", model)
        except OSError:
            return
        run.extra_models.append(model)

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
        replace(work, target)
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
        replace(tmp, path)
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
    shards: list[str] = field(default_factory=list)
    """Shard files of runs in progress copied, as `id/I-of-N/file`."""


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
                if same:  # the models of the source run that the target run does not list
                    run = target.get(rid)
                    assert run is not None
                    for model in [record.get("model") or {}, *_extra_models(folder)]:
                        target.add_model(run, model)
                continue
            tmp = target.root / ".partial" / f"merge-{uuid.uuid4().hex}"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copytree(folder, tmp)
                check_run_files(tmp, record)
                replace(tmp, existing)
            except BaseException:
                shutil.rmtree(tmp, ignore_errors=True)
                raise
        report.copied.append(rid)
    _merge_shards(source, target, report)
    return report


def _merge_shards(source: RunStore, target: RunStore, report: MergeReport) -> None:
    """Copy the finished shard files of the runs that `source` makes in shards (`--shard I/N`
    on another machine). A file the target has with other bytes, or another shard count, is a
    conflict; a run the target has as a folder (complete, or a conflict of its own) needs none.
    Each file is written whole by its shard, so a shard still running gives the files of the
    datasets it has finished. Like complete runs, the source is trusted for what it predicted:
    only the count of records is checked, when the run is completed."""
    partial = source.root / ".partial"
    if not partial.is_dir():
        return
    for shards in sorted(partial.glob("*/shards")):
        rid = shards.parent.name
        try:
            count = int((shards / "count").read_text(encoding="utf-8").strip())
        except (FileNotFoundError, ValueError):
            continue  # no count yet, or the source completed the run meanwhile: merge again
        if count < 1:
            report.invalid.append(f"{rid}/count")
            continue
        root = target.root / ".partial" / rid / "shards"
        # the run lock all along: a shard claims the count and completes the run under it, so
        # no file is copied into a run being completed
        with target.lock(rid):
            if target.path(rid).exists():
                continue
            mine = root / "count"
            claimed = not mine.is_file()
            if claimed:  # claimed first, so an interrupted merge still guards the count
                root.mkdir(parents=True, exist_ok=True)
                _write_text(mine, str(count))
            elif mine.read_text(encoding="utf-8").strip() != str(count):
                report.conflicts.append(f"{rid}/count")
                continue
            _copy_shards(rid, shards, root, count, target, report)
            if claimed and not any(root.glob(f"*-of-{count}/*.jsonl")):
                shutil.rmtree(root)  # nothing copied: no shards in progress on the target


def _copy_shards(
    rid: str, shards: Path, root: Path, count: int, target: RunStore, report: MergeReport
) -> None:
    """Copy the shard files of `shards` absent from `root` (called under the run lock)."""
    for folder in sorted(shards.glob(f"*-of-{count}")):
        index = folder.name.split("-of-")[0]
        lock = target.lock(f"{rid}.shard-{index}-of-{count}")
        try:  # never copied under a shard that runs on the target: skipped, merge again
            lock.acquire(timeout=0)
        except Timeout:
            continue
        try:
            for file in [*sorted(folder.glob("*.jsonl")), folder / "settings.json"]:  # #475
                if file.is_symlink() or not file.is_file():
                    continue  # a link would copy a file from outside the store
                name = f"{folder.name}/{file.name}"
                there = root / name
                try:
                    if there.is_file():
                        if sha256_file(there) != sha256_file(file):
                            report.conflicts.append(f"{rid}/{name}")
                        continue
                    there.parent.mkdir(parents=True, exist_ok=True)
                    tmp = there.with_name(f".{there.name}.{uuid.uuid4().hex}.tmp")
                    try:
                        shutil.copyfile(file, tmp)
                        replace(tmp, there)
                    finally:
                        tmp.unlink(missing_ok=True)
                except FileNotFoundError:
                    continue  # the source completed the run meanwhile: merge again
                report.shards.append(f"{rid}/{name}")
        finally:
            lock.release()


def _write_text(path: Path, text: str) -> None:
    """Write a small file through a temporary file: a stop leaves the old file or none."""
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def check_run_files(folder: Path, record: dict[str, Any]) -> None:
    """Check that the files of a copied run are those of its record."""
    if _files(folder) != record["files"]:
        raise RunError(f"{record['id']}: the copy differs from the source")
