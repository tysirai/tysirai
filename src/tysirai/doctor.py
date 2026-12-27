"""`tysirai doctor`: check a machine and a stack before a run, and suggest a fix for each problem.

The checks, in order: the machine (Python, PyTorch, the device, free memory, CPU threads, free
disk in the cache), the graph (validation without weights, code that needs `trust_code`), the
build (the packages the nodes import, with the extra that gives them), the resources (the size of
the weights against the free memory of the device), the input (the video or camera opens), a dry
run (one frame through the stack, with the time per node and, with `fps`, the frame rate the
stack can follow), and the output (an MP4 video can be written). The doctor changes nothing on
the machine, except that building the stack may download its components and the weights of
its nodes into their caches.

Built on: tysirai.core (validation, build), tysirai.runs.provenance, tysirai.runtime.sources.
"""

from __future__ import annotations

import contextlib
import copy
import math
import os
import shutil
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from importlib.metadata import PackageNotFoundError, requires
from pathlib import Path
from typing import Any, cast

import torch

__all__ = ["Check", "diagnose"]

MODULES = {"cv2": "opencv-python-headless", "PIL": "pillow", "sklearn": "scikit-learn"}
"""Module names that are not the name of their package."""


@dataclass
class Check:
    """One check: `status` is `ok`, `warn`, `fail` or, for `--check`, `not checked`;
    `fix` says what to do when it is not ok."""

    area: str
    status: str
    detail: str
    fix: str | None = None


def _extra(module: str) -> str:
    """The install command that gives `module`: the extra of TysirAI that lists its package."""
    package = MODULES.get(module, module).lower().replace("_", "-")
    try:
        for line in requires("tysirai") or []:
            name, _, marker = line.partition(";")
            dist = name.split("[")[0].split(">")[0].split("=")[0].split("<")[0].strip().lower()
            if dist == package and "extra ==" in marker:
                extra = marker.split("extra ==")[1].strip().strip("\"'")
                return f'pip install "tysirai[{extra}]"'
    except PackageNotFoundError:  # a source tree without metadata
        pass
    return f"pip install {package}"


def _probe(device: str) -> None:
    """Raise when `device` cannot hold a tensor."""
    torch.empty(0, device=device)


def _machine(device: str) -> list[Check]:
    from tysirai.hosts.config import cache_dir
    from tysirai.runs.provenance import environment

    out = []
    try:
        _probe(device)
    except (RuntimeError, AssertionError) as exc:
        fix = "run with --device cpu, or install the PyTorch build for this accelerator"
        return [
            Check(
                "machine",
                "fail",
                f"device {device} is not available: {str(exc).splitlines()[0]}",
                fix,
            )
        ]
    env = environment(device)
    where = f", {env['gpu']}" if "gpu" in env else ""
    out.append(
        Check(
            "machine",
            "ok",
            f"Python {env['python']}, PyTorch "
            f"{env['libraries']['torch']}, {env['system']}, device {device}{where}",
        )
    )
    if torch.device(device).type == "cuda":
        for i in range(torch.cuda.device_count()):
            try:
                free, total = torch.cuda.mem_get_info(i)
            except (RuntimeError, AssertionError) as exc:  # another process holds it
                fix = "the stack can use the other GPUs; CUDA_VISIBLE_DEVICES hides this one"
                out.append(Check("machine", "warn", f"cuda:{i} cannot be queried: {exc}", fix))
                continue
            gb = f"{free / 2**30:.1f} of {total / 2**30:.1f} GB free"
            out.append(Check("machine", "ok", f"cuda:{i}: {gb}"))
    out.append(
        Check(
            "machine", "ok", f"{os.cpu_count()} CPU threads, PyTorch uses {torch.get_num_threads()}"
        )
    )
    folder = cache_dir()
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    free_gb = shutil.disk_usage(folder).free / 2**30
    disk = Check("machine", "ok", f"{free_gb:.0f} GB free in the model cache")
    if free_gb < 10:
        disk.status, disk.fix = (
            "warn",
            "free disk space, or set TYSIRAI_CACHE to a folder on a larger disk",
        )
    out.append(disk)
    return out


def _graph(stack: str | Path | Mapping[str, Any], trust_code: bool) -> list[Check]:
    from tysirai.core.graph import Graph, GraphError
    from tysirai.core.model import untrusted_types
    from tysirai.core.schema import SchemaError, load_document

    try:
        doc = load_document(stack if not isinstance(stack, Mapping) else dict(stack))
    except SchemaError as exc:
        errors = "; ".join(exc.errors)
        return [Check("graph", "fail", f"the stack is not valid: {errors}", "fix the graph file")]
    except OSError as exc:
        return [Check("graph", "fail", f"the stack cannot be read: {exc}", "check its path")]
    risky = untrusted_types(doc)  # before any type is resolved: resolving one can import it
    if risky and not trust_code:
        fix = "read the code it names, then run with --trust-code"
        return [Check("graph", "fail", f"the stack names code that runs when built: {risky}", fix)]
    try:
        if not any(spec.type == "graph" for spec in doc.nodes.values()):
            Graph.build(doc)  # a stack's components are inlined by the build, checked after
    except (SchemaError, GraphError) as exc:
        errors = "; ".join(exc.errors)
        return [Check("graph", "fail", f"the stack is not valid: {errors}", "fix the graph file")]
    return [Check("graph", "ok", f"valid: {len(doc.nodes)} nodes")]


def _inputs(kinds: Mapping[str, str], source: str | None) -> tuple[dict[str, Any] | None, Check]:
    """One frame of `source` (a file, or a camera number), else a synthetic one."""
    if source is not None:
        from tysirai.hosts.names import redact
        from tysirai.runtime.sources import Video1

        shown = str(redact(source))  # a stream URL can hold a user, a password or a token
        target = {"camera": int(source)} if source.isdigit() else {"path": source}
        try:
            # @1: a camera is not opened for its rate, which one frame does not need
            frames = iter(Video1(**target, limit=1, realtime=False))
            try:
                item = next(frames, None)
            finally:
                frames.close()  # the camera is released here, not by a traceback
        except (OSError, RuntimeError, ValueError, ImportError) as exc:
            return None, Check(
                "input",
                "fail",
                f"{shown} cannot be read: {exc}",
                "check the path or the camera number, and that no other program holds the camera",
            )
        if item is None:
            return None, Check("input", "fail", f"{shown} gives no frame", "check the video")
        h, w = item["images"].shape[-2:]
        by_kind = {"image": item["images"], "frame_index": item["frames"]}
        unknown = sorted(k for k in kinds.values() if k not in by_kind)
        if unknown:
            fix = "the dry run uses a synthetic frame; pass inputs of these types from Python"
            return None, Check(
                "input", "warn", f"a video gives no input of the types {unknown}", fix
            )
        frame = {name: by_kind[kind] for name, kind in kinds.items()}
        return frame, Check("input", "ok", f"{shown} opens: frames of {w} x {h}")
    synthetic = {
        "image": torch.zeros(1, 3, 480, 640, dtype=torch.uint8),
        "frame_index": torch.zeros(1, dtype=torch.int64),
    }
    unknown = sorted(k for k in kinds.values() if k not in synthetic)
    if unknown:
        return None, Check(
            "input",
            "warn",
            f"no synthetic value for the input types {unknown}",
            "give --input to run a real frame",
        )
    note = "a synthetic black frame of 640 x 480 (no face: give --input to time every node)"
    return {name: synthetic[kind] for name, kind in kinds.items()}, Check("input", "ok", note)


def _dry_run(
    model: Any, inputs: dict[str, Any], device: str, fps: float | None, repeats: int
) -> list[Check]:
    from tysirai.devices import synchronize

    executor = model.executor
    names = set(model.graph.document.inputs)
    times = dict.fromkeys(["(input)", *executor.order], 0.0)
    try:  # a full device is a finding too
        with torch.inference_mode():
            for run in range(repeats + 1):  # the first run warms up and is not counted
                start = time.perf_counter()  # the run moves every frame to the device
                values = {
                    k: v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in inputs.items()
                    if k in names
                }
                synchronize(device)
                if run:
                    times["(input)"] += (time.perf_counter() - start) / repeats
                for name in executor.order:
                    start = time.perf_counter()
                    executor.step(name, values)
                    synchronize(executor.devices.get(name, device))  # a placed node too
                    if run:
                        times[name] += (time.perf_counter() - start) / repeats
    except Exception as exc:  # any node error is a finding, not a crash of the doctor
        fix = "run the stack on this frame in Python to see the node that fails"
        return [Check("dry run", "fail", f"one frame through the stack failed: {exc}", fix)]
    total = sum(times.values())
    slowest = sorted(times.items(), key=lambda kv: -kv[1])[:5]
    per_node = ", ".join(f"{name} {1000 * t:.1f} ms" for name, t in slowest)
    rate = 1 / total if total > 0 else math.inf
    out = [
        Check(
            "dry run",
            "ok",
            f"{1000 * total:.1f} ms per frame ({rate:.1f} frames per "
            f"second); slowest nodes: {per_node}",
        )
    ]
    if fps is not None and rate < fps:
        node = next((n for n, _ in slowest if n != "(input)"), "NODE")
        skipped = 1 - rate / fps
        out.append(
            Check(
                "dry run",
                "warn",
                f"the stack follows {rate:.1f} of {fps:g} frames per second with its nodes "
                f"one after another: --stream with one executor skips about "
                f"{100 * skipped:.0f}% of the frames (executors that overlap skip fewer)",
                f"--every {math.ceil(fps / rate)}, a faster slot for {node}, or --place "
                f"{node.split('__')[0]}=<another device>",
            )
        )
    return out


def _output() -> Check:
    try:
        import cv2
    except ImportError:
        return Check("output", "warn", "no annotated video: OpenCV is missing", _extra("cv2"))
    with tempfile.TemporaryDirectory() as folder:
        path = str(Path(folder) / "check.mp4")
        writer = cv2.VideoWriter(path, cv2.VideoWriter.fourcc(*"mp4v"), 30.0, (64, 64))
        opened = writer.isOpened()
        writer.release()
    if not opened:
        return Check(
            "output",
            "warn",
            "OpenCV cannot write an MP4 video (mp4v) here",
            "install an OpenCV build with video writing, or run without --video-out",
        )
    return Check("output", "ok", "an MP4 video (mp4v) can be written")


def _versions() -> Check:
    """The versions a bug report needs: tysirai, the catalog in use, the main libraries."""
    from tysirai import __version__
    from tysirai.catalog.source import status
    from tysirai.runs.provenance import LIBRARIES, _version

    found = ", ".join(f"{n} {v}" for n in LIBRARIES[1:] if (v := _version(n)) is not None)
    try:
        catalog = status(latest=False)["in_use"] or "not fetched yet"
    except Exception:  # a bad TYSIRAI_CATALOG must not hide the other checks
        # the error is not printed: the setting may hold a token, and this line goes in reports
        detail = f"tysirai {__version__}, catalog unreadable; {found}"
        return Check("versions", "warn", detail, "check TYSIRAI_CATALOG: tysirai catalog status")
    return Check("versions", "ok", f"tysirai {__version__}, catalog {catalog}; {found}")


def diagnose(
    stack: str | Path | Mapping[str, Any] | None,
    *,
    device: str | None = None,
    slots: Mapping[str, str] | None = None,
    trust_code: bool = False,
    source: str | None = None,
    fps: float | None = None,
    repeats: int = 5,
    place: Mapping[str, str] | None = None,
) -> list[Check]:
    """The checks of `stack` on this machine and `device` (see the module docstring). A failed
    graph or build ends the list; an unavailable device ends it after the build (on the CPU)."""
    from tysirai.api import build
    from tysirai.core.model import UntrustedCodeError
    from tysirai.core.schema import SchemaError, read_raw
    from tysirai.devices import as_device, default_device

    if repeats < 1:
        raise ValueError("repeats must be at least 1 (one warm-up run comes on top)")
    try:
        device = str(as_device(device or default_device()))
    except (RuntimeError, ValueError) as exc:  # a device type this PyTorch does not know
        fix = "choose another device, or install the PyTorch plugin of this accelerator"
        checks, usable, device = [Check("machine", "fail", f"device: {exc}", fix)], False, "cpu"
    else:
        checks = _machine(device)
        usable = checks[-1].status != "fail"
    checks.append(_versions())
    if stack is None:
        return checks
    if isinstance(stack, Mapping):  # a copy: the caller may change its mapping meanwhile
        stack = copy.deepcopy(dict(stack))
    else:  # one read: the graph, the build and the placement agree
        try:
            stack = read_raw(stack)
        except (OSError, SchemaError) as exc:
            return [
                *checks,
                Check("graph", "fail", f"the stack cannot be read: {exc}", "check its path"),
            ]
    graph = _graph(stack, trust_code)
    checks += graph
    if any(c.status == "fail" for c in graph):
        return checks
    try:
        model = build(stack, slots=slots, trust_code=trust_code).eval()
    except ModuleNotFoundError as exc:
        module = (exc.name or "").split(".")[0]
        return [
            *checks,
            Check("packages", "fail", f"a node needs the module {module!r}", _extra(module)),
        ]
    except ImportError as exc:
        module = (getattr(exc, "name", None) or "").split(".")[0]
        fix = _extra(module) if module else "install the package the error names"
        return [*checks, Check("packages", "fail", f"an import failed: {exc}", fix)]
    except UntrustedCodeError as exc:
        return [
            *checks,
            Check(
                "graph",
                "fail",
                str(exc),
                "read the card of the component, then run with --trust-code",
            ),
        ]
    except Exception as exc:  # a host, a slot or a node that cannot be built
        fix = "check the slots and the hosts of the components (tysirai models get NAME)"
        return [*checks, Check("build", "fail", f"the stack cannot be built: {exc}", fix)]
    checks.append(Check("packages", "ok", "every node of the stack imports and builds"))
    if not usable:
        return checks
    raw = stack
    placement = {**((raw.get("runtime") or {}).get("placement") or {}), **(place or {})}
    unplaced = Check("resources", "fail", "", "fix runtime.placement or --place")
    names = model.graph.nodes  # unused nodes count too, as in `Executor.place`
    unknown = sorted(
        k for k in placement if not any(n == k or n.startswith(f"{k}__") for n in names)
    )
    if unknown:  # before any node loads weights onto a device
        return [
            *checks,
            replace(unplaced, detail=f"placement: no node or component named {unknown}"),
        ]
    inputs, found = _inputs(model.graph.document.inputs, source)  # before any weights load too
    if found.status == "fail":
        return [*checks, found]

    def resolved(value: str) -> str:  # `cuda` and `cuda:0` count as one GPU
        wanted = as_device(value)
        if wanted.type == "cuda" and wanted.index is None:
            wanted = torch.device("cuda", torch.cuda.current_device())
        return str(wanted)

    targets: dict[str, str] = {}  # the device of each node, as the run puts it
    free: dict[str, int] = {}  # sampled before any node loads its own weights onto a device
    try:
        for name in model.executor.keys:
            placed = [k for k in placement if name == k or name.startswith(f"{k}__")]
            targets[name] = resolved(placement[max(placed, key=len)] if placed else device)
        for where in set(targets.values()):
            if torch.device(where).type == "cuda":
                free[where] = torch.cuda.mem_get_info(torch.device(where))[0]
        for value in placement.values():  # also the devices of nodes that do not run
            where = resolved(value)
            if torch.device(where).type != "cuda":
                torch.empty(0, device=where)  # another backend: raises when it is not there
            elif where not in free:
                torch.cuda.mem_get_info(torch.device(where))
        for i in range(torch.cuda.device_count()):  # GPUs a device map may use
            with contextlib.suppress(RuntimeError, AssertionError):  # unusable: not a finding
                free.setdefault(f"cuda:{i}", torch.cuda.mem_get_info(i)[0])
    except (RuntimeError, ValueError, AssertionError, NotImplementedError) as exc:  # not there
        return [*checks, replace(unplaced, detail=f"placement: {str(exc).splitlines()[0]}")]
    sizes = dict.fromkeys(free, 0)
    total = 0
    unsized: list[str] = []
    for name, where in targets.items():
        node = model.executor.node(name)
        size = sum(t.numel() * t.element_size() for t in [*node.parameters(), *node.buffers()])
        for part in node.modules():  # nodes that load their own weights report their size
            external = getattr(part, "external_size", None)
            if callable(external):
                if inputs is None and getattr(part, "device_map", None) is not None:
                    unsized.append(name)  # sizing it loads it: not with no frame to run
                    continue
                try:
                    reported = int(external().get("weights_bytes", 0))
                except Exception as exc:  # a download or a load that fails is a finding
                    if isinstance(exc, ModuleNotFoundError) and exc.name:  # a lazy import
                        fix = _extra(exc.name.split(".")[0])
                    else:
                        fix = "check the network and the cache of the model it names"
                    failed = Check("build", "fail", f"a model cannot be loaded: {exc}", fix)
                    return [*checks, failed]
                if getattr(part, "device_map", None) is None:
                    size += reported
                    continue
                # a device map spreads the weights itself: charge each device what it holds
                loaded = cast(Any, part).load()[0]  # the loader of vlm.External
                for t in {id(t): t for t in [*loaded.parameters(), *loaded.buffers()]}.values():
                    held = t.numel() * t.element_size()
                    total += held
                    if str(t.device) in sizes:
                        sizes[str(t.device)] += held
        total += size
        if where in sizes:
            sizes[where] += size
    resource = Check("resources", "ok", f"{total / 2**30:.2f} GB of weights")
    if unsized:  # their device map places them at load time
        detail = f"{resource.detail}; not sized (device map, no input): {sorted(set(unsized))}"
        resource = Check("resources", "warn", detail, "give --input to load and size them")
    for where, size in sizes.items():
        if size > free[where]:
            free_gb = free[where] / 2**30
            resource = Check(
                "resources",
                "fail",
                f"{size / 2**30:.2f} GB of weights, {free_gb:.2f} GB free on {where}",
                "another device, or --place NODE=DEVICE for the largest nodes",
            )
            break
    checks.append(resource)
    if resource.status == "fail":
        return checks
    if placement:  # as the run does: an unavailable placed device is a finding
        try:
            model.executor.place({k: as_device(v) for k, v in placement.items()}, default=device)
        except (RuntimeError, ValueError) as exc:
            return [*checks, replace(unplaced, detail=f"placement: {exc}")]
    else:
        try:
            model.to(device)
        except RuntimeError as exc:  # memory taken by another process since the check
            fix = "free the device, or --place NODE=DEVICE for the largest nodes"
            return [*checks, Check("resources", "fail", f"the weights do not fit: {exc}", fix)]
    checks.append(found)
    if inputs is not None:
        checks += _dry_run(model, inputs, device, fps, repeats)
    checks.append(_output())
    return checks
