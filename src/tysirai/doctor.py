"""`tysirai doctor`: check a machine and a stack before a run, and suggest a fix for each problem.

The checks, in order: the machine (Python, PyTorch, the device, free memory, CPU threads, free
disk in the cache), the graph (validation without weights, code that needs `trust_code`), the
build (the packages the nodes import, with the extra that gives them), the resources (the size of
the weights against the free memory of the device), the input (the video or camera opens), a dry
run (one frame through the stack, with the time per node and, with `fps`, the frame rate the
stack can follow), and the output (an MP4 video can be written). The doctor changes nothing on
the machine.

Built on: tysirai.core (validation, build), tysirai.runs.provenance, tysirai.runtime.sources.
"""

from __future__ import annotations

import math
import os
import shutil
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, requires
from pathlib import Path
from typing import Any

import torch

__all__ = ["Check", "diagnose"]

MODULES = {"cv2": "opencv-python-headless", "PIL": "pillow", "sklearn": "scikit-learn"}
"""Module names that are not the name of their package."""


@dataclass
class Check:
    """One check: `status` is `ok`, `warn` or `fail`; `fix` says what to do when it is not ok."""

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
            free, total = torch.cuda.mem_get_info(i)
            out.append(
                Check(
                    "machine", "ok", f"cuda:{i}: {free / 2**30:.1f} of {total / 2**30:.1f} GB free"
                )
            )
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
        disk.status, disk.fix = "warn", "free disk space, or set HF_HOME to a larger disk"
    out.append(disk)
    return out


def _graph(stack: str | Path | Mapping[str, Any], trust_code: bool) -> list[Check]:
    from tysirai.core.graph import Graph, GraphError
    from tysirai.core.model import untrusted_types
    from tysirai.core.schema import SchemaError, load_document

    try:
        doc = load_document(stack if not isinstance(stack, Mapping) else dict(stack))
        if not any(spec.type == "graph" for spec in doc.nodes.values()):
            Graph.build(doc)  # a stack's components are inlined by the build, checked after
    except (SchemaError, GraphError) as exc:
        errors = "; ".join(exc.errors)
        return [Check("graph", "fail", f"the stack is not valid: {errors}", "fix the graph file")]
    except OSError as exc:
        return [Check("graph", "fail", f"the stack cannot be read: {exc}")]
    out = [Check("graph", "ok", f"valid: {len(doc.nodes)} nodes")]
    risky = untrusted_types(doc)
    if risky and not trust_code:
        fix = "read the code it names, then run with --trust-code"
        out.append(
            Check("graph", "fail", f"the stack names code that runs when built: {risky}", fix)
        )
    return out


def _inputs(kinds: Mapping[str, str], source: str | None) -> tuple[dict[str, Any] | None, Check]:
    """One frame of `source` (a file, or a camera number), else a synthetic one."""
    if source is not None:
        from tysirai.runtime.sources import Video

        target = {"camera": int(source)} if source.isdigit() else {"path": source}
        try:
            item = next(iter(Video(**target, limit=1, realtime=False)), None)
        except (OSError, RuntimeError, ValueError, ImportError) as exc:
            return None, Check(
                "input",
                "fail",
                f"{source} cannot be read: {exc}",
                "check the path or the camera number, and that no other program holds the camera",
            )
        if item is None:
            return None, Check("input", "fail", f"{source} gives no frame", "check the video")
        h, w = item["images"].shape[-2:]
        return item, Check("input", "ok", f"{source} opens: frames of {w} x {h}")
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
    values0 = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in inputs.items()
        if k in names
    }
    times = dict.fromkeys(executor.order, 0.0)
    try:
        with torch.inference_mode():
            for run in range(repeats + 1):  # the first run warms up and is not counted
                values = dict(values0)
                for name in executor.order:
                    start = time.perf_counter()
                    executor.step(name, values)
                    synchronize(device)
                    if run:
                        times[name] += (time.perf_counter() - start) / repeats
    except Exception as exc:  # any node error is a finding, not a crash of the doctor
        return [Check("dry run", "fail", f"one frame through the stack failed: {exc}")]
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
        skipped = 1 - rate / fps
        out.append(
            Check(
                "dry run",
                "warn",
                f"the stack follows {rate:.1f} of {fps:g} frames per second: --stream skips about "
                f"{100 * skipped:.0f}% of the frames",
                f"--every {math.ceil(fps / rate)}, a faster slot for {slowest[0][0]}, or --place "
                f"{slowest[0][0].split('__')[0]}=<another device>",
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


def diagnose(
    stack: str | Path | Mapping[str, Any],
    *,
    device: str | None = None,
    slots: Mapping[str, str] | None = None,
    trust_code: bool = False,
    source: str | None = None,
    fps: float | None = None,
    repeats: int = 5,
) -> list[Check]:
    """The checks of `stack` on this machine and `device` (see the module docstring). A failed
    graph or build ends the list; an unavailable device ends it after the build (on the CPU)."""
    from tysirai.api import build
    from tysirai.core.model import UntrustedCodeError
    from tysirai.devices import as_device, default_device

    device = str(as_device(device or default_device()))
    checks = _machine(device)
    usable = checks[-1].status != "fail"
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
        return [*checks, Check("packages", "fail", f"an import failed: {exc}")]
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
        return [*checks, Check("build", "fail", f"the stack cannot be built: {exc}")]
    checks.append(Check("packages", "ok", "every node of the stack imports and builds"))
    if not usable:
        return checks
    size = sum(t.numel() * t.element_size() for t in [*model.parameters(), *model.buffers()])
    for part in model.modules():  # nodes that load their own weights report their size
        external = getattr(part, "external_size", None)
        if callable(external):
            try:
                size += int(external().get("weights_bytes", 0))
            except Exception as exc:  # a download or a load that fails is a finding
                return [*checks, Check("build", "fail", f"a model cannot be loaded: {exc}")]
    resource = Check("resources", "ok", f"{size / 2**30:.2f} GB of weights")
    if torch.device(device).type == "cuda":
        free, _ = torch.cuda.mem_get_info(torch.device(device))
        if size > free:
            resource = Check(
                "resources",
                "fail",
                f"{size / 2**30:.2f} GB of weights, {free / 2**30:.2f} GB free on {device}",
                "another device, or --place NODE=DEVICE for the largest nodes",
            )
    checks.append(resource)
    if resource.status == "fail":
        return checks
    model.to(device)
    inputs, found = _inputs(model.graph.document.inputs, source)
    checks.append(found)
    if inputs is not None:
        checks += _dry_run(model, inputs, device, fps, repeats)
    checks.append(_output())
    return checks
