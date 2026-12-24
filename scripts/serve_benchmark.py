"""Serve mode benchmark (#241): a stack served to N clients against one client in eager.

Each request is one frame of a video. The script first runs every frame in eager (one client,
the reference), then serves the same frames to 1, 4, 16 ... clients with a `BATCH` link before
the age model, and prints per setting the throughput, the latency (median and 95th
percentile), the batches of the `BATCH` link, and the largest difference to the eager outputs.

    python scripts/serve_benchmark.py examples/stacks/face_age_all.json clip.avi \\
        --device cuda --frames 200 --clients 1,4,16 --out serve.json
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import threading
import time
from pathlib import Path
from typing import Any

import torch

from tysirai import build
from tysirai.core.schema.runtime import EdgeSpec
from tysirai.data.readers.video import read_video
from tysirai.devices import synchronize
from tysirai.runtime.serve import Server


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def summary(latencies: list[float], seconds: float) -> dict[str, float]:
    return {
        "requests": len(latencies),
        "per_second": len(latencies) / seconds,
        "latency_ms_p50": 1000 * statistics.median(latencies),
        "latency_ms_p95": 1000 * percentile(latencies, 0.95),
    }


def difference(a: dict[str, Any], b: dict[str, Any]) -> float:
    """The largest absolute difference between two output sets (0 for equal non-tensors)."""
    worst = 0.0
    for key, value in a.items():
        other = b[key]
        if isinstance(value, torch.Tensor):
            if value.shape != other.shape:
                return float("inf")
            if value.numel():
                gap = (value.float().cpu() - other.float().cpu()).abs().max().item()
                if not math.isfinite(gap):  # max(0.0, nan) would keep 0.0
                    return float("inf")
                worst = max(worst, gap)
        elif value != other:
            return float("inf")
    return worst


def serve(
    model: Any,
    frames: list[torch.Tensor],
    reference: list[dict[str, Any]],
    clients: int,
    edges: dict[str, EdgeSpec],
    batch_key: str,
    device: str,
) -> dict[str, Any]:
    """The frames served to `clients` threads, each sending its share one request at a time."""
    latencies: list[float] = []
    failures: list[BaseException] = []
    served: dict[int, dict[str, Any]] = {}
    lock = threading.Lock()
    with torch.inference_mode(), Server(model, edges=edges, max_pending=4 * clients) as server:
        server.infer({"images": frames[0]})  # warm-up of the threads
        synchronize(device)  # the warm-up kernels finish before the clock starts

        def client(c: int) -> None:
            try:
                for i in range(c, len(frames), clients):  # the frames, shared out
                    t = time.perf_counter()
                    outputs = server.infer({"images": frames[i]}, timeout=120)
                    synchronize(device)  # the same completion point as eager
                    took = time.perf_counter() - t
                    with lock:
                        latencies.append(took)
                        served[i] = outputs  # compared after the timed part
            except BaseException as exc:  # reported after the join: a thread does not re-raise
                with lock:
                    failures.append(exc)

        start = time.perf_counter()
        threads = [threading.Thread(target=client, args=(c,)) for c in range(clients)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        seconds = time.perf_counter() - start
        stats = server.batched().get(batch_key, {})
    if failures:
        raise RuntimeError(f"{len(failures)} of {clients} clients failed") from failures[0]
    if len(latencies) != len(frames):
        raise RuntimeError(f"{len(latencies)} of {len(frames)} requests answered")
    row: dict[str, Any] = summary(latencies, seconds)
    row["max_difference_to_eager"] = max(difference(served[i], reference[i]) for i in served)
    if stats.get("batches"):
        row["batches"] = stats["batches"]
        row["requests_per_batch"] = stats["items"] / stats["batches"]
        row["largest_batch_requests"] = stats["largest"]
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("stack")
    parser.add_argument("video")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--frames", type=int, default=200)
    parser.add_argument("--clients", default="1,4,16")
    parser.add_argument("--batch-key", default="every:faces", help="the key of the BATCH link")
    parser.add_argument("--batch-max", type=int, default=32)
    parser.add_argument("--timeout-ms", type=float, default=5.0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    frames = []
    for frame in read_video(args.video):
        frames.append(frame.image[None])
        if len(frames) == args.frames:
            break
    model = build(args.stack).eval().to(args.device)
    results: dict[str, Any] = {"frames": len(frames), "device": args.device}
    with torch.inference_mode():
        model(images=frames[0])  # warm-up: weights loaded, kernels chosen
        synchronize(args.device)  # the warm-up kernels finish before the clock starts
        reference, latencies = [], []
        start = time.perf_counter()
        for image in frames:
            t = time.perf_counter()
            reference.append(model(images=image))
            synchronize(args.device)
            latencies.append(time.perf_counter() - t)
        results["eager"] = summary(latencies, time.perf_counter() - start)
    edges = {
        args.batch_key: EdgeSpec(policy="BATCH", max=args.batch_max, timeout_ms=args.timeout_ms)
    }
    for clients in [int(c) for c in args.clients.split(",")]:
        row = serve(model, frames, reference, clients, edges, args.batch_key, args.device)
        results[f"serve_{clients}"] = row
        print(json.dumps({f"serve_{clients}": row}))
    print(json.dumps({"eager": results["eager"]}))
    if args.out:
        args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
