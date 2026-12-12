"""The face demo on a video file or a camera: every face of every frame, with its track, its
age, its quality and, when a gallery is given, its identity, as a JSON log and an optional
annotated video (face demo, steps D4 and D6; TYSIR.md decisions 40 to 43).

    python scripts/face_demo.py VIDEO --log faces.jsonl [--video-out out.mp4]
        [--gallery DIR] [--every 2] [--min-quality 0.3] [--stream] [--slot age=file://...]
        [--trust-code]

The script wraps the stack (`--stack`, by default `examples/stacks/face_demo.json`) in a
pipeline, as `examples/pipelines/face_demo_full.json` does for the default stack, and runs it
with `tysirai.runtime.pipeline.run` (docs/pipelines.md): the video source `io.Video@1`, the
sinks `face.DemoLog@1` and `face.DemoVideo@1`, and `gallery DIR` before the start for
`--gallery`. In `--stream` mode, type `threshold X`, `pause`, `resume` or `gallery DIR` and
Enter while it runs. See docs/face-demo.md.

Run with the extras `face`, `tracking` and `vision`; the default age model (MiVOLO v2) also
needs `--trust-code`.

Built on: tysirai.runtime.pipeline.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from tysirai.core.schema import read_raw
from tysirai.runtime.pipeline import run

STACK = Path(__file__).resolve().parents[1] / "examples" / "stacks" / "face_demo.json"
FACES = {  # input of the face sinks: output of the stack
    "track": "track",
    "box": "boxes",
    "score": "scores",
    "age": "age:years",
    "quality": "quality",
    "identity": "identity",
    "similarity": "similarity",
    "gallery": "gallery",
}


def pipeline(
    stack: dict[str, Any],
    video: str,
    log: str,
    video_out: str | None = None,
    every: int = 1,
    min_quality: float | None = None,
) -> dict[str, Any]:
    """The pipeline document of the face demo for the graph document `stack`: its graph
    inputs `images` and `frames` read from the video, its outputs written by the face sinks."""
    args = {"camera": int(video)} if video.isdigit() else {"path": video}
    nodes: dict[str, Any] = {"video": {"type": "io.Video@1", "args": {**args, "every": every}}}
    inputs = {name: f"video:{name}" for name in stack.get("inputs", {})}
    for name, node in stack["nodes"].items():
        refs = node.get("inputs", {})
        nodes[name] = {**node, "inputs": {k: inputs.get(v, v) for k, v in refs.items()}}
    outputs = stack["outputs"]
    faces = {port: outputs[out] for port, out in FACES.items() if out in outputs}
    nodes["log"] = {
        "type": "face.DemoLog@1",
        "args": {"path": log, "min_quality": min_quality},
        "inputs": {"frame": "video:index", "time": "video:time", **faces},
    }
    if video_out:
        nodes["annotated"] = {
            "type": "face.DemoVideo@1",
            "args": {"path": video_out, "min_quality": min_quality},
            "inputs": {"images": "video:images", **faces},
        }
    gallery = {k: v for k, v in outputs.items() if k in ("identity", "similarity", "gallery")}
    out = {"schema": stack["schema"], "slots": stack.get("slots", {}), "nodes": nodes}
    return {**out, "outputs": gallery} if gallery else out  # the outputs `gallery DIR` checks


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("video", help="a video file, or the number of a camera")
    parser.add_argument("--log", required=True, help="JSON lines output")
    parser.add_argument("--video-out", help="annotated video output (MP4)")
    parser.add_argument("--gallery", help="folder of consenting people, one folder per person")
    parser.add_argument("--stack", default=str(STACK))
    parser.add_argument("--slot", action="append", default=[], help="NAME=MODEL")
    parser.add_argument("--every", type=int, default=1, help="keep one frame in N")
    parser.add_argument("--min-quality", type=float, help="no age below this quality")
    parser.add_argument("--stream", action="store_true", help="live: skip late frames")
    parser.add_argument("--device", help="cuda:0, npu:0, cpu, ... (default: the first accelerator)")
    parser.add_argument("--trust-code", action="store_true")
    args = parser.parse_args()
    document = pipeline(
        read_raw(args.stack), args.video, args.log, args.video_out, args.every, args.min_quality
    )
    try:
        counts = run(
            document,
            stream=args.stream,
            device=args.device,
            slots=dict(s.split("=", 1) for s in args.slot),
            trust_code=args.trust_code,
            commands=sys.stdin if args.stream else None,
            do=[f"gallery {args.gallery}"] if args.gallery else [],
        )
    except (ValueError, OSError) as error:
        raise SystemExit(f"error: {error}") from None
    print(
        f"{args.log}: read {counts['read']}, processed {counts['processed']}, "
        f"skipped {counts['skipped']}, paused {counts['paused']}"
    )


if __name__ == "__main__":
    main()
