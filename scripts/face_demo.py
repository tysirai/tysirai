"""The face demo on a video file or a camera: every face of every frame, with its track and its
age, as a JSON log (face demo, step D4; TYSIR.md decisions 40 to 43).

    python scripts/face_demo.py VIDEO --log faces.jsonl [--every 2] [--slot age=file://...]

Each line of the log is one face of one frame: `frame`, `time` (seconds), `track` (-1 when the
face starts no track), `box` (x, y, w, h in pixels), `score` and `age` (years; null when the
age model gives no number). The first line records the provenance: the stack, its slots and
the version of TysirAI. Run with the extras `face` and `tracking`; the default age model
(MiVOLO v2) also needs `vision` and `--trust-code`.

Built on: tysirai (build, read_video), torch.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

import tysirai
from tysirai.core.schema.graph import load_document
from tysirai.data.readers.video import read_video

STACK = Path(__file__).resolve().parents[1] / "examples" / "stacks" / "face_age_video.json"


def finite(value: float) -> float | None:
    """A value rounded to 0.1, or None (JSON null) when the model gave no number (NaN)."""
    return round(value, 1) if math.isfinite(value) else None


def effective_slots(stack: str, overrides: dict[str, str]) -> dict[str, str]:
    """The slots of the stack file with the `--slot` overrides: the models actually used."""
    return {**load_document(Path(stack)).slots, **overrides}  # JSON or YAML, as build() reads it


def check_outputs(video: str, outputs: list[str | None]) -> None:
    """Refuse an output path that is the input video (opening it would truncate the video)."""
    if video.isdigit() or not Path(video).exists():
        return
    for out in outputs:
        if out and Path(out).exists() and Path(out).samefile(video):
            raise SystemExit(f"{out} is the input video; choose another output path")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("video", help="a video file, or the number of a camera")
    parser.add_argument("--log", required=True, help="JSON lines output")
    parser.add_argument("--stack", default=str(STACK))
    parser.add_argument("--slot", action="append", default=[], help="NAME=MODEL")
    parser.add_argument("--every", type=int, default=1, help="keep one frame in N")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--trust-code", action="store_true")
    args = parser.parse_args()
    slots = dict(s.split("=", 1) for s in args.slot)
    check_outputs(args.video, [args.log])
    stack = tysirai.build(args.stack, slots=slots, trust_code=args.trust_code)
    stack = stack.to(args.device).eval()
    source = int(args.video) if args.video.isdigit() else args.video
    faces = 0
    with open(args.log, "w", encoding="utf-8") as log, torch.inference_mode():
        head = {
            "stack": Path(args.stack).name,
            "slots": effective_slots(args.stack, slots),
            "tysirai": tysirai.__version__,
        }
        log.write(json.dumps(head) + "\n")
        for frame in read_video(source, every=args.every):
            out = stack(images=frame.image[None].to(args.device))
            for box, score, track, age in zip(
                out["boxes"].tolist(),
                out["scores"].tolist(),
                out["track"].tolist(),
                out["age:years"].tolist(),
                strict=True,
            ):
                row = {"frame": frame.index, "time": round(frame.time, 3), "track": track,
                       "box": [round(v, 1) for v in box], "score": round(score, 3),
                       "age": finite(age)}  # fmt: skip
                log.write(json.dumps(row) + "\n")
                faces += 1
    print(f"{args.log}: {faces} faces")


if __name__ == "__main__":
    main()
