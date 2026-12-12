"""The face demo on a video file or a camera: every face of every frame, with its track, its
age, its quality and, when a gallery is given, its identity, as a JSON log and an optional
annotated video (face demo, steps D4 and D6; TYSIR.md decisions 40 to 43).

    python scripts/face_demo.py VIDEO --log faces.jsonl [--video-out out.mp4]
        [--gallery DIR] [--every 2] [--min-quality 0.3] [--stream] [--slot age=file://...]
        [--trust-code]

Each line of the log is one face of one frame: `frame`, `time` (seconds), `track` (-1 when the
face starts no track), `box` (x, y, w, h in pixels), `score`, `age` (years; null when the age
model gives no number), `quality` and, with a gallery, `identity` (a name, or null) and
`similarity`. The first line records the provenance: the stack, its slots, the version of
TysirAI, the number of people in the gallery and, per component (`models`), the model of
its slot and, for a published one, the host, the revision and the SHA-256 of its files.

`--min-quality Q` gives no age (null) to a face whose quality is below Q: a blurred or turned
face gives a poor age (TYSIR.md decision 41).

`--gallery DIR` holds one folder per person, named after the person, with photos of that
person only. Use it only with people who agreed in writing (decision 42); the gallery and the
log stay on the machine that runs the demo. The largest face of each photo is embedded, and a
person is the mean of their embeddings. The photos are embedded by a small stack of their
own (`src/tysirai/packs/face/gallery.json`: the detector of the demo, the 112 x 112 alignment
and AdaFace), so they never pass through the tracker.

`--stream` runs the stack with the stream executor (TYSIR.md Section 7, decision 40): each
node runs in its own thread and the input keeps only the newest frame (LIFO), so a camera is
never late; the frames the stack cannot follow are skipped and their number is printed at the
end. While it runs, type a command and Enter: `threshold 0.8` changes the detection
threshold, `pause` drops the frames until `resume`, and `gallery DIR` sets a new gallery.

Run with the extras `face`, `tracking` and `vision`; the default age model (MiVOLO v2) also
needs `--trust-code`.

Built on: tysirai (build, read_video), OpenCV, torch.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

import tysirai
from tysirai.core.schema.graph import load_document
from tysirai.core.schema.runtime import EdgeSpec
from tysirai.data.readers.video import Frame, read_video
from tysirai.devices import as_device, default_device
from tysirai.packs.face.demo import (
    Enrolment,
    detector_node,
    label,
    shown_age,
)
from tysirai.runtime.pipeline import frame_group
from tysirai.runtime.sinks import annotate
from tysirai.runtime.stream import StreamExecutor

STACK = Path(__file__).resolve().parents[1] / "examples" / "stacks" / "face_demo.json"
IMAGES = 32  # --stream keeps the images of the newest frames only, so a stall cannot fill memory
NO_IMAGE = torch.empty(0, dtype=torch.uint8)


def provenance(stack: Any) -> dict[str, Any]:
    """Per component: the model of its slot and, when it is published, the host, the
    revision and the SHA-256 of its files, as loaded. The files are the record: some
    components keep their weights outside the torch state dict (OpenCV, ONNX), or load them
    on first use."""
    found = stack.component_provenance
    models = {}
    for name, model in stack.components.items():
        record = {k: v for k, v in found.get(name, {}).items() if k != "name"}
        models[name] = {"model": model, **record}
    return {"models": models}


def effective_slots(stack: str, overrides: dict[str, str]) -> dict[str, str]:
    """The slots of the stack file with the `--slot` overrides: the models actually used."""
    return {**load_document(Path(stack)).slots, **overrides}  # JSON or YAML, as build() reads it


def check_outputs(video: str, outputs: list[str | None]) -> None:
    """Refuse an output path that is the input video or another output (opening it would
    truncate the video, or two writers would share one file)."""
    paths = [Path(out) for out in outputs if out]
    for i, a in enumerate(paths):
        for b in paths[:i]:
            if a.resolve() == b.resolve() or (a.exists() and b.exists() and a.samefile(b)):
                raise SystemExit(f"{a} is given twice as an output; choose another path")
    if video.isdigit() or not Path(video).exists():
        return
    for out in outputs:
        if out and Path(out).exists() and Path(out).samefile(video):
            raise SystemExit(f"{out} is the input video; choose another output path")


def control(
    stream: StreamExecutor,
    detector: str,
    lines: Any = sys.stdin,
    paused: threading.Event | None = None,
    gallery: Any = None,
) -> None:
    """Apply the commands read from `lines` to a running stream: `threshold X` (the
    detector), `pause` and `resume` (the `paused` event) and `gallery DIR` (`gallery(DIR)`
    sets a new gallery and gives its number of people)."""
    for line in lines:
        words = line.split()
        if paused is not None and words in (["pause"], ["resume"]):
            paused.set() if words == ["pause"] else paused.clear()
            print("paused" if paused.is_set() else "resumed", file=sys.stderr)
            continue
        if gallery is not None and len(words) >= 2 and words[0] == "gallery":
            folder = line.strip()[len("gallery") :].strip()  # the path may hold spaces
            try:
                print(f"gallery: {gallery(Path(folder))} people", file=sys.stderr)
            except (SystemExit, Exception) as error:  # the stream goes on with the old one
                print(f"ignored {line.strip()!r}: {error}", file=sys.stderr)
            continue
        try:
            if len(words) != 2 or words[0] != "threshold":
                raise ValueError("expected: threshold X, pause, resume or gallery DIR")
            value = float(words[1])
            if not 0.0 < value < 1.0:
                raise ValueError("the threshold must be in (0, 1)")
        except ValueError as error:
            print(f"ignored {line.strip()!r}: {error}", file=sys.stderr)
            continue
        stream.set_param(detector, "score_threshold", value)
        print(f"detection threshold set to {value}", file=sys.stderr)


def stream_executor(stack: Any) -> StreamExecutor:
    """The stream executor of `--stream`: the input keeps the newest frame. Built before the
    log is opened, so a stack it refuses leaves an earlier log as it was."""
    # the frame index is small: a long FIFO, so the source never waits for the tracker
    edges = {"images": EdgeSpec(policy="LIFO", max=1), "frames": EdgeSpec(max=4096)}
    edges = {name: edge for name, edge in edges.items() if name in stack.document.inputs}
    # every built node that reads the frame runs in one executor, on the same frame: two LIFO
    # links would drop different frames, and an alignment would wait for one the detector skipped
    frame = frame_group(stack.executor.order, stack.document.nodes, "images")
    groups = {"frame": frame} if frame else None  # no running node may read the frame
    return StreamExecutor(stack.executor, executors=groups, edges=edges)


def streamed(
    stack: Any,
    frames: Iterator[Frame],
    device: str,
    paced: bool = False,
    gallery: Any = None,
    paused: threading.Event | None = None,
    stream: StreamExecutor | None = None,
) -> Iterator[tuple[Frame, dict[str, Any]]]:
    """Run the stack on `frames` with the stream executor (`stream`, or `stream_executor`).
    `paced` gives the frames at their time (a video file) instead of as fast as they come;
    `gallery` is the `gallery DIR` command and `paused` the event of `pause` (`control`)."""
    stream = stream or stream_executor(stack)
    detector = detector_node(stack.executor)
    paused = paused or threading.Event()
    threading.Thread(
        target=control, args=(stream, detector, sys.stdin, paused, gallery), daemon=True
    ).start()
    kept: dict[int, Frame] = {}  # by the number of the input given to the stream
    read, sent, done, held = 0, 0, 0, 0

    def inputs() -> Iterator[dict[str, Any]]:
        nonlocal read, sent, held
        start = time.monotonic()
        for frame in frames:
            read += 1
            if paced:  # a file is read at its own frame rate, as a camera would give it
                time.sleep(max(0.0, frame.time - (time.monotonic() - start)))
            if paused.is_set():  # read and dropped: the video goes on, as a camera does
                held += 1
                continue
            kept[sent] = frame  # not by `read`: the paused frames are not inputs
            old = kept.get(sent - IMAGES)
            if old is not None:  # still waited for: keep its index and time, free its image
                kept[sent - IMAGES] = replace(old, image=NO_IMAGE)
            sent += 1
            yield frame_inputs(stack, frame, device)

    for seq, out in stream.run_indexed(inputs()):
        for old in [k for k in list(kept) if k < seq]:  # frames dropped by the LIFO input
            del kept[old]
        done += 1
        yield kept.pop(seq), out
    print(f"skipped frames: {read - done - held} of {read}, paused: {held}", file=sys.stderr)


def frame_inputs(stack: Any, frame: Frame, device: str) -> dict[str, torch.Tensor]:
    """The graph inputs of one frame: `images`, and `frames` (the index of the frame in the
    video) only when the stack declares it, so a stack with `face.ByteTrack@1` still runs."""
    given = {"images": frame.image[None].to(device)}
    if "frames" in stack.document.inputs:
        given["frames"] = torch.tensor([frame.index], dtype=torch.int64)
    return given


def frame_rate(source: str | int) -> float:
    """The frame rate of a video file; 30 for a camera or when the file gives none."""
    import cv2

    if isinstance(source, int):
        return 30.0  # shortcut: cameras are not probed (a second open can fail); measure if needed
    capture = cv2.VideoCapture(source)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    capture.release()
    return float(fps)


def draw(image: torch.Tensor, rows: list[dict[str, Any]]) -> np.ndarray:
    """The frame as a BGR array with a box and a label per face."""
    return annotate(image, [row["box"] for row in rows], [label(row) for row in rows])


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
    # discovery only when no device is given; as_device registers torch_npu for an npu string
    args.device = str(as_device(args.device or default_device()))
    slots = dict(s.split("=", 1) for s in args.slot)
    check_outputs(args.video, [args.log, args.video_out])
    stack = tysirai.build(args.stack, slots=slots, trust_code=args.trust_code)
    stack = stack.to(args.device).eval()
    source = int(args.video) if args.video.isdigit() else args.video
    faces, writer = 0, None
    gallery = Enrolment(stack, args.device)  # builds the gallery stack on first use

    given = gallery(Path(args.gallery)) if args.gallery else 0  # before the log is truncated
    runner = stream_executor(stack) if args.stream else None  # also checks the stack first
    with open(args.log, "w", encoding="utf-8") as log, torch.inference_mode():
        head = {"stack": Path(args.stack).name, "slots": effective_slots(args.stack, slots),
                "tysirai": tysirai.__version__, "stream": args.stream,
                "gallery_people": given, "min_quality": args.min_quality,
                **provenance(stack)}  # fmt: skip
        log.write(json.dumps(head) + "\n")
        frames = read_video(source, every=args.every)
        results = (
            streamed(stack, frames, args.device, not isinstance(source, int), gallery, None, runner)
            if args.stream
            else ((f, stack(**frame_inputs(stack, f, args.device))) for f in frames)
        )
        for frame, out in results:
            rows = []
            for i in range(len(out["boxes"])):
                quality = float(out["quality"][i])
                row: dict[str, Any] = {
                    "frame": frame.index,
                    "time": round(frame.time, 3),
                    "track": int(out["track"][i]),
                    "box": [round(v, 1) for v in out["boxes"][i].tolist()],
                    "score": round(float(out["scores"][i]), 3),
                    "age": shown_age(float(out["age:years"][i]), quality, args.min_quality),
                    "quality": round(quality, 3),
                }
                if gallery.people:
                    who = int(out["identity"][i])
                    row["identity"] = gallery.people[who] if who >= 0 else None
                    row["similarity"] = round(float(out["similarity"][i]), 3)
                    row["gallery"] = int(out["gallery"][i])  # the gallery that gave the match
                rows.append(row)
                log.write(json.dumps(row) + "\n")
            faces += len(rows)
            if args.video_out and frame.image.numel():  # a frame late by IMAGES is not drawn
                import cv2

                bgr = draw(frame.image, rows)
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(args.video_out, fourcc,
                                             frame_rate(source) / args.every,
                                             (bgr.shape[1], bgr.shape[0]))  # fmt: skip
                    if not writer.isOpened():
                        raise SystemExit(f"{args.video_out}: cannot open the video for writing")
                writer.write(bgr)
    if writer is not None:
        writer.release()
    print(f"{args.log}: {faces} faces")


if __name__ == "__main__":
    main()
