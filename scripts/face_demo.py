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
own (`examples/stacks/face_gallery.json`: the detector of the demo, the 112 x 112 alignment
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
import math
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
from tysirai.core.compose import SEP
from tysirai.core.schema.graph import load_document
from tysirai.core.schema.runtime import EdgeSpec
from tysirai.data.readers.video import Frame, read_video
from tysirai.devices import as_device, default_device
from tysirai.runtime.stream import StreamExecutor

STACK = Path(__file__).resolve().parents[1] / "examples" / "stacks" / "face_demo.json"
GALLERY_STACK = STACK.with_name("face_gallery.json")
PHOTOS = (".jpg", ".jpeg", ".png", ".bmp")
IMAGES = 32  # --stream keeps the images of the newest frames only, so a stall cannot fill memory
NO_IMAGE = torch.empty(0, dtype=torch.uint8)


def load_gallery(stack: Any, folder: Path, device: str) -> tuple[list[str], torch.Tensor]:
    """The people of `folder/<name>/` and the mean embedding of each, embedded with `stack`
    (the gallery stack: outputs `boxes` and `embedding`)."""
    import cv2

    names, means = [], []
    for person in sorted(p for p in folder.iterdir() if p.is_dir()):
        embeddings = []
        for photo in sorted(person.iterdir()):
            if photo.suffix.lower() not in PHOTOS:
                continue
            bgr = cv2.imread(str(photo))
            if bgr is None:  # refused, so the gallery in use stays as it is
                raise SystemExit(f"{photo}: cannot read this photo")
            image = torch.from_numpy(bgr[..., ::-1].copy()).permute(2, 0, 1)[None]
            out = stack(images=image.to(device))
            if len(out["boxes"]):
                largest = int((out["boxes"][:, 2] * out["boxes"][:, 3]).argmax())
                embeddings.append(out["embedding"][largest].float().cpu())
        if embeddings:
            names.append(person.name)
            means.append(torch.stack(embeddings).mean(0))
    if not names:
        raise SystemExit(f"{folder}: no face found in the photos of the gallery")
    return names, torch.stack(means)


def set_people(node: Any, people: list[str], names: list[str], means: torch.Tensor) -> None:
    """Set the gallery `names` on the gallery node. `people` (every name given in this run)
    only grows, and the node gets all of it, with a zero embedding (similarity 0, never a
    match) for the people not in this gallery: an identity read from a frame that ran with
    an earlier gallery still names the right person."""
    for name in names:
        if name not in people:
            people.append(name)
    rows = torch.zeros(len(people), means.shape[1])
    for name, mean in zip(names, means, strict=True):
        rows[people.index(name)] = mean
    node.set_gallery(list(people), rows)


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


def finite(value: float) -> float | None:
    """A value rounded to 0.1, or None (JSON null) when the model gave no number (NaN)."""
    return round(value, 1) if math.isfinite(value) else None


def shown_age(age: float, quality: float, min_quality: float | None) -> float | None:
    """The age to log: None for a face below `min_quality`, or when the model gave no number."""
    return None if min_quality is not None and quality < min_quality else finite(age)


def effective_slots(stack: str, overrides: dict[str, str]) -> dict[str, str]:
    """The slots of the stack file with the `--slot` overrides: the models actually used."""
    return {**load_document(Path(stack)).slots, **overrides}  # JSON or YAML, as build() reads it


def check_embed(document: Any) -> None:
    """Refuse a gallery when the graph (`GraphModel.document` of the running stack) aligns or
    embeds faces otherwise than the gallery stack, so that the two embeddings would not be
    comparable, or does not output what the log reads."""
    missing = {"identity", "similarity", "gallery"} - set(document.outputs)
    if missing:  # the log reads both once a gallery is set
        raise SystemExit(f"a gallery needs the outputs {sorted(missing)} of the stack")
    node = document.nodes.get("gallery")  # the node that `set_people` updates
    wired = all(
        document.outputs[out] == f"gallery:{out}" for out in ("identity", "similarity", "gallery")
    )
    if node is None or node.type != "face.Gallery@2" or not wired:
        raise SystemExit("a gallery needs `identity`, `similarity` and `gallery` to be the outputs "
                         "of one `gallery` node of type face.Gallery@2")  # fmt: skip
    if node.inputs.get("embedding") != "embed:embedding":
        raise SystemExit("a gallery needs the `gallery` node to read `embed:embedding`")
    ours, theirs = load_document(GALLERY_STACK).nodes, document.nodes
    detector = None  # the node that gives the landmarks: every detector input must come from it
    for name in ("align112", "every112", "embed"):  # the face path, from the image to `embed`
        node, want = theirs.get(name), ours[name]
        if node is None or (node.type, node.args) != (want.type, want.args):
            raise SystemExit(f"a gallery needs a `{name}` node of type {want.type} with "
                             f"the arguments {want.args} in the stack")  # fmt: skip
        if detector is None:
            detector = node.inputs.get("landmarks", "").split(":")[0]
        for port, source in want.inputs.items():  # the detector node name differs once inlined
            got = node.inputs.get(port, "")
            same = got.split(":")[0] == detector if source.startswith("det:") else got == source
            if not same:
                raise SystemExit(f"a gallery needs the input `{port}` of `{name}` wired as in "
                                 f"{GALLERY_STACK.name}")  # fmt: skip
        if set(node.inputs) != set(want.inputs):
            raise SystemExit(f"a gallery needs `{name}` to have the inputs {sorted(want.inputs)}")


def face_detector(document: Any, components: dict[str, str]) -> tuple[str, str]:
    """The name and model of the component that gives `align112` its landmarks in the running
    graph (`GraphModel.document` and `.components`): the gallery photos must use the same
    detector. An inlined node is named `<component>__<node>`, and a name may itself hold `__`,
    so two components can claim a node; that is refused unless both are the same model."""
    node = document.nodes["align112"].inputs.get("landmarks", "").split(":")[0]
    owners = {name: model for name, model in components.items() if node.startswith(f"{name}{SEP}")}
    if len(set(owners.values())) != 1:
        raise SystemExit("a gallery needs the landmarks of `align112` to come from one published "
                         "detector component of the stack")  # fmt: skip
    return next(iter(owners.items()))


def check_detector(stack: Any, built: Any, name: str) -> None:
    """Refuse a gallery when the node that gives `align112` its landmarks in the running graph
    is not the same as its twin in the gallery stack `built` (detector component `det`): same
    type, arguments and weights. A top-level node named `<name>__x` is not part of the
    component, and this check refuses it."""
    node = stack.document.nodes["align112"].inputs["landmarks"].split(":")[0]
    twin = f"det{SEP}{node[len(name) + len(SEP) :]}"
    ours, theirs = stack.document.nodes[node], built.document.nodes.get(twin)
    same = theirs is not None and (ours.type, ours.args) == (theirs.type, theirs.args)
    if same:
        a = stack.executor.node(node).state_dict()
        b = built.executor.node(twin).state_dict()
        same = a.keys() == b.keys() and all(torch.equal(a[k].cpu(), b[k].cpu()) for k in a)
    if not same:
        raise SystemExit(f"`{node}` is not the detector of the component `{name}`")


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


def detector_node(executor: Any) -> str:
    """The name of the face detector in the built stack (the node with a score threshold)."""
    for name in executor.keys:
        if hasattr(executor.node(name), "score_threshold"):
            return name
    raise SystemExit("the stack has no detector with a score threshold")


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
    order, nodes = stack.executor.order, stack.document.nodes
    readers = [n for n in order if "images" in nodes[n].inputs.values()]
    need = set(readers)  # the readers and every node they depend on
    for name in reversed(order):
        if name in need:
            need |= {ref.split(":")[0] for ref in nodes[name].inputs.values() if ":" in ref}
    first = order.index(readers[0]) if readers else 0
    frame = [n for n in order[first:] if n in need]  # earlier nodes run before the group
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
    import cv2

    bgr = np.ascontiguousarray(image.permute(1, 2, 0).cpu().numpy()[..., ::-1])
    height, width = bgr.shape[:2]
    scale = max(0.6, min(height, width) / 500)  # readable on a small clip and on 1080p
    thick = max(1, round(scale * 1.5))
    font, green, black = cv2.FONT_HERSHEY_SIMPLEX, (0, 200, 0), (0, 0, 0)
    for row in rows:
        x, y, w, h = (int(v) for v in row["box"])
        age = "?" if row["age"] is None else f"{row['age']:.0f}"
        label = f"#{row['track']} {age}y q{row['quality']:.2f}"
        if row.get("identity"):
            label += f" {row['identity']}"
        cv2.rectangle(bgr, (x, y), (x + w, y + h), green, thick + 1)
        (tw, th), base = cv2.getTextSize(label, font, scale, thick)
        pad = max(2, thick)
        lx = min(max(x, 0), max(width - tw - 2 * pad, 0))  # the label stays inside the frame
        top = y - th - base - 2 * pad  # above the box, or inside it at the top edge
        ly = top if top >= 0 else max(y, 0)
        cv2.rectangle(bgr, (lx, ly), (lx + tw + 2 * pad, ly + th + base + 2 * pad), green, -1)
        cv2.putText(bgr, label, (lx + pad, ly + pad + th), font, scale, black, thick, cv2.LINE_AA)
    return bgr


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
    people: list[str] = []  # every name of every gallery of this run, in order
    enrol: list[Any] = []  # the gallery stack, built on first use

    def gallery(folder: Path) -> int:
        if not enrol:
            check_embed(stack.document)  # the running graph, not the file as it is now
            name, model = face_detector(stack.document, stack.components)
            # never with trust_code: this second resolution of the detector must run no code of
            # its own before its provenance is compared with the running one
            try:
                built = tysirai.build(GALLERY_STACK, slots={"detector": model})
            except Exception as error:
                raise SystemExit(f"the gallery stack cannot load {model} without "
                                 f"--trust-code: {error}") from error  # fmt: skip
            # shortcut: a local detector folder has no provenance, so a change of it in place
            # is not seen; record its files with provenance if local detectors are used for this
            if built.component_provenance.get("det") != stack.component_provenance.get(name):
                raise SystemExit(f"the detector {model} resolved to other files than at start")
            check_detector(stack, built, name)
            enrol.append(built.to(args.device).eval())
        with torch.inference_mode():  # also in the control thread
            names, means = load_gallery(enrol[0], folder, args.device)
        set_people(stack.executor.node("gallery"), people, names, means)
        return len(names)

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
                if people:
                    who = int(out["identity"][i])
                    row["identity"] = people[who] if who >= 0 else None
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
