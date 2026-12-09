"""The face demo on a video file or a camera: every face of every frame, with its track, its
age, its quality and, when a gallery is given, its identity, as a JSON log and an optional
annotated video (face demo, steps D4 and D6; TYSIR.md decisions 40 to 43).

    python scripts/face_demo.py VIDEO --log faces.jsonl [--video-out out.mp4]
        [--gallery DIR] [--every 2] [--slot age=file://...] [--trust-code]

Each line of the log is one face of one frame: `frame`, `time` (seconds), `track` (-1 when the
face starts no track), `box` (x, y, w, h in pixels), `score`, `age` (years; null when the age
model gives no number), `quality` and, with a gallery, `identity` (a name, or null) and
`similarity`. The first line records the provenance: the stack, its slots, the version of
TysirAI and the number of people in the gallery.

`--gallery DIR` holds one folder per person, named after the person, with photos of that
person only. Use it only with people who agreed in writing (decision 42); the gallery and the
log stay on the machine that runs the demo. The largest face of each photo is embedded, and a
person is the mean of their embeddings.

Run with the extras `face`, `tracking` and `vision`; the default age model (MiVOLO v2) also
needs `--trust-code`.

Built on: tysirai (build, read_video), OpenCV, torch.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

import tysirai
from tysirai.core.schema.graph import load_document
from tysirai.data.readers.video import read_video

STACK = Path(__file__).resolve().parents[1] / "examples" / "stacks" / "face_demo.json"
PHOTOS = (".jpg", ".jpeg", ".png", ".bmp")


def load_gallery(stack: Any, folder: Path, device: str) -> list[str]:
    """Embed the photos of `folder/<name>/` with the stack and set its gallery."""
    import cv2

    names, means = [], []
    for person in sorted(p for p in folder.iterdir() if p.is_dir()):
        embeddings = []
        for photo in sorted(person.iterdir()):
            if photo.suffix.lower() not in PHOTOS:
                continue
            bgr = cv2.imread(str(photo))
            if bgr is None:
                continue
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
    stack.executor.node("gallery").set_gallery(names, torch.stack(means))
    stack.executor.node("track").reset()  # the photos are not frames of the video
    return names


def finite(value: float) -> float | None:
    """A value rounded to 0.1, or None (JSON null) when the model gave no number (NaN)."""
    return round(value, 1) if math.isfinite(value) else None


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
    for row in rows:
        x, y, w, h = (int(v) for v in row["box"])
        age = "?" if row["age"] is None else f"{row['age']:.0f}"
        label = f"#{row['track']} {age}y q{row['quality']:.2f}"
        if row.get("identity"):
            label += f" {row['identity']}"
        cv2.rectangle(bgr, (x, y), (x + w, y + h), (0, 200, 0), 2)
        cv2.putText(bgr, label, (x, max(y - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 200, 0), 1, cv2.LINE_AA)  # fmt: skip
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
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--trust-code", action="store_true")
    args = parser.parse_args()
    slots = dict(s.split("=", 1) for s in args.slot)
    check_outputs(args.video, [args.log, args.video_out])
    stack = tysirai.build(args.stack, slots=slots, trust_code=args.trust_code)
    stack = stack.to(args.device).eval()
    source = int(args.video) if args.video.isdigit() else args.video
    faces, writer = 0, None
    with open(args.log, "w", encoding="utf-8") as log, torch.inference_mode():
        names = load_gallery(stack, Path(args.gallery), args.device) if args.gallery else []
        head = {"stack": Path(args.stack).name, "slots": effective_slots(args.stack, slots),
                "tysirai": tysirai.__version__,
                "gallery_people": len(names)}  # fmt: skip
        log.write(json.dumps(head) + "\n")
        for frame in read_video(source, every=args.every):
            out = stack(images=frame.image[None].to(args.device))
            rows = []
            for i in range(len(out["boxes"])):
                row: dict[str, Any] = {
                    "frame": frame.index,
                    "time": round(frame.time, 3),
                    "track": int(out["track"][i]),
                    "box": [round(v, 1) for v in out["boxes"][i].tolist()],
                    "score": round(float(out["scores"][i]), 3),
                    "age": finite(float(out["age:years"][i])),
                    "quality": round(float(out["quality"][i]), 3),
                }
                if names:
                    who = int(out["identity"][i])
                    row["identity"] = names[who] if who >= 0 else None
                    row["similarity"] = round(float(out["similarity"][i]), 3)
                rows.append(row)
                log.write(json.dumps(row) + "\n")
            faces += len(rows)
            if args.video_out:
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
