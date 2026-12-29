"""The face demo as parts of a pipeline (`tysirai run`, issue #244).

1. `gallery DIR` is a command (a live one in `--stream` mode, or `--do "gallery DIR"` before
   the run starts): it embeds the photos of `DIR/<name>/` with the gallery stack of this pack
   (`gallery.json`: the detector of the running graph, the 112 x 112 alignment and AdaFace)
   and sets them on the `gallery` node. Use it only with people who agreed in writing.
2. `threshold X` sets the score threshold of the face detector, in (0, 1).
3. `face.DemoLog@1` writes one JSON line per face: `frame`, `time`, `track`, `box`, `score`,
   `age` (null below `min_quality` or when the model gives no number), `quality` and, once a
   gallery is set, `identity` (a name or null), `similarity` and `gallery` (its number).
4. `face.DemoVideo@1` draws the same faces on the frames, as an MP4 video; `face.DemoVideo@2`
   puts each frame at its time, as `io.VideoWriter@2`.

Built on: tysirai.build, OpenCV, torch.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tysirai.core.compose import SEP
from tysirai.core.schema.graph import load_document
from tysirai.packs.face.nodes import file_bytes
from tysirai.runtime.pipeline import RunContext, register_command, register_sink
from tysirai.runtime.sinks import JSONL, VideoWriter, VideoWriter2, annotate

__all__ = [
    "GALLERY_STACK",
    "DemoLog",
    "DemoVideo",
    "DemoVideo2",
    "Enrolment",
    "check_detector",
    "check_embed",
    "detector_node",
    "face_detector",
    "face_rows",
    "finite",
    "load_gallery",
    "set_people",
    "shown_age",
]

GALLERY_STACK = Path(__file__).with_name("gallery.json")
PHOTOS = (".jpg", ".jpeg", ".png", ".bmp")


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
            data = file_bytes(photo)
            bgr = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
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
        # @1 and @2 of EveryFace run the same code; @2 only declares the unit of its rows
        got = None if node is None else node.type
        if got == "face.EveryFace@1":  # the code of @2, which only declares the unit of its rows
            got = "face.EveryFace@2"
        if node is None or (got, node.args) != (want.type, want.args):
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


def detector_node(executor: Any) -> str:
    """The name of the face detector in the built stack (the node with a score threshold)."""
    for name in executor.keys:
        if hasattr(executor.node(name), "score_threshold"):
            return name
    raise SystemExit("the stack has no detector with a score threshold")


class Enrolment:
    """Sets galleries on the running `stack`: builds the gallery stack once, with the detector
    of the running graph, checks that it is the same detector, and embeds each gallery."""

    def __init__(self, stack: Any, device: str) -> None:
        self.stack, self.device = stack, device
        self.people: list[str] = []  # every name of every gallery of this run, in order
        self.active = 0  # the people of the gallery in use (the others never match)
        self.built: Any = None

    def __call__(self, folder: Path) -> int:
        """Set the gallery of `folder`; give its number of people."""
        import tysirai

        stack = self.stack
        if self.built is None:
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
            self.built = built.to(self.device).eval()
        with torch.inference_mode():  # also in the command thread
            names, means = load_gallery(self.built, folder, self.device)
        set_people(stack.executor.node("gallery"), self.people, names, means)
        self.active = len(names)
        return len(names)


@register_command("gallery")
def gallery_command(context: RunContext, folder: str) -> str:
    """`gallery DIR`: a new gallery; the one in use stays when it is refused."""
    if not folder:
        raise ValueError("expected: gallery DIR")
    enrol = context.state.setdefault("face.gallery", Enrolment(context.model, context.device))
    return f"gallery: {enrol(Path(folder))} people"


@register_command("threshold")
def threshold_command(context: RunContext, value: str) -> str:
    """`threshold X`: the score threshold of the face detector, in (0, 1)."""
    threshold = float(value)
    if not 0.0 < threshold < 1.0:
        raise ValueError("the threshold must be in (0, 1)")
    node = detector_node(context.model.executor)
    if context.stream is not None:  # applied by its executor before its next step
        context.stream.set_param(node, "score_threshold", threshold)
        return f"detection threshold queued: {threshold}"
    context.model.executor.node(node).score_threshold = threshold
    return f"detection threshold set to {threshold}"


def finite(value: float) -> float | None:
    """A value rounded to 0.1, or None (JSON null) when the model gave no number (NaN)."""
    return round(value, 1) if math.isfinite(value) else None


def shown_age(age: float, quality: float, min_quality: float | None) -> float | None:
    """The age to log: None for a face below `min_quality`, or when the model gave no number."""
    return None if min_quality is not None and quality < min_quality else finite(age)


def face_rows(
    values: dict[str, Any], names: list[str], min_quality: float | None
) -> list[dict[str, Any]]:
    """One dict per face of a frame, as the demo logs it; `names` is the list of the gallery
    node (empty before the first gallery). `frame` and `time` are left out when not given (the
    video sink does not read them)."""
    head: dict[str, Any] = {}
    if "frame" in values:
        head["frame"] = int(values["frame"])
    if "time" in values:
        head["time"] = round(float(values["time"]), 3)
    rows = []
    for i in range(len(values["box"])):
        quality = float(values["quality"][i])
        row: dict[str, Any] = {
            **head,
            "track": int(values["track"][i]),
            "box": [round(v, 1) for v in values["box"][i].tolist()],
            "score": round(float(values["score"][i]), 3),
            "age": shown_age(float(values["age"][i]), quality, min_quality),
            "quality": round(quality, 3),
        }
        if names:
            who = int(values["identity"][i])
            row["identity"] = names[who] if who >= 0 else None
            row["similarity"] = round(float(values["similarity"][i]), 3)
            row["gallery"] = int(values["gallery"][i])  # the gallery that gave the match
        rows.append(row)
    return rows


class _Faces:
    """The names of the `gallery` node of the running graph, when it has one."""

    gallery: str
    node: Any = None
    context: Any = None

    def bind(self, context: RunContext, reads: dict[str, str]) -> None:
        """Take the gallery node; refuse, before any sink opens, a sink whose identity values
        do not come from that node (its names would not decode them)."""
        executor = context.model.executor
        self.node = executor.node(self.gallery) if self.gallery in executor.keys else None
        self.context = context
        for port in ("identity", "similarity", "gallery"):
            if port in reads and reads[port] != f"{self.gallery}:{port}":
                raise ValueError(f"the input {port!r} must read {self.gallery}:{port}, the node "
                                 "whose names the sink writes")  # fmt: skip

    @property
    def active(self) -> int:
        """The people of the gallery in use at start (an earlier `--do` gallery is not)."""
        enrol = self.context.state.get("face.gallery") if self.context is not None else None
        if enrol is None or self.gallery != "gallery":  # `gallery DIR` sets the node `gallery`
            return len(self.names)
        return int(enrol.active)

    @property
    def names(self) -> list[str]:
        return list(getattr(self.node, "names", None) or [])  # a node `gallery` may not be one


@register_sink("face.DemoLog@1")
class DemoLog(_Faces, JSONL):
    """The face demo log at `path`: a header, then one line per face (see the module)."""

    def __init__(
        self, path: str, min_quality: float | None = None, gallery: str = "gallery"
    ) -> None:
        super().__init__(path)
        self.min_quality, self.gallery = min_quality, gallery

    def start(self, info: dict[str, Any]) -> None:
        extra = {"gallery_people": self.active, "min_quality": self.min_quality}
        super().start({**info, **extra})

    def write(self, values: dict[str, Any], item: dict[str, Any]) -> None:
        for row in face_rows(values, self.names, self.min_quality):
            self.file.write(json.dumps(row) + "\n")


@register_sink("face.DemoVideo@1")
class DemoVideo(_Faces, VideoWriter):
    """The frames at `path` (MP4) with a box and a label per face: track, age, quality and the
    name once a gallery is set."""

    def __init__(
        self,
        path: str,
        fps: float | None = None,
        min_quality: float | None = None,
        gallery: str = "gallery",
    ) -> None:
        super().__init__(path, fps)
        self.min_quality, self.gallery = min_quality, gallery

    def frame(self, values: dict[str, Any]) -> np.ndarray | None:
        if values.get("images") is None:  # stream mode: too late, no image left
            return None
        rows = face_rows(values, self.names, self.min_quality)
        return annotate(values["images"], [r["box"] for r in rows], [label(r) for r in rows])


@register_sink("face.DemoVideo@2")
class DemoVideo2(DemoVideo, VideoWriter2):
    """`face.DemoVideo@1` with each frame at its time, as `io.VideoWriter@2`."""

    name = "face.DemoVideo@2"


def label(row: dict[str, Any]) -> str:
    """The label of one face on the video."""
    age = "?" if row["age"] is None else f"{row['age']:.0f}"
    text = f"#{row['track']} {age}y q{row['quality']:.2f}"
    return text + f" {row['identity']}" if row.get("identity") else text
