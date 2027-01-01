"""What the evaluation and the made fields of a dataset share: reading a batch, the prefix of a
protocol, the identity of a model, and progress lines.

`tysirai.eval.evaluator` and `tysirai.data.fields` both use it, so neither needs the private
names of the other (#1044).

Built on: torch, torchvision (`pil_to_tensor`), the cache of `tysirai.eval.prefix_cache`.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tysirai.catalog.cards import ArraySpec
from tysirai.catalog.derived import closure
from tysirai.core.model import GraphModel, UntrustedCodeError, untrusted_types
from tysirai.core.schema.graph import load_document
from tysirai.data.arrays import ArrayError, read_array, read_rows
from tysirai.data.broken import SOMEWHERE, Place, broken, raise_named
from tysirai.data.images import rgb
from tysirai.data.loaders import SplitSource
from tysirai.eval.prefix_cache import PrefixCache, prefix_key
from tysirai.eval.protocol import Prefix
from tysirai.runs.store import canonical_hash


class EvaluationError(RuntimeError):
    """The model and the protocol do not fit, or a model output is not what the protocol scores."""


def weights_hash(model: torch.nn.Module) -> str:
    """SHA-256 of the state dict: names, dtypes, shapes and bytes, in name order.

    Computed at each call: a write through `p.data` or a numpy view leaves no trace on the tensor,
    so a kept hash could be the one of other weights.
    """
    state = sorted(model.state_dict().items())
    h = hashlib.sha256()
    for name, tensor in state:
        t = tensor.detach().to("cpu").contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}\n".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy())  # the buffer itself, no copy
    return h.hexdigest()


def model_identity(model: GraphModel) -> dict[str, str]:
    """What identifies a model in a run: its graph and the bytes of its weights, and, if any, the
    files of its nodes, the exported file that runs in place of its network, and its build when
    that is not the PyTorch one."""
    document = json.loads(model.document.to_json())
    return {
        "graph": canonical_hash(document),
        "weights": weights_hash(model),
        **({"files": canonical_hash(files)} if (files := model.node_files()) else {}),
        **({"backend": model.backend} if model.backend != "torch" else {}),
        **({"export": model.export["sha256"]} if model.export else {}),
    }


def read_batch(
    data: Any, start: int, n: int, batch_size: int, media_name: str, array: ArraySpec | None = None,
    place: Place = SOMEWHERE,
) -> tuple[dict[str, Any], list[Any]]:  # fmt: skip
    """The rows of one batch and their media, with the images decoded and the arrays read."""
    at = slice(start, min(start + batch_size, n))
    try:
        rows = data[at] if array is None else read_rows(data, at, media_name)
    except Exception as exc:
        raise_named(exc, data, range(at.start, at.stop), place)
    media = rows[media_name]
    for i, value in enumerate(media):
        if array is not None:
            try:
                media[i] = read_array(value, array, str(rows["sample_id"][i]))
            except ArrayError as exc:
                raise EvaluationError(str(exc)) from exc
        elif hasattr(value, "load"):  # a PIL image opens lazily: decode it here, in the thread
            try:
                media[i] = rgb(value, str(rows["sample_id"][i]))
            except Exception as exc:
                broken(exc, rows["sample_id"][i], start + i, place)
        elif isinstance(value, dict):
            media[i] = _Clip(value, rows["sample_id"][i], start + i, place)
    return rows, media


class _Clip(dict[str, Any]):
    """A clip that is not decoded yet, and its sample, for the error when it cannot be."""

    def __init__(self, value: dict[str, Any], sample: Any, row: int, place: Place) -> None:
        super().__init__(value)
        self.of = (sample, row, place)


def to_tensor(value: Any, frames: int | None = None) -> torch.Tensor:
    """An image as `(3, H, W)`, or a clip read without decoding as `(T, 3, H, W)`, uint8 (the
    `frames` that a graph keeps, `Graph.frames_kept`, or all); an array that `read_batch` read
    stays as it is."""
    if isinstance(value, torch.Tensor):
        return value
    from torchvision.transforms.functional import pil_to_tensor

    if isinstance(value, np.ndarray):  # what a function of a protocol file gave
        return torch.from_numpy(value)
    if isinstance(value, dict | bytes | bytearray):  # a video column (`tysirai.data.loaders`)
        from tysirai.data.video import decode_video

        try:
            return decode_video(value, frames)
        except Exception as exc:
            if isinstance(value, _Clip):
                broken(exc, *value.of)
            raise
    return pil_to_tensor(rgb(value))


def full_image(image: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """`image` scaled into the height and width of the crop `like`, in the middle of black
    borders."""
    from torchvision.transforms.v2.functional import resize

    if like.dtype != torch.uint8 or like.ndim != 3 or like.shape[0] != image.shape[0]:
        raise EvaluationError("the full image can only take the place of an RGB crop")
    high, wide = like.shape[-2:]
    scale = min(high / image.shape[-2], wide / image.shape[-1])
    size = [max(1, round(side * scale)) for side in image.shape[-2:]]
    top, left = (high - size[0]) // 2, (wide - size[1]) // 2
    out = torch.zeros_like(like, device="cpu")  # on the CPU: the same pixels on every device
    out[:, top : top + size[0], left : left + size[1]] = resize(image.cpu(), size, antialias=True)
    return out


def run_prefix(
    prefix: GraphModel,
    spec: Prefix,
    input_name: str,
    tensors: list[torch.Tensor],
    sample_ids: list[str] | None,
    cache: PrefixCache | None,
) -> tuple[Any, list[bool] | None]:
    """The output of the prefix for a batch, and its found flags: `spec` names the outputs,
    `input_name` the input."""
    output, flag = spec.output, spec.found
    valid = getattr(spec, "valid", None)

    def compute(batch: list[torch.Tensor]) -> tuple[Any, list[bool] | None]:
        out = prefix(**{input_name: batch})  # nodes such as Align5 make their crops on the CPU
        crops, flags = out[output], None if flag is None else [bool(f) for f in out[flag]]
        if valid is not None:  # per sample, its valid crops only: the padding of this batch goes
            crops = [c[m.bool().to(c.device)] for c, m in zip(crops, out[valid], strict=True)]
        return crops, flags

    def packed(outs: list[torch.Tensor]) -> torch.Tensor:
        """The valid crops of each sample, padded with black to the most faces of the batch
        (one slot at least), the same with and without the cache."""
        most = max(1, *(len(o) for o in outs))
        return torch.stack([torch.cat([o, o.new_zeros(most - len(o), *o.shape[1:])]) for o in outs])

    if cache is None or sample_ids is None:
        crops, flags = compute(tensors)
        return (packed(crops) if valid is not None else crops), flags
    held = cache.get(sample_ids)
    missing = [i for i, sid in enumerate(sample_ids) if sid not in held]
    if missing:
        crops, flags = compute([tensors[i] for i in missing])
        if valid is None and not isinstance(crops, torch.Tensor):  # the cache keeps tensors
            return (crops, flags) if len(missing) == len(tensors) else compute(tensors)
        new = {
            sample_ids[i]: (crops[j], True if flags is None else flags[j])
            for j, i in enumerate(missing)
        }
        cache.put(new)
        held.update(new)
    outs = [held[sid][0].cpu() for sid in sample_ids]  # the cache gives CPU tensors
    found = None if flag is None else [held[sid][1] for sid in sample_ids]
    if valid is not None:
        return packed(outs), found
    if any(o.shape != outs[0].shape for o in outs):
        # padded to an earlier batch, and which slots are faces is not known (no `valid`):
        # run the prefix on this batch
        return compute(tensors)
    return torch.stack(outs), found


def load_model(
    name: str, *, trust_code: bool = False, overrides: Mapping[str, Any] | None = None
) -> GraphModel:
    """`tysirai.load`, and the folder of `tysirai export` too (its `file://` address)."""
    from tysirai.api import load
    from tysirai.hosts.names import parse_ref
    from tysirai.models.export import MANIFEST, load_export

    ref = parse_ref(name)
    if ref.path is None or not (folder := Path(ref.path).expanduser() / MANIFEST).is_file():
        return load(name, trust_code=trust_code, overrides=overrides)
    if overrides:
        raise ValueError("an exported file has no overrides; export the changed model")
    return load_export(folder.parent, trust_code=trust_code)


@dataclass(frozen=True)
class PrefixGraph:
    """What runs before every model: a graph file of the catalog, or a published model."""

    document: dict[str, Any]
    model: GraphModel
    sha256: str
    """In the identity of a run: of the document, and of the weights of a published model."""


def load_prefix(spec: Prefix, path: Path | None, trust_code: bool = False) -> PrefixGraph:
    """The prefix `spec`, with `path` the file of its graph if it has one."""
    if spec.model is not None:
        model = load_model(spec.model, trust_code=trust_code)
        document = json.loads(model.document.to_json())
        return PrefixGraph(document, model, canonical_hash(model_identity(model)))
    if path is None or not path.is_file():
        raise EvaluationError(f"the prefix graph {path} is missing")
    document = json.loads(path.read_text(encoding="utf-8"))
    risky = [] if trust_code else untrusted_types(load_document(document))
    if risky:  # the catalog is published content: the same rule as a published model
        raise UntrustedCodeError(
            f"the prefix graph {path.name} names code that building it would run: "
            f"{risky}. Review the protocol, then evaluate with trust_code=True"
        )
    return PrefixGraph(document, GraphModel(document), canonical_hash(document))


def prefix_cache(
    before: PrefixGraph, spec: Prefix, media: str, srcs: Sequence[SplitSource], device: str
) -> PrefixCache:
    """The cache of the outputs of a prefix on the field `media` of a dataset."""
    reads: dict[str, Any] = {
        "output": spec.output,
        "found": spec.found,
        "media": media,
        **({"valid": spec.valid} if spec.valid else {}),
    }
    if chain := closure([media], srcs[0].fields):  # a field made by functions
        reads["made"] = {name: each.content() for name, each in chain.items()}
    card = srcs[0].card
    data: dict[str, Any] = {"card": canonical_hash(card.model_dump(mode="json"))}
    keys = {src.copy.variant for src in srcs}
    if card.files is not None and card.samples.id == "{path}" and len(keys) == 1:
        # the list of the card fixes the content of every path, so every split shares one cache
        (key,) = keys
        other = card.alternatives.get(key)
        data |= {"variant": key, "list": other.files.sha256 if other and other.files else None}
    else:
        data |= {
            "variant": [src.copy.variant for src in srcs],  # chosen per split
            "files": [[rel, sha] for src in srcs for rel, sha in src.files.items()],
        }
    types = {name: b.node_type.name for name, b in before.model.graph.nodes.items()}
    bytes_of = {k: v for k, v in model_identity(before.model).items() if k != "graph"}
    weights = bytes_of["weights"] if len(bytes_of) == 1 else canonical_hash(bytes_of)
    return PrefixCache(prefix_key(before.document, types, reads, data, device, weights=weights))


PROGRESS_SECONDS = 60.0  # at most one progress line a minute per test set (#460)


class Progress:
    """Progress lines of one test set: at the first batch, then at most every
    `PROGRESS_SECONDS`, and at the end. `saved` counts the records already in the part file."""

    def __init__(self, name: str, total: int, done: int, say: Callable[[str], None]) -> None:
        self.name, self.total, self.start_done, self.saved = name, total, done, done
        self.say = say
        self.started = self.last = time.perf_counter()
        self.shown = False

    def update(self, done: int, *, final: bool = False) -> None:
        self.saved = done
        now = time.perf_counter()
        if self.shown and not final and now - self.last < PROGRESS_SECONDS:
            return
        self.shown, self.last = True, now
        made, elapsed = done - self.start_done, now - self.started
        line = f"{self.name}: {done} of {self.total} samples"
        if made > 0 and elapsed > 0:
            rate = made / elapsed
            left = (self.total - done) / rate
            line += f", {rate:.2f}/s" + ("" if final else f", about {_duration(left)} left")
        self.say(line)


def _duration(seconds: float) -> str:
    """`1 h 05 min`, `12 min` or `40 s`."""
    s = int(seconds)
    if s >= 3600:
        return f"{s // 3600} h {s % 3600 // 60:02d} min"
    return f"{s // 60} min" if s >= 60 else f"{s} s"
