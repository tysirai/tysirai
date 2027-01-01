"""Compare the images of two splits by content: is a test image also a training image, under
another name (#819).

    report = compare_splits("tysirai/A@v1", "test", "tysirai/B@v1", "train")
    report["pairs"]  # [{"left": "test/3", "right": "train/8", "level": 2, "distance": 1}]

1. Level 1, certain: the same SHA-256 of the decoded RGB pixels and their size, so the same image
   in another file or lossless format.
2. Level 2, a candidate: a perceptual hash (pHash, 64 bits) within `max_distance` bits, the best
   over the 8 flips and rotations by 90 degrees of the left image. It finds copies that are
   resized, compressed, mirrored or turned, not crops. A pair of level 1 is not repeated.

Images of one kind (X-rays, brain slices) can be close without being copies. `control` names a
split known to hold no copy; the report counts the samples of both by their distance to the
closest right image (`nearest`), and `max_distance` is chosen below what the control reaches. A
search that finds nothing is not a proof that there is no copy.

The report (`overlap/1`) holds ids and distances, no pixels, and the SHA-256 of both cards. One
image is decoded at a time; a split of 100,000 images keeps about 60 MB of hashes, and the search
holds one block of `BLOCK` x N distances.

Built on: ImageHash (pHash), numpy, Pillow, the dataset loader.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any

import numpy as np

from tysirai.data.images import rgb
from tysirai.runs.store import canonical_hash

__all__ = ["Hashes", "compare", "compare_splits", "hash_images"]

BITS = 64
TURNS = 8
BLOCK = 256


@dataclass(frozen=True)
class Hashes:
    """The hashes of the images of a split."""

    ids: list[str]
    pixels: list[str]
    """SHA-256 of the size and the RGB pixels."""
    turns: np.ndarray
    """`(N, 8, 64)` int8, the bits as -1 and 1, one hash per flip and rotation; the first is the
    image as it is."""


def hash_images(samples: Iterable[tuple[str, Any]]) -> Hashes:
    """The hashes of `(id, PIL image)` pairs, read one at a time."""
    try:
        import imagehash
        from PIL import Image
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("comparing images needs ImageHash: pip install 'tysirai[data]'") from exc
    flips = [None, *Image.Transpose]  # the image, and its 7 other flips and rotations
    ids, pixels, turns = [], [], []
    for sample_id, image in samples:
        image = rgb(image, sample_id)
        ids.append(sample_id)
        digest = hashlib.sha256(f"{image.width}x{image.height}:".encode())
        digest.update(image.tobytes())
        pixels.append(digest.hexdigest())
        small = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)  # the size of pHash
        bits = [imagehash.phash(small if f is None else small.transpose(f)).hash for f in flips]
        turns.append(np.stack(bits).reshape(TURNS, BITS).astype(np.int8) * 2 - 1)
    stacked = np.stack(turns) if turns else np.zeros((0, TURNS, BITS), dtype=np.int8)
    return Hashes(ids, pixels, stacked)


def _distances(left: Hashes, right: Hashes) -> Iterable[tuple[int, np.ndarray]]:
    """Blocks of rows of the `(left, right)` table of distances, the best over the turns."""
    plain = right.turns[:, 0].astype(np.float32).T
    for start in range(0, len(left.ids), BLOCK):
        part = left.turns[start : start + BLOCK].astype(np.float32)
        # two rows of -1 and 1 that differ in d bits have the product 64 - 2 d
        best = part[:, 0] @ plain
        for t in range(1, TURNS):  # one table at a time: a table is BLOCK x N
            np.maximum(best, part[:, t] @ plain, out=best)
        yield start, ((BITS - best) / 2).astype(np.int16)


def compare(
    left: Hashes, right: Hashes, max_distance: int = 4
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """The pairs of level 1 and those of level 2 with at most `max_distance` different bits, and
    how many left images have their closest right image at each distance."""
    if not 0 <= max_distance <= BITS:
        raise ValueError(f"max_distance is a number of bits, 0 to {BITS}")
    if not right.ids:
        return [], {}
    same: dict[str, list[int]] = defaultdict(list)
    for j, digest in enumerate(right.pixels):
        same[digest].append(j)
    pairs, nearest = [], np.zeros(BITS + 1, dtype=int)
    for start, table in _distances(left, right):
        nearest += np.bincount(table.min(axis=1), minlength=BITS + 1)
        for i, distances in enumerate(table, start):
            exact = set(same.get(left.pixels[i], []))
            for j in sorted({*exact, *np.flatnonzero(distances <= max_distance).tolist()}):
                level = 1 if j in exact else 2
                pair = {"left": left.ids[i], "right": right.ids[j], "level": level}
                pairs.append(pair | {"distance": int(distances[j])})
    return pairs, _counts(nearest)


def _counts(nearest: np.ndarray) -> dict[str, int]:
    return {str(d): int(n) for d, n in enumerate(nearest) if n}


def _nearest(left: Hashes, right: Hashes) -> dict[str, int]:
    """How many left images have their closest right image at each distance."""
    nearest = np.zeros(BITS + 1, dtype=int)
    if right.ids:
        for _, table in _distances(left, right):
            nearest += np.bincount(table.min(axis=1), minlength=BITS + 1)
    return _counts(nearest)


def compare_splits(
    left: str,
    left_split: str,
    right: str,
    right_split: str,
    *,
    control: tuple[str, str] | None = None,
    max_distance: int = 4,
) -> dict[str, Any]:
    """The `overlap/1` report of two splits that are on this machine; `control` is the dataset
    and the split of images known not to be in `right`."""
    first, second = _read(left, left_split), _read(right, right_split)
    pairs, nearest = compare(first[1], second[1], max_distance)
    method = {"name": "phash", "bits": BITS, "turns": TURNS, "max_distance": max_distance}
    report: dict[str, Any] = {
        "overlap": "overlap/1",
        "left": first[0],
        "right": second[0],
        "method": method | {"package": f"ImageHash {version('ImageHash')}"},
        "nearest": {"left": nearest},
        "pairs": pairs,
        "reviewed": False,
    }
    if control is not None:
        third = _read(*control)
        report["control"] = third[0]
        report["nearest"]["control"] = _nearest(third[1], second[1])
    return report


def _read(name: str, split: str) -> tuple[dict[str, Any], Hashes]:
    import datasets

    from tysirai.catalog.scanner import Registry
    from tysirai.catalog.tiers import find_card
    from tysirai.data.broken import Place, each_row
    from tysirai.data.loaders import read_split, resolve_split

    registry = Registry()
    card = find_card(name).card
    seconds = {e.field for e in card.listed.tree if e.read} if card.listed else set()
    fields = [f for f, kind in card.samples.media.items() if kind == "image" and f not in seconds]
    if len(fields) != 1:
        raise ValueError(f"{name}: comparing needs one image per sample, the card has {fields}")
    source = resolve_split(name, split, registry=registry, needs=fields)
    data = read_split(source, registry).select_columns(["sample_id", fields[0]])
    if not isinstance(data.features[fields[0]], datasets.Image):
        data = data.cast_column(fields[0], datasets.Image())  # a parquet copy can hold plain bytes
    rows = each_row(data, Place.of(card, split))
    hashes = hash_images((row["sample_id"], row[fields[0]]) for row in rows)
    head = {"dataset": f"{card.name}@{card.version}", "split": split, "n": len(hashes.ids)}
    return head | {"card_sha256": canonical_hash(card.model_dump(mode="json"))}, hashes
