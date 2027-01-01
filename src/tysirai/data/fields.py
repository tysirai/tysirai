"""Fields that a graph or a published model makes from another field of a dataset.

The `protocols.yaml` beside a card of the format 3 names them (`fields`), for example `face`: the
aligned face of `image`. `prepare` makes a field for every sample of the dataset and keeps it in
the cache folder, one shard per batch, so it can be stopped and started again. The evaluation
reads and fills the same cache (`tysirai.eval.prefix_cache`), and `load_dataset` reads it.

Built on: the prefix of a protocol (`tysirai.eval.evaluator`), datasets, Pillow, filelock.
"""

from __future__ import annotations

import io
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import torch
from filelock import FileLock

from tysirai.catalog.derived import Derived
from tysirai.catalog.protocols import imported, is_file_name, own_protocol, read_protocols
from tysirai.catalog.scanner import Registry
from tysirai.catalog.tiers import Found, find_card
from tysirai.data.broken import Place
from tysirai.data.loaders import (
    DataNotFoundError,
    SplitSource,
    read_column,
    read_split,
    resolve_split,
)
from tysirai.data.photos import beside
from tysirai.devices import as_device, default_device
from tysirai.eval.evaluator import (
    PrefixGraph,
    _Progress,
    _read_rows,
    _to_tensor,
    full_image,
    load_prefix,
    prefix_cache,
    run_prefix,
)
from tysirai.eval.prefix_cache import PrefixCache
from tysirai.eval.protocol import MadeField, read_fields, split_fields

__all__ = ["attach", "known_fields", "made_fields", "prepare"]

READ = 64
"""Samples read from the cache at once."""


def known_fields(found: Found) -> tuple[dict[str, MadeField], dict[str, Derived]]:
    """The fields of a dataset that a model or a graph makes from another one, and those that
    `tysirai.catalog.derived` makes, by name."""
    models: dict[str, MadeField] = {}
    derived: dict[str, Derived] = {}
    for each in (found, *imported(found.card)):
        one, other = read_fields(each, read_protocols(each)[1])
        models, derived = one | models, other | derived
    return models, derived


def made_fields(found: Found) -> dict[str, MadeField]:
    """The fields of a dataset that a model or a graph makes from another one, by name."""
    return known_fields(found)[0]


def _load(field: MadeField) -> tuple[PrefixGraph, str]:
    before = load_prefix(field.prefix, field.path)
    (input_name,) = before.model.document.inputs
    return before, input_name


def prepare(
    name: str,
    field: str,
    *,
    device: str | None = None,
    batch_size: int = 64,
    registry: Registry | None = None,
    catalogs: list[Path] | None = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Make the field `field` for every sample of the dataset `name` and keep it in the cache
    folder. Samples that are there are not made again. `name` can be the YAML file of a protocol,
    whose own fields are then known too."""
    if is_file_name(name):
        own = own_protocol(name, catalogs)
        found = own.found
        known, derived = split_fields(own)
    else:
        found = find_card(name, catalogs)
        known, derived = known_fields(found)
    card, catalogs = found.card, [found.catalog]
    ref = f"{card.name}@{card.version}"
    if field not in known:
        raise DataNotFoundError(
            f"{ref} has no field {field!r} made from another; it has {[*known]}"
        )
    made = known[field]
    registry = registry if registry is not None else Registry()
    device = device or default_device()
    torch_device = as_device(device)
    # an alternative does not have every sample; the others are counted in `left_out`
    here = [s for s in card.splits if card.files or registry.find(card.name, card.version, s)]
    sources = [
        resolve_split(
            ref,
            split,
            registry=registry,
            catalogs=catalogs,
            needs=[made.source],
            missing="drop",
            fields=derived,
        )
        for split in here or card.splits
    ]
    before, input_name = _load(made)
    model = before.model.to(torch_device).eval()
    result: dict[str, Any] = {
        "dataset": ref, "field": field, "from": made.source,
        "by": made.prefix.model or made.prefix.graph,
        "samples": 0, "made": 0, "not_found": 0, "left_out": 0, "folders": [],
    }  # fmt: skip
    for source in sources:
        data = read_split(source, registry)
        ids = [str(i) for i in read_column(data, "sample_id")]
        cache = prefix_cache(before, made.prefix, made.source, [source], torch_device.type)
        cache.folder.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(f"{cache.folder}.lock"):  # a second process waits, then finds them made
            cache = PrefixCache(cache.key)
            todo = [i for i, sid in enumerate(ids) if sid not in cache]
            _make(model, made, input_name, data.select(todo), torch_device, batch_size, cache,
                  _Progress(f"{ref} {field}", len(ids), len(ids) - len(todo),
                            progress or (lambda line: None)),
                  Place.of(source.card, source.split))  # fmt: skip
        result["samples"] += len(ids)
        result["made"] += len(todo)
        result["not_found"] += cache.found(ids).count(False)
        result["left_out"] += source.left_out
        if str(cache.folder) not in result["folders"]:
            result["folders"].append(str(cache.folder))
    return result


def _make(
    model: Any, made: MadeField, input_name: str, data: Any, device: torch.device,
    batch_size: int, cache: PrefixCache, progress: _Progress, place: Place,
) -> None:  # fmt: skip
    n, start_done = len(data), progress.start_done
    # the next batch is read and decoded in a thread while the model runs on this one
    with ThreadPoolExecutor(max_workers=1) as reader:

        def read(start: int) -> Any:
            return reader.submit(_read_rows, data, start, n, batch_size, made.source, None, place)

        ahead = read(0) if n else None
        for start in range(0, n, batch_size):
            assert ahead is not None
            rows, media = ahead.result()
            ahead = read(start + batch_size) if start + batch_size < n else None
            tensors = [_to_tensor(value).to(device) for value in media]
            ids = [str(i) for i in rows["sample_id"]]
            with torch.inference_mode():
                run_prefix(model, made.prefix, input_name, tensors, ids, cache)
            if ids[0] not in cache:  # a list of outputs of several shapes
                raise DataNotFoundError(f"{made.name}: its outputs have no common shape")
            progress.update(start_done + min(start + batch_size, n))


def _png(image: torch.Tensor) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(image.permute(1, 2, 0).numpy()).save(buffer, "PNG")
    return buffer.getvalue()


def _images(
    folder: Path, name: str, ids: Sequence[str], full: dict[str, bytes]
) -> Iterator[dict[str, Any]]:
    cache = PrefixCache(folder.name, folder.parent)
    with ThreadPoolExecutor() as pool:
        for start in range(0, len(ids), READ):
            some = list(ids[start : start + READ])
            held = cache.get(some)
            pngs = pool.map(lambda sid, held=held: full.get(sid) or _png(held[sid][0]), some)
            for png in pngs:
                yield {name: {"bytes": png, "path": None}}


def attach(
    data: Any, made: MadeField, source: SplitSource, missing: str, keep_source: bool, name: str
) -> Any:
    """`data` with the prepared field in place of the one it is made from (beside it when
    `keep_source`). A sample where the model found nothing has its full image, in the size of the
    others, or is left out when `missing` is `drop`. `name` is what the user asked for."""
    import datasets

    ids = [str(i) for i in read_column(data, "sample_id")]
    ref = f"{source.card.name}@{source.card.version}"
    before, _ = _load(made)
    # the outputs of a GPU and of the CPU can differ, so each device type has its own cache
    caches = [
        prefix_cache(before, made.prefix, made.source, [source], kind)
        for kind in dict.fromkeys((torch.device(default_device()).type, "cpu"))
    ]
    cache = max(caches, key=lambda c: sum(sid in c for sid in ids))
    if absent := sum(sid not in cache for sid in ids):
        raise DataNotFoundError(
            f"{absent} of the {len(ids)} samples of {ref} {source.split!r} have no prepared "
            f"{made.name!r}. Run: tysirai data prepare {name} --field {made.name}"
        )
    if ids:
        first = cache.get(ids[:1])[ids[0]][0]
        if first.dtype != torch.uint8 or first.ndim != 3 or first.shape[0] != 3:
            # shortcut: only RGB images are read here, until a dataset has another made field
            raise DataNotFoundError(f"{made.name!r} is not an RGB image: use it in a protocol")
    flags = cache.found(ids) if made.prefix.found is not None else [True] * len(ids)
    full: dict[str, bytes] = {}
    if missing == "drop":
        data = data.select([i for i, ok in enumerate(flags) if ok])
        ids = [sid for sid, ok in zip(ids, flags, strict=True) if ok]
    else:
        for i in (i for i, ok in enumerate(flags) if not ok):
            full[ids[i]] = _png(full_image(_to_tensor(data[i][made.source]), first))
    # shortcut: a second copy as PNG on the disk, until a dataset can read the cache itself
    column = datasets.Dataset.from_generator(
        _images,
        features=datasets.Features({made.name: datasets.Image()}),
        cache_dir=str(cache.folder / "arrow"),
        # a tuple: `datasets` splits a list over calls of the generator, one for each id
        gen_kwargs={"folder": cache.folder, "name": made.name, "ids": tuple(ids), "full": full},
    )
    names = [n for n in data.column_names if n != "sample_id" and (keep_source or n != made.source)]
    data = data.select_columns(["sample_id", *names])
    data = beside(data.flatten_indices(), column)
    return data.select_columns(["sample_id", made.name, *names])
