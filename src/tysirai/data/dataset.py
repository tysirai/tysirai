"""One dataset and its samples.

    d = tysirai.open_dataset("org/name@v1")        # what the card says; reads no sample
    train = d.split("train", fields=["image", "age"])
    train[0]                                       # {"sample_id": ..., "image": ..., "age": 34}

`Dataset` knows the card, the splits, the protocols and the files. `Split` gives the samples: a row
is a dict with `sample_id` and the fields that were asked for, and no other. It holds a
`datasets.Dataset` and does not inherit from it: that class gives a plain `Dataset` back from most
of its functions, without the card. No function changes a split, each gives a new one, and one with
other samples or labels than the card says is `changed`.

Built on: datasets (Hugging Face), torchvision (its transforms v2), numpy.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import random
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from tysirai.catalog.benchmarks import benchmarks_on
from tysirai.catalog.cards import CARD_FILE, CardError, DatasetCard
from tysirai.catalog.folds import FoldRule, divide, one_group, write_benchmark
from tysirai.catalog.names import load_names
from tysirai.catalog.protocols import (
    ProtocolFileError,
    ProtocolSource,
    benchmarks_of,
    dataset_entries,
    file_or_row_codes,
    fold_parts,
    joined_entry,
    kept_codes,
    label_sources,
    parts_of,
    test_sets,
)
from tysirai.catalog.scanner import Registry
from tysirai.catalog.source import core_root
from tysirai.catalog.tiers import CatalogError, Found, catalog_dirs, find_card, own_root
from tysirai.data.broken import Place, raise_named
from tysirai.data.loaders import (
    DataNotFoundError,
    _group,
    _load_one,
    contents,
    iter_rows,
    load_set,
    read_column,
)
from tysirai.hosts.names import COMMIT, LATEST, parse_ref
from tysirai.hosts.resolver import open_hosts, served

if TYPE_CHECKING:
    from tysirai.eval.protocol import Protocol

__all__ = ["Dataset", "DatasetProtocol", "Fold", "Split", "open_dataset"]

ID = "sample_id"
Format = Literal["torch", "numpy"]
Row = dict[str, Any]
_IN_PLACE = (
    "landmark", "point", "pose", "polygon", "mask", "boxes3d", "depth.", "flow.", "seg.", "head_",
)  # fmt: skip
"""In the type of a layer: a place in the image, or an angle, that an augmentation would have to
move."""


class _Labels(dict[str, Any]):
    """A row for `filter` and `map`, without its images."""

    media: tuple[str, ...] = ()

    def __missing__(self, key: str) -> Any:
        if key in self.media:
            raise KeyError(f"{key!r} is not opened by filter and map; use with_transform for it")
        raise KeyError(f"{key!r}; the fields are {[*self]}")


@dataclass(frozen=True)
class _Step:
    """A function on each sample when it is read; with a seed, an augmentation."""

    function: Callable[..., Any]
    seed: int | None = None


class Split:
    """The samples of a split, a fold, or a set of a protocol."""

    def __init__(
        self,
        data: Any,
        card: DatasetCard,
        name: str,
        *,
        test: bool = False,
        changed: bool = False,
        steps: tuple[_Step, ...] = (),
        form: Format | None = None,
        epoch: int = 0,
        home: Path | None = None,
        short: str | None = None,
    ) -> None:
        self._data, self._card, self.name = data, card, name
        self._home, self._short = home, short
        """The folder of the card, and the SHA-256 of the whole card when `_card` is without its
        lists (in a worker)."""
        self.changed = changed
        """Whether samples were chosen or labels changed: the scores of a protocol are never of
        such a split."""
        self._test, self._steps, self._form, self._epoch = test, steps, form, epoch

    def _with(self, data: Any = None, **change: Any) -> Split:
        about: dict[str, Any] = {
            "test": self._test, "changed": self.changed, "steps": self._steps,
            "form": self._form, "epoch": self._epoch, "home": self._home, "short": self._short,
        }  # fmt: skip
        return Split(self._data if data is None else data, self._card, self.name, **about | change)

    def __getstate__(self) -> dict[str, Any]:
        """For a worker process: a card can list 500,000 files, and reading a sample needs none."""
        if self._short or self._home is None or not (self._home / CARD_FILE).is_file():
            return self.__dict__
        return self.__dict__ | {"_card": self._card.without_lists(), "_short": _sha(self._card)}

    @property
    def card(self) -> DatasetCard:
        """The card of the dataset."""
        if self._short and self._home is not None:
            card = DatasetCard.load(self._home)
            if _sha(card) != self._short:
                raise CardError(["the card changed after the split was opened"], str(self._home))
            self._card, self._short = card, None
        return self._card

    # what it is

    def __len__(self) -> int:
        return len(self._data)

    def __repr__(self) -> str:
        more = ", changed" if self.changed else ""
        ref = f"{self._card.name}@{self._card.version}"
        return f"Split({ref} {self.name}, {len(self):,} samples, {self.fields}{more})"

    @property
    def fields(self) -> list[str]:
        return [name for name in self._data.column_names if name != ID]

    @property
    def ids(self) -> list[str]:
        """The sample ids, without opening an image."""
        return [str(i) for i in read_column(self._data, ID)]

    @property
    def _media(self) -> list[str]:
        """The fields that are opened when they are read."""
        plain = {"Value", "List", "LargeList", "ClassLabel", "Sequence", "dict", "list"}
        return [n for n, kind in self._data.features.items() if type(kind).__name__ not in plain]

    def count_missing(self) -> dict[str, int]:
        """How many samples have no value, by field."""
        return {name: int(self._table(name).null_count) for name in self.fields}

    def _table(self, name: str) -> Any:
        """A column as it is stored, in the order of the split; opens no file."""
        return self._data.select_columns([name]).with_format("arrow")[:][name]

    # read

    def __getitem__(self, key: Any) -> Any:
        """`s[0]` is a sample, `s[0:4]` a dict of lists, `s["age"]` a column as it is stored."""
        if isinstance(key, str):
            return self._data[key]
        if isinstance(key, slice):
            rows = self.__getitems__(range(*key.indices(len(self))))
            return {name: [row[name] for row in rows] for name in (rows[0] if rows else ())}
        i, n = int(key), len(self)
        if not -n <= i < n:
            raise IndexError(f"row {i} of {n} samples")
        return self._read(self._open(i % n))

    def __getitems__(self, rows: Iterable[int]) -> list[Row]:
        """The samples of a batch, as a `DataLoader` of PyTorch asks for them."""
        return [self._read(self._open(int(i))) for i in rows]

    def __iter__(self) -> Iterator[Row]:
        return (self._read(self._open(i)) for i in range(len(self)))

    def _open(self, i: int) -> Row:
        try:
            row: Row = self._data[i]
        except Exception as exc:
            raise_named(exc, self._data, [i], Place.of(self._card, self.name))
        return row

    def _read(self, row: Row) -> Row:
        for i, step in enumerate(self._steps, 1):
            if step.seed is None:
                row = step.function(row)
            else:
                tensors = self._form == "torch" and i == len(self._steps)
                row = _augmented(step, row, self._card, self._epoch, tensors)
        return row if self._form is None else {k: _as(v, self._form) for k, v in row.items()}

    def batches(self, size: int) -> Iterator[dict[str, Any]]:
        """Dicts of `size` samples, the last one can be smaller. With a format, values of one
        shape are one array; others stay a list."""
        if size < 1:
            raise ValueError(f"size is at least 1, got {size}")
        for start in range(0, len(self), size):
            batch = self[start : start + size]
            yield batch if self._form is None else {k: _stacked(v) for k, v in batch.items()}

    # choose

    def select(self, rows: Iterable[int]) -> Split:
        return self._with(self._data.select([int(i) for i in rows]), changed=True)

    def select_fields(self, names: Iterable[str]) -> Split:
        """The same samples with only these fields."""
        names = [*names]
        if lost := [n for n in names if n not in self.fields]:
            raise ValueError(f"{self.name} has no {lost}; it has {self.fields}")
        return self._with(self._data.select_columns([ID, *names]))

    def filter(self, keep: Callable[[Row], Any]) -> Split:
        """The samples for which `keep` is true. It gets the id and the labels, not the images."""
        return self.select([i for i, row in enumerate(self._labels()) if keep(row)])

    def shuffle(self, seed: int = 0) -> Split:
        return self._with(
            self._data.select(np.random.default_rng(seed).permutation(len(self))), changed=True
        )

    def groups(self, name: str = "cluster") -> dict[Any, Split]:
        """The samples of each value of a label, or of each `cluster` of the card, such as a
        patient. A sample without the label is in the group None."""
        rows: dict[Any, list[int]] = {}
        for i, value in enumerate(self._group_of(name)):
            rows.setdefault(value, []).append(i)
        return {value: self.select(chosen) for value, chosen in rows.items()}

    def _group_of(self, name: str) -> list[Any]:
        if name == "cluster":
            if self.card.cluster is None:
                raise ValueError(f"{self.card.name}: the card names no cluster; name a label")
            return [_group(self.card, i.partition("#")[0]) for i in self.ids]
        if name not in self.fields or name in self._media:
            raise ValueError(f"{name!r} is not a label of this split; it has {self.fields}")
        values = read_column(self._data, name)
        if any(isinstance(v, list) for v in values):
            raise ValueError(f"{name!r} has a list per sample, so it makes no groups")
        return values

    def shard(
        self,
        index: int | None = None,
        of: int | None = None,
        *,
        even: Literal["drop"] | None = None,
    ) -> Split:
        """The part of one of several processes; without numbers, of this process, as `torchrun`
        and `accelerate` start it (`RANK`, `WORLD_SIZE`). Each sample is in exactly one part, so
        predictions can be joined by their id. `even="drop"` leaves out the last samples that would
        give some processes one more: a training needs the same number of steps in each."""
        if (index is None) != (of is None):
            raise ValueError("give both numbers, shard(2, of=8), or none")
        rank = int(os.environ.get("RANK", 0)) if index is None else index
        world = int(os.environ.get("WORLD_SIZE", 1)) if of is None else of
        if not 0 <= rank < world:
            raise ValueError(f"shard {rank} of {world}: the first is 0, the last {world - 1}")
        end = len(self) - len(self) % world if even == "drop" else len(self)
        if world == 1:
            return self
        return self._with(self._data.select(range(rank, end, world)), changed=True)

    # change

    def _labels(self) -> Iterator[_Labels]:
        media = tuple(self._media)
        plain = self._data.select_columns([n for n in self._data.column_names if n not in media])
        for row in iter_rows(plain):
            labels = _Labels(row)
            labels.media = media
            yield labels

    def map(self, change: Callable[[Row], Mapping[str, Any]]) -> Split:
        """Add or change labels: `change` gets the id and the labels of a sample and gives the
        new ones, `{"adult": row["age"] >= 18}`."""
        import datasets

        from tysirai.data.photos import beside

        new = [dict(change(row)) for row in self._labels()]
        names = [*dict.fromkeys(name for row in new for name in row)]
        if wrong := {ID, *self._media} & {*names}:
            raise ValueError(f"map: {sorted(wrong)} cannot be changed, only labels")
        if not names:
            return self
        column = datasets.Dataset.from_dict({n: [row.get(n) for row in new] for n in names})
        kept = [n for n in self._data.column_names if n not in names]
        data = beside(self._data.select_columns(kept).flatten_indices(), column)
        order = dict.fromkeys([*self._data.column_names, *names])
        return self._with(data.select_columns([*order]), changed=True)

    def with_transform(self, function: Callable[[Row], Row]) -> Split:
        """Run a function on each sample, with its images, when it is read. In a `DataLoader` with
        workers it is a function of a module, not a lambda."""
        return self._with(steps=(*self._steps, _Step(function)), changed=True)

    def augment(self, transform: Callable[..., Any], seed: int = 0) -> Split:
        """Change training samples at random when they are read. A transform of
        `torchvision.transforms.v2` gets the images and boxes together, so both move the same way;
        any other function gets the sample. The draw depends on the seed, the sample and the epoch
        (`set_epoch`), not on the order or the number of workers. Test samples are refused."""
        if self._test:
            raise ValueError(f"{self.name}: test samples are not augmented")
        if _of_torchvision(transform) and (
            still := [
                n for n in self.fields
                if (layer := self._card.layers.get(n)) is not None
                and (
                    layer.level in ("pixel", "point", "voxel")
                    or any(word in layer.type for word in _IN_PLACE)
                )
            ]
        ):  # fmt: skip
            raise ValueError(
                f"augment: {still} are places in the image that would not move with it: leave "
                "them out (select_fields), or give a function that moves them"
            )
        if (
            _of_torchvision(transform)
            and _removes_boxes(transform)
            and (tied := _of_boxes(self.fields, self._card))
        ):
            raise ValueError(
                f"augment: SanitizeBoundingBoxes removes boxes, but not their part of {tied}: "
                "leave them out (select_fields), or give a function that changes them too"
            )
        return self._with(steps=(*self._steps, _Step(transform, seed)), changed=True)

    def set_epoch(self, epoch: int) -> Split:
        """The same split with the draws of another epoch."""
        return self._with(epoch=epoch)

    def with_format(self, form: Format | None) -> Split:
        """`torch`: images are `uint8` tensors `(C, H, W)`; `numpy`: `(H, W, C)`; numbers follow and
        text stays. Only the container changes: nothing is scaled or resized. None: Python."""
        if form not in (None, "torch", "numpy"):
            raise ValueError(f"with_format: torch, numpy or None, not {form!r}")
        return self._with(form=form)

    def to_hf(self) -> Any:
        """The `datasets.Dataset`, with the functions of this split as its transform."""
        if not self._steps and self._form is None:
            return self._data

        def read(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
            count = len(next(iter(batch.values())))
            rows = [self._read({k: v[i] for k, v in batch.items()}) for i in range(count)]
            return {name: [row[name] for row in rows] for name in rows[0]}

        return self._data.with_transform(read)


def _of_torchvision(transform: Any) -> bool:
    return any(
        c.__module__.startswith("torchvision.transforms.v2") for c in type(transform).__mro__
    )


@contextlib.contextmanager
def _seeded(*key: Any) -> Iterator[None]:
    """The generators of Python, NumPy and PyTorch with a seed of `key`; put back after."""
    import torch

    seed = int.from_bytes(hashlib.sha256(repr(key).encode()).digest()[:4], "big")
    before, arrays = random.getstate(), np.random.get_state()
    with torch.random.fork_rng(devices=[]):
        random.seed(seed)
        np.random.seed(seed)
        torch.default_generator.manual_seed(seed)
        try:
            yield
        finally:
            random.setstate(before)
            np.random.set_state(arrays)


def _sha(card: DatasetCard) -> str:
    """SHA-256 of a card with its lists of files, which its JSON can leave out."""
    lists = [[key, v.files, v.splits] for key, v in card.variants.items()]
    return hashlib.sha256((card.model_dump_json() + json.dumps(lists)).encode()).hexdigest()


def _augmented(step: _Step, row: Row, card: DatasetCard, epoch: int, tensors: bool) -> Row:
    with _seeded(step.seed, row[ID], epoch):
        if not _of_torchvision(step.function):
            return dict(step.function(row))
        return row | _moved(step.function, row, card, tensors)


def _removes_boxes(transform: Any) -> bool:
    from torchvision.transforms.v2 import SanitizeBoundingBoxes

    if isinstance(transform, SanitizeBoundingBoxes):
        return True
    # `Compose` and the others keep their parts in a list, which `modules()` does not see
    return any(_removes_boxes(part) for part in getattr(transform, "transforms", ()))


def _of_boxes(fields: Iterable[str], card: DatasetCard) -> list[str]:
    """The fields with one value per box, beside the boxes: they do not fit when a box goes."""
    layers = {n: card.layers[n] for n in fields if n in card.layers}
    boxes = [n for n, layer in layers.items() if layer.type == "det.boxes"]
    return [
        n for n, layer in layers.items()
        if boxes and n != boxes[0]
        and (layer.level in ("instance", "track") or layer.type.startswith("det."))
    ]  # fmt: skip


def _moved(transform: Callable[..., Any], row: Row, card: DatasetCard, tensors: bool) -> Row:
    """The images and the boxes of a sample after one draw of a transform of torchvision. With
    `tensors`, the images stay `uint8` tensors `(C, H, W)`, the values of `with_format("torch")`."""
    import torch
    from PIL import Image
    from torchvision import tv_tensors
    from torchvision.transforms.v2 import functional as F

    images = {k: v for k, v in row.items() if isinstance(v, Image.Image)}
    if not images:
        raise ValueError(f"augment: the sample has no image, only {[*row]}")
    given: dict[str, Any] = {k: tv_tensors.Image(F.pil_to_tensor(v)) for k, v in images.items()}
    sizes = {v.shape[-2:] for v in given.values()}
    boxes = [
        k for k, v in row.items()
        if v is not None and k in card.layers and card.layers[k].type == "det.boxes"
    ]  # fmt: skip
    if boxes and len(sizes) > 1:
        raise ValueError(f"augment: {boxes} are on one of several images of other sizes")
    for k in boxes:
        many = row[k] if not row[k] or isinstance(row[k][0], list | tuple) else [row[k]]
        given[k] = tv_tensors.BoundingBoxes(
            torch.tensor(many, dtype=torch.float32).reshape(-1, 4),
            format="XYWH", canvas_size=tuple(*sizes),
        )  # fmt: skip
    out = transform(given)
    made: Row = {}
    for k in images:
        if out[k].dtype != torch.uint8:
            raise ValueError("augment: the image is not uint8 any more: scaling is for the model")
        # a copy: a crop is a view, which would keep and send the whole image
        plain = out[k].as_subclass(torch.Tensor)
        made[k] = plain.to("cpu", copy=True) if tensors else F.to_pil_image(out[k])
    for k in boxes:
        single = bool(row[k]) and not isinstance(row[k][0], list | tuple)
        if len(out[k]) != len(given[k]):
            if single:
                raise ValueError(f"augment: {k!r}, the only box of the sample, was removed")
            if tied := _of_boxes(row, card):
                raise ValueError(f"augment: boxes were removed, so {tied} do not fit them")
        found = [[round(x, 3) for x in box] for box in out[k].tolist()]
        made[k] = found[0] if single else found
    return made


def _as(value: Any, form: Format) -> Any:
    """A value in the format: images, numbers, and lists of numbers of one length."""
    if value is None or isinstance(value, str | bytes):
        return value
    if hasattr(value, "convert") and hasattr(value, "size"):  # an image of Pillow
        array = np.array(value)  # a copy: PyTorch wants an array it may write
        array = array[:, :, None] if array.ndim == 2 else array
        array = array.transpose(2, 0, 1) if form == "torch" else array
    else:
        try:
            array = np.asarray(value)
        except ValueError:  # lists of several lengths
            return value
        if array.dtype.kind not in "biuf":
            return value
    if form == "numpy":
        return array if array.ndim else array[()]
    import torch

    return torch.as_tensor(np.ascontiguousarray(array) if array.ndim else array)


def _stacked(values: list[Any]) -> Any:
    first = values[0]
    if any(getattr(v, "shape", None) is None for v in values):
        return values
    if len({(tuple(v.shape), str(v.dtype)) for v in values}) > 1:
        return values
    if isinstance(first, np.ndarray | np.generic):
        return np.stack(values)
    import torch

    return torch.stack(values)


@dataclass(frozen=True)
class Fold:
    """One round of a protocol or a benchmark; a part is read when it is asked for."""

    name: str
    parts: Mapping[str, str]
    _open: Callable[[str], Split]

    def _part(self, name: str) -> Split:
        if name not in self.parts:
            raise DataNotFoundError(f"{self.name} has no {name}; it has {[*self.parts]}")
        return self._open(self.parts[name])

    @property
    def train(self) -> Split:
        return self._part("train")

    @property
    def val(self) -> Split:
        return self._part("val")

    @property
    def test(self) -> Split:
        return self._part("test")


@dataclass(frozen=True)
class DatasetProtocol:
    """A protocol of a dataset: which samples and fields a model gets, and how it is scored."""

    source: ProtocolSource
    dataset: Dataset

    @property
    def name(self) -> str:
        return self.source.name

    @property
    def inputs(self) -> dict[str, str]:
        return dict(self.source.entry.get("inputs") or {})

    @property
    def target(self) -> Any:
        return self.source.entry.get("target")

    @property
    def metrics(self) -> list[str]:
        return list(self.source.entry.get("metrics") or [])

    @property
    def labels(self) -> list[DatasetProtocol]:
        """What an evaluation runs: one protocol per label when `target` has several with their
        metrics (`both-gender@v1` of `both@v1`), or this one."""
        return [DatasetProtocol(one, self.dataset) for one in label_sources(self.source)]

    @property
    def sets(self) -> list[str]:
        """The names for `data`: the parts, or the folds."""
        return list(parts_of(self.source))

    def data(self, name: str | None = None) -> Split:
        """The samples of a set, with only the fields of the protocol; without a name, of its one
        test set. An evaluation reads them with the same code."""
        tests = list(test_sets(self.source))
        if name is None:
            if len(tests) > 1:
                raise ValueError(f"{self.name} has the test sets {tests}: name one, or use folds")
            name = tests[0]
        d = self.dataset
        data = load_set(self.source, name, d.registry)
        return Split(data, d.card, f"{self.name} {name}", test=name in tests, home=d.found.folder)

    @property
    def folds(self) -> list[Fold]:
        """The rounds, each with `train`, `val` and `test` where the protocol has them."""
        sets, tests = parts_of(self.source), list(test_sets(self.source))
        out = []
        for test in tests:
            base = test.removesuffix("-test")
            parts = {n.removeprefix(f"{base}-"): n for n in sets if n.startswith(f"{base}-")}
            if len(tests) == 1 and not parts:  # the parts of one split: train, test
                parts = {n: n for n in sets if n != test}
            out.append(Fold(base, {**parts, "test": test}, self.data))
        return out

    @cached_property
    def protocol(self) -> Protocol:
        """What `tysirai.evaluate` runs. Raises `ProtocolError` with every problem."""
        from tysirai.eval.protocol import protocol_of

        return protocol_of(self.source)

    def check(self) -> list[str]:
        """What stops an evaluation: a wrong field, input or metric, or files that are not
        here."""
        from tysirai.eval.evaluator import EvaluationError, resolve_sources
        from tysirai.eval.protocol import ProtocolError

        if isinstance(self.target, dict):
            return list(dict.fromkeys(p for one in self.labels for p in one.check()))
        catalogs = [self.source.found.catalog]
        try:
            resolve_sources(self.protocol, self.dataset.registry, catalogs)
            return self.protocol.check_datasets(catalogs)
        except ProtocolError as exc:
            return exc.errors
        except (CatalogError, DataNotFoundError, EvaluationError, ProtocolFileError) as exc:
            return [str(exc)]

    def scan(self, folder: str | Path) -> dict[str, Any]:
        """Check only the files that this protocol needs; nothing is recorded. The protocol is
        saved first."""
        from tysirai import service

        return service.data_scan([Path(folder)], protocol=self.name)

    def download(self, to: str | Path | None = None) -> DatasetProtocol:
        """Get the files of the dataset, as `Dataset.download`."""
        self.dataset.download(to)
        return self

    def export(self, out: str | Path) -> Path:
        """Write the protocol as one file for somebody else, without data."""
        from tysirai.eval.exchange import write_export

        write_export(self.name, Path(out), [self.source.found.catalog])
        return Path(out)

    def save(self) -> str:
        """Keep a new protocol, so its name is known everywhere: beside the card of a dataset of
        the user, or in the folder of the user for a dataset of somebody else, whose files never
        change. A saved protocol does not change: another content needs a new version."""
        from tysirai.data.own import save_protocol

        return save_protocol(self.source)


class _CatalogProtocol(DatasetProtocol):
    """A protocol of the folder `protocols/` of a catalog, for one dataset with a card of the
    format 2: `sets` are the splits that it scores, and there is no training set."""

    @property
    def labels(self) -> list[DatasetProtocol]:
        return [self]

    @property
    def sets(self) -> list[str]:
        names, card = load_names(), self.dataset.ref
        of = [e for e in self.protocol.datasets if names.same_card(card, e.dataset)]
        return list(dict.fromkeys(split for e in of for split in e.splits))

    def data(self, name: str | None = None) -> Split:
        sets = self.sets
        if name is None and len(sets) > 1:
            raise ValueError(f"{self.name} has the test sets {sets}: name one")
        name = sets[0] if name is None else name
        if name not in sets:
            raise DataNotFoundError(f"{self.name} has no {name!r}; it has {sets}")
        entry = self.source.entry
        fields = [*entry["inputs"].values(), entry["target"], entry["target_std"]]
        split = self.dataset.split(name, list(dict.fromkeys(f for f in fields if f)))
        return Split(split._data, split.card, f"{self.name} {name}", test=True, home=split._home)

    @property
    def folds(self) -> list[Fold]:
        return [Fold(name, {"test": name}, self.data) for name in self.sets]

    @cached_property
    def protocol(self) -> Protocol:
        from tysirai.eval.protocol import load_protocol

        return load_protocol(self.name, [self.source.found.catalog])

    def scan(self, folder: str | Path) -> dict[str, Any]:
        """Find and check the files of the datasets under a folder, as `Dataset.scan`."""
        return self.dataset.scan(folder)

    def export(self, out: str | Path) -> Path:
        raise ValueError(f"{self.name}: only a protocol of a card of the format 3 is exported")

    def save(self) -> str:
        return self.name  # it is a file of the catalog already


def _catalogs(found: Found) -> list[Path]:
    """The catalogs in the order in which a protocol is searched by its name."""
    return list(dict.fromkeys([found.catalog, *catalog_dirs(core=False), core_root()]))


def _catalog_protocols(found: Found) -> list[str]:
    """The names of the protocols of the catalogs that score a dataset of the format 2."""
    from tysirai.eval.protocol import load_all

    names, ref = load_names(), f"{found.card.name}@{found.card.version}"
    paths = [p for c in _catalogs(found) for p in sorted((c / "protocols").glob("*/*.yaml"))]
    loaded = [protocol for path in paths for protocol in load_all(path)]
    mine = [p.ref for p in loaded if any(names.same_card(ref, e.dataset) for e in p.datasets)]
    return list(dict.fromkeys(mine))


class Dataset:
    """A dataset of a catalog: what it has, before anything is read."""

    def __init__(self, found: Found, registry: Registry | None = None) -> None:
        self.found = found
        self._registry = registry

    @property
    def registry(self) -> Registry:
        """The local copies; looked up each time, since a scan can add one."""
        return self._registry if self._registry is not None else Registry()

    @property
    def card(self) -> DatasetCard:
        return self.found.card

    @property
    def ref(self) -> str:
        return f"{self.card.name}@{self.card.version}"

    def __repr__(self) -> str:
        return f"Dataset({self.ref}, splits {self.splits}, fields {self.fields})"

    @property
    def splits(self) -> dict[str, int]:
        """The samples of each split, without those that the card leaves out (`removed.tsv`)."""
        sizes = {name: split.size for name, split in self.card.splits.items()}
        if self.card.removed is None:
            return sizes
        return {name: len(kept_codes(self.found, name)) for name in sizes}

    @property
    def fields(self) -> list[str]:
        """The media and the labels, then the fields made from others."""
        made = dataset_entries(self.found)[1] if self.card.files is not None else {}
        images = [a.field for a in self.card.alternatives.values() if a.field]
        return [*dict.fromkeys([*self.card.samples.media, *self.card.layers, *images, *made])]

    @property
    def protocols(self) -> list[str]:
        """The names for `protocol`: of the `protocols.yaml` beside the card, or for a card of the
        format 2 those of the folder `protocols/` of the catalogs, such as `cls/cifar-10@v1`."""
        if self.card.files is None:
            return _catalog_protocols(self.found)
        return list(dataset_entries(self.found)[0])

    @property
    def benchmarks(self) -> dict[str, int]:
        """The ways to divide the samples that are known here, and their number of folds."""
        if self.card.files is None:
            return {
                name: len(b.folds)
                for name, b in benchmarks_on(self.ref, _catalogs(self.found)).items()
            }
        return {name: len(spec.folds) for name, (spec, _) in benchmarks_of(self.found).items()}

    def scan(self, folder: str | Path, *, full: bool = False) -> dict[str, Any]:
        """Find and check the files of the datasets under a folder, and remember them. `full` also
        hashes files that did not change since the last scan."""
        from tysirai import service

        return service.data_scan([Path(folder)], verify=full)

    def split(
        self,
        name: str,
        fields: Sequence[str] | None = None,
        *,
        fold: int | None = None,
        part: str = "test",
        missing: Literal["error", "drop"] = "error",
    ) -> Split:
        """The samples of a split, or of a part of a fold: `split("age/name-5fold@v1", fold=0,
        part="train")`. A sample has only `fields`; without them, all that the card has, for a
        dataset with one medium."""
        media = [*self.card.samples.media]
        if fields is None and len(media) > 1:
            raise ValueError(f"{self.ref} has {media}: name the fields, of {self.fields}")
        if fields is not None and (lost := [f for f in fields if f not in self.fields]):
            raise ValueError(f"{self.ref} has no {lost}; it has {self.fields}")
        # a word of the name too: `test_10`, `object_test`
        test = "test" in re.split(r"[_-]", name.partition("?")[0]) or "part=test" in name
        if fold is not None:
            name, test = f"{name}#{fold}" + ("" if part == "test" else f"-{part}"), part == "test"
        elif "@" in name and "#" in name:
            test = "-" not in name.rpartition("#")[2]
        needs = [*(fields or ())]
        data, _ = _load_one(self.ref, name, needs, missing, self.registry, self._where, False)
        if fields is not None:
            data = data.select_columns([ID, *dict.fromkeys(fields)])
        return Split(data, self.card, name, test=test, home=self.found.folder)

    @property
    def _where(self) -> list[Path]:
        return [self.found.catalog]

    def folds(self, benchmark: str, fields: Sequence[str] | None = None) -> list[Fold]:
        """The rounds of a benchmark, each with its parts; `fields` are those of `split`."""
        out = []
        if self.card.files is None:
            known = benchmarks_on(self.ref, _catalogs(self.found))
            if benchmark not in known:
                raise ValueError(f"{self.ref} has no benchmark {benchmark!r}; it has {[*known]}")
            for i, fold in enumerate(known[benchmark].folds):
                if lists := [n for n, part in fold.parts.items() if part.official is None]:
                    raise ValueError(f"{benchmark}: {lists} are lists of samples, not splits")
                splits = {n: str(part.official) for n, part in fold.parts.items()}
                out.append(Fold(f"fold{i}", splits, partial(self._official, splits, fields)))
            return out
        for i, names in enumerate(fold_parts(self.found, benchmark)):
            parts = {n: f"{benchmark}#{i}" + ("" if n == "test" else f"-{n}") for n in names}
            out.append(Fold(f"fold{i}", parts, partial(self.split, fields=fields)))
        return out

    def _official(self, parts: dict[str, str], fields: Sequence[str] | None, name: str) -> Split:
        """An official split that is a part of a fold: its test part may have any name."""
        split = self.split(name, fields)
        test = split._test or name == parts.get("test")
        return Split(split._data, split.card, name, test=test, home=split._home)

    def make_folds(
        self,
        name: str,
        *,
        kind: Literal["kfold", "holdout", "leave_one_out"] = "kfold",
        folds: int | None = None,
        test: float | None = None,
        repeats: int = 1,
        group: str | None = None,
        stratify: str | None = None,
        val: float | None = None,
        seed: int = 0,
        split: str | None = None,
    ) -> str:
        """Divide a split by a rule and save the folds as the benchmark `name`, for example
        `age/my-5fold@v1`, which a protocol can use. The samples of one value of `group` stay
        together; without it, those of one cluster of the card. Identical files always do."""
        if self.card.files is None:
            raise ValueError(
                f"{self.ref}: new folds need a card of the format 3; it has the benchmarks "
                f"{[*self.benchmarks]}"
            )
        if split is None:
            if len(self.splits) != 1:
                raise ValueError(f"split: name the split to divide, one of {[*self.splits]}")
            (split,) = self.splits
        if split not in self.splits:
            raise ValueError(f"{self.ref} has no split {split!r}; it has {[*self.splits]}")
        if group is None and self.card.cluster is not None:
            group = "cluster"
        rule = FoldRule(
            kind=kind, split=split, folds=5 if kind == "kfold" and folds is None else folds,
            test=test, repeats=repeats, group=group, stratify=stratify, val=val, seed=seed,
        )  # fmt: skip
        labels = [f for f in dict.fromkeys([group, stratify]) if f and f != "cluster"]
        needs = labels or [*self.card.samples.media][:1]
        data, source = _load_one(self.ref, split, needs, "error", self.registry, self._where, False)
        own = Split(data, self.card, split)
        names = None if group is None else own._group_of(group)
        classes = None if stratify is None else own._group_of(stratify)
        together = one_group(contents(source, data), *([] if names is None else [names]))
        rounds = divide(rule, together, names, classes)
        codes = file_or_row_codes(self.found, own.ids, source.known)
        write_benchmark(own_root(self.card.name), name, self.ref, rule, codes, rounds)
        return name

    def protocol(self, name: str) -> DatasetProtocol:
        """A protocol of the dataset, `age@v1`, or `age/agedb@v1` of a card of the format 2."""
        if self.card.files is None:
            from tysirai.eval.protocol import load_protocol

            if name not in (known := self.protocols):
                raise ProtocolFileError(f"{self.ref} has no protocol {name!r}; it has {known}")
            keys = ("inputs", "target", "target_std", "metrics")
            entry = {k: getattr(load_protocol(name, self._where), k) for k in keys}
            return _CatalogProtocol(ProtocolSource(self.found, name, entry, {}), self)
        entries, fields = dataset_entries(self.found)
        short = name.removeprefix(f"{self.card.name}/")
        if short not in entries:
            raise ProtocolFileError(f"{self.ref} has no protocol {short!r}; it has {[*entries]}")
        from tysirai.eval.protocol import find_source

        source = find_source(f"{self.card.name}/{short}", self._where)
        if source is None:  # pragma: no cover - `dataset_entries` found it
            raise ProtocolFileError(f"{self.ref} has no protocol {short!r}")
        return DatasetProtocol(replace(source, fields=fields | source.fields), self)

    def new_protocol(
        self,
        name: str,
        *,
        extends: str | None = None,
        split: str | list[str] | None = None,
        benchmark: str | None = None,
        fold: Literal["each"] | int | None = None,
        where: Mapping[str, Any] | None = None,
        parts: Mapping[str, float] | None = None,
        seed: int | None = None,
        fields: Mapping[str, Any] | None = None,
        **entry: Any,
    ) -> DatasetProtocol:
        """A protocol of the user, `adults@v1`: which samples, `inputs` (model input to field),
        `target`, `prediction`, `metrics` and the other keys of an entry of `protocols.yaml`, which
        a protocol that it `extends` can give. Nothing is written before `save`."""
        fold = "each" if benchmark is not None and fold is None else fold
        chosen = {
            "split": split, "benchmark": benchmark, "fold": fold, "where": where and dict(where),
            "parts": parts and dict(parts), "seed": seed,
        }  # fmt: skip
        data = {k: v for k, v in chosen.items() if v is not None}
        own = {**({"extends": extends} if extends else {}), **({"data": data} if data else {})}
        source = joined_entry(self.found, name, own | entry, dict(fields or {}))
        made = DatasetProtocol(source, self)
        _ = made.sets  # a wrong split, layer or part is known now
        return made

    def download(self, to: str | Path | None = None) -> Dataset:
        """Get the files from the addresses of the card, check them and register the copy."""
        from tysirai.data.share import download

        download(self, None if to is None else Path(to))
        return self

    def publish(
        self,
        name: str | None = None,
        *,
        private: bool = True,
        data: bool = False,
        to: str | Path | None = None,
    ) -> str:
        """Save the card, the protocols and the folds, and with `data=True` the files too, as a
        dataset repository of Hugging Face, or in a folder `to`. See `tysirai.data.share`."""
        from tysirai.data.share import publish

        return publish(self, name, private=private, data=data, to=None if to is None else Path(to))

    @staticmethod
    def from_hf(data: Any, name: str, **about: Any) -> Dataset:
        """A `datasets.Dataset` or `DatasetDict` as a dataset of the user; see `own.from_hf`."""
        from tysirai.data.own import from_hf

        return from_hf(data, name, **about)


def open_dataset(
    name: str, *, download: bool = False, to: str | Path | None = None,
    source: str | Path | None = None,
    inputs: Sequence[str] = (), subset: str | None = None,
    registry: Registry | None = None, catalogs: list[Path] | None = None,
) -> Dataset:  # fmt: skip
    """The dataset `org/name@v1` of the catalogs, or `hf://datasets/user/name` of Hugging Face,
    which gets a draft card fixed to one commit. Nothing is downloaded without `download=True`,
    which gets a card that no catalog has from Hugging Face, and the files, to the folder `to`; a
    dataset of somebody else, `user/name` or `user/name@commit`, gets a draft card too.
    `source` is a folder with published datasets, for example on a shared disk, in place of Hugging
    Face. `inputs` are the columns that a model gets, when a draft card cannot tell, and `subset`
    is one configuration of a dataset that has several: a dataset of its own,
    `user/name--subset`."""
    from tysirai.data.own import from_hub, subset_name

    folder = None if to is None else Path(to)
    if name.startswith("hf://"):
        return from_hub(name, download=download, to=folder, inputs=inputs, subset=subset)
    if subset is not None:
        repo, at, version = name.partition("@")
        part = subset_name(repo, subset) + at + version
    else:
        part = name
    try:
        found = find_card(part, catalogs)
    except CatalogError as exc:
        if not download:
            raise CatalogError(
                f"{exc}; to look for a dataset of that name on Hugging Face: download=True"
            ) from None
        from tysirai.data.share import FolderDatasets, fetch_card

        ref = parse_ref(name)
        commit = ref.version if COMMIT.fullmatch(ref.version or "") else None
        newest = ref.version in (None, LATEST)
        # the address of a configured host is never looked for elsewhere
        newest = newest and ref.kind == "logical"
        if source is None and (commit or newest) and not served(ref.org or "", open_hosts()):
            address = f"hf://datasets/{ref.repo}" + (f"@{commit}" if commit else "")
            made = from_hub(address, download=True, to=folder, inputs=inputs, subset=subset)
            return Dataset(made.found, registry)
        found = fetch_card(part, host=None if source is None else FolderDatasets(source))
    dataset = Dataset(found, registry)
    return dataset.download(to) if download else dataset
