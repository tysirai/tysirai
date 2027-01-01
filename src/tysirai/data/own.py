"""A dataset of the user: from files, or from a `datasets.Dataset`, to a card and its data.

    tysirai data init ./photos --name me/photos          # a folder or file of images, audio, tables
    tysirai.data.own.from_hf(data, name="me/photos")     # what `datasets` can load

The files are read by `datasets` and written as parquet, one or more files per split, to
`<home>/data/<org>/<name>/<version>`; the files of the user stay as they are. The card is a draft in
`<home>/own/<org>/datasets/<name>`: the types of the fields come from the data, and what nobody can
read from it, such as the license, is marked as unknown for the user to fill in.

A dataset of Hugging Face that is in parquet files keeps these files: the card names them at one
commit, so no second copy is made there.

Built on: datasets, pyarrow.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import os
import re
import shutil
import tempfile
from collections.abc import Collection, Iterable, Mapping, Sequence
from glob import escape
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

import yaml

from tysirai.catalog.cards import CARD_FILE, DatasetCard
from tysirai.catalog.listed import TREE_FILE
from tysirai.catalog.protocols import PROTOCOLS_FILE, ProtocolSource, dataset_entries
from tysirai.catalog.scanner import Registry, scan
from tysirai.catalog.tiers import CatalogError, Found, catalog_dirs, own_root
from tysirai.core.schema import load_yaml
from tysirai.hosts.config import home
from tysirai.hosts.integrity import sha256_file
from tysirai.hosts.names import parse_ref

if TYPE_CHECKING:
    from tysirai.data.dataset import Dataset

__all__ = ["from_files", "from_hf", "from_hub", "save_protocol"]

CLASSES = 200
"""Texts with at most this many values, each used twice on average, are classes."""
SHARD = 500 * 10**6
"""The size of a parquet file, about."""
SPLITS = {
    "train": ("train", "training"),
    "validation": ("validation", "valid", "val", "dev"),
    "test": ("test", "testing", "eval", "evaluation"),
}
"""The names of the folders and files that are splits, as `datasets` has them."""
MEDIA = {"Image": "image", "Audio": "audio", "Video": "video"}
ROW_NUMBERS = {"id", "idx", "index", "unnamed: 0", "__index_level_0__"}
"""Columns that count the rows when no value repeats, so they are no label."""
KINDS = {".csv": "csv", ".tsv": "csv", ".json": "json", ".jsonl": "json", ".parquet": "parquet"}
"""The table files, and the reader of `datasets` for each."""
LIST = "manifests/release.tsv.gz"
UNKNOWN = "unknown"


def from_files(
    path: str | Path, name: str, *, version: str = "v1", inputs: Sequence[str] = (),
    task: str = UNKNOWN, to: Path | None = None,
) -> Dataset:  # fmt: skip
    """A dataset from a folder or a file that `datasets` can read: images or audio in a folder per
    class, with or without a `metadata.csv`, and CSV, JSON or parquet files. Folders or files named
    train, test or validation are the splits, unless the `README.md` of the folder names the files
    of its splits."""
    import datasets

    path = Path(path)
    if not path.exists():
        raise ValueError(f"{path} does not exist")
    _free(name, version)
    if path.is_file() and path.suffix.lower() not in KINDS:
        raise ValueError(f"{path.name}: a file is one of {', '.join(KINDS)}; else give a folder")
    home().mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".init-", dir=home(), ignore_cleanup_errors=True) as t:
        try:
            if path.is_file():
                more = {"sep": "\t"} if path.suffix.lower() == ".tsv" else {}
                data = datasets.load_dataset(
                    KINDS[path.suffix.lower()], data_files=str(path), cache_dir=t, **more
                )
            else:
                files = _split_files(path)
                data = datasets.load_dataset(str(path.resolve()), data_files=files, cache_dir=t)
        except (datasets.exceptions.DatasetsError, FileNotFoundError) as exc:
            raise ValueError(f"{path}: datasets cannot read it: {exc}") from exc
        made = from_hf(data, name, version=version, inputs=inputs, task=task, to=to)
        del data  # Windows does not delete an open file
        return made


def _declares_files(path: Path) -> bool:
    """Whether the settings that `datasets` reads in a folder name the files of the splits."""
    from huggingface_hub import metadata_load

    settings: dict[str, Any] = {}
    if (page := path / "README.md").is_file():
        settings |= metadata_load(page) or {}
    if (file := path / ".huggingface.yaml").is_file():  # it goes before the page
        settings |= load_yaml(file.read_text(encoding="utf-8"), file.name, strict=False) or {}
    return any({"data_files", "data_dir"} & {*config} for config in settings.get("configs") or [])


def _split_files(path: Path) -> dict[str, list[str]] | None:
    """The files of each split of a folder; None leaves it to `datasets`. That library also takes a
    class named `crash test` for a split: its images are then in the wrong split or in two, and
    those of other classes in none."""

    if _declares_files(path):
        return None

    def split_of(word: str) -> str | None:
        return next((split for split, names in SPLITS.items() if word.lower() in names), None)

    inside = (p.relative_to(path) for p in sorted(path.rglob("*")) if p.is_dir())
    folders = [p for p in inside if not any(part[0] in "._" for part in p.parts)]
    named = [p for p in folders if split_of(p.name) is not None]
    tops = [p for p in named if not any(other in p.parents for other in named)]
    if tops:
        found: dict[str, list[str]] = {}
        for top in tops:
            found.setdefault(split_of(top.name) or "", []).append(f"{escape(top.as_posix())}/**")
        known = {*tops, *(parent for top in tops for parent in top.parents)}
        if other := [p for p in folders if p not in known and not {*tops} & {*p.parents}]:
            names = [p.as_posix() for p in other[:5]]
            raise ValueError(f"{path}: the folders {names} are beside those of the splits")
        return found
    for file in path.rglob("*"):
        named_here = file.suffix.lower() in KINDS or file.parent == path
        if named_here and file.is_file() and split_of(re.split(r"[-._ ]", file.stem)[0]):
            return None
    return {"train": ["**"]}


def from_hf(
    data: Any, name: str, *, version: str = "v1", inputs: Sequence[str] = (),
    task: str = UNKNOWN, to: Path | None = None, source: str | None = None,
    terms: str | None = None,
) -> Dataset:  # fmt: skip
    """A `datasets.Dataset` or `DatasetDict` as the dataset `name`, `org/name`, written to the
    folder `to`. `inputs` are the columns that a model gets, when the data has no image, audio or
    video column and no column of free text. `terms` is the name of the license."""
    import datasets
    from datasets.table import embed_table_storage

    if isinstance(data, datasets.Dataset):
        data = {str(data.split or "train"): data}
    if not isinstance(data, Mapping) or not all(
        isinstance(d, datasets.Dataset) for d in data.values()
    ):
        raise ValueError(f"expected a datasets.Dataset or DatasetDict, got {type(data).__name__}")
    _free(name, version)
    tables = {split: _named(_plain(table)) for split, table in data.items()}
    root = to if to is not None else home() / "data" / name / version
    if root.exists() and any(root.iterdir()):
        raise ValueError(f"{root} is not empty: choose another folder (to)")
    about = _describe(tables, inputs, _class_columns(data))  # before anything is written
    root.parent.mkdir(parents=True, exist_ok=True)
    draft = Path(tempfile.mkdtemp(prefix=".own-", dir=root.parent))
    try:
        files: dict[str, str] = {}
        for split, table in tables.items():
            count = max(1, -(-_bytes(table) // SHARD))
            for i in range(count):
                rel = f"data/{split}-{i:05}-of-{count:05}.parquet"
                (draft / "data").mkdir(exist_ok=True)
                part = table.shard(count, i, contiguous=True).with_format("arrow")
                part = part.map(embed_table_storage, batched=True, batch_size=100)
                part.with_format(None).to_parquet(str(draft / rel))
                files[rel] = split
        root.mkdir(parents=True, exist_ok=True)
        os.replace(draft / "data", root / "data")
    finally:
        shutil.rmtree(draft, ignore_errors=True)
    sizes = {split: len(table) for split, table in tables.items()}
    return _register(root, files, sizes, about, name, version, task, source, terms)


def subset_name(repo: str, subset: str) -> str:
    """The name of a subset as a dataset of its own, `user/name--subset`. Hugging Face refuses `--`
    in a name, so no other dataset has it."""
    # shortcut: two subsets that differ only in upper case share a folder on Windows
    plain = re.sub(r"[^A-Za-z0-9._-]+", "-", subset).strip("._-")
    if plain != subset:  # two subsets never get one name
        plain = f"{plain}-{hashlib.sha256(subset.encode()).hexdigest()[:6]}".lstrip("-")
    return f"{repo}--{plain}"


def from_hub(
    address: str, *, download: bool = False, to: Path | None = None, inputs: Sequence[str] = (),
    subset: str | None = None,
) -> Dataset:  # fmt: skip
    """The dataset `hf://datasets/user/name`, or `...@commit`, at one commit. One that TysirAI
    published has its card; another one gets a draft, for which its files are needed. `subset` is
    one of its configurations, when it has several."""
    import datasets
    from datasets.packaged_modules.parquet.parquet import Parquet

    from tysirai.data.dataset import Dataset
    from tysirai.data.share import HuggingFaceDatasets, fetch_card, fetch_files, write_origin

    match = re.fullmatch(r"hf://datasets/([\w.-]+/[\w.-]+)(?:@([\w./-]+))?", address)
    if match is None:
        raise ValueError(f"{address!r}: expected hf://datasets/user/name")
    repo, host = match[1], HuggingFaceDatasets()
    commit = host.commit(repo, match[2])
    files = host.files(repo, commit)
    if f"tysirai/{CARD_FILE}" in files:
        if subset is not None:
            raise CatalogError(f"{repo} has a card of TysirAI, which has no subsets")
        dataset = Dataset(fetch_card(repo, revision=commit))
        return dataset.download(to) if download else dataset
    tree = f"https://huggingface.co/datasets/{repo}/tree/{commit}"
    name, source = repo, tree
    if subset is not None:
        name, source = subset_name(repo, subset), f"{tree}#{subset}"
    if (made := _made(name, source)) is not None:
        return made
    if not download:
        size = sum(files.values())
        raise CatalogError(
            f"{repo} has no card of TysirAI, so its files are needed to make one "
            f"({size / 1e6:,.1f} MB in the repository): download=True"
        )
    try:
        subsets = datasets.get_dataset_config_names(repo, revision=commit)
        if subset not in subsets and (subset is not None or len(subsets) > 1):
            what = "choose one" if subset is None else f"{subset!r} is not one of them"
            raise CatalogError(f"{repo} has the subsets {subsets}: {what} (subset)")
        builder = datasets.load_dataset_builder(repo, subset or subsets[0], revision=commit)
    except (datasets.exceptions.DatasetsError, FileNotFoundError, ValueError, RuntimeError) as exc:
        if isinstance(exc, CatalogError):
            raise
        raise CatalogError(f"{repo}: datasets cannot read it: {exc}") from exc  # or has a script
    if len(subsets) == 1:  # the dataset itself
        name, source = repo, tree
        if (made := _made(name, source)) is not None:
            return made
    version = f"v{max((int(card.version[1:]) for card in _versions(name)), default=0) + 1}"
    terms = host.terms(repo, commit)
    if not isinstance(builder, Parquet):  # images in folders, CSV: written as parquet here
        return from_hf(
            datasets.load_dataset(repo, builder.config.name, revision=commit), name,
            version=version, inputs=inputs, to=to, source=source, terms=terms,
        )  # fmt: skip
    start = f"hf://datasets/{repo}@{commit}/"
    rels = {
        str(file).removeprefix(start): str(split)
        for split, found in (builder.config.data_files or {}).items()
        for file in found
    }
    if strange := [rel for rel in rels if rel not in files]:
        raise CatalogError(f"{repo}: {strange[:3]} are not files of the repository")
    root = to if to is not None else home() / "data" / name / version
    fetch_files(host, repo, commit, {rel: files[rel] for rel in rels}, root)
    data = {
        split: datasets.load_dataset(
            "parquet", data_files=[str(root / r) for r in sorted(rels) if rels[r] == split],
            split="train",
        )
        for split in dict.fromkeys(rels.values())
    }  # fmt: skip
    tables = {split: _named(table) for split, table in data.items()}
    sizes = {split: len(table) for split, table in tables.items()}
    about = _describe(tables, inputs, _class_columns(data))
    dataset = _register(root, rels, sizes, about, name, version, UNKNOWN, source, terms)
    write_origin(dataset.found.folder, "huggingface", repo, commit)
    return dataset


def _made(name: str, source: str) -> Dataset | None:
    """The dataset of the user that was made from `source` before."""
    from tysirai.data.dataset import Dataset

    for card in _versions(name):
        if card.lineage.source == source:
            return Dataset(Found(card, own_root(name) / "datasets", True))
    return None


def _versions(name: str) -> list[DatasetCard]:
    """The versions of an own dataset."""
    folder = own_root(name) / "datasets" / name.partition("/")[2]
    paths = [folder / CARD_FILE, *folder.glob(f"v[0-9]*/{CARD_FILE}")]
    cards = [DatasetCard.load(p) for p in paths if p.is_file()]
    return sorted(cards, key=lambda card: int(card.version[1:]))


def _free(name: str, version: str) -> None:
    ref = parse_ref(name)
    if ref.kind != "logical" or ref.version is not None:
        raise ValueError(f"{name!r}: a dataset is named org/name, for example me/photos")
    if any((d / name.partition("/")[2] / CARD_FILE).is_file() for d in _others(name)):
        raise ValueError(f"{name} is in a catalog: use another name")
    if version in {card.version for card in _versions(name)}:
        raise ValueError(f"{name}@{version} exists: use another version or name")


def _others(name: str) -> Iterable[Path]:
    """The catalogs, without fetching one, that have a card of this name and are not the user's."""
    mine = (home() / "own").resolve()
    for folder in catalog_dirs(core=False):
        path = folder / name.partition("/")[2] / CARD_FILE
        if mine in folder.resolve().parents or not path.is_file():
            continue
        if DatasetCard.load(path, lists=False).name == name:
            yield folder


def _plain(table: Any) -> Any:
    """The table without a format or a transform, which a file cannot hold."""
    return table.with_format(None)


def _named(table: Any) -> Any:
    """The table with the names of its classes in place of their numbers."""
    from tysirai.data.loaders import class_names

    if "sample_id" in table.column_names:
        raise ValueError("the column sample_id has the name of our ids: rename it")
    return class_names(table)


def _class_columns(tables: Mapping[str, Any]) -> set[str]:
    """The columns that hold classes by their type, however many there are."""
    import datasets

    return {
        name for table in tables.values() for name, kind in table.features.items()
        if isinstance(kind, datasets.ClassLabel)
    }  # fmt: skip


def _bytes(table: Any) -> int:
    """The size of a table with its files, which are not in it yet."""
    size = int(table.data.nbytes)
    for name, kind in table.features.items():
        if type(kind).__name__ in MEDIA:
            for cell in table.select_columns([name]).with_format("arrow")[:][name].to_pylist():
                if cell and cell.get("bytes") is None and cell.get("path"):
                    size += os.path.getsize(cell["path"])
    return size


def _describe(
    tables: Mapping[str, Any], inputs: Sequence[str], classes: Collection[str] = ()
) -> dict[str, Any]:
    """The sections `samples` and `layers` of a card, from the data."""
    features = next(iter(tables.values())).features
    if other := [split for split, t in tables.items() if t.features != features]:
        raise ValueError(f"the splits {other} have other columns than the first split")
    if lost := [n for n in inputs if n not in features]:
        raise ValueError(f"inputs: the data has no {lost}; it has {[*features]}")
    media: dict[str, str] = {}
    arrays: dict[str, Any] = {}
    layers: dict[str, Any] = {}
    labels: dict[str, tuple[Any, list[Any]]] = {}
    rows: list[str] = []
    total = sum(map(len, tables.values()))
    for name, kind in features.items():
        if (found := MEDIA.get(type(kind).__name__)) is not None:
            if not inputs or name in inputs:
                media[name] = found
            continue
        parts = [t.with_format("arrow")[name].to_pylist() for t in tables.values()]
        cells = [v for part in parts for v in part]
        known = [v for v in cells if v is not None]
        if name in inputs:
            media[name], array = _input(name, known)
            if array is not None:
                arrays[name] = array
        else:
            labels[name] = kind, known
            if name.lower() in ROW_NUMBERS and all(len({*map(str, p)}) == len(p) for p in parts):
                rows.append(name)
    if len(labels) + len(media) > len(rows) + 1:  # an input and a label are left
        labels = {name: about for name, about in labels.items() if name not in rows}
    texts = [
        name for name, (_, known) in labels.items()
        if known and isinstance(known[0], str) and name not in classes and not _classes(known)
    ]  # fmt: skip
    if not media and len(texts) == 1:
        media[texts[0]] = "text"
        labels.pop(texts[0])
    if not media:
        raise ValueError(f"inputs: name the columns that a model gets, of {[*features]}")
    for name, (kind, known) in labels.items():
        layers[name] = {
            "level": "sample",
            "scheme": f"the column {name} of the source; describe here how it was made",
            "coverage": round(len(known) / total, 6) if total else 0.0,
            **_layer(kind, known, name in classes),
        }
    if not layers:
        raise ValueError(f"the data has no label beside {[*media]}, and a card needs one")
    samples = {"id": "{split}/{row}", "media": media}
    return {"samples": samples | ({"arrays": arrays} if arrays else {}), "layers": layers}


def _classes(known: Sequence[Any]) -> bool:
    count = len(set(known))
    return 0 < count <= CLASSES and count * 2 <= max(len(known), 4)


def _input(name: str, known: list[Any]) -> tuple[str, dict[str, Any] | None]:
    """The kind of an input column that is no image, audio or video."""
    if known and isinstance(known[0], str):
        return "text", None
    if known and isinstance(known[0], list):
        import numpy as np

        try:
            shapes = {np.asarray(v, dtype="float64").shape for v in known}
        except (TypeError, ValueError):
            shapes = set()
        if len(shapes) != 1:
            raise ValueError(f"inputs: the lists of {name} are not numbers of one shape")
        return "array", {"shape": [*shapes.pop()], "stored": "float32"}
    return "number", None


def _layer(kind: Any, known: list[Any], classes: bool = False) -> dict[str, Any]:
    """The type of a label column, and its values or its range."""
    import datasets

    if not isinstance(kind, datasets.Value) or not known:
        return {"type": "label.list" if known else UNKNOWN}
    if isinstance(known[0], bool):
        return {"type": "label.bool"}
    if isinstance(known[0], str):
        if not classes and not _classes(known):
            return {"type": "label.text"}
        return {"type": "label.class", "values": {v: v for v in sorted(set(known)) if v}}
    if isinstance(known[0], int | float):
        numbers = [v for v in known if v == v and abs(v) != float("inf")]
        ends = {"range": [min(numbers), max(numbers)]} if numbers else {}
        return {"type": "label.number", **ends}
    return {"type": "label.other"}


def _register(
    root: Path, files: dict[str, str], sizes: dict[str, int], about: dict[str, Any], name: str,
    version: str, task: str, source: str | None, terms: str | None = None,
) -> Dataset:  # fmt: skip
    """Write the draft card of the parquet `files` (path to split) under `root`, and record the
    copy."""
    from tysirai.data.dataset import Dataset

    catalog, short = own_root(name) / "datasets", name.partition("/")[2]
    first = catalog / short
    folder = first if not (first / CARD_FILE).is_file() else first / version
    lines = ["path\tsize\tsha256\tsplit"] + [
        f"{rel}\t{(root / rel).stat().st_size}\t{sha256_file(root / rel)}\t{split}"
        for rel, split in sorted(files.items())
    ]
    places = sorted({PurePosixPath(rel).parent.as_posix() for rel in files})
    names = [n for n in (*about["samples"]["media"], *about["layers"])]
    tree = {
        "files": "files/1",
        "card": f"{name}@{version}",
        "tree": [
            {"path": "*.parquet" if p == "." else f"{p}/*.parquet", "field": names} for p in places
        ],
    }
    written = {
        TREE_FILE: yaml.safe_dump(tree, sort_keys=False, allow_unicode=True).encode(),
        LIST: gzip.compress("\n".join([*lines, ""]).encode(), mtime=0),
    }
    where = source or "a dataset of the user"
    card = DatasetCard.parse(
        {
            "card": "dataset-card/3", "name": name, "version": version, "title": short,
            "tasks": [task], "lineage": {"source": where},
            "license": {
                "name": terms or UNKNOWN, "redistribution": "unstated", "commercial": "unstated",
                "checked": dt.date.today().isoformat(),
            },
            "acquire": {"access": UNKNOWN, "source": where},
            "governance": {"access": "local_only", "allowed_uses": [UNKNOWN]},
            **about,
            "splits": {split: {"size": size, "official": False} for split, size in sizes.items()},
            "files": {"format": "parquet", "list": LIST, "names": "readable"},
            "sha256": {rel: hashlib.sha256(raw).hexdigest() for rel, raw in written.items()},
            "notes": ["A draft: check the types and the text of the labels, and the license."],
        }
    )  # fmt: skip
    for rel, raw in written.items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_bytes(raw)
    card.save(folder)
    record(root, folder)
    return Dataset(Found(DatasetCard.load(folder), catalog, True))


def record(root: Path, folder: Path) -> None:
    """Find the copy of the card in `folder` under `root` and remember it."""
    card = DatasetCard.load(folder)
    with Registry.locked() as registry:
        copies = scan([root], [card], registry)
        if not copies:
            raise ValueError(f"{root} has no file of {card.name}@{card.version}")
        registry.copies |= {copy.key: copy for copy in copies}
        registry.save()


def save_protocol(source: ProtocolSource) -> str:
    """Keep the protocol of `Dataset.new_protocol`; gives its name."""
    found, short = source.found, source.name.rpartition("/")[2]
    entry = {k: v for k, v in source.entry.items() if k != "old_names"}
    known, made = dataset_entries(found)
    if short in known:  # the same content: `joined_entry` refuses any other
        return source.name
    fields = {k: v for k, v in source.fields.items() if k not in made}
    path = found.folder / PROTOCOLS_FILE
    if found.catalog.resolve() == (own_root(found.card.name) / "datasets").resolve():
        old: dict[str, Any] = {
            "protocols": "protocols/1", "dataset": f"{found.card.name}@{found.card.version}",
        }  # fmt: skip
        if path.is_file():
            old = load_yaml(path.read_text(encoding="utf-8"))
        if fields:
            old["fields"] = {**(old.get("fields") or {}), **fields}
        old[short] = entry
        part = path.with_name(path.name + ".part")
        part.write_text(
            yaml.safe_dump(old, sort_keys=False, allow_unicode=True), encoding="utf-8", newline="\n"
        )
        os.replace(part, path)
        return source.name
    from tysirai.eval.exchange import import_protocol, write_export

    with tempfile.TemporaryDirectory() as t:
        text = {
            "protocols": "protocols/1", "dataset": f"{found.card.name}@{found.card.version}",
            **({"fields": fields} if fields else {}), short: entry,
        }  # fmt: skip
        file = Path(t) / "protocol.yaml"
        file.write_text(yaml.safe_dump(text, sort_keys=False, allow_unicode=True), encoding="utf-8")
        write_export(str(file), Path(t) / "protocol.zip", [found.catalog])
        import_protocol(Path(t) / "protocol.zip")
    return source.name
