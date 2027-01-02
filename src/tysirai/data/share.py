"""Publish a dataset, and get a published one.

    d.publish(private=True, data=False)                    # to Hugging Face, or to=FOLDER
    tysirai.open_dataset("me/photos@v1", download=True)

A repository has the card, its lists, the protocols and the folds in `tysirai/`, and the data files
beside it when they were asked for; the version is a tag. `datasets.load_dataset("me/photos")` reads
a parquet dataset without TysirAI. What comes from a repository is of a stranger: only small files
of known types are taken, no code, and every data file is checked against the card.

A host is behind the interface `DatasetHost`: Hugging Face, or a folder.

Built on: huggingface_hub.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import yaml

from tysirai.catalog.cards import CARD_FILE, DatasetCard
from tysirai.catalog.listed import card_name, file_code
from tysirai.catalog.protocols import PROTOCOLS_FILE, benchmarks_of, read_benchmark
from tysirai.catalog.scanner import Copy, Registry
from tysirai.catalog.tiers import Found, imports_folder
from tysirai.files import replace
from tysirai.hosts.base import HostError, NotFoundError, VersionExistsError
from tysirai.hosts.integrity import check_relative, sha256_file
from tysirai.hosts.names import parse_ref
from tysirai.hosts.pinned import refuse_offline

if TYPE_CHECKING:
    from tysirai.data.dataset import Dataset

__all__ = [
    "DatasetHost", "FolderDatasets", "HuggingFaceDatasets", "download", "fetch_card",
    "fetch_files", "publish", "write_origin",
]  # fmt: skip

INSIDE = "tysirai/"
"""The folder of the card in a repository."""
ORIGIN = "origin.json"
"""Beside a card: the repository and the commit that have the data files of its list."""
TYPES = (".yaml", ".json", ".tsv", ".tsv.gz")
MOST = 256 * 2**20
"""The most bytes that the card and its lists can have."""
FILES = 100_000
"""More files than this are not published one by one: a limit of Hugging Face."""


class DatasetHost(Protocol):
    """A place with repositories of datasets."""

    name: str

    def commit(self, repo: str, version: str | None) -> str:
        """The fixed revision of a version, or of the newest state. Raises `NotFoundError`."""
        ...

    def files(self, repo: str, commit: str) -> dict[str, int]:
        """The files of a revision with their sizes."""
        ...

    def get(self, repo: str, commit: str, rel: str, folder: Path) -> Path:
        """Write one file to `folder/rel`."""
        ...

    def put(self, folder: Path, repo: str, version: str, private: bool) -> str:
        """Publish a folder as a version; gives its address. Raises `VersionExistsError`."""
        ...


class FolderDatasets:
    """Repositories in a folder, `<root>/<org>/<name>/<version>`, for example on a shared disk."""

    name = "folder"

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def commit(self, repo: str, version: str | None) -> str:
        found = [p.name for p in (self.root / repo).glob("v[0-9]*") if p.name[1:].isdigit()]
        if version is None and found:
            return max(found, key=lambda v: int(v[1:]))
        if version not in found:
            raise NotFoundError(f"{repo}@{version} is not in {self.root}; it has {found}")
        assert version is not None
        return version

    def files(self, repo: str, commit: str) -> dict[str, int]:
        root = self.root / repo / commit
        return {
            p.relative_to(root).as_posix(): p.stat().st_size for p in root.rglob("*") if p.is_file()
        }

    def get(self, repo: str, commit: str, rel: str, folder: Path) -> Path:
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / repo / commit / rel, target)
        return target

    def put(self, folder: Path, repo: str, version: str, private: bool) -> str:
        target = self.root / repo / version
        if target.exists():
            raise VersionExistsError(f"{repo}@{version} exists in {self.root}")
        target.parent.mkdir(parents=True, exist_ok=True)
        draft = Path(tempfile.mkdtemp(prefix=".put-", dir=target.parent))
        try:
            shutil.copytree(folder, draft / "files")
            replace(draft / "files", target)
        finally:
            shutil.rmtree(draft, ignore_errors=True)
        return str(target)


class HuggingFaceDatasets:
    """Dataset repositories of Hugging Face, with the login of the user (`hf auth login`)."""

    name = "huggingface"

    def __init__(self, api: Any = None) -> None:
        from huggingface_hub import HfApi

        self.api = api if api is not None else HfApi()

    def commit(self, repo: str, version: str | None) -> str:
        with _reached(repo):
            return str(self.api.dataset_info(repo, revision=version).sha)

    def files(self, repo: str, commit: str) -> dict[str, int]:
        with _reached(repo):
            items = self.api.list_repo_tree(
                repo, repo_type="dataset", revision=commit, recursive=True
            )
            return {i.path: int(i.size) for i in items if hasattr(i, "size")}

    def terms(self, repo: str, commit: str) -> str | None:
        """The license that the page names, if it does."""
        with _reached(repo):
            about = self.api.dataset_info(repo, revision=commit).card_data or {}
        named = about.get("license")
        if named == "other":
            named = about.get("license_name") or named
        text = ", ".join(map(str, named)) if isinstance(named, list) else str(named or "")
        return None if text in ("", "unknown") else text

    def get(self, repo: str, commit: str, rel: str, folder: Path) -> Path:
        with _reached(repo):
            return Path(
                self.api.hf_hub_download(
                    repo, rel, repo_type="dataset", revision=commit, local_dir=folder
                )
            )

    def put(self, folder: Path, repo: str, version: str, private: bool) -> str:
        address = f"https://huggingface.co/datasets/{repo}"
        if "--" in repo:
            raise HostError(
                f"{repo} is a subset of a dataset of Hugging Face, which takes no name with '--': "
                "make a dataset with a name of your own (from_hf)"
            )
        with _reached(repo):
            if self.api.repo_exists(repo, repo_type="dataset"):
                if private and not self.api.dataset_info(repo).private:
                    raise HostError(
                        f"{address} exists and is public: private=False to publish there, or "
                        "make it private first"
                    )
                tags = self.api.list_repo_refs(repo, repo_type="dataset").tags
                if version in {tag.name for tag in tags}:
                    raise VersionExistsError(f"{repo}@{version} exists on Hugging Face")
            else:
                self.api.create_repo(repo, repo_type="dataset", private=private)
            info = self.api.upload_folder(
                repo_id=repo, repo_type="dataset", folder_path=str(folder),
                commit_message=f"Publish {version}", delete_patterns=[f"{INSIDE}*", "data/*"],
            )  # fmt: skip
            self.api.create_tag(repo, repo_type="dataset", tag=version, revision=info.oid)
        return f"{address}/tree/{version}"


@contextmanager
def _reached(repo: str) -> Iterator[None]:
    """The errors of Hugging Face as a `HostError` that says what to do."""
    from huggingface_hub.errors import (
        GatedRepoError,
        HfHubHTTPError,
        RepositoryNotFoundError,
        RevisionNotFoundError,
    )  # fmt: skip

    try:
        yield
    except GatedRepoError as exc:
        raise HostError(
            f"{repo}: accept its terms on https://huggingface.co/datasets/{repo}, then log in with "
            "hf auth login"
        ) from exc
    except (RepositoryNotFoundError, RevisionNotFoundError) as exc:
        raise NotFoundError(
            f"{repo} is not on Hugging Face in this version, or it is private: hf auth login"
        ) from exc
    except HfHubHTTPError as exc:
        raise HostError(f"{repo}: Hugging Face refused: {exc}") from exc
    except OSError as exc:
        raise HostError(f"{repo}: Hugging Face cannot be reached: {exc}") from exc


def _host(kind: str, root: str | None) -> DatasetHost:
    if kind == "folder" and root:
        return FolderDatasets(root)
    if kind == "huggingface":
        return HuggingFaceDatasets()
    raise HostError(f"unknown host {kind!r}")


def write_origin(folder: Path, kind: str, repo: str, commit: str, root: Path | None = None) -> None:
    about = {"host": kind, "repo": repo, "commit": commit, "root": root and str(root.resolve())}
    text = json.dumps({k: v for k, v in about.items() if v}, indent=2)
    (folder / ORIGIN).write_text(text, encoding="utf-8", newline="\n")


def fetch_card(name: str, *, host: DatasetHost | None = None, revision: str | None = None) -> Found:
    """Get the card of `org/name@v1` from a host, with its lists, protocols and folds, into the
    folder of what other people wrote. It is searched after every catalog, so it can never take the
    place of one of their cards."""
    ref = parse_ref(name)
    if ref.kind != "logical":
        raise ValueError(f"{name!r}: a dataset is named org/name@v1")
    refuse_offline(f"the card of {name}")
    host = host if host is not None else HuggingFaceDatasets()
    version = None if ref.version == "latest" else ref.version
    commit = revision if revision is not None else host.commit(ref.repo, version)
    files = host.files(ref.repo, commit)
    if INSIDE + CARD_FILE not in files:
        raise NotFoundError(
            f"{ref.repo} has no card of TysirAI; to make one: "
            f"open_dataset('hf://datasets/{ref.repo}', download=True)"
        )
    wanted = {rel: size for rel, size in files.items() if rel.startswith(INSIDE)}
    if sum(wanted.values()) > MOST or len(wanted) > 1000:
        raise HostError(f"{ref.repo}: the card and its lists are too large")
    for rel in wanted:
        check_relative(rel)
        if not rel.endswith(TYPES) or ":" in rel:
            raise HostError(f"{ref.repo}: {rel}: only {', '.join(TYPES)} files are taken")
    base = imports_folder() / ref.repo
    base.mkdir(parents=True, exist_ok=True)
    draft = Path(tempfile.mkdtemp(prefix=".fetch-", dir=base))
    try:
        for rel in wanted:
            host.get(ref.repo, commit, rel, draft)
        card = DatasetCard.load(draft / INSIDE)
        if card.name != ref.repo or version not in (None, card.version):
            raise HostError(f"{ref.repo} has the card of {card.name}@{card.version}")
        catalog = draft / "catalog"
        folder = catalog / card.short_name
        catalog.mkdir()
        replace(draft / INSIDE, folder)
        if (folder / "benchmarks").is_dir():
            replace(folder / "benchmarks", catalog / "benchmarks")
        if (folder / ORIGIN).is_file() and not _on_hub(folder / ORIGIN):
            raise HostError(f"{ref.repo}: its {ORIGIN} names a folder")
        if not (folder / ORIGIN).is_file():  # else the card names another repository
            root = host.root if isinstance(host, FolderDatasets) else None
            write_origin(folder, host.name, ref.repo, commit, root)
        target = base / f"hub-{card.version}"
        if target.exists():
            known = DatasetCard.load(target / card.short_name)
            if known.model_dump() != card.model_dump():
                raise HostError(f"{target} has another {card.name}@{card.version}: look at it")
            # written by this function; the protocols can be newer
            replace(target, draft / "old")
        try:
            replace(catalog, target)
        except OSError:
            if (draft / "old").is_dir():
                replace(draft / "old", target)
            raise
    finally:
        shutil.rmtree(draft, ignore_errors=True)
    return Found(DatasetCard.load(target / card.short_name), target, True)


def fetch_files(
    host: DatasetHost, repo: str, commit: str, files: dict[str, int], root: Path,
    listed: Callable[[str, Path], bool] | None = None,
) -> None:  # fmt: skip
    """Get files into `root`; one that is there with its size is kept, and checked by the scan.
    `listed` tells whether a new file is the one of the card."""
    from concurrent.futures import ThreadPoolExecutor

    for rel in files:
        check_relative(rel)
    todo = [r for r, n in files.items() if not _there(root / r, n)]
    if todo:
        refuse_offline(f"{todo[0]} of {repo}")
    root.mkdir(parents=True, exist_ok=True)
    size, free = sum(files[r] for r in todo), shutil.disk_usage(root).free
    if free < size:
        raise HostError(f"{root} needs {size / 1e9:.1f} GB, the disk has {free / 1e9:.1f} GB free")
    draft = root / ".download"  # kept after a stop, so the next call goes on
    with ThreadPoolExecutor(4) as pool:
        for rel in pool.map(lambda r: (host.get(repo, commit, r, draft), r)[1], todo):
            if listed is not None and not listed(rel, draft / rel):
                (draft / rel).unlink()
                raise HostError(f"{rel} of {repo} is not the file of the card: get it again")
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            replace(draft / rel, root / rel)
    shutil.rmtree(draft, ignore_errors=True)


def _whole(card: DatasetCard, registry: Registry) -> Copy | None:
    """A local copy with every split."""
    copies = registry.find(card.name, card.version, next(iter(card.splits)))
    return next(
        (c for c in copies if c.variant == "files" and {*card.splits} <= {*c.splits_ok}), None
    )


def _there(path: Path, size: int) -> bool:
    if not path.exists():
        return False
    if path.stat().st_size != size:
        raise HostError(f"{path} exists with another size; it is never replaced: move it away")
    return True


def download(dataset: Dataset, to: Path | None) -> None:
    """Get the data files of a dataset and record the copy; nothing when a whole copy is known."""
    from tysirai.data import archives
    from tysirai.data.own import record
    from tysirai.hosts.config import home

    card, folder = dataset.card, dataset.found.folder
    if card.listed is None:
        raise ValueError(f"{dataset.ref}: use `tysirai data download` for a card of the format 2")
    if _whole(card, dataset.registry) is not None:
        return
    root = to if to is not None else home() / "data" / card.name / card.version
    found = (folder / ORIGIN).is_file()
    if found:
        origin = json.loads((folder / ORIGIN).read_text(encoding="utf-8"))
        repo, commit = str(origin["repo"]), str(origin["commit"])
        host = _host(str(origin["host"]), origin.get("root"))
        known, listed = host.files(repo, commit), card.listed
        if listed.hidden:
            files = {r: n for r, n in known.items() if listed.fits(r) and not r.startswith(INSIDE)}
        else:
            files = {r: known[r] for r in listed.names.values() if r in known}
        found = len(files) >= len(listed.names)
        if not found and not (card.files and card.files.archives):
            raise HostError(
                f"{repo} has {len(files)} of the {len(listed.names)} files of {dataset.ref}: only "
                f"its card was published. Get the files from: {card.acquire.source}"
            )
        if found:

            def in_card(rel: str, path: Path) -> bool:
                return file_code(card_name(rel), sha256_file(path)) in listed.names

            fetch_files(host, repo, commit, files, root, in_card)
    if not found:
        release = archives.read(dataset.ref)
        plan = archives.plan_download(release, root / "archives")
        if plan.missing:
            raise archives.ArchiveError(
                f"{dataset.ref}: {plan.missing} have no address: get them from {release.source}"
            )
        archives.download(plan)
        archives.extract(archives.plan_extract(release, root / "archives", root))
    record(root, folder)


def publish(
    dataset: Dataset, name: str | None, *, private: bool, data: bool, to: Path | None,
    host: DatasetHost | None = None,
) -> str:  # fmt: skip
    """Publish the card, the protocols and the folds of a dataset, and its files with `data`."""
    card, found = dataset.card, dataset.found
    if card.files is None or card.listed is None:
        raise ValueError(f"{dataset.ref}: only a card of the format 3 is published")
    if name is not None and name != card.name:
        raise ValueError(
            f"the repository has the name of the dataset, {card.name}; for another name: from_hf"
        )
    linked = _on_hub(found.folder / ORIGIN)
    if data and linked:
        raise ValueError(
            f"the files of {dataset.ref} are published already, and the card names them: data=False"
        )
    if data and not private and card.license.redistribution != "allowed":
        raise ValueError(
            f"{dataset.ref}: the license ({card.license.name}) does not say that the files can be "
            "given to others: publish without data, or private. If it does, write redistribution: "
            f"allowed in {found.folder / CARD_FILE}"
        )
    if data and not private and card.files.names == "hidden":
        raise ValueError(f"{dataset.ref}: the file names are hidden: {card.files.hidden_because}")
    if (count := len(card.listed.names)) > FILES and data:
        raise ValueError(f"{count:,} files are too many for a repository: pack them (from_hf)")
    with tempfile.TemporaryDirectory(prefix="tysirai-") as t:
        stage = Path(t)
        inside = stage / INSIDE
        lists = [a.files.list for a in card.alternatives.values() if a.files is not None]
        rels = [CARD_FILE, *card.sha256, *lists, PROTOCOLS_FILE, "clusters.tsv"]
        rels += [ORIGIN] if linked else []  # else it has a path of this computer
        for rel in dict.fromkeys(rels):
            if (path := found.folder / rel).is_file():
                _copy(path, inside / rel)
        if code := sorted(p.name for p in found.folder.glob("*.py")):
            warnings.warn(f"{code}: Python files are not published", stacklevel=3)
        for ref, (spec, _) in benchmarks_of(found).items():
            _, _, path = read_benchmark(found, ref)
            place = inside / "benchmarks" / Path(spec.name).parent
            for file in (
                path.name,
                spec.parts.file,
                *([spec.exclude.file] if spec.exclude else []),
            ):
                _copy(path.parent / file, place / file)
        if data:
            for rel, path in _files(dataset).items():
                _link(path, stage / rel)
        (stage / "README.md").write_text(_readme(dataset, data), encoding="utf-8", newline="\n")
        if host is None:
            host = HuggingFaceDatasets() if to is None else FolderDatasets(to)
        return host.put(stage, card.name, card.version, private)


def _on_hub(origin: Path) -> bool:
    """Whether the files of a card are on Hugging Face already."""
    if not origin.is_file():
        return False
    return bool(json.loads(origin.read_text(encoding="utf-8")).get("host") == "huggingface")


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def _link(source: Path, target: Path) -> None:
    """The file without a second copy on the disk, where the system can."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def _files(dataset: Dataset) -> dict[str, Path]:
    """The data files of a whole local copy, checked against the card."""
    card = dataset.card
    assert card.listed is not None
    if (copy := _whole(card, dataset.registry)) is None:
        raise ValueError(f"no whole local copy of {dataset.ref}: tysirai data scan FOLDER")
    out = {}
    for rel, state in copy.files.items():
        path = Path(copy.root) / rel
        if sha256_file(path) != state.sha256:
            raise ValueError(f"{path} changed after the scan")
        out[rel] = path
    return out


def _readme(dataset: Dataset, data: bool) -> str:
    """The page of the repository, with what `datasets` needs to read the files."""
    card = dataset.card
    assert card.listed is not None and card.files is not None
    head: dict[str, Any] = {"pretty_name": card.title, "tags": ["tysirai"]}
    if card.in_rows and data:
        head["configs"] = [
            {
                "config_name": "default",
                "data_files": [
                    {
                        "split": "train" if split == "all" else split,  # a word of `datasets`
                        "path": sorted(card.listed.names[c] for c in card.listed.splits[split]),
                    }
                    for split in card.splits
                ],
            }
        ]
    elif not data:
        head["viewer"] = False
    lines = [
        "---", yaml.safe_dump(head, sort_keys=False, allow_unicode=True).strip(), "---", "",
        f"# {card.title}", "",
        f"`{dataset.ref}`, a dataset with a card of [TysirAI](https://tysirai.com).", "",
        "| Split | Samples |", "|---|---|",
        *(f"| {split} | {size:,} |" for split, size in dataset.splits.items()), "",
        "| Label | What it is |", "|---|---|",
        *(f"| {n} | {layer.scheme.replace('|', '/')} |" for n, layer in card.layers.items()), "",
        f"License: {card.license.name}. Source: {card.acquire.source}", "",
        *([] if data else ["The files of the data are not here: see the source.", ""]),
        "```python", "import tysirai", "",
        f'd = tysirai.open_dataset("{dataset.ref}", download=True)',
        f'samples = d.split("{next(iter(card.splits))}")', "```", "",
    ]  # fmt: skip
    if card.in_rows and data:
        lines += [
            "Without TysirAI:", "", "```python", "from datasets import load_dataset", "",
            f'data = load_dataset("{card.name}", revision="{card.version}")', "```", "",
        ]  # fmt: skip
    return "\n".join(lines)


def page_settings(page: Path) -> dict[str, Any]:
    """The settings at the top of a `README.md`, as Hugging Face reads them."""
    from huggingface_hub import metadata_load

    return metadata_load(page) or {}
