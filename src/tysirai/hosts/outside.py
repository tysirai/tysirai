"""Repositories of other libraries, such as `google/vit-base-patch16-224`, at one commit (#1157).

`fetch_outside` gives a local folder with the settings and the weights of a repository that has
no versions and no manifest of ours. What is taken:

1. the settings: the `.json`, `.txt` and `.jinja` files at the top of the repository, and the
   vocabulary of a tokenizer in another format (`tokenizer.model`, `.tiktoken`, `.bpe`);
2. the weights: `model.safetensors`, or the parts that `model.safetensors.index.json` names;
   without them `pytorch_model.bin`, a pickle file (#1171).

Nothing else is fetched, so no code of a repository is on the disk. A pickle file is only read by
`tysirai.models.safety`, which runs nothing of it. The loader reads the folder only, and nothing
outside `hosts/` asks the host.

The cache is `<cache>/outside/<host>/<org>/<name>/<commit>`; the record beside it has the SHA-256
of each file. With a full commit, a repository that was fetched before needs no network. Weights
are checked against the SHA-256 that the host gives. Hugging Face gives none for a small file, so
that one is recorded at its first download.

Built on: huggingface_hub.
"""

from __future__ import annotations

import dataclasses
import json
import re
import shutil
import sys
import uuid
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from tysirai.files import replace
from tysirai.hosts.base import HostError, NotFoundError, Outside, OutsideReader
from tysirai.hosts.config import cache_dir, check_publisher
from tysirai.hosts.integrity import (
    IntegrityError,
    absent_files,
    check_files,
    check_relative,
    commit_folder,
    remove_damaged,
    sha256_file,
)
from tysirai.hosts.names import COMMIT

__all__ = [
    "PICKLE",
    "HuggingFaceRepositories",
    "OutsideError",
    "fetch_outside",
    "fetch_source",
    "settings_files",
    "weight_files",
]

_NAME = re.compile(r"[\w.-]+/[\w.-]+", re.ASCII)
# without its vocabulary, transformers makes an empty tokenizer and gives no error
_SETTINGS = (".json", ".txt", ".jinja", ".model", ".tiktoken", ".bpe")
WEIGHTS = "model.safetensors"
INDEX = "model.safetensors.index.json"
PICKLE = "pytorch_model.bin"
"""Taken only when there are no safe weights. Weights in several pickle files are refused."""


class OutsideError(HostError):
    """A repository of another library that cannot be used, with the reason."""


def fetch_outside(
    repo: str,
    commit: str | None = None,
    *,
    host: OutsideReader | None = None,
    check: Callable[[Path, Outside], object] | None = None,
) -> tuple[Path, Outside]:
    """The folder with the settings and the weights of `repo` at `commit`, by default its newest
    commit, and what the host says about it. `check` gets the same two, with the settings alone in
    the folder, and an error of it stops before the weights, which can be many GB. One line on
    stderr gives their size before they are downloaded."""
    check_publisher(repo.partition("/")[0], repo)
    host = host if host is not None else HuggingFaceRepositories()
    found = host.find(repo, commit)
    check_publisher(found.repo.partition("/")[0], found.repo)  # a renamed repository
    folder = host.get(found, settings_files(found))
    if check is not None:
        check(folder, found)
    weights = weight_files(found, folder)
    if missing := [rel for rel in weights if not (folder / rel).is_file()]:
        size = sum(found.sizes[rel] for rel in missing)
        note = f" ({PICKLE} is a pickle file: it is read without running it)"
        print(
            f"{found.repo}@{found.commit} from {found.host}, license {found.license or 'unknown'}: "
            f"downloading {size / 1e6:,.1f} MB{note if PICKLE in missing else ''}",
            file=sys.stderr,
        )
    folder = host.get(found, weights)
    return folder, host.find(found.repo, found.commit)  # as recorded, with every SHA-256


def fetch_source(source: Mapping[str, Any]) -> Path:
    """The folder with the files of the `source` of a node: `repository`, `commit` and `files`, each
    path with its SHA-256. A file that is not the one of the graph is an error."""
    folder, found = fetch_outside(source["repository"], source["commit"])
    for name, digest in source["files"].items():
        if found.sha256.get(name) != digest:
            raise IntegrityError(
                f"{found.repo}@{found.commit}: {name} is not the file of this graph"
            )
    return folder


def settings_files(found: Outside) -> list[str]:
    """The settings of a repository that holds a model with weights that can be read safely; an
    error says why another one cannot be used."""
    top = [rel for rel in found.sizes if "/" not in rel]
    if "config.json" not in top:
        if "adapter_config.json" in top:
            raise OutsideError(
                f"{found.repo} holds only an adapter (LoRA), which needs its base model: merge "
                "the two with peft and save the result"
            )
        raise OutsideError(f"{found.repo} has no config.json, so its model is not known")
    if not {WEIGHTS, INDEX, PICKLE} & {*top}:
        other = [rel for rel in top if rel.endswith((".bin", ".safetensors", ".h5", ".pt", ".pth"))]
        raise OutsideError(
            f"{found.repo} has no {WEIGHTS} and no {PICKLE}; it has "
            f"{sorted(other)[:5] or 'no weights'}. Look for a conversion to safetensors, for "
            "example in the pull requests of the repository"
        )
    if not {WEIGHTS, INDEX} & {*top}:
        from tysirai.models.safety import MAX_PICKLE_BYTES

        if found.sizes[PICKLE] > MAX_PICKLE_BYTES:
            raise OutsideError(
                f"{found.repo}: {PICKLE} has {found.sizes[PICKLE] / 1e9:.1f} GB, and a pickle file "
                f"is read up to {MAX_PICKLE_BYTES / 1e9:.1f} GB"
            )
    return sorted(rel for rel in top if rel.endswith(_SETTINGS))


def weight_files(found: Outside, folder: Path) -> list[str]:
    """The files with the weights: the one file, or the parts that the index names."""
    if WEIGHTS in found.sizes:
        return [WEIGHTS]
    if INDEX not in found.sizes:
        return [PICKLE]
    try:
        parts = set(json.loads((folder / INDEX).read_text(encoding="utf-8"))["weight_map"].values())
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise OutsideError(f"{found.repo}: {INDEX} cannot be read: {exc}") from exc
    for rel in parts:
        if not isinstance(rel, str) or "/" in rel or not rel.endswith(".safetensors"):
            raise OutsideError(f"{found.repo}: {INDEX} names {rel!r}, which is not a part")
    if missing := sorted(parts - set(found.sizes)):
        raise OutsideError(f"{found.repo}: {INDEX} names {missing[:3]}, which are not there")
    if not parts:
        raise OutsideError(f"{found.repo}: {INDEX} names no file")
    return sorted(parts)


class HuggingFaceRepositories:
    """Model repositories of Hugging Face, with the login of the user (`hf auth login`)."""

    name = "huggingface"

    def __init__(self, api: Any = None, cache: Path | None = None) -> None:
        from huggingface_hub import HfApi

        self.api = api if api is not None else HfApi()
        self.cache = cache if cache is not None else cache_dir() / "outside" / self.name

    def find(self, repo: str, commit: str | None = None) -> Outside:
        """`repo` at `commit`, by default its newest one. A commit that is in the cache needs no
        network; offline and without a commit, the only one in the cache is taken."""
        if not _NAME.fullmatch(repo):
            raise ValueError(f"expected 'org/name', got {repo!r}")
        check_relative(repo)
        if commit is not None:
            if not COMMIT.fullmatch(commit):
                raise ValueError(
                    f"{repo}@{commit}: give a full commit (40 characters 0 to 9 and a to f); a "
                    "branch or a tag can move to other files"
                )
            if (known := self._recorded(repo, commit)) is not None:
                return known
        if self._offline():
            cached = sorted(p.stem for p in (self.cache / repo).glob("*.json"))
            if commit is None and len(cached) == 1:
                known = self._recorded(repo, cached[0])
                if known is not None:
                    return known
            has = f"; the cache has {cached}: name one" if commit is None and cached else ""
            raise HostError(f"{repo} is not in the cache, and Hugging Face is offline{has}")
        with self._reached(repo):
            info = self.api.model_info(repo, revision=commit, files_metadata=True)
        files = {s.rfilename: s for s in info.siblings or []}
        for rel in files:
            check_relative(rel)
        card = getattr(info, "card_data", None)
        stated = getattr(card, "license", None)
        if stated == "other":
            stated = getattr(card, "license_name", None) or stated
        return Outside(
            host=self.name,
            repo=str(info.id),  # the Hub takes any case and follows a renamed repository
            commit=str(info.sha),
            sizes={rel: int(s.size or 0) for rel, s in files.items()},
            sha256={rel: str(s.lfs.sha256) for rel, s in files.items() if s.lfs is not None},
            license=", ".join(stated) if isinstance(stated, list) else stated,
        )

    def get(self, found: Outside, files: Collection[str]) -> Path:
        """The folder of the commit, with `files` in it, each one checked."""
        folder = self.cache / found.repo / found.commit
        if unknown := sorted(set(files) - set(found.sizes)):
            raise IntegrityError(f"{unknown} are no files of {found.repo}@{found.commit}")
        known = self._recorded(found.repo, found.commit)
        digests = {**(known.sha256 if known else {}), **found.sha256}
        have = {rel: digests[rel] for rel in files if rel in digests}
        try:
            absent = set(absent_files(folder, have))
        except IntegrityError:
            if self._offline():
                raise
            remove_damaged(folder, have)
            absent = set(absent_files(folder, have))
        for rel in files:  # one by one: a stopped download loses one file only
            if rel in have and rel not in absent:
                continue
            if self._offline():
                raise HostError(
                    f"{found.repo}: {rel} is not in the cache, and Hugging Face is offline"
                )
            digests[rel] = self._download(found, rel, folder, digests.get(rel))
            self._record(dataclasses.replace(found, sha256=dict(digests)))
        return folder

    def _download(self, found: Outside, rel: str, folder: Path, digest: str | None) -> str:
        """Add one file to `folder`, and give its SHA-256."""
        folder.parent.mkdir(parents=True, exist_ok=True)
        tmp = folder.parent / f".tmp-{uuid.uuid4().hex}"
        try:
            with self._reached(found.repo):
                self.api.hf_hub_download(
                    found.repo, rel, revision=found.commit, local_dir=str(tmp / "files")
                )
            clean = tmp / "clean"  # without the notes that huggingface_hub keeps beside the file
            clean.mkdir()
            replace(tmp / "files" / rel, clean / rel)
            digest = digest or sha256_file(clean / rel)
            check_files(clean, {rel: digest})
            if (folder / rel).is_file() and sha256_file(folder / rel) != digest:
                (folder / rel).unlink()  # left without a record by a stopped download
            commit_folder(clean, folder, {rel: digest})
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return digest

    def _record(self, found: Outside) -> None:
        path = self.cache / found.repo / f"{found.commit}.json"
        part = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        part.write_text(json.dumps(dataclasses.asdict(found), indent=2) + "\n", encoding="utf-8")
        replace(part, path)

    def _recorded(self, repo: str, commit: str) -> Outside | None:
        """What was recorded for the commit, or None; a record that cannot be read is made again."""
        try:
            text = (self.cache / repo / f"{commit}.json").read_text(encoding="utf-8")
            found = Outside(**json.loads(text))
            return found if found.commit == commit and isinstance(found.sizes, dict) else None
        except (OSError, ValueError, TypeError):
            return None

    @staticmethod
    def _offline() -> bool:
        from huggingface_hub import constants

        return bool(constants.HF_HUB_OFFLINE)

    @staticmethod
    @contextmanager
    def _reached(repo: str) -> Iterator[None]:
        """The errors of Hugging Face as a `HostError` that says what to do."""
        from huggingface_hub.errors import (
            GatedRepoError,
            HfHubHTTPError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )

        from tysirai.hosts.huggingface import HuggingFaceHost

        try:
            with HuggingFaceHost._reached(repo):  # a busy Hub, and one that is not reached
                yield
        except GatedRepoError as exc:
            raise OutsideError(
                f"{repo}: accept its terms on https://huggingface.co/{repo}, then log in with "
                "hf auth login"
            ) from exc
        except RevisionNotFoundError as exc:
            raise NotFoundError(f"{repo} does not have this commit") from exc
        except RepositoryNotFoundError as exc:
            raise NotFoundError(
                f"{repo} is not on Hugging Face, or it is private: hf auth login"
            ) from exc
        except HfHubHTTPError as exc:
            raise HostError(f"{repo}: Hugging Face refused: {exc}") from exc
