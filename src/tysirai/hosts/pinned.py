"""Single files of a GitHub or Hugging Face repository at a pinned commit, checked against
their SHA-256.

Packs reach GitHub only through `fetch_pinned` (model files such as YuNet, split files of
published benchmarks); `fetch_url` gets a release file at another `https` address (the
pretrained weights of a recipe `init`). A file is downloaded once into the cache; its bytes
are checked before they enter the cache and again when they are read from it. A cached file
that no longer matches is downloaded again and replaced in one step (`os.replace`), so a
reader never sees it missing.

A file that is not in the cache is looked for in the folders of the user (`weights` of
`config.yaml`) before its address: at `<folder>/<owner>/<name>/<path>`, which is what
`hf download owner/name --local-dir <folder>/owner/name` writes, and for `fetch_url` at
`<folder>/<file name>`. It is read there, not copied, and only with the right SHA-256.

Built on: urllib, hashlib, huggingface_hub.
"""

from __future__ import annotations

import contextlib
import hashlib
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import warnings
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import Any

from tysirai.files import replace
from tysirai.hosts.base import HostError, NotFoundError
from tysirai.hosts.config import cache_dir, weight_folders
from tysirai.hosts.integrity import IntegrityError, check_relative
from tysirai.hosts.names import redact

__all__ = [
    "fetch_hub",
    "fetch_pinned",
    "fetch_url",
    "hub_file",
    "needs_download",
    "no_downloads",
    "refuse_offline",
]

_REPOSITORY = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_MAX_URL_BYTES = (
    64 * 2**30
)  # shortcut: one cap for every URL file, raise it for a larger checkpoint


_offline = False
from_folders: set[str] = set()
"""The files that this process read from a folder of the user, by their public names."""


@contextlib.contextmanager
def no_downloads() -> Iterator[None]:
    """Read every file from the caches: one that is not there is an error, as with
    `HF_HUB_OFFLINE=1`. For the whole process, so not for a server."""
    global _offline
    from huggingface_hub import constants

    before = _offline, constants.HF_HUB_OFFLINE
    _offline = constants.HF_HUB_OFFLINE = True
    try:
        yield
    finally:
        _offline, constants.HF_HUB_OFFLINE = before


def offline_note() -> str:
    """Why only the cached versions are seen, for an error of the offline mode."""
    why = "this check downloads nothing" if _offline else "HF_HUB_OFFLINE=1 is set"
    return f"; {why}, so only the cached versions are seen"


def refuse_offline(name: str) -> None:
    """Raise `HostError` inside `no_downloads`: `name` would be downloaded."""
    if _offline:
        raise HostError(f"{name} is not in the cache, and this check downloads nothing")


def needs_download(exc: BaseException) -> bool:
    """Whether a library of Hugging Face raised `exc` because a file is not in its cache and it
    may not, or cannot, be downloaded."""
    from huggingface_hub.errors import LocalEntryNotFoundError, OfflineModeIsEnabled

    return isinstance(exc, LocalEntryNotFoundError | OfflineModeIsEnabled)


class _HttpsOnly(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only to another `https` address."""

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Any:
        if not newurl.startswith("https://"):
            raise urllib.error.HTTPError(
                newurl, code, f"redirect to a non-https address: {redact(newurl)}", headers, fp
            )
        fp.close()  # the stdlib then reads the redirect body whole; a closed one reads b""
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _open(url: str, attempts: int = 3) -> Any:
    """The answer of `url`; a busy server (HTTP 429 or 5xx) is asked again after 2 s, then 4 s."""
    opener = urllib.request.build_opener(_HttpsOnly)
    for attempt in range(attempts):
        try:
            return opener.open(url, timeout=60)
        except urllib.error.HTTPError as exc:
            if attempt == attempts - 1 or not (exc.code == 429 or exc.code >= 500):
                raise
        time.sleep(2 ** (attempt + 1))
    raise AssertionError("unreachable")


def _save(url: str, target: Path, sha256: str, name: str) -> Path:
    """Put the file at `url` in place as `target`, in one step. It is streamed and hashed on the
    way, up to 64 GiB; redirects stay on `https`."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    digest, size = hashlib.sha256(), 0
    try:
        with _open(url) as response, tmp.open("wb") as out:
            while chunk := response.read(2**20):
                size += len(chunk)
                if size > _MAX_URL_BYTES:
                    raise ValueError(f"{url} is larger than {_MAX_URL_BYTES} bytes")
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != sha256:
            raise ValueError(f"{name} does not match its SHA-256")
        replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
    return target


def _digest(path: Path) -> str:
    with path.open("rb") as file:  # in chunks: a checkpoint may not fit in memory
        return hashlib.file_digest(file, "sha256").hexdigest()


def _in_folders(rel: str, sha256: str, name: str) -> Path | None:
    """The file `rel` of the first folder of the user that has it with this SHA-256."""
    for folder in weight_folders():
        file = folder / rel
        if not file.is_file():
            continue
        if _digest(file) == sha256:
            from_folders.add(name)
            return file
        warnings.warn(f"{file} is not used: it does not have the SHA-256 of {name}", stacklevel=3)
    return None


@contextlib.contextmanager
def _last_source(rel: str, url: str, sha256: str) -> Iterator[None]:
    """Say where a file was looked for when its address, the last source, does not give it."""
    try:
        yield
    except (OSError, HostError) as exc:
        tried = [str(folder / rel) for folder in weight_folders()]
        code = getattr(exc, "code", None) or getattr(
            getattr(exc, "response", None), "status_code", None
        )
        # an address that refuses or does not have the file: to try again does not help
        raise (NotFoundError if code in (401, 403, 404) else HostError)(
            f"{url} cannot be read: {exc}\nLooked for in "
            f"{', '.join(['the cache', *tried, 'its address'])}. A copy of the file with the "
            f"SHA-256 {sha256} can be used from a folder of `weights` in config.yaml, as {rel}"
        ) from exc


def fetch_pinned(repository: str, revision: str, path: str, sha256: str) -> Path:
    """A file of a GitHub repository at a commit, downloaded once into the cache and checked
    against its SHA-256 (also when it is read from the cache)."""
    if not _COMMIT.match(revision):
        raise ValueError(f"revision must be a full commit SHA, got {revision!r}")
    if not _SHA256.match(sha256):
        raise ValueError(f"sha256 must be 64 hex characters, got {sha256!r}")
    if not _REPOSITORY.match(repository):
        raise ValueError(f"repository must be 'owner/name', got {repository!r}")
    try:  # the file stays inside the cache folder of the commit
        check_relative(repository)
        check_relative(path)
    except IntegrityError as exc:
        raise ValueError(f"{repository}/{path}: {exc}") from None
    target = cache_dir() / "external" / repository / revision / path
    if target.is_file() and _digest(target) == sha256:
        return target
    name, rel = f"{repository}@{revision}/{path}", f"{repository}/{path}"
    if found := _in_folders(rel, sha256, name):
        return found
    url = f"https://github.com/{repository}/raw/{revision}/{path}"
    with _last_source(rel, url, sha256):
        refuse_offline(rel)
        return _save(url, target, sha256, name)


def fetch_url(url: str, sha256: str) -> Path:
    """A file at an `https` URL (the release files of torchvision, for example), downloaded
    once into the cache under its SHA-256 and checked against it (also when it is read from
    the cache). The URL has no query, fragment or user part; redirects stay on `https`; the
    download is streamed and hashed on the way, up to 64 GiB."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError(f"url must start with https://, got {redact(url)!r}")
    if parts.query or parts.fragment or parts.username or parts.password:
        raise ValueError(f"url must have no query, fragment or user part, got {redact(url)!r}")
    if not _SHA256.match(sha256):
        raise ValueError(f"sha256 must be 64 hex characters, got {sha256!r}")
    name = PurePosixPath(urllib.parse.unquote(parts.path)).name
    try:
        check_relative(name)
    except IntegrityError as exc:
        raise ValueError(f"{url}: {exc}") from None
    target = cache_dir() / "external" / "url" / sha256 / name
    if target.is_file() and _digest(target) == sha256:
        return target
    if found := _in_folders(name, sha256, url):
        return found
    with _last_source(name, url, sha256):
        refuse_offline(url)
        return _save(url, target, sha256, url)


def fetch_hub(repository: str, revision: str, path: str, sha256: str) -> Path:
    """A file of a Hugging Face model repository at a commit (cached by `huggingface_hub`),
    checked against its SHA-256 each time it is read."""
    from huggingface_hub import hf_hub_download, hf_hub_url, try_to_load_from_cache

    if not _COMMIT.match(revision):
        raise ValueError(f"revision must be a full commit SHA, got {revision!r}")
    if not _SHA256.match(sha256):
        raise ValueError(f"sha256 must be 64 hex characters, got {sha256!r}")
    name, rel = f"{repository}@{revision}/{path}", f"{repository}/{path}"
    if weight_folders():
        try:
            check_relative(rel)
        except IntegrityError as exc:
            raise ValueError(f"{rel}: {exc}") from None
        cached = try_to_load_from_cache(repository, path, revision=revision)
        if isinstance(cached, str) and _digest(Path(cached)) == sha256:
            return Path(cached)
        if found := _in_folders(rel, sha256, name):
            return found
    with _last_source(rel, hf_hub_url(repository, path, revision=revision), sha256):
        local = Path(hf_hub_download(repository, path, revision=revision))
    if _digest(local) != sha256:
        raise ValueError(f"{name} does not match its SHA-256")
    return local


def hub_file(repository: str, revision: str, path: str, *, dataset: bool = False) -> Path:
    """A file of a Hugging Face repository at a revision, for one without a known SHA-256; use
    `fetch_hub` where there is one. `dataset`: the repository is a dataset."""
    from huggingface_hub import hf_hub_download

    if dataset:
        return Path(hf_hub_download(repository, path, revision=revision, repo_type="dataset"))
    return Path(hf_hub_download(repository, path, revision=revision))
