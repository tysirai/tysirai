"""High-level functions: load, build, evaluate, train, scan.

This release has `fetch` and `load`; the other functions come with their issues.

Names are resolved through the configured hosts, in order (`~/.tysirai/config.yaml`):

- `tysirai/CRNN-STR@v1`: a frozen version;
- `tysirai/CRNN-STR@latest`: the latest version;
- `tysirai/CRNN-STR`: the latest version, with a warning, because the result changes when a
  new version is published. The resolved version is always returned and recorded;
- `hf://org/repo` or `hf://org/repo@v1`: a Hugging Face repository in the TysirAI layout
  (version tags and `manifest.json`), from any publisher, without the configured hosts;
- `file:///path/to/folder`: a local folder, without any host.

A `rebuild` model (docs/guides/rebuild.md) publishes no weights: `rebuild_model` (`tysirai models
rebuild`) makes them once from the original files, into the local cache, and `load` reads them
from there, after checking that they belong to the published version.

A version is frozen on each host. Two hosts can still hold different files under the same
name, and the first host in order that has the version is used; `model.provenance` records
the host, the revision and the SHA-256 of every file, so a run can detect a change.

Built on: the host backends (`tysirai.hosts`) and `GraphModel.from_pretrained`.
"""

from __future__ import annotations

import json
import re
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

from tysirai.core.model import CONFIG_NAME, META_NAME, WEIGHTS_NAME, GraphModel, IntegrityError
from tysirai.core.schema import GraphDocument, load_yaml
from tysirai.hosts import resolver
from tysirai.hosts.base import FileReader, Resolved, Store
from tysirai.hosts.config import cache_dir, check_publisher
from tysirai.hosts.names import LATEST, Ref, RefError, check_version, parse_ref
from tysirai.models.cards import (
    BACKENDS,
    CARD_NAME,
    ModelCard,
    Rebuild,
    build_folder,
    build_prefix,
    folder_card,
)

__all__ = [
    "UnpinnedVersionWarning",
    "check_model_files",
    "fetch",
    "load",
    "rebuild_model",
    "rebuilt_folder",
]


class UnpinnedVersionWarning(UserWarning):
    """A name without a version was resolved to the latest version."""


def fetch(
    name: str, *, hosts: Sequence[Store] | None = None, backend: str | None = None
) -> tuple[Path, Resolved | None]:
    """Local folder of a published item, and the version it was resolved to.

    `hosts` replaces the configured hosts (for tests and scripts). The resolved version is
    `None` for a `file://` address, which has no version. Of a model with several builds, only
    `backend` is downloaded, by default the one of its card.
    """
    folder, resolved, _ = _fetch(name, hosts, backend, stacklevel=3)
    return folder, resolved


def load(
    name: str,
    *,
    hosts: Sequence[Store] | None = None,
    strict: bool = True,
    trust_code: bool = False,
    overrides: Mapping[str, Any] | None = None,
    backend: str | None = None,
) -> GraphModel:
    """Load a model by logical name or address (see the module documentation).

    The folder is fetched (and checked against the host checksums), then loaded with
    `GraphModel.from_pretrained`, which checks the model checksums and node versions. The
    model is in evaluation mode, ready to predict; call `.train()` to train it further.
    A published graph comes from its publisher: unless `trust_code=True`, only registered
    node types and plain `torch.nn` classes are allowed (`UntrustedCodeError` otherwise).
    `model.loaded_from` records the resolved name, for example `tysirai/CRNN-STR@v1`, and
    `model.provenance` the host, revision and file checksums. `overrides` changes node
    arguments, as `{"processing.keep_ratio": True}` (`GraphModel.from_pretrained`). `backend`
    names one build of a model that has several (`onnx`); without it, the default of its card
    is loaded. The `file://` address of a checkpoint of `tysirai train`
    (`<out>/checkpoints/step-<N>`) gives the model at that step.
    """
    folder, resolved, pinned = _fetch(name, hosts, backend, stacklevel=3)
    if resolved is None:
        from tysirai.train.progress import is_checkpoint, load_checkpoint_model

        if is_checkpoint(folder):
            build_prefix(None, backend)  # it has a PyTorch build only
            if overrides:
                raise ValueError("a training checkpoint has no overrides; change the final model")
            model = load_checkpoint_model(folder, trust_code=trust_code)
            model.loaded_from = pinned
            return model
    card = folder_card(folder)
    prefix = build_prefix(card, backend)
    source = folder / prefix
    if resolved is not None and check_model_files(resolved, card, backend):
        source = _rebuilt_weights(resolved, pinned, folder, backend, trust_code=trust_code)
    model = GraphModel.from_pretrained(
        source, strict=strict, trust_code=trust_code, overrides=overrides
    )
    model.loaded_from = pinned
    model.card = card
    model.backend = "torch" if card is None else card.backend(backend)
    if (folder / prefix / "generation.json").is_file():
        text = (folder / prefix / "generation.json").read_text(encoding="utf-8")
        model.generation = json.loads(text)
    if resolved is not None:
        model.provenance = {
            "name": pinned,
            "host": resolved.host,
            "revision": resolved.revision,
            "files": dict(resolved.files),
        }
        if strict and not overrides:  # a partial or changed load is not the published model
            files = {k: v for k, v in resolved.files.items() if k.startswith(prefix)}
            model.provenance["weights"] = _published_weights(model, files)
    return model


def read_graph(
    name: str, *, hosts: Sequence[Store] | None = None, backend: str | None = None
) -> GraphDocument:
    """The graph of a model by logical name or address, read without its weights (a host that
    serves whole versions only fetches them). `backend` as for `load`."""
    from tysirai.core.schema import load_document
    from tysirai.core.schema.graph import parse_raw

    ref = parse_ref(name)
    folder: Path | None = None
    if ref.kind == "file":
        assert ref.path is not None
        folder = Path(ref.path).expanduser()
    else:
        store, resolved = resolve_ref(ref, hosts)
        if isinstance(store, FileReader):
            data = read_config(store, resolved, backend)
        else:
            folder = fetch_build(store, resolved, backend)
    if folder is not None:
        data = (build_folder(folder, folder_card(folder), backend) / CONFIG_NAME).read_bytes()
    return load_document(parse_raw(data, CONFIG_NAME))


def read_config(store: FileReader, resolved: Resolved, backend: str | None = None) -> bytes:
    """`config.json` of a build of a published version. The card is read only when the files
    are not at the root."""
    nested = any(f.startswith(f"{BACKENDS}/") for f in resolved.files)
    if CONFIG_NAME in resolved.files and not nested and backend in (None, "torch"):
        return store.read_file(resolved, CONFIG_NAME)
    card = None
    if CARD_NAME in resolved.files:
        text = store.read_file(resolved, CARD_NAME).decode("utf-8")
        card = ModelCard.parse(load_yaml(text, CARD_NAME, strict=False), resolved.repo)
    return store.read_file(resolved, build_prefix(card, backend) + CONFIG_NAME)


def _published_weights(model: GraphModel, files: Mapping[str, str]) -> str:
    """The weights hash (`identity.model.weights` of a run) of the published `files` as loaded,
    so that a board can refuse a run of weights changed after loading (#470). It is computed
    once per set of files and kept in the cache."""
    import hashlib
    import json
    import os
    import uuid

    from tysirai.eval.evaluator import weights_hash

    key = hashlib.sha256(json.dumps(sorted(files.items())).encode()).hexdigest()
    file = cache_dir() / "weights" / f"{key}.txt"
    if file.is_file():
        return file.read_text(encoding="ascii").strip()
    value = weights_hash(model)
    part = file.with_name(f".{file.name}.{uuid.uuid4().hex}.tmp")
    try:  # the cache saves time only: a read-only cache does not fail the load
        file.parent.mkdir(parents=True, exist_ok=True)
        part.write_text(value + "\n", encoding="ascii")
        os.replace(part, file)
    except OSError:
        part.unlink(missing_ok=True)
    return value


def build(
    source: str | Path | Mapping[str, Any],
    *,
    slots: Mapping[str, str] | None = None,
    hosts: Sequence[Store] | None = None,
    trust_code: bool = False,
    backend: str | None = None,
) -> GraphModel:
    """A model from a graph document (a file or a mapping). Its sub-graph nodes (stacks of
    published components) are loaded with `load` and inlined, and `slots`
    fills or replaces the components named by the slots of the document. Its modules
    (`tysirai.modules`) are inlined first. A stack with components is in evaluation mode, as
    `load` gives them; a graph without components has new weights and is in training mode.
    `backend` is the build of every component, as for `load`; one that lacks it is an error.

    Unless `trust_code=True`, the document and every component may name only registered node
    types and plain `torch.nn` classes (`UntrustedCodeError` otherwise).
    """
    from tysirai.core.compose import compose
    from tysirai.core.schema import load_document
    from tysirai.modules import expand

    doc, _ = expand(load_document(source if not isinstance(source, Mapping) else dict(source)))
    return compose(
        doc,
        lambda name: load(name, hosts=hosts, trust_code=trust_code, backend=backend),
        slots=slots,
        trust_code=trust_code,
        open_document=lambda name: read_graph(name, hosts=hosts, backend=backend),
    )


def rebuilt_folder(resolved: Resolved, prefix: str = "") -> Path:
    """Where the weights of a rebuild model version are made: `<cache>/rebuilt/<host>/<org>/
    <name>/<version>`, then the `prefix` of its build (`build_prefix`)."""
    host = quote(resolved.host, safe="")  # one folder per host, without collisions
    return cache_dir() / "rebuilt" / host / resolved.repo / resolved.version / prefix


def rebuild_model(
    name: str,
    originals: Sequence[str | Path],
    *,
    hosts: Sequence[Store] | None = None,
    trust_code: bool = False,
    backend: str | None = None,
) -> Path:
    """Make the weights of a published `rebuild` model from its original files, one per source
    of its card in that order (`models.remap.rebuild`), into `rebuilt_folder`; return the
    folder. `load` then finds them."""
    from tysirai.models.remap import rebuild

    folder, resolved, _ = _fetch(name, hosts, backend, stacklevel=3)
    card = folder_card(folder)
    if resolved is None or card is None or card.build(backend).kind != "rebuild":
        raise ValueError(f"{name}: not a published rebuild model")
    out = rebuilt_folder(resolved, build_prefix(card, backend))
    rebuild(folder, list(originals), out=out, trust_code=trust_code, backend=backend)
    return out


_HUB_FILE = re.compile(
    r"https://huggingface\.co/([\w.-]+/[\w.-]+)/resolve/([0-9a-f]{40})/([\w./-]+)"
)


def _hub_originals(spec: Rebuild | None) -> list[Path] | None:
    """The original files of a rebuild model, downloaded; None unless every source with a url
    is a file of a Hugging Face repository at a commit."""
    from tysirai.hosts.pinned import fetch_hub

    if spec is None or spec.sources is None:
        return None
    sources = [s for s in spec.sources if s.url is not None]
    found = [_HUB_FILE.fullmatch(str(s.url)) for s in sources]
    if not all(found):
        return None
    return [fetch_hub(m[1], m[2], m[3], s.sha256) for m, s in zip(found, sources, strict=True) if m]


def _rebuilt_weights(
    resolved: Resolved,
    pinned: str,
    folder: Path,
    backend: str | None = None,
    *,
    trust_code: bool = False,
) -> Path:
    """The rebuilt folder of `resolved`, when its graph and metadata are the host's files; the
    weights are checked against the metadata by `GraphModel.from_pretrained`. Weights that are
    not there yet are made from the originals when these are on Hugging Face."""
    from tysirai.hosts.integrity import sha256_file
    from tysirai.models.remap import rebuild
    from tysirai.nodes.hub import MAX_BIN

    card = ModelCard.load(folder)
    prefix = build_prefix(card, backend)
    out = rebuilt_folder(resolved, prefix)
    if not (out / WEIGHTS_NAME).is_file():
        originals = _hub_originals(card.build(backend).rebuild)
        if originals is not None:
            rebuild(
                folder,
                originals,
                out=out,
                trust_code=trust_code,
                max_bytes=MAX_BIN,
                backend=backend,
            )
    if not (out / WEIGHTS_NAME).is_file():
        raise IntegrityError(
            f"{pinned} is a rebuild model: its weights are made on your machine from the "
            f"original files. Run: tysirai models rebuild {pinned} --original FILE "
            "(see the card for the files and where to download them)"
        )
    for name in (CONFIG_NAME, META_NAME):
        path = out / name
        if not path.is_file() or sha256_file(path) != resolved.files[prefix + name]:
            raise IntegrityError(
                f"{pinned}: the rebuilt {name} in {out} is not the published one; "
                f"run tysirai models rebuild {pinned} again"
            )
    return out


def check_model_files(
    resolved: Resolved, card: ModelCard | None = None, backend: str | None = None
) -> bool:
    """Require the host manifest to list every file a model reads (host checksums cover them).
    True for a `rebuild` model, which publishes no weights: they are made on this machine."""
    prefix = build_prefix(card, backend)
    rebuilt = (
        card is not None
        and prefix + WEIGHTS_NAME not in resolved.files
        and card.build(backend).kind == "rebuild"
    )
    needed = {CONFIG_NAME, META_NAME} | (set() if rebuilt else {WEIGHTS_NAME})
    missing = {prefix + name for name in needed} - set(resolved.files)
    if missing:
        raise IntegrityError(
            f"{resolved.repo}@{resolved.version}: the host manifest does not list {sorted(missing)}"
        )
    return rebuilt


def resolve_ref(ref: Ref, hosts: Sequence[Store] | None = None) -> tuple[Store, Resolved]:
    """The store and version of a hosted reference: an explicit `hf://` address has its own
    host, a logical name is looked up in the configured hosts."""
    store: Store
    if ref.kind == "hf":
        from tysirai.hosts.huggingface import HuggingFaceHost

        if ref.version is not None and ref.version != LATEST:
            try:
                check_version(ref.version)
            except RefError:
                raise RefError(
                    f"{ref}: only version tags ('v1', 'v2', ...) of repositories published "
                    "by TysirAI can be loaded, not other revisions"
                ) from None
        assert ref.org is not None
        check_publisher(ref.org, str(ref))
        # Explicit addresses have their own cache, apart from the configured hosts.
        cache = cache_dir() / "addresses" / "hf"
        store = HuggingFaceHost(f"hf://{ref.org}", ref.org, cache=cache)
        return store, store.resolve(ref.repo, ref.version)
    stores = list(hosts) if hosts is not None else resolver.open_hosts()
    return resolver.resolve(ref.repo, ref.version, stores)


def fetch_build(store: Store, resolved: Resolved, backend: str | None = None) -> Path:
    """Local folder of a model version with the files that its builds share and those of one
    build (default: the one of its card)."""
    shared = [f for f in resolved.files if not f.startswith(f"{BACKENDS}/")]
    if len(shared) == len(resolved.files):
        folder = store.fetch(resolved)
        if backend is not None:  # refuses a build that the model does not have
            build_prefix(folder_card(folder), backend)
        return folder
    card = folder_card(store.fetch(resolved, shared))
    prefix = build_prefix(card, backend)
    return store.fetch(resolved, [*shared, *(f for f in resolved.files if f.startswith(prefix))])


def _fetch(
    name: str, hosts: Sequence[Store] | None, backend: str | None = None, *, stacklevel: int
) -> tuple[Path, Resolved | None, str]:
    """Folder, resolved version, and the pinned name (`org/name@v1`, `hf://org/name@v1`)."""
    ref = parse_ref(name)
    if ref.kind == "file":
        assert ref.path is not None
        folder = Path(ref.path).expanduser()
        if not folder.is_dir():
            raise FileNotFoundError(f"{name}: {folder} is not a folder")
        return folder, None, f"file://{folder}"
    store, resolved = resolve_ref(ref, hosts)
    pinned = str(ref.with_version(resolved.version))
    if ref.version is None:
        warnings.warn(
            f"{name} has no version; using the latest, {pinned}. "
            f"Write {pinned} to get this version again when a newer one is published.",
            UnpinnedVersionWarning,
            stacklevel=stacklevel,
        )
    return fetch_build(store, resolved, backend), resolved, pinned
