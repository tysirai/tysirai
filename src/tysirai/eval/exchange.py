"""A protocol of a `protocols.yaml` as one zip file, to give it to somebody else.

The zip is a small catalog: the protocol with what it extends, the card with its list of files,
the benchmark that divides the samples, and the graph of a made field. `export.json` names every
file with its SHA-256. It has no data and no code. The codes of a card with hidden names are in
it, and the names of a card with readable names, so `export` can be asked what it would write.

`import_protocol` reads the zip as a file of a stranger: only the files that `export.json` names,
of known types and of a limited size. It writes them into a folder of their own,
`<home>/protocols/<org>/<dataset>/<protocol>/`, and never changes a catalog. The other person scans
their own copy of the data and gets the same samples.

Built on: zipfile, pydantic, PyYAML.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import shutil
import tempfile
import zipfile
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tysirai.catalog.cards import CARD_FILE, CardError
from tysirai.catalog.derived import bases, closure
from tysirai.catalog.protocols import (
    PROTOCOLS_FILE,
    ProtocolFileError,
    ProtocolSource,
    label_sources,
    needed,
    read_benchmark,
)
from tysirai.catalog.tiers import CatalogError, find_card, imports_folder
from tysirai.eval.protocol import (
    Protocol,
    ProtocolError,
    entry_groups,
    find_source,
    protocol_of,
    split_fields,
)
from tysirai.files import replace
from tysirai.hosts.integrity import IntegrityError, check_relative
from tysirai.runs.plugins import plugins
from tysirai.runs.store import canonical_hash

__all__ = ["ExchangeError", "Export", "import_protocol", "read_export", "write_export"]

MANIFEST = "export.json"
LIMIT = 512 * 2**20
"""The most bytes that an export can have after it is unpacked."""
FILES = 200
_BROKEN = (OSError, zipfile.BadZipFile, zlib.error, EOFError, NotImplementedError, RuntimeError)
_TYPES = (".yaml", ".json", ".tsv", ".tsv.gz")
_PART = r"[A-Za-z0-9][A-Za-z0-9._-]*"


class ExchangeError(ValueError):
    """A protocol that cannot be exported, or a file that cannot be imported."""


class Manifest(BaseModel):
    """`export.json`."""

    model_config = ConfigDict(extra="forbid")

    export: Literal["protocol-export/1"]
    protocol: str = Field(pattern=rf"^{_PART}/{_PART}/{_PART}@v\d+$")
    dataset: str = Field(pattern=rf"^{_PART}/{_PART}@{_PART}$")
    identity: str
    """The hash of what the protocol measures; the other person must get the same."""
    tysirai: str
    """The version that wrote the file."""
    requires: list[str] = Field(default_factory=list)
    """The metrics that packages of other people give, and the Python files with functions; an
    import never installs or runs them."""
    files: dict[str, str]


@dataclass(frozen=True)
class Export:
    manifest: Manifest
    files: dict[str, bytes]
    source: ProtocolSource
    protocols: list[Protocol]
    """One, or one for each label."""

    def about(self) -> dict[str, Any]:
        """What is inside, for a person."""
        card, prefix = self.source.found.card, self.protocols[0].prefix
        assert card.files is not None
        return {
            "protocol": self.manifest.protocol,
            "dataset": self.manifest.dataset,
            "license": card.license.name,
            "names": card.files.names,
            "test_sets": {name: len(codes) for name, codes in needed(self.source).items()},
            "metrics": list(dict.fromkeys(m for p in self.protocols for m in p.metrics)),
            "requires": self.manifest.requires,
            "model": None if prefix is None else prefix.model,
            "files": {name: len(data) for name, data in self.files.items()},
        }


def write_export(name: str, out: Path | None = None, catalogs: list[Path] | None = None) -> Export:
    """The export of the protocol `name` (`org/dataset/age@v2`, or the YAML file of an own one),
    written to the file `out` when it is given. A file that exists is not replaced."""
    from tysirai import __version__

    if out is not None and out.exists():
        raise ExchangeError(f"{out} exists")
    source = find_source(name, catalogs)
    if source is None:
        raise ExchangeError(
            f"{name}: no protocols.yaml of a dataset has it, and only such a protocol is exported"
        )
    protocols = [protocol_of(one) for one in label_sources(source)]
    card = source.found.card
    assert card.files is not None
    folder, short = source.found.folder, card.short_name
    lists = [item.files.list for item in card.alternatives.values() if item.files is not None]
    beside = (CARD_FILE, card.files.tree, card.files.list, *lists)
    paths = {f"{short}/{rel}": folder / rel for rel in beside}
    models, derived = split_fields(source)
    first = bases(_used(source), derived) & models.keys()
    made = closure([*_used(source), *(models[key].source for key in first)], derived)
    used = {
        key: source.fields[key]
        for key in dict.fromkeys([*_used(source), *bases(_used(source), derived)])
        if key in models
    }
    for key in used:
        graph = models[key]
        if graph.path is not None:  # it can be one that several datasets share
            paths[f"{short}/{graph.prefix.graph}"] = graph.path
    refs = [source.entry["data"].get("benchmark"), *(v.splits for v in card.same_samples.values())]
    for ref in dict.fromkeys(ref for ref in refs if ref):
        spec, _, path = read_benchmark(source.found, ref)
        names = [path.name, spec.parts.file, *([spec.exclude.file] if spec.exclude else [])]
        base = Path(f"benchmarks/{spec.name}").parent.as_posix()
        paths |= {f"{base}/{rel}": path.parent / rel for rel in names}
    # a Python file is named with its hash, never inside
    used |= {key: spec.content() | {"when": spec.when} for key, spec in made.items()}
    code = [f"{s.apply} (SHA-256 {s.sha256[:12]})" for s in made.values() if s.apply and s.sha256]
    entry = {key: value for key, value in source.entry.items() if key != "old_names"}
    text = {
        "protocols": "protocols/1",
        "dataset": f"{card.name}@{card.version}",
        **({"fields": used} if used else {}),
        source.name.rpartition("/")[2]: entry,
    }
    files = {name: path.read_bytes() for name, path in paths.items()}
    files[f"{short}/{PROTOCOLS_FILE}"] = yaml.safe_dump(
        text, sort_keys=False, allow_unicode=True
    ).encode()
    manifest = Manifest(
        export="protocol-export/1",
        protocol=source.name,
        dataset=f"{card.name}@{card.version}",
        identity=_identity(protocols),
        tysirai=__version__,
        requires=[
            metric
            for package in plugins((), [(p.family, m) for p in protocols for m in p.metrics])
            for metric in package["metrics"]
        ]
        + code,
        files={name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    )
    _check(manifest, files)  # what this writes, the other person can read
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        part = out.with_name(out.name + ".part")
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(MANIFEST, manifest.model_dump_json(indent=2))
            for name, data in files.items():
                z.writestr(name, data)
        replace(part, out)
    return Export(manifest, files, source, protocols)


def _identity(protocols: list[Protocol]) -> str:
    each = [p.identity() for p in protocols]
    return canonical_hash(each[0] if len(each) == 1 else each)


def _used(source: ProtocolSource) -> list[str]:
    """Every field that the protocol names."""
    if isinstance(source.entry.get("target"), dict):
        return list(dict.fromkeys(n for one in label_sources(source) for n in _used(one)))
    entry = source.entry
    by = (entry.get("score") or {}).get("by") or []
    labels = [entry.get("target"), entry.get("target_std"), *by, *entry_groups(entry)]
    where = (entry.get("data") or {}).get("where") or {}
    return [str(n) for n in [*(entry.get("inputs") or {}).values(), *labels, *where] if n]


def _check(manifest: Manifest, files: dict[str, bytes]) -> None:
    short = manifest.dataset.partition("@")[0].partition("/")[2]
    if not manifest.protocol.startswith(manifest.dataset.partition("@")[0] + "/"):
        raise ExchangeError(f"{manifest.protocol} is not a protocol of {manifest.dataset}")
    size = 0
    for name, data in files.items():
        try:
            check_relative(name)
        except IntegrityError as exc:
            raise ExchangeError(str(exc)) from None
        if ":" in name or not name.startswith((f"{short}/", "benchmarks/")):
            raise ExchangeError(f"{name}: not a file of an export of {manifest.dataset}")
        if not name.endswith(_TYPES):
            raise ExchangeError(f"{name}: an export has only {', '.join(_TYPES)} files")
        if hashlib.sha256(data).hexdigest() != manifest.files.get(name):
            raise ExchangeError(f"{name} does not match its SHA-256")
        size += len(data)
        if name.endswith(".gz"):  # a small file can hold very much
            try:
                with gzip.open(io.BytesIO(data)) as z:
                    while block := z.read(2**20):
                        size += len(block)
                        if size > LIMIT:
                            break
            except (OSError, EOFError, zlib.error) as exc:
                raise ExchangeError(f"{name}: {exc}") from None
        if size > LIMIT:
            raise ExchangeError(f"the files have more than {LIMIT >> 20} MB")


def read_export(path: Path) -> tuple[Manifest, dict[str, bytes]]:
    """The files of an export, checked against its `export.json`; writes nothing."""
    try:
        with zipfile.ZipFile(path) as z:
            items = z.infolist()
            names = [item.filename for item in items]
            if len(set(names)) < len(names) or len(names) > FILES or MANIFEST not in names:
                raise ExchangeError(f"{path} is not an export of a protocol")
            if sum(item.file_size for item in items) > LIMIT:
                raise ExchangeError(f"{path}: the files have more than {LIMIT >> 20} MB")
            data = {name: z.read(name) for name in names}
    except _BROKEN as e:
        raise ExchangeError(f"cannot read {path}: {e}") from None
    try:
        manifest = Manifest.model_validate_json(data.pop(MANIFEST))
    except ValidationError as exc:
        raise ExchangeError(f"{path}: {MANIFEST}: {exc}") from None
    if set(data) != set(manifest.files):
        raise ExchangeError(f"{path}: its files are not those that {MANIFEST} names")
    _check(manifest, data)
    return manifest, data


def import_protocol(path: Path) -> tuple[Export, Path | None]:
    """Read the export `path` into the folder of imported protocols. Gives the export and its
    folder, None when the same protocol is known already. Another protocol, card or benchmark
    with the same name is an error."""
    manifest, files = read_export(path)
    root = imports_folder()
    root.mkdir(parents=True, exist_ok=True)
    draft = Path(tempfile.mkdtemp(prefix=".import-", dir=root))
    try:
        for name, data in files.items():
            target = draft / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        export = Export(manifest, files, *_loaded(manifest, draft))
        if _known(export):
            return export, None
        folder = root / manifest.protocol
        if folder.exists():
            raise ExchangeError(f"{folder} exists, and it is not a protocol that can be read")
        folder.parent.mkdir(parents=True, exist_ok=True)
        replace(draft, folder)
    finally:
        shutil.rmtree(draft, ignore_errors=True)
    return Export(manifest, files, *_loaded(manifest, folder)), folder


def _loaded(manifest: Manifest, folder: Path) -> tuple[ProtocolSource, list[Protocol]]:
    """The protocol of an unpacked export, which must be the one that was exported."""
    try:
        source = find_source(manifest.protocol, [folder])
        if source is None or source.found.catalog != folder:
            raise ExchangeError(f"the export has no protocol {manifest.protocol}")
        protocols = [protocol_of(one) for one in label_sources(source)]
        needed(source)
    except (CardError, CatalogError, ProtocolError, ProtocolFileError) as exc:
        text = str(exc).replace(str(folder), "export")
        if manifest.requires:
            text += f" (it needs {', '.join(manifest.requires)})"
        raise ExchangeError(
            f"{manifest.protocol}, exported with tysirai {manifest.tysirai}: {text}"
        ) from None
    if _identity(protocols) != manifest.identity:
        raise ExchangeError(
            f"{manifest.protocol} does not measure here what it did where it was exported "
            f"(tysirai {manifest.tysirai})"
        )
    return source, protocols


def _known(export: Export) -> bool:
    """Whether the same protocol is known here. Raises when a name has another content here."""
    manifest, card = export.manifest, export.source.found.card

    def look(action: Callable[[], Any]) -> Any:
        try:
            return action()
        except (CatalogError, ProtocolError, ProtocolFileError):
            return None  # not known here

    here = look(lambda: find_card(manifest.dataset))
    if here is None:
        return False
    if canonical_hash(here.card.model_dump(mode="json")) != canonical_hash(
        card.model_dump(mode="json")
    ):
        raise ExchangeError(f"another card of {manifest.dataset} is in {here.catalog}")
    refs = {export.source.entry["data"].get("benchmark")} - {None}
    refs |= {v.splits for v in card.same_samples.values() if v.splits}
    for ref in sorted(refs):
        mine = look(partial(read_benchmark, here, ref))
        if mine is not None and mine[0] != read_benchmark(export.source.found, ref)[0]:
            raise ExchangeError(f"another benchmark {ref} is in {mine[2]}")
    known = look(lambda: find_source(manifest.protocol))
    protocols = look(lambda: [protocol_of(one) for one in label_sources(known)]) if known else None
    if protocols is None:
        return False
    if _identity(protocols) != manifest.identity:
        raise ExchangeError(f"another protocol {manifest.protocol} is known here")
    return True
