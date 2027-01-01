"""Model cards: `tysirai_card.yaml`, the source of truth of every published model.

A card states what a model is (name, version, kind, task), what it expects and returns
(interface), its place in the taxonomy (record), where it comes from (lineage), under which
terms (licenses), which files it has (SHA-256 of each) and how its port is checked (fidelity).
Host cards, such as the Hugging Face `README.md`, are generated from it.

The interface and the taxonomy record are generated from the graph and never written by hand;
`check_card` reports every disagreement between the card, the graph and the files of the model
folder.

Built on: pydantic, pyyaml.
"""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from tysirai.core.graph import Graph, GraphError
from tysirai.core.model import CONFIG_NAME, WEIGHTS_NAME, graph_slots, untrusted_types
from tysirai.core.schema import SchemaError, load_document, load_yaml
from tysirai.core.taxonomy import TaxonomyError, TaxonomyRecord, taxonomy_record
from tysirai.hosts.integrity import (
    DRAFT_NAME,
    HOST_MANIFEST,
    IntegrityError,
    check_relative,
    manifest,
)
from tysirai.hosts.names import RefError, check_version, parse_ref
from tysirai.models.fidelity import EXPECTED, EXPECTED_JSON, INPUTS
from tysirai.models.remap import RemapError, WeightMap

CARD_NAME = "tysirai_card.yaml"
CARD_SCHEMA: Literal["model-card/3"] = "model-card/3"
"""`model-card/3` adds the taxonomy record; `model-card/2` added `model_type` and `external`.
Older cards are read as `/3` (`migrate_card`)."""
BUILDS_SCHEMA: Literal["model-card/4"] = "model-card/4"
"""The card of a model with its builds under `backends/`; a model with its files at the root of
the folder keeps `model-card/3`, and is read as one PyTorch build (`ModelCard.build`)."""
BACKENDS = "backends"
"""The folder of the builds: `backends/torch/`, `backends/onnx/`."""
Backend = Literal["torch", "jax", "tensorflow", "keras", "onnx", "tflite"]
"""The program that runs a build, which is also the name of its folder."""
CITATION_NEEDED = "[CITATION NEEDED]"
"""Placeholder for a reference that has not been checked yet."""

NOT_MODEL_FILES = frozenset({CARD_NAME, DRAFT_NAME, HOST_MANIFEST, "README.md"})
"""The card and its draft, the record of a host version, and the host README, which is generated
from the card."""
_SHA256 = re.compile(r"[0-9a-f]{64}")
NonEmpty = Annotated[str, Field(min_length=1)]
Line = Annotated[str, Field(pattern=r"^[^\r\n]*\S[^\r\n]*$")]
"""One line of plain text, not blank."""


class CardError(ValueError):
    """A card is invalid or disagrees with its graph or files; `errors` lists every problem."""

    def __init__(self, errors: list[str], source: str | None = None) -> None:
        self.errors = errors
        where = f"{source}: " if source else ""
        super().__init__(where + "; ".join(errors))


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Interface(_Strict):
    """Public inputs, outputs and parameters, as the graph declares them."""

    inputs: dict[str, str] = Field(default_factory=dict)
    """Input name to its type, for example `{"x": "features"}`."""
    outputs: dict[str, str] = Field(default_factory=dict)
    """Output name to its port type, for example `{"cls:probs": "Tensor(B, C) [cls.probs]"}`."""
    params: dict[str, str] = Field(default_factory=dict)
    """Public parameter to the node argument it sets: `{"classes": "head.num_classes"}`."""

    @classmethod
    def from_graph(cls, graph: Graph) -> Interface:
        """The interface of a graph, built without any node or weight."""
        slots = graph_slots(graph)
        return cls(
            inputs={s.name: s.type for s in slots if s.kind == "In"},
            outputs={s.name: s.type for s in slots if s.kind == "Out"},
            params=dict(graph.document.params),
        )


class TrainingData(_Strict):
    """One dataset used to train the model."""

    dataset: NonEmpty
    role: Literal["train", "validation", "pretrain", "finetune"] = "train"
    version: str | None = None
    benchmark: NonEmpty | None = None
    """The benchmark whose part the model was trained on, for example
    `isic/isic2018-official@v1`; the evaluator refuses a test on these samples."""
    part: NonEmpty | None = None
    """The part of the benchmark, for example `train`; needs `benchmark`."""
    fold: int | None = Field(default=None, ge=0)
    """The fold of the benchmark; absent for fold 0."""

    @model_validator(mode="after")
    def _benchmark_part(self) -> TrainingData:
        if (self.benchmark is None) != (self.part is None):
            raise ValueError("give benchmark and part together")
        return self


class Comparison(_Strict):
    """The outputs of a port against those of the original code on the same inputs, made once
    before the version is published; or `not_compared`, the reason why there is none."""

    script: Line | None = None
    """The script that made the comparison, for example `scripts/cxr_xrv_original.py`."""
    commit: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")] | None = None
    """Commit of the repository of the script."""
    original: Line | None = None
    """The original code that ran and its version, for example `torchxrayvision 1.5.7`."""
    inputs: Line | None = None
    """How many inputs and which, for example `the 8 images of the fidelity set`."""
    max_difference: dict[NonEmpty, Annotated[float, Field(ge=0, allow_inf_nan=False)]] | None = None
    """Output name to its largest absolute difference; for an output that is text, the share of
    the inputs whose text differs."""
    not_compared: Line | None = None

    @model_validator(mode="after")
    def _all_or_reason(self) -> Comparison:
        parts = (self.script, self.commit, self.original, self.inputs, self.max_difference)
        given = [bool(p) for p in parts]
        if any(given) if self.not_compared is not None else not all(given):
            raise ValueError(
                "give script, commit, original, inputs and max_difference, or only not_compared"
            )
        return self


class Lineage(_Strict):
    """Where the model comes from. Unknown references stay `[CITATION NEEDED]`."""

    paper: NonEmpty = CITATION_NEEDED
    original_code: str | None = None
    """URL of the original code, if any."""
    original_weights: str | None = None
    """URL of the original weights, if any."""
    comparison: Comparison | None = None
    """The check of the port against the original code; absent when it was not recorded."""
    training_data: list[TrainingData] | Literal["undisclosed"] = "undisclosed"


class Licenses(_Strict):
    """Licenses of the code, the weights and the training data, stated separately.

    Every field is required: use an SPDX identifier, a short name, or `unknown`.
    """

    code: NonEmpty
    weights: NonEmpty
    training_data: NonEmpty


class Tolerance(_Strict):
    """Allowed difference between our outputs and the reference outputs."""

    atol: float = Field(default=0.0, ge=0)
    rtol: float = Field(default=0.0, ge=0)


class Fidelity(_Strict):
    """Pointer to the fidelity set (inputs and reference outputs) and its tolerances."""

    set: NonEmpty
    """Folder of the fidelity set, relative to the model folder."""
    tolerances: dict[str, Tolerance] = Field(min_length=1)
    """Output name to its tolerance."""


class Source(_Strict):
    """One original checkpoint file: its official source, its SHA-256 and a name prefix."""

    url: NonEmpty | None = None
    """The official source. A file of a Hugging Face repository at a full commit SHA
    (`https://huggingface.co/<org>/<name>/resolve/<commit>/<file>`) is downloaded by `load`."""
    file: NonEmpty | None = None
    """A file of the model folder instead of `url`: the parts trained by the publisher, such as
    the head of a probe."""
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    prefix: NonEmpty | None = None
    """Prepended to every tensor name of this file before the weight map runs (`M0.`), so
    that files with the same tensor names do not collide."""
    module: bool | None = None
    """`true` when the file pickles a whole `torch.nn.Module`: its state dict is read without
    running its classes (`models.safety`, `module=True`). Left out otherwise."""

    @model_validator(mode="after")
    def _one_place(self) -> Source:
        if (self.url is None) == (self.file is None):
            raise ValueError("a source has a url or a file")
        return self


class Rebuild(_Strict):
    """How a `rebuild` model produces its weights locally.

    `remap`: convert the original checkpoint files `sources` (one or more, in this order) with
    the weight map `map`, a file of the model folder (`models.remap`). `remake`: train from the
    recipe `recipe`; declared here, run by the trainer.
    """

    method: Literal["remap", "remake"]
    sources: list[Source] | None = Field(default=None, min_length=1)
    map: NonEmpty | None = None
    recipe: NonEmpty | None = None

    @model_validator(mode="after")
    def _check(self) -> Rebuild:
        if self.method == "remap" and (self.sources is None or self.map is None):
            raise ValueError("remap needs sources and map")
        if self.method == "remake" and self.recipe is None:
            raise ValueError("remake needs recipe")
        return self


ModelType = Literal["classical", "specialized", "foundation", "vlm", "llm", "generalist", "hybrid"]
"""Values of the `model_type` facet: classical, a model of one task,
a foundation model, a vision-language model, a language model, a generalist model, or a model
with classical and deep parts."""


class ExternalModel(_Strict):
    """A model that an `external` node of the graph loads from its own repository."""

    repository: NonEmpty
    """Repository id on its host, for example `Qwen/Qwen2.5-VL-7B-Instruct`."""
    revision: Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
    """Full commit SHA: the only revision that fixes the files."""
    license: NonEmpty
    """License of the weights of that repository."""


class NoLayers(_Strict):
    """Why a build has no list of its layers (`layers.json`)."""

    made: Literal[False] = False
    reason: Line


class Build(_Strict):
    """One build of a model: the same weights for one framework or format."""

    kind: Literal["hosted", "rebuild"]
    """`hosted`: the weights are in the repository. `rebuild`: they are produced locally."""
    made_from: Backend | None = None
    """The build that this one was converted from."""
    files: dict[str, str] = Field(default_factory=dict)
    """SHA-256 of the files in the folder of the build, by their path in it."""
    rebuild: Rebuild | None = None
    """Required for a `rebuild` build, absent for a `hosted` one. Its files are those of `files`."""
    max_abs_diff: dict[NonEmpty, Annotated[float, Field(ge=0, allow_inf_nan=False)]] | None = None
    """Output of the converted network to its largest difference on the fidelity set."""
    layers: NoLayers | None = None
    """Only for a build whose list of layers could not be made."""


class ModelCard(_Strict):
    """The card of one published model version."""

    card: Literal["model-card/3", "model-card/4"] = CARD_SCHEMA
    name: NonEmpty
    """Logical name `org/name`."""
    version: NonEmpty
    """Frozen version `v1`, `v2`, ..."""
    kind: Literal["hosted", "rebuild"] | None = None
    """`model-card/3`: as in `Build`. Read it with `build()`, which knows both formats."""
    default_backend: Backend | None = None
    """`model-card/4`: the build that is loaded when none is named, and that a board ranks."""
    backends: dict[Backend, Build] | None = None
    """`model-card/4`: the builds, each in `backends/<name>/`."""
    task: NonEmpty
    interface: Interface
    lineage: Lineage = Field(default_factory=Lineage)
    licenses: Licenses
    files: dict[str, str] = Field(default_factory=dict)
    """SHA-256 of every model file: not the card, the host `manifest.json` or `README.md`. In
    `model-card/4` only the files that the builds share; `all_files` has the others too."""
    fidelity: Fidelity | None = None
    taxonomy: TaxonomyRecord | None = None
    """The taxonomy record, derived from the graph. Absent in a card read from `model-card/2`
    or older: `check_card` derives it."""
    blueprint_note: Line | None = None
    """Why the model does not fit the blueprint of its task, when it does not: a model that does
    not fit is allowed and marked, never hidden."""
    model_type: ModelType = "specialized"
    """The `model_type` facet of the taxonomy."""
    external: list[ExternalModel] = Field(default_factory=list)
    """Models that `external` nodes load from their own repositories (VLMs): every such node
    of the graph must load one of them, at that commit."""
    rebuild: Rebuild | None = None
    """`model-card/3`: required for a `rebuild` model, absent for a `hosted` one."""
    notes: list[Line] = Field(default_factory=list)
    """Facts a user should know (conversion, fixes, terms of the authors), one line each."""

    @model_validator(mode="after")
    def _check(self) -> ModelCard:
        try:
            ref = parse_ref(self.name)
        except RefError as exc:
            raise ValueError(f"name: {exc}") from None
        if ref.kind != "logical" or ref.version is not None:
            raise ValueError(f"name: expected 'org/name' without a version, got {self.name!r}")
        try:
            check_version(self.version)
        except RefError as exc:
            raise ValueError(f"version: {exc}") from None
        if self.card == BUILDS_SCHEMA:
            self._check_builds()
        elif self.kind is None:
            raise ValueError("kind: Field required")
        elif self.backends is not None or self.default_backend is not None:
            raise ValueError(f"backends: a card with builds has the format {BUILDS_SCHEMA}")
        bad = sorted(k for k, v in self.all_files().items() if not _SHA256.fullmatch(v))
        if bad:
            raise ValueError(f"files: not a SHA-256 for {bad}")
        for reserved in sorted(NOT_MODEL_FILES):
            if reserved in self.files:
                raise ValueError(f"files: {reserved} cannot be listed")
        return self

    def _check_builds(self) -> None:
        if self.kind is not None or self.rebuild is not None:
            raise ValueError("kind and rebuild belong to a build, under backends")
        builds = self.backends or {}
        if self.default_backend not in builds:
            raise ValueError(f"default_backend: {self.default_backend!r} is not in backends")
        for name, build in builds.items():
            if build.made_from is not None and build.made_from not in builds.keys() - {name}:
                raise ValueError(
                    f"backends.{name}.made_from: {build.made_from!r} is no other build"
                )
        if inside := sorted(k for k in self.files if k.split("/")[0] == BACKENDS):
            raise ValueError(f"files: {inside} belong to a build")

    def build(self, backend: str | None = None) -> Build:
        """The build `backend` (default: the one of the card). A card of the format 3 is one
        PyTorch build, whose folder is the model folder."""
        name = self.backend(backend)
        if self.backends is not None:
            return self.backends[name]
        assert self.kind is not None  # checked by the format
        return Build(kind=self.kind, files=self.files, rebuild=self.rebuild)

    def backend(self, backend: str | None = None) -> Backend:
        """The name of the build `backend`, checked; the default of the card for None."""
        names: list[Backend] = list(self.backends or ("torch",))
        for name in names:
            if name == (backend or self.default_backend or "torch"):
                return name
        raise ValueError(f"{self.name}@{self.version} has no build {backend!r}; it has {names}")

    def all_files(self) -> dict[str, str]:
        """SHA-256 of every model file, by its path in the model folder."""
        of_builds = {
            f"{BACKENDS}/{name}/{rel}": digest
            for name, build in (self.backends or {}).items()
            for rel, digest in build.files.items()
        }
        return {**self.files, **of_builds}

    def to_yaml(self) -> str:
        """The card as YAML, in field order."""
        data = self.model_dump(mode="json", exclude_none=True)
        if not data["notes"]:
            del data["notes"]
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)

    def save(self, folder: str | Path) -> Path:
        """Write `tysirai_card.yaml` into `folder`.

        The card is written to a temporary file, then renamed over the old one: an
        interrupted save keeps the old card, and a link at the card path is replaced, not
        followed.
        """
        path = Path(folder) / CARD_NAME
        tmp = path.with_name(f".{CARD_NAME}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(self.to_yaml(), encoding="utf-8", newline="\n")
            os.replace(tmp, path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return path

    @classmethod
    def load(cls, path: str | Path) -> ModelCard:
        """Read a card file, or `tysirai_card.yaml` of a folder. Raises `CardError`."""
        return cls.parse(*_read_card(path))

    @classmethod
    def parse(cls, data: Any, source: str | None = None) -> ModelCard:
        """Validate card data; every problem is listed with its field path."""
        if not isinstance(data, dict):
            raise CardError(["the card must be a mapping"], source)
        try:
            return cls.model_validate(migrate_card(data))
        except ValidationError as exc:
            errors = [
                f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}"
                for e in exc.errors()
            ]
            raise CardError(errors, source) from None


def build_prefix(card: ModelCard | None, backend: str | None = None) -> str:
    """The path of the build `backend` in the model folder, with a `/` at its end: empty for a
    model with its files at the root (`model-card/3`, or a folder without a card)."""
    if card is None:
        if backend not in (None, "torch"):
            raise ValueError(f"a model folder without a card has no build {backend!r}")
        return ""
    name = card.backend(backend)
    return "" if card.backends is None else f"{BACKENDS}/{name}/"


def build_folder(folder: Path, card: ModelCard | None, backend: str | None = None) -> Path:
    """The folder with `config.json`, the weights and `tysirai.json` of a build."""
    return folder / build_prefix(card, backend)


def folder_card(folder: Path) -> ModelCard | None:
    """The card of a model folder, if it has one."""
    return ModelCard.load(folder) if (folder / CARD_NAME).is_file() else None


def _read_card(path: str | Path) -> tuple[Any, str]:
    """The data of a card file, or of `tysirai_card.yaml` of a folder, and its path."""
    path = Path(path)
    if path.is_dir():
        path = path / CARD_NAME
    try:
        text = path.read_text(encoding="utf-8")
        return load_yaml(text, path.name, strict=False), str(path)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise CardError([f"cannot read the card: {exc}"], str(path)) from None


def migrate_card(data: dict[str, Any]) -> dict[str, Any]:
    """Card data of an older schema as `model-card/3`; other data is returned unchanged.

    `model-card/2` has no taxonomy record; `check_card` derives it from the graph, so published
    models are not published again. `model-card/1` has no `model_type` and no `external` either,
    so their defaults apply. The VLM cards published before `/2` existed are `/1` with these two
    fields; they are read the same way.
    """
    if data.get("card") in ("model-card/1", "model-card/2"):
        return {**data, "card": CARD_SCHEMA}
    return data


def make_card(
    folder: str | Path,
    *,
    name: str,
    version: str,
    licenses: Licenses | dict[str, str],
    kind: Literal["hosted", "rebuild"] | None = None,
    lineage: Lineage | dict[str, Any] | None = None,
    fidelity: Fidelity | dict[str, Any] | None = None,
    rebuild: Rebuild | dict[str, Any] | None = None,
    notes: list[str] | None = None,
    model_type: ModelType = "specialized",
    external: list[ExternalModel] | list[dict[str, Any]] | None = None,
    default_backend: Backend = "torch",
    builds: Mapping[str, Mapping[str, Any]] | None = None,
    task: str | None = None,
) -> ModelCard:
    """A card for a model folder you made: task and interface from its graph, files hashed.

    The graph is built, so use it on your own folders; `check_card` checks a folder from
    someone else.

    `task` is for a graph that does not say its task.
    `kind` defaults to `hosted` when the folder has `model.safetensors`, else `rebuild`.

    A folder with `backends/` gets a card of the format 4. `builds` then gives what the files
    do not say of a build, as `{"onnx": {"made_from": "torch", "max_abs_diff": {...}}}`, and
    `kind` and `rebuild` are given there.
    """
    folder = Path(folder)
    nested = (folder / BACKENDS).is_dir()
    if nested and (kind is not None or rebuild is not None):
        raise CardError(["kind and rebuild belong to a build: give them in builds"], str(folder))
    try:
        files = _model_files(folder)
        main = folder / BACKENDS / default_backend if nested else folder
        graph = Graph.build(main / CONFIG_NAME)
        record = taxonomy_record(graph)
    except (SchemaError, GraphError) as exc:
        raise CardError([f"{CONFIG_NAME}: {e}" for e in exc.errors], str(folder)) from None
    except TaxonomyError as exc:
        raise CardError([f"taxonomy: {e}" for e in exc.errors], str(folder)) from None
    except (IntegrityError, OSError) as exc:
        raise CardError([f"files: {exc}"], str(folder)) from None
    head: dict[str, Any] = {}
    if nested:
        made: dict[str, Any] = {name: dict(given) for name, given in (builds or {}).items()}
        for rel in [f for f in files if f.startswith(f"{BACKENDS}/")]:
            _, backend, inner = rel.split("/", 2)
            made.setdefault(backend, {}).setdefault("files", {})[inner] = files.pop(rel)
        for build in made.values():
            hosted = WEIGHTS_NAME in build.get("files", {})
            build.setdefault("kind", "hosted" if hosted else "rebuild")
        head = {"card": BUILDS_SCHEMA, "default_backend": default_backend, "backends": made}
    else:
        head = {"kind": kind or ("hosted" if WEIGHTS_NAME in files else "rebuild")}
    return ModelCard.parse(
        {
            "name": name,
            "version": version,
            **head,
            "task": graph.document.task or task or "",
            "interface": Interface.from_graph(graph).model_dump(),
            "taxonomy": record.model_dump(),
            "lineage": _dump(lineage) if lineage is not None else {},
            "licenses": _dump(licenses),
            "files": files,
            **({"fidelity": _dump(fidelity)} if fidelity is not None else {}),
            **({"rebuild": _dump(rebuild)} if rebuild is not None else {}),
            **({"notes": list(notes)} if notes else {}),
            "model_type": model_type,
            **({"external": [_dump(e) for e in external]} if external else {}),
        },
        source=str(folder),
    )


def _repository(args: Mapping[str, Any]) -> tuple[str, str] | None:
    """The repository and the commit that an `external` node reads, or None when its weights are
    in the model folder."""
    source = args.get("source")
    if not isinstance(source, dict):
        return str(args.get("model")), str(args.get("revision"))
    if args.get("weights") == "inside":
        return None
    return str(source.get("repository")), str(source.get("commit"))


def check_card(
    folder: str | Path,
    *,
    trust_code: bool = False,
    partial: bool = False,
    backend: str | None = None,
) -> ModelCard:
    """Validate the card of a model folder against its files and its graph.

    The folder may come from someone else, so the checks run in this order: the card is
    inside the folder and valid, every file stays inside the folder and matches its SHA-256
    (no file missing or unlisted). Only then is the graph built, and with `trust_code=False`
    only if it names no other code than registered node types and plain `torch.nn` classes (see
    `GraphModel.from_pretrained`). Then: task and interface against the graph, weights
    against the kind, the taxonomy record and the fidelity set. Raises `CardError` listing
    every problem. A card without a record (`model-card/2`) is returned with the derived one.

    `partial` is for a folder of the download cache, where builds may be missing: only the shared
    files and the build `backend` (default: the one of the card) are checked.
    """
    folder = Path(folder)
    source = str(folder / CARD_NAME)
    try:
        card_path = (folder / CARD_NAME).resolve()
        inside = folder.resolve() in card_path.parents and card_path.is_file()
    except (OSError, RuntimeError) as exc:  # RuntimeError: a link loop before Python 3.13
        raise CardError([f"{CARD_NAME} cannot be resolved: {exc}"], source) from None
    if not inside:
        raise CardError([f"{CARD_NAME} is missing or points outside the folder"], source)
    data, _ = _read_card(folder)
    card = ModelCard.parse(data, source)  # an invalid card fails before the folder is hashed
    legacy = data.get("card") in ("model-card/1", "model-card/2")  # written before blueprint_note
    try:
        actual = _model_files(folder)
    except (IntegrityError, OSError) as exc:
        raise CardError([f"files: {exc}"], source) from None
    problems: list[str] = []
    here = [card.backend(backend)] if partial else list(card.backends or ("torch",))
    if partial and (prefix := build_prefix(card, backend)):
        others = [f for f in actual if f.startswith(f"{BACKENDS}/") and not f.startswith(prefix)]
        actual = {rel: digest for rel, digest in actual.items() if rel not in others}
    listed_files = card.files | {
        build_prefix(card, name) + rel: digest
        for name in here
        for rel, digest in card.build(name).files.items()
    }
    for rel in sorted(set(listed_files) | set(actual)):
        if rel not in actual:
            problems.append(f"files.{rel}: listed but missing")
        elif rel not in listed_files:
            problems.append(f"files.{rel}: present but not listed")
        elif listed_files[rel] != actual[rel]:
            problems.append(f"files.{rel}: does not match its SHA-256")
    for name in here:
        if CONFIG_NAME not in card.build(name).files:
            problems.append(f"files: {build_prefix(card, name)}{CONFIG_NAME} must be listed")
    if problems:  # the graph is read only from files that match the card
        raise CardError(problems, source)
    for name in here:
        where = "" if card.backends is None else f"{BACKENDS}.{name}."
        at = build_folder(folder, card, name)
        problems += [where + p for p in _build_problems(card.build(name), at)]
    if card.fidelity is not None and not _inside(folder, card.fidelity.set):
        problems.append(f"fidelity.set: {card.fidelity.set!r} is not a folder of the model")
    elif card.fidelity is not None:
        listed = {Path(rel).as_posix() for rel in card.files}  # shared by all builds
        place = PurePosixPath(card.fidelity.set)
        if (place / INPUTS).as_posix() not in listed:
            problems.append(f"fidelity.set: {INPUTS} is missing")
        if not {(place / n).as_posix() for n in (EXPECTED, EXPECTED_JSON)} & listed:
            problems.append(f"fidelity.set: {EXPECTED} or {EXPECTED_JSON} is missing")
    graphs: dict[str, Graph] = {}
    for name in here:
        config = f"{build_prefix(card, name)}{CONFIG_NAME}"
        try:
            doc = load_document(folder / config)
            risky = [] if trust_code else untrusted_types(doc)
            if risky:
                problems.append(
                    f"{config}: names code that building the graph would run: {risky}; "
                    "check with trust_code=True if you trust the publisher"
                )
                raise CardError(problems, source)
            graphs[name] = Graph.build(doc)
        except (SchemaError, GraphError) as exc:
            problems += [f"{config}: {e}" for e in exc.errors]
            raise CardError(problems, source) from None
    main = card.backend() if card.backend() in here else here[0]
    graph = graphs.pop(main)
    expected = Interface.from_graph(graph)
    for built, other in graphs.items():  # the other builds: the same task and interface
        if other.document.task != graph.document.task:
            problems.append(f"{BACKENDS}.{built}: its graph has the task {other.document.task!r}")
        found = Interface.from_graph(other)  # an exported network has no setting to change
        if (found.inputs, found.outputs) != (expected.inputs, expected.outputs):
            problems.append(f"{BACKENDS}.{built}: its graph has another interface than the default")
    if card.task != graph.document.task:
        problems.append(f"task: card says {card.task!r}, graph says {graph.document.task!r}")
    try:
        record = taxonomy_record(graph)
    except TaxonomyError as exc:
        problems += [f"taxonomy: {e}" for e in exc.errors]
    else:
        if card.taxonomy is None:
            card = card.model_copy(update={"taxonomy": record})
        elif card.taxonomy != record and main == card.backend():  # it is that of the default
            problems.append("taxonomy: the record differs from the one derived from the graph")
        # an exported network has no roles: a blueprint describes the default build
        if record.misfit and card.blueprint_note is None and not legacy and main == card.backend():
            problems += [f"taxonomy: {m}; give the reason in blueprint_note" for m in record.misfit]
    parts = ("inputs", "outputs", "params") if main == card.backend() else ("inputs", "outputs")
    for part in parts:
        got, want = getattr(card.interface, part), getattr(expected, part)
        for key in sorted(set(got) | set(want)):
            if key not in want:
                problems.append(f"interface.{part}.{key}: not in the graph")
            elif key not in got:
                problems.append(f"interface.{part}.{key}: missing; the graph has {want[key]!r}")
            elif got[key] != want[key]:
                problems.append(
                    f"interface.{part}.{key}: card says {got[key]!r}, graph says {want[key]!r}"
                )
    loaded = {
        needed
        for g in (graph, *graphs.values())
        for name, spec in g.document.nodes.items()
        if g.nodes[name].cls.kind == "external" and (needed := _repository(spec.args)) is not None
    }
    declared = {(e.repository, e.revision) for e in card.external}
    for repo, rev in sorted(loaded - declared):
        problems.append(f"external: the graph loads {repo}@{rev}, which the card does not list")
    unread = len(here) < len(card.backends or here)  # another build may load them
    for repo, rev in sorted(() if unread else declared - loaded):
        problems.append(f"external: {repo}@{rev} is listed but the graph does not load it")
    if card.fidelity is not None:
        unknown = sorted(set(card.fidelity.tolerances) - set(expected.outputs))
        if unknown:
            problems.append(f"fidelity.tolerances: {unknown} are not outputs of the graph")
    if card.lineage.comparison is not None:
        unknown = sorted(set(card.lineage.comparison.max_difference or {}) - set(expected.outputs))
        if unknown:
            problems.append(f"lineage.comparison: {unknown} are not outputs of the graph")
    if problems:
        raise CardError(problems, source)
    return card


def _build_problems(build: Build, folder: Path) -> list[str]:
    """What is wrong with the kind, the files and the rebuild section of a build."""
    problems = []
    has_weights = WEIGHTS_NAME in build.files
    if build.kind == "hosted" and not has_weights:
        problems.append(f"kind: a hosted model lists {WEIGHTS_NAME}")
    if build.kind == "rebuild" and has_weights:
        problems.append(f"kind: a rebuild model does not ship {WEIGHTS_NAME}")
    if build.kind == "rebuild" and build.rebuild is None:
        problems.append("rebuild: a rebuild model says how its weights are produced")
    if build.kind == "hosted" and build.rebuild is not None:
        problems.append("rebuild: a hosted model ships its weights")
    if build.rebuild is not None and build.rebuild.map is not None:
        for origin in build.rebuild.sources or []:
            if origin.file is not None and build.files.get(origin.file) != origin.sha256:
                problems.append(f"rebuild.sources: {origin.file!r} is not a file of the model")
        if build.rebuild.map not in build.files:
            problems.append(f"rebuild.map: {build.rebuild.map!r} is not a file of the model")
        else:
            try:
                WeightMap.load(folder / build.rebuild.map)
            except RemapError as exc:
                problems += [f"rebuild.map: {e}" for e in exc.errors]
    return problems


def _model_files(folder: Path) -> dict[str, str]:
    """SHA-256 of the files of a model folder: all but the card and the host record."""
    return {k: v for k, v in manifest(folder).items() if k not in NOT_MODEL_FILES}


def _inside(folder: Path, rel: str) -> bool:
    """True if `rel` is a safe relative path to a folder that resolves inside `folder`."""
    try:
        check_relative(rel)
        target = (folder / rel).resolve()
        return target.is_dir() and folder.resolve() in target.parents
    except (IntegrityError, OSError, RuntimeError, ValueError):  # RuntimeError: a link loop
        return False


def _dump(value: BaseModel | dict[str, Any]) -> dict[str, Any]:
    return value.model_dump(mode="json") if isinstance(value, BaseModel) else dict(value)
