"""Training of a pair-scoring head on frozen embeddings (recipe `pairs/1`).

A `pairs/1` recipe trains the head of a model whose graph gives `embedding` (a frozen
speaker model, as a component of a stack) and the outputs `left` and `right` of a head
(`tysirai.packs.voice.kinship`):

    recipe: pairs/1
    model: graphs/ecapa-affine.json      # a graph file (relative to the recipe) or a model
    slots: {speaker: tysirai/ECAPA-Speaker@v1}  # optional: fills the slots of the graph
    protocol: voice/kinship-matched@v1   # its dataset, key layer and clips name the clips
    split: train
    triplets:                            # in the folder of the protocol
      file: train/kinshipvoice-matched-train-seed0.csv
      sha256: ...
    head: head                           # the node trained by its `fit`
    seed: 0
    threads: 8                           # CPU threads of torch during `fit`
    settings: {epochs: 15, lr: 0.001}    # passed to `fit`

The triplets file has one row per training triplet: `left`, `right`, `negative` (clip names
`<key>/<role>`, as in a trials file) and the integer codes `left_gender`, `right_gender`,
`left_language`, `right_language`. Every clip is embedded once with the model (output
`embedding`), on CPU unless `device` says otherwise; the head is then trained by
`fit(triplets, seed=..., **settings)`, which reads only the embeddings, with `threads` CPU
threads (the thread count changes the trained weights in the last bits, and 8 is what the
KinshipVoice paper used). The output folder
holds `recipe.json`, `train.json` (the model source, the framework version, the environment,
the code, what `fit` returned) and `model/` (`save_pretrained`).

Built on: torch, PyYAML, the evaluator (clip lookup and embedding).
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field

from tysirai.core.schema import load_yaml
from tysirai.train.recipe import training_data

__all__ = ["PairsRecipe", "Triplets", "is_pairs_recipe", "train_pairs"]

COLUMNS = ("left", "right", "negative", "left_gender", "right_gender",
           "left_language", "right_language")  # fmt: skip


@dataclass
class Triplets:
    """Training triplets: embeddings `(N, D)` and integer codes `(N,)`, one row per
    (positive, negative) pair, in the order of the training file."""

    parent: torch.Tensor
    child: torch.Tensor
    negative: torch.Tensor
    parent_gender: torch.Tensor
    child_gender: torch.Tensor
    parent_language: torch.Tensor
    child_language: torch.Tensor


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TripletsFile(_Strict):
    file: str
    """Relative to the folder of the protocol; `{seed}` is replaced by the seed of the run."""
    sha256: str | dict[int, str]
    """The SHA-256 of the file, or of the file of each seed."""

    def for_seed(self, seed: int) -> tuple[str, str]:
        """The file and the SHA-256 of a run with `seed`."""
        if isinstance(self.sha256, str):
            return self.file.format(seed=seed), self.sha256
        if seed not in self.sha256:
            raise ValueError(f"the recipe has no triplets file for seed {seed}")
        return self.file.format(seed=seed), self.sha256[seed]


class PairsRecipe(_Strict):
    recipe: Literal["pairs/1"]
    model: str
    slots: dict[str, str] = Field(default_factory=dict)
    protocol: str
    split: str = "train"
    triplets: TripletsFile
    head: str = "head"
    seed: int = 0
    threads: int = Field(default=8, ge=1)
    settings: dict[str, Any] = Field(default_factory=dict)

    _folder: Path | None = None

    @classmethod
    def load(cls, path: str | Path) -> PairsRecipe:
        path = Path(path)
        recipe = cls.model_validate(load_yaml(path.read_text(encoding="utf-8"), path))
        recipe._folder = path.parent
        return recipe


def is_pairs_recipe(path: str | Path) -> bool:
    """Whether the recipe file at `path` is a `pairs/1` recipe."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return False
    return isinstance(data, dict) and data.get("recipe") == "pairs/1"


def _read_triplets(path: Path, sha256: str) -> list[dict[str, str]]:
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{path.name} does not have the SHA-256 of the recipe")
    rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
    if not rows or not set(COLUMNS) <= set(rows[0]):
        raise ValueError(f"{path.name} has no rows {','.join(COLUMNS)}")
    return rows


def train_pairs(
    recipe: PairsRecipe | str | Path,
    out: str | Path,
    *,
    device: str = "cpu",
    seed: int | None = None,
    slots: Mapping[str, str] | None = None,
    trust_code: bool = False,
    embeddings: Mapping[str, torch.Tensor] | None = None,
    catalogs: list[Path] | None = None,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Train the head of `recipe` into `out`; return the folder of the model. `seed` and
    `slots` override those of the recipe. `embeddings` (clip name to embedding) replaces the
    embedding of the clips, for a check against embeddings computed elsewhere. `catalogs`
    are the folders of dataset cards, as for `evaluate`."""
    from tysirai.api import build, load
    from tysirai.catalog.scanner import Registry
    from tysirai.catalog.source import core_root
    from tysirai.data.broken import Place
    from tysirai.data.loaders import read_split, resolve_split
    from tysirai.eval.evaluator import TRAINING_RECORD, _embed_clips, _embedded
    from tysirai.eval.protocol import Protocol, load_protocol

    say = progress or (lambda message: None)
    recipe = recipe if isinstance(recipe, PairsRecipe) else PairsRecipe.load(recipe)
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise ValueError(f"{out} is not empty; give another folder")
    seed = recipe.seed if seed is None else seed
    filled = {**recipe.slots, **(slots or {})}
    recipe = recipe.model_copy(update={"seed": seed, "slots": filled})  # as it is run
    source = Path(recipe.model)
    if recipe._folder is not None and not source.is_absolute():
        source = recipe._folder / source
    if source.suffix in (".json", ".yaml", ".yml") and source.is_file():
        model = build(source, slots=filled, trust_code=trust_code)
    elif filled:
        raise ValueError(
            f"slots {filled}: they fill the slots of a graph file, and {recipe.model!r} is not one"
        )
    else:
        model = load(recipe.model, trust_code=trust_code)
    model = model.to(device).eval()

    named = Path(recipe.protocol)  # a protocol file next to the recipe, or a catalog name
    if recipe._folder is not None and named.suffix in (".yaml", ".yml"):
        named = recipe._folder / named
    protocol = Protocol.load(named) if named.is_file() else load_protocol(recipe.protocol)
    spec = protocol.verification
    if spec is None:
        raise ValueError(f"{recipe.protocol} is not a verification protocol")
    folder = protocol._folder or core_root() / "protocols" / protocol.name.split("/", 1)[0]
    file, sha256 = recipe.triplets.for_seed(seed)
    path = folder / file
    if not path.resolve().is_relative_to(folder.resolve()):
        raise ValueError(f"the triplets file {file!r} is outside {folder}")
    rows = _read_triplets(path, sha256)
    say(f"{path.name}: {len(rows)} triplets")

    names = sorted({r[c] for r in rows for c in ("left", "right", "negative")})
    given = embeddings is not None
    if embeddings is None:
        entry = protocol.datasets[0]
        source_split = resolve_split(
            entry.dataset, recipe.split, catalogs=catalogs, needs=[spec.key, *spec.clips.values()]
        )
        data = read_split(source_split, Registry())
        keys = list(data[spec.key])
        index = {k: i for i, k in enumerate(keys)}

        def clip(name: str) -> tuple[int, str]:
            key, _, role = name.rpartition("/")
            if key not in index or role not in spec.clips:
                raise ValueError(f"the clip {name!r} is not in split {recipe.split!r}")
            return index[key], spec.clips[role]

        wanted = {n: clip(n) for n in names}
        for row, media in wanted.values():
            _embedded(data[row][media], media)  # bytes in the split only
        say(f"embedding {len(wanted)} clips")
        with torch.inference_mode():
            raw = protocol.model_copy(update={"prediction": "embedding"})  # not a role output
            found, _ = _embed_clips(
                model,
                raw,
                sorted(set(wanted.values())),
                data,
                torch.device(device),
                32,
                place=Place.of(source_split.card, source_split.split),
            )
        missing = [n for n in names if found[wanted[n]] is None]
        if missing:
            raise ValueError(f"no finite embedding for {len(missing)} clips, first {missing[0]}")
        embeddings = {n: found[wanted[n]] for n in names}

    def stack(column: str) -> torch.Tensor:
        return torch.stack([embeddings[r[column]].detach().float().cpu() for r in rows])

    def codes(column: str) -> torch.Tensor:
        return torch.tensor([int(r[column]) for r in rows])

    triplets = Triplets(
        parent=stack("left"), child=stack("right"), negative=stack("negative"),
        parent_gender=codes("left_gender"), child_gender=codes("right_gender"),
        parent_language=codes("left_language"), child_language=codes("right_language"),
    )  # fmt: skip
    head = model.executor.node(recipe.head)
    fit = getattr(head, "fit", None)
    if not callable(fit):
        raise ValueError(f"the node {recipe.head!r} has no `fit` method")
    say(f"training {type(head).__name__} (seed {seed})")
    head.cpu().train()
    threads = torch.get_num_threads()
    torch.set_num_threads(recipe.threads)
    try:
        info = fit(triplets, seed=seed, **recipe.settings) or {}
    finally:
        torch.set_num_threads(threads)
    model = model.cpu().eval()

    out.mkdir(parents=True, exist_ok=True)
    (out / "recipe.json").write_text(
        recipe.model_dump_json(indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    folder_out = model.save_pretrained(out / "model")
    # the triplets name a part of the split; the components are trained before, on other data
    part = {"dataset": protocol.datasets[0].dataset, "split": recipe.split, "ids": sha256}
    trained = training_data(recipe.model, "pretrained", [part], [])
    (folder_out / TRAINING_RECORD).write_text(
        json.dumps(trained, indent=2) + "\n", encoding="utf-8"
    )
    from tysirai import __version__
    from tysirai.runs.provenance import code, environment

    # they were computed on `device`, and the head is trained on the CPU
    where = {k: v for k, v in environment(device).items() if k in ("device", "gpu")}
    meta = {"model": recipe.model, "slots": filled, "seed": seed, "tysirai": __version__,
            "environment": environment("cpu"), "embeddings": None if given else where,
            "code": code(),
            "triplets": {"file": file, "sha256": sha256}, "fit": info}  # fmt: skip
    (out / "train.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    say(f"model written to {folder_out}")
    return folder_out
