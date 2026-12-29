"""Declarative weight maps of `rebuild` repositories (remap).

A `rebuild` repository publishes no weights. Its card names the original checkpoint files
(official source, SHA-256 and an optional name prefix of each) and a weight map,
`weight_map.yaml`, that turns their tensors into the state dict of our graph. The rules run in
order; each one matches tensor names with a regular expression (`re.fullmatch`) and must match
at least one name. A pattern that repeats a repetition (`(a+)+`) is refused, since `re` has no
time limit:

```yaml
schema: weight-map/1
key: state_dict                    # nested state dict of the checkpoint (optional)
rules:
  - drop: {match: '.*\\.num_batches_tracked'}
  - rename: {match: 'module\\.(.*)', to: 'nodes.\\1'}
  - transpose: {match: '.*\\.proj\\.weight', dims: [0, 1]}
  - split: {match: '(.*)\\.qkv\\.weight', into: ['\\1.q.weight', '\\1.k.weight', '\\1.v.weight']}
  - concat: {match: '(.*)\\.a', from: ['\\1.a', '\\1.b'], into: '\\1.ab'}
  - cast: {match: '.*', dtype: float32}
```

`rebuild` checks each original file against its SHA-256, reads it safely (`models.safety`),
prefixes its tensor names, merges the files, applies the map, checks the result against the
names, shapes and dtypes of the graph, and writes `model.safetensors`. The file must match the
SHA-256 recorded in `tysirai.json` at publication, so a rebuilt model loads like a hosted one.

Built on: safetensors, torch, pydantic, pyyaml.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import torch
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from safetensors.torch import save_model

from tysirai.core.model import (
    CONFIG_NAME,
    META_NAME,
    WEIGHTS_NAME,
    GraphModel,
    UntrustedCodeError,
    untrusted_types,
)
from tysirai.core.schema import load_document, load_yaml
from tysirai.hosts.integrity import sha256_file
from tysirai.models.safety import MAX_PICKLE_BYTES, load_checkpoint_bytes, read_limited

__all__ = ["MAP_NAME", "RemapError", "WeightMap", "apply_map", "check_state", "rebuild"]

MAP_NAME = "weight_map.yaml"
MAP_SCHEMA: Literal["weight-map/1"] = "weight-map/1"
DTYPES = {
    "float64": torch.float64,
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}
NonEmpty = Annotated[str, Field(min_length=1)]


class RemapError(ValueError):
    """A weight map that does not apply, or a result that does not match the graph.

    `errors` lists every problem, with the tensor names concerned.
    """

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("; ".join(errors))


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Match(_Strict):
    match: NonEmpty
    """Regular expression, matched against the whole tensor name."""
    optional: bool = False
    """A rule that may match no tensor; by default, matching nothing is an error."""

    @field_validator("match")
    @classmethod
    def _compiles(cls, value: str) -> str:
        try:
            re.compile(value)
        except re.error as exc:
            raise ValueError(f"not a regular expression: {exc}") from None
        if _nested_repetition(value):  # `re` has no time limit: such a pattern can run for hours
            raise ValueError(
                f"{value!r} repeats a repetition, as (a+)+ does, which can take hours on one "
                "name; write it without the outer repetition"
            )
        return value


def _nested_repetition(pattern: str) -> bool:
    """Whether `pattern` has a repetition of variable count (`*`, `+`, `{1,3}`) inside another
    repetition (`(a+)+`, `(.*)*`): the matching time can then double with each character."""
    # shortcut: re._parser is private (Python 3.11+); move to the `regex` package and its
    # timeout if a Python release changes it
    from re import _parser  # type: ignore[attr-defined]

    repeats = {_parser.MAX_REPEAT, _parser.MIN_REPEAT, _parser.POSSESSIVE_REPEAT}

    def walk(node: Any, inside: bool) -> bool:
        if isinstance(node, _parser.SubPattern):
            node = node.data
        if not isinstance(node, list | tuple):
            return False
        if len(node) == 2 and node[0] in repeats:
            low, high, sub = node[1]
            if inside and high > max(low, 1):  # a variable count inside a repetition
                return True
            return walk(sub, inside or high > 1)
        return any(walk(item, inside) for item in node)

    return walk(_parser.parse(pattern), False)


class Rename(_Match):
    to: NonEmpty
    """New name; `\\1` and `\\g<name>` refer to the groups of `match`."""


class Transpose(_Match):
    dims: tuple[int, int] = (0, 1)


class Split(_Match):
    into: list[NonEmpty] = Field(min_length=2)
    """Names of the parts, in order; groups of `match` are expanded."""
    dim: int = 0
    sizes: list[Annotated[int, Field(gt=0)]] | None = None
    """Size of each part along `dim`; equal parts when absent."""


class Concat(_Match):
    from_: list[NonEmpty] = Field(alias="from", min_length=2)
    """Names of the parts, in order. `match` selects one name per group, usually the first."""
    into: NonEmpty
    dim: int = 0


class Cast(_Match):
    dtype: Literal[tuple(DTYPES)]  # type: ignore[valid-type]


class _DropRule(_Strict):
    drop: _Match


class _RenameRule(_Strict):
    rename: Rename


class _TransposeRule(_Strict):
    transpose: Transpose


class _SplitRule(_Strict):
    split: Split


class _ConcatRule(_Strict):
    concat: Concat


class _CastRule(_Strict):
    cast: Cast


Rule = _DropRule | _RenameRule | _TransposeRule | _SplitRule | _ConcatRule | _CastRule


class WeightMap(_Strict):
    """Rules that turn the tensors of an original checkpoint into the state dict of a graph."""

    schema_: Literal["weight-map/1"] = Field(default=MAP_SCHEMA, alias="schema")
    key: NonEmpty | None = None
    """Nested state dict of the checkpoint, with dots for several levels (`state_dict`)."""
    rules: list[Rule] = Field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> WeightMap:
        """Read a `weight_map.yaml`. Raises `RemapError` listing every problem."""
        path = Path(path)
        try:
            data = load_yaml(path.read_text(encoding="utf-8"), path.name, strict=False)
        except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            raise RemapError([f"{path.name}: cannot read the weight map: {exc}"]) from None
        return cls.parse(data, source=path.name)

    @classmethod
    def parse(cls, data: Any, source: str = MAP_NAME) -> WeightMap:
        if not isinstance(data, dict):
            raise RemapError([f"{source}: the weight map must be a mapping"])
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            raise RemapError(
                [
                    f"{source}: {'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}"
                    for e in exc.errors()
                ]
            ) from None


def apply_map(tensors: dict[str, torch.Tensor], wmap: WeightMap) -> dict[str, torch.Tensor]:
    """Apply the rules of `wmap` in order; return the new state dict.

    Raises `RemapError` when a rule matches no tensor, needs a tensor that is missing, or
    produces a name that already exists.
    """
    state = dict(tensors)
    for number, rule in enumerate(wmap.rules, start=1):
        (op, spec), *_ = rule.model_dump(by_alias=True).items()
        label = f"rule {number} ({op} {spec['match']!r})"
        pattern = re.compile(spec["match"])
        matches = [(name, m) for name in sorted(state) if (m := pattern.fullmatch(name))]
        if not matches:
            if spec["optional"]:
                continue
            raise RemapError([f"{label}: matches no tensor"])
        state = _apply(op, spec, state, matches, label)
    return state


def _apply(
    op: str,
    spec: dict[str, Any],
    state: dict[str, torch.Tensor],
    matches: list[tuple[str, re.Match[str]]],
    label: str,
) -> dict[str, torch.Tensor]:
    if op == "concat":
        groups = [([m.expand(p) for p in spec["from"]], m.expand(spec["into"])) for _, m in matches]
        targets = Counter(into for _, into in groups)
        used = Counter(p for parts, _ in groups for p in parts)
        problems = []
        missing = sorted({p for p in used if p not in state})
        if missing:
            problems.append(f"{label}: missing tensors {missing}")
        twice = sorted(t for t, n in targets.items() if n > 1)
        if twice:
            problems.append(f"{label}: {twice} produced by several groups")
        shared = sorted(p for p, n in used.items() if n > 1)
        if shared:
            problems.append(f"{label}: {shared} used by several groups")
        if problems:
            raise RemapError(problems)
        out = {k: v for k, v in state.items() if k not in set(used)}
        for parts, into in groups:  # a group may replace one of its own parts
            _put(out, into, _cat(state, parts, spec["dim"], label), label)
        return out
    matched = {name for name, _ in matches}
    out = {k: v for k, v in state.items() if k not in matched}
    for name, m in matches:
        t = state[name]
        if op == "drop":
            continue
        if op == "rename":
            _put(out, m.expand(spec["to"]), t, label)
        elif op == "transpose":
            _put(out, name, _transpose(t, spec["dims"], name, label), label)
        elif op == "cast":
            _put(out, name, t.to(DTYPES[spec["dtype"]]), label)
        elif op == "split":
            pieces = _split(t, len(spec["into"]), spec["sizes"], spec["dim"], name, label)
            for part_name, part in zip(spec["into"], pieces, strict=True):
                _put(out, m.expand(part_name), part.contiguous(), label)
    return out


def _put(state: dict[str, torch.Tensor], name: str, tensor: torch.Tensor, label: str) -> None:
    if name in state:
        raise RemapError([f"{label}: {name!r} already exists"])
    state[name] = tensor


def _transpose(t: torch.Tensor, dims: list[int], name: str, label: str) -> torch.Tensor:
    try:
        return t.transpose(dims[0], dims[1]).contiguous()
    except IndexError as exc:
        raise RemapError([f"{label}: {name} of shape {list(t.shape)}: {exc}"]) from None


def _split(
    t: torch.Tensor, n: int, sizes: list[int] | None, dim: int, name: str, label: str
) -> tuple[torch.Tensor, ...]:
    try:
        length = t.shape[dim]
    except IndexError as exc:
        raise RemapError([f"{label}: {name} of shape {list(t.shape)}: {exc}"]) from None
    if sizes is None:
        if length % n:
            raise RemapError([f"{label}: {name} has {length} along dim {dim}, not {n} equal parts"])
        sizes = [length // n] * n
    if len(sizes) != n or sum(sizes) != length:
        raise RemapError([f"{label}: sizes {sizes} do not split {length} into {n} parts"])
    return torch.split(t, sizes, dim=dim)


def _cat(state: dict[str, torch.Tensor], parts: list[str], dim: int, label: str) -> torch.Tensor:
    try:
        return torch.cat([state[p] for p in parts], dim=dim)
    except (RuntimeError, IndexError) as exc:
        shapes = {p: list(state[p].shape) for p in parts}
        raise RemapError([f"{label}: cannot concatenate {shapes}: {exc}"]) from None


def check_state(state: dict[str, torch.Tensor], expected: dict[str, torch.Tensor]) -> list[str]:
    """Problems of a state dict against the expected one: names, shapes and dtypes."""
    problems = []
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    if missing:
        problems.append(f"missing tensors: {missing}")
    if unexpected:
        problems.append(f"unexpected tensors: {unexpected}")
    for name in sorted(set(state) & set(expected)):
        got, want = state[name], expected[name]
        if got.shape != want.shape:
            problems.append(f"{name}: shape {list(got.shape)}, the graph has {list(want.shape)}")
        elif got.dtype != want.dtype:
            problems.append(f"{name}: dtype {got.dtype}, the graph has {want.dtype}")
    return problems


def rebuild(
    folder: str | Path,
    checkpoints: Sequence[str | Path],
    *,
    out: str | Path,
    trust_code: bool = False,
    max_bytes: int = MAX_PICKLE_BYTES,
) -> Path:
    """Produce `model.safetensors` of a `rebuild` model folder from its original checkpoints.

    `checkpoints` lists the original files in the order of `rebuild.sources` in the card, one
    per source with a `url`; a source with a `file` is read from `folder`. The
    card is checked first (`check_card`). Then `config.json`, `tysirai.json`,
    the weight map and every checkpoint are each read once, checked against their SHA-256 (in
    the card), and used from those bytes, so a file changed during the call is never used.
    Each checkpoint is read safely, its tensor names get the `prefix` of its source, and the
    files are merged (a name given by two files is an error) before the weight map runs. With
    `trust_code=False`, the graph read is checked again for code it would run.

    The weights must match the SHA-256 recorded in `tysirai.json`; otherwise nothing is
    written. They are written into `out`, a folder outside `folder` (which stays the
    published repository), with `config.json` and `tysirai.json`, so `out` is a model folder
    that `GraphModel.from_pretrained` loads. Every file is staged first; when all are ready they
    replace the files of `out`, and if a replacement fails the previous files are put back.
    Returns the path of the weights.
    """
    from tysirai.models.cards import CardError, check_card  # cards imports this module

    if isinstance(checkpoints, str | Path):
        raise TypeError("checkpoints is a list of paths, one per source of the card with a url")
    folder, out = Path(folder), Path(out)
    if out.resolve() == folder.resolve() or folder.resolve() in out.resolve().parents:
        raise ValueError(f"{out}: write the weights outside the model folder")
    card = check_card(folder, trust_code=trust_code)
    spec = card.rebuild
    if card.kind != "rebuild" or spec is None:
        raise CardError([f"kind: {card.name}@{card.version} is not a rebuild model"])
    if spec.method != "remap" or spec.sources is None or spec.map is None:
        raise NotImplementedError(
            f"{card.name}@{card.version}: rebuild by {spec.method} comes with the trainer"
        )
    wanted = sum(source.file is None for source in spec.sources)
    if len(checkpoints) != wanted:
        raise RemapError([f"{len(checkpoints)} checkpoints given, the card lists {wanted} sources"])
    given = iter(checkpoints)
    paths = [Path(next(given)) if s.file is None else folder / s.file for s in spec.sources]
    raw = {name: _read_checked(folder, name, card.files) for name in (CONFIG_NAME, META_NAME)}
    wmap = WeightMap.parse(
        load_yaml(_read_checked(folder, spec.map, card.files), spec.map, strict=False), spec.map
    )
    originals = [read_limited(path, max_bytes) for path in paths]
    wrong = [
        f"{path.name}: does not match the SHA-256 of {source.url or 'the card'}"
        for path, data, source in zip(paths, originals, spec.sources, strict=True)
        if hashlib.sha256(data).hexdigest() != source.sha256
    ]
    if wrong:
        raise RemapError(wrong)
    merged: dict[str, torch.Tensor] = {}
    given_by: dict[str, str] = {}
    twice: list[str] = []
    for i, (path, source) in enumerate(zip(paths, spec.sources, strict=True)):
        tensors = load_checkpoint_bytes(
            originals[i], path.name, key=wmap.key, module=bool(source.module)
        )
        originals[i] = b""  # loaded: the bytes are not needed again (several large files)
        for key, tensor in sorted(tensors.items()):
            name = (source.prefix or "") + key
            if name in merged:
                twice.append(f"{name!r} is given by {given_by[name]} and {path.name}")
                continue
            merged[name], given_by[name] = tensor, path.name
    if twice:
        raise RemapError(twice)
    state = apply_map(merged, wmap)
    del merged, tensors  # the tensors that a cast replaced are no longer needed
    doc = load_document(json.loads(raw[CONFIG_NAME]))
    risky = [] if trust_code else untrusted_types(doc)
    if risky:
        raise UntrustedCodeError(f"{CONFIG_NAME} names code that building would run: {risky}")
    model = GraphModel(doc)
    expected = model.executor.state_dict()
    # as BatchNorm does on load: checkpoints of torch before 0.4 have no `num_batches_tracked`
    for name, tensor in expected.items():
        if name.endswith(".num_batches_tracked"):
            state.setdefault(name, tensor)
    problems = check_state(state, expected)
    if problems:
        raise RemapError(problems)
    model.executor.load_state_dict(state, strict=True)
    nodes = sorted({n.node_type.name for n in model.graph.nodes.values()})
    want = _recorded_weights(raw[META_NAME], hashlib.sha256(raw[CONFIG_NAME]).hexdigest(), nodes)
    out.mkdir(parents=True, exist_ok=True)
    staged: dict[str, Path] = {}
    try:
        staged[WEIGHTS_NAME] = _stage(out, WEIGHTS_NAME)
        save_model(model.executor, str(staged[WEIGHTS_NAME]))
        if sha256_file(staged[WEIGHTS_NAME]) != want:
            raise RemapError(
                [f"{WEIGHTS_NAME}: the rebuilt weights do not match the SHA-256 in {META_NAME}"]
            )
        for file, data in raw.items():
            staged[file] = _stage(out, file)
            staged[file].write_bytes(data)
        _replace_all(out, staged, [CONFIG_NAME, META_NAME, WEIGHTS_NAME])  # the weights last
    finally:
        for tmp in staged.values():
            tmp.unlink(missing_ok=True)
    return out / WEIGHTS_NAME


def _replace_all(out: Path, staged: dict[str, Path], order: list[str]) -> None:
    """Move the staged files into `out`. If a move fails, the files moved so far are taken
    back and the previous files of `out` are restored. A staged file leaves `staged` only once
    it is in place, so the caller can delete what is left."""
    done: list[tuple[str, Path | None]] = []  # file, and the previous file moved aside
    try:
        for file in order:
            target = out / file
            backup = None
            if target.exists():
                backup = _stage(out, f"{file}.old")
                os.replace(target, backup)
            done.append((file, backup))
            os.replace(staged[file], target)
            del staged[file]
    except BaseException:
        for file, backup in reversed(done):
            if backup is not None:
                os.replace(backup, out / file)
            else:
                (out / file).unlink(missing_ok=True)
        raise
    for _file, backup in done:
        if backup is not None:
            backup.unlink(missing_ok=True)


def _read_checked(folder: Path, name: str, files: dict[str, str]) -> bytes:
    """The bytes of a model file, checked against its SHA-256 in the card."""
    data = (folder / name).read_bytes()
    if name not in files or hashlib.sha256(data).hexdigest() != files[name]:
        raise RemapError([f"{name}: does not match its SHA-256 in the card"])
    return data


def _stage(out: Path, name: str) -> Path:
    fd, path = tempfile.mkstemp(prefix=f".{name}.", suffix=".tmp", dir=out)
    os.close(fd)
    return Path(path)


def _recorded_weights(meta_bytes: bytes, config_sha256: str, nodes: list[str]) -> str:
    """The SHA-256 of the weights in `tysirai.json`.

    The record must be one that `GraphModel.from_pretrained` accepts for the rebuilt folder:
    checksums of `config.json` and the weights only, the SHA-256 of this `config.json`, and
    the node types of the graph when it lists them.
    """
    try:
        meta = json.loads(meta_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RemapError([f"{META_NAME}: not valid JSON: {exc}"]) from None
    files = meta.get("files") if isinstance(meta, dict) else None
    if not isinstance(files, dict):
        raise RemapError([f"{META_NAME}: no 'files' mapping"])
    digest = files.get(WEIGHTS_NAME)
    if not isinstance(digest, str):
        raise RemapError([f"{META_NAME}: no SHA-256 recorded for {WEIGHTS_NAME}"])
    if set(files) != {CONFIG_NAME, WEIGHTS_NAME}:
        raise RemapError(
            [f"{META_NAME}: records {sorted(files)}, not only {[CONFIG_NAME, WEIGHTS_NAME]}"]
        )
    if files.get(CONFIG_NAME) != config_sha256:
        raise RemapError([f"{META_NAME}: does not record the SHA-256 of {CONFIG_NAME}"])
    recorded = meta.get("nodes")
    if recorded is not None and (not isinstance(recorded, list) or sorted(recorded) != nodes):
        raise RemapError([f"{META_NAME}: node types {recorded}, the graph has {nodes}"])
    return digest
