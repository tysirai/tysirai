"""Fidelity sets: published inputs and expected outputs of a model, and their check.

A fidelity set is a folder of the model repository (named by `fidelity.set` in the card) with
4 to 16 samples:

- `inputs.safetensors`: one tensor per graph input, with the samples along the first axis;
- `inputs.json`: the text inputs (the questions of a VQA model), one string per sample;
- `expected.safetensors`: the tensor outputs;
- `expected.json`: the other outputs (text, lists of labels), as JSON.

The expected outputs are produced on CPU, in evaluation mode, with deterministic algorithms.
`check_fidelity` runs the model again and compares every output of the set: integer, boolean
and text outputs must be equal; floating-point outputs must agree within the `atol` and `rtol`
of the card (exact when the card gives none).

Built on: safetensors, torch.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from safetensors.torch import load_file, save_file

if TYPE_CHECKING:
    from collections.abc import Sequence

    from tysirai.core.model import GraphModel
    from tysirai.hosts.base import Store
    from tysirai.models.cards import ModelCard, Tolerance

__all__ = [
    "EXPECTED",
    "EXPECTED_JSON",
    "INPUTS",
    "INPUTS_JSON",
    "FidelityError",
    "FidelityReport",
    "OutputResult",
    "check_fidelity",
    "check_model",
    "make_fidelity_set",
]

INPUTS = "inputs.safetensors"
INPUTS_JSON = "inputs.json"
EXPECTED = "expected.safetensors"
EXPECTED_JSON = "expected.json"
MIN_SAMPLES, MAX_SAMPLES = 4, 16


class FidelityError(ValueError):
    """A fidelity set that cannot be made or read."""


@dataclass
class OutputResult:
    """The comparison of one output with its expected value."""

    name: str
    ok: bool
    detail: str = ""
    max_abs_diff: float | None = None
    """The largest difference of a floating-point output; None when the two do not have the same
    NaN and infinite values, or when it is too large for a float."""


@dataclass
class FidelityReport:
    """The result of a fidelity check: one entry per expected output."""

    results: list[OutputResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.results)

    @property
    def failures(self) -> list[OutputResult]:
        return [r for r in self.results if not r.ok]

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "results": [asdict(r) for r in self.results]}


@contextmanager
def _deterministic() -> Iterator[None]:
    """Deterministic algorithms and no gradients; the previous setting of torch (enabled,
    warn only) is restored afterwards. The setting is global to the process: do not run other
    work in parallel threads during a fidelity run."""
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        with torch.inference_mode():
            yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


def run(model: GraphModel, inputs: Mapping[str, Any]) -> dict[str, Any]:
    """The public outputs of `model` on copies of `inputs`, in evaluation mode and
    deterministic. The training flag of every module is restored afterwards, and the inputs
    are never changed, even by nodes that work in place."""
    modes = [(m, m.training) for m in model.modules()]
    model.eval()
    try:
        with _deterministic():
            return model(**{k: v.clone() if isinstance(v, torch.Tensor) else list(v)
                            for k, v in inputs.items()})  # fmt: skip
    finally:
        for module, training in modes:
            module.training = training


def make_fidelity_set(
    model: GraphModel, inputs: Mapping[str, torch.Tensor | list[str]], folder: str | Path
) -> Path:
    """Run `model` on `inputs` and write the fidelity set into `folder`; return `folder`.

    `inputs` holds one CPU tensor per graph input, with 4 to 16 samples along the first axis,
    or, for a text input, one string per sample. Floating-point inputs must be `float32`; at
    least one input is a tensor.
    """
    _check_inputs(model, inputs)
    # own contiguous memory for each name: aliased and transposed inputs can be saved
    saved = {
        k: v.detach().clone(memory_format=torch.contiguous_format)
        for k, v in inputs.items()
        if isinstance(v, torch.Tensor)
    }
    texts = {k: list(v) for k, v in inputs.items() if not isinstance(v, torch.Tensor)}
    outputs = run(model, saved | texts)
    tensors, other = {}, {}
    for name, value in outputs.items():
        if isinstance(value, torch.Tensor):
            tensors[name] = value.detach().cpu().clone().contiguous()
        else:
            other[name] = _json_value(name, value)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_file(saved, folder / INPUTS)
    for path in (folder / INPUTS_JSON, folder / EXPECTED, folder / EXPECTED_JSON):
        path.unlink(missing_ok=True)  # a set holds only what this model returned
    if texts:
        text = json.dumps(texts, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        (folder / INPUTS_JSON).write_text(text, encoding="utf-8", newline="\n")
    if tensors:
        save_file(tensors, folder / EXPECTED)
    if other:
        text = json.dumps(other, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
        (folder / EXPECTED_JSON).write_text(text, encoding="utf-8", newline="\n")
    return folder


def _check_inputs(model: GraphModel, inputs: Mapping[str, Any]) -> None:
    names = {s.name for s in model.slots() if s.kind == "In"}
    if set(inputs) != names:
        raise FidelityError(f"inputs: the graph takes {sorted(names)}, got {sorted(inputs)}")
    if not any(isinstance(t, torch.Tensor) for t in inputs.values()):
        raise FidelityError("inputs: at least one input is a tensor")
    sizes = set()
    for name, t in inputs.items():
        if isinstance(t, list) and t and all(isinstance(x, str) for x in t):
            sizes.add(len(t))
            continue
        if not isinstance(t, torch.Tensor) or t.device.type != "cpu" or t.dim() == 0:
            raise FidelityError(
                f"inputs.{name}: expected a CPU tensor with a sample axis, or a list of strings"
            )
        if t.is_floating_point() and t.dtype != torch.float32:
            raise FidelityError(f"inputs.{name}: floating-point inputs must be float32")
        sizes.add(t.shape[0])
    if len(sizes) != 1 or not MIN_SAMPLES <= next(iter(sizes)) <= MAX_SAMPLES:
        raise FidelityError(
            f"inputs: {MIN_SAMPLES} to {MAX_SAMPLES} samples, the same for every input; "
            f"got {sorted(sizes)}"
        )


def _json_value(name: str, value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError):
        raise FidelityError(
            f"output {name}: a {type(value).__name__} is neither a tensor nor JSON"
        ) from None


def load_set(folder: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """The inputs and the expected outputs of a fidelity set."""
    folder = Path(folder)
    if not (folder / INPUTS).is_file():
        raise FidelityError(f"{folder.name}: {INPUTS} is missing")
    inputs: dict[str, Any] = dict(load_file(folder / INPUTS))
    if (folder / INPUTS_JSON).is_file():
        try:
            texts = json.loads((folder / INPUTS_JSON).read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FidelityError(f"{INPUTS_JSON}: not valid JSON: {exc}") from None
        if not isinstance(texts, dict) or not all(
            isinstance(v, list) and all(isinstance(x, str) for x in v) for v in texts.values()
        ):
            raise FidelityError(f"{INPUTS_JSON}: expected a mapping of lists of strings")
        twice = sorted(set(texts) & set(inputs))
        if twice:
            raise FidelityError(f"inputs {twice} are in both {INPUTS} and {INPUTS_JSON}")
        inputs.update(texts)
    expected: dict[str, Any] = {}
    if (folder / EXPECTED).is_file():
        expected.update(load_file(folder / EXPECTED))
    if (folder / EXPECTED_JSON).is_file():
        try:
            data = json.loads((folder / EXPECTED_JSON).read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise FidelityError(f"{EXPECTED_JSON}: not valid JSON: {exc}") from None
        if not isinstance(data, dict):
            raise FidelityError(f"{EXPECTED_JSON}: expected a mapping of outputs")
        twice = sorted(set(data) & set(expected))
        if twice:
            raise FidelityError(f"outputs {twice} are in both {EXPECTED} and {EXPECTED_JSON}")
        expected.update(data)
    if not expected:
        raise FidelityError(f"{folder.name}: no expected outputs")
    return inputs, expected


def check_fidelity(
    model: GraphModel,
    folder: str | Path,
    tolerances: Mapping[str, Tolerance] | None = None,
) -> FidelityReport:
    """Run `model` on the inputs of the fidelity set in `folder` and compare every expected
    output. `tolerances` (from the card) apply to floating-point outputs, and to `uint8` images."""
    inputs, expected = load_set(folder)
    _check_inputs(model, inputs)
    try:
        outputs = run(model, inputs)
    except Exception as exc:  # any failure of the model is a failure of the check
        return FidelityReport([OutputResult("<run>", False, f"the model failed: {exc}")])
    tolerances = tolerances or {}
    report = FidelityReport()
    for name in sorted(set(outputs) - set(expected)):
        report.results.append(OutputResult(name, False, "not in the fidelity set"))
    for name in sorted(expected):
        if name not in outputs:
            report.results.append(OutputResult(name, False, "not returned by the model"))
            continue
        report.results.append(_compare(name, outputs[name], expected[name], tolerances.get(name)))
    return report


def _compare(name: str, got: Any, want: Any, tol: Tolerance | None) -> OutputResult:
    if isinstance(want, torch.Tensor):
        if not isinstance(got, torch.Tensor):
            return OutputResult(name, False, f"returned a {type(got).__name__}, not a tensor")
        got = got.detach().cpu()
        if got.shape != want.shape:
            return OutputResult(
                name, False, f"shape {list(got.shape)}, expected {list(want.shape)}"
            )
        if got.dtype != want.dtype:
            return OutputResult(name, False, f"dtype {got.dtype}, expected {want.dtype}")
        if want.dtype == torch.uint8 and tol is not None and (tol.atol or tol.rtol):
            got, want = got.double(), want.double()  # an image: interpolation rounds differently
        if not want.is_floating_point():
            diff = int((got != want).sum())
            ok = diff == 0
            return OutputResult(name, ok, "" if ok else f"{diff} values differ")
        atol, rtol = (tol.atol, tol.rtol) if tol is not None else (0.0, 0.0)
        # a difference says nothing where a value is NaN or infinite: those must be the same
        same = (got == want) | (got.isnan() & want.isnan())
        odd = int((~got.isfinite() & ~same).sum())
        lost = int((got.isfinite() & ~want.isfinite()).sum())
        said, of = [], f"of {got.numel()} values are"
        if odd:
            said.append(f"{odd} {of} NaN or infinite where the fidelity set has others")
        if lost:
            said.append(f"{lost} {of} finite where the fidelity set has NaN or infinity")
        if said:
            return OutputResult(name, False, "; ".join(said))
        finite = want.isfinite()
        delta = (got.double() - want.double()).abs()[finite]
        max_abs = float(delta.max()) if delta.numel() else 0.0
        ok = torch.allclose(got, want, atol=atol, rtol=rtol, equal_nan=True)
        detail = "" if ok else f"max |diff| {max_abs:.3g} beyond atol {atol:g}, rtol {rtol:g}"
        return OutputResult(name, ok, detail, max_abs if math.isfinite(max_abs) else None)
    try:
        value = json.loads(json.dumps(got, allow_nan=False))
    except (TypeError, ValueError):
        return OutputResult(name, False, f"returned a {type(got).__name__}, not JSON")
    ok = _same(value, want)
    return OutputResult(name, ok, "" if ok else f"{_short(value)}, expected {_short(want)}")


def _same(a: Any, b: Any) -> bool:
    """JSON values equal in value and type: `true` is not `1`, and `1` is not `1.0`."""
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    return bool(a == b)


def _short(value: Any, limit: int = 80) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def check_model(
    name: str,
    *,
    hosts: Sequence[Store] | None = None,
    trust_code: bool = False,
    weights: str | Path | None = None,
    backend: str | None = None,
) -> tuple[ModelCard, FidelityReport]:
    """Check a published model, or a local model folder, against its fidelity set.

    `name` is a logical name, an `hf://` address or a folder. The card is checked first
    (`check_card`, which also checks the files of the set). `weights` is a folder made by
    `rebuild`, for a `rebuild` model whose repository has no weights; without it, a model
    given by name uses the weights that `load` makes or finds. `backend` names the build, for a
    model with several.
    """
    from tysirai.api import _fetch, _rebuilt_weights, check_model_files
    from tysirai.core.model import WEIGHTS_NAME, GraphModel
    from tysirai.models.cards import build_folder, check_card, folder_card

    folder = Path(name)
    cached = not folder.is_dir()
    if cached:
        folder, resolved, pinned = _fetch(name, hosts, backend, stacklevel=3)
        if (
            resolved is not None
            and weights is None
            and check_model_files(resolved, folder_card(folder), backend)
        ):  # as `load`: made from the originals, once
            weights = _rebuilt_weights(resolved, pinned, folder, backend, trust_code=trust_code)
    card = check_card(folder, trust_code=trust_code, partial=cached, backend=backend)
    if card.fidelity is None:
        raise FidelityError(f"{card.name}@{card.version}: the card names no fidelity set")
    if weights is not None and card.build(backend).kind != "rebuild":
        raise FidelityError(
            f"{card.name}@{card.version}: weights from another folder are only for a rebuild model"
        )
    published = build_folder(folder, card, backend)
    source = Path(weights) if weights is not None else published
    if not (source / WEIGHTS_NAME).is_file():
        raise FidelityError(
            f"{card.name}@{card.version}: no {WEIGHTS_NAME}; for a rebuild model, run rebuild "
            "and pass its output folder as weights"
        )
    if source != published and _document(source).model_dump() != _document(published).model_dump():
        # compared before anything is built: a different graph never runs its code
        raise FidelityError(f"{source}: its graph differs from the graph of {card.name}")
    model = GraphModel.from_pretrained(source, trust_code=trust_code)
    tolerances = card.fidelity.tolerances
    return card, check_fidelity(model, folder / card.fidelity.set, tolerances)


def _document(folder: Path) -> Any:
    from tysirai.core.model import CONFIG_NAME
    from tysirai.core.schema import load_document

    return load_document(folder / CONFIG_NAME)
