r"""Model folders, fidelity sets and card drafts of the STR models (issue 45).

The models are listed in `catalog/configs/str/models.yaml`; each has a graph in
`catalog/configs/str/<name>/config.json`. The stages run in this order:

    python scripts/str_models.py configs                      # configs from the DTR configs
    python scripts/str_models.py stage    --staging DIR       # model folders from the Hub weights
    DTR_SRC=... python scripts/str_models.py dtr --staging DIR  # DTR's outputs (DTR environment)
    python scripts/str_models.py fidelity --staging DIR       # fidelity sets and card drafts
    python scripts/str_models.py card     --staging DIR       # cards of the hosted models

1. `configs` converts the DTR configuration of `Bekhouche/<name>` with `from_dtr`, applies
   the `fixes` of `models.yaml`, checks the conversion notes against `models.yaml`, and
   writes `config.json`.
2. `stage` downloads the converted weights `model.safetensors` of `Bekhouche/<name>`, renames
   them with `weight_map` (`core.compat.dtr`), loads them strictly into the graph, and writes
   the model folder `DIR/<name>` with `save_pretrained`. A `hosted` model also gets `LICENSE`,
   the license file of its original repository (from the GitHub API), with the copyright line
   of `models.yaml` first when the file does not have it. It also renders the 16 fidelity
   inputs: 8 words, black on white, with Pillow's default font, each cropped to the text with
   a small margin and resized to 48 x 160; then the same words made harder (`HARD`: blur,
   noise, rotation, low contrast, bold text, a tight crop), with a fixed seed. They form a
   float32 batch `(16, 3, 48, 160)` with integer values in [0, 255], which is what
   `str.ImageProcessor@1` takes (the raw image batch). Working files go to `DIR/.work/<name>/`.
3. `dtr` runs DTR's own pipeline (DeepTextRecognition, not distributed with TysirAI) with the
   same Hub weights and configuration on the same inputs, one image at a time, and writes its
   outputs to `DIR/.work/<name>/dtr.json`. Set `DTR_SRC` to the `DeepTextRecognition` package
   folder and run it in an environment with DTR's dependencies (transformers, ...) and
   TysirAI. DTR is run as it computes, except MORN, which runs MORAN's test mode with
   `enhance=0` like `str.CustomMORNModel@1` (DTR ran the random training mode).
4. `fidelity` writes `DIR/<name>/fidelity/` (`make_fidelity_set`), checks that the labels of
   our model equal DTR's on every input (and the DAN confidences within `ATOL`), stores DTR's
   outputs as the expected outputs, runs `check_fidelity`, and writes `DIR/<name>/card_draft.yaml`.
5. `card`, for the `hosted` models: makes `tysirai_card.yaml` from the draft (which moves to
   `DIR/.work/<name>/`), then checks the card and the fidelity set (`check_model`). The folder
   is then ready to publish.

A model that was never in DTR has no `hub` in `models.yaml`: its `config.json` is written by
hand, `stage` converts its original checkpoint (`--originals ORIG`, the files of `originals`)
with `catalog/configs/str/<name>/weight_map.yaml`, and the reference outputs come from the original
code instead of DTR:

    ORIGINAL_SRC=MGP python scripts/str_models.py reference --staging DIR --originals ORIG \
        --model MGP-STR-Base-STR --model MGP-STR-Base-Union14M-STR
    ORIGINAL_SRC=PARSEQ python scripts/str_models.py reference --staging DIR --originals ORIG \
        --model PARSeq-STR

`ORIGINAL_SRC` is the folder of the original code of the selected models (at the commit of
their `reference.commit`), so one run selects only models of one repository; the runner of
each model is in `scripts/str_original.py` (field `reference.runner`). It writes
`DIR/.work/<name>/reference.json`, which `fidelity` then uses in place of `dtr.json`.

A `rebuild` model (none at present: every model of `models.yaml` is hosted) has a later
stage, which needs the original checkpoints:

    python scripts/str_models.py keys     --originals ORIG --model NAME   # help write the map
    python scripts/str_models.py finalize --staging DIR --originals ORIG

`ORIG` is a folder with the original files under the names of `models.yaml` (`originals`). Its
path is used for this run only and never written to any file. `keys` prints the tensor names of
the original files next to those of the graph, to write
`catalog/configs/str/<name>/weight_map.yaml`.
`finalize` turns `DIR/<name>` into a `rebuild` repository: it hashes the original files, adds
the weight map, moves `model.safetensors` out, makes the card with the `rebuild` sources, and
checks that `rebuild` reproduces the weights and that the rebuilt model passes its fidelity set.

Built on: huggingface_hub, safetensors, torch, Pillow, pyyaml.
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from safetensors.torch import load_file, save_file

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "catalog" / "configs" / "str"
MODELS_FILE = CONFIGS / "models.yaml"
ORG = "tysirai"
VERSION = "v1"
WORK = ".work"
FIDELITY = "fidelity"
DRAFT = "card_draft.yaml"
REFERENCE = "reference.json"
"""Outputs of the original code on the fidelity inputs (models that were never in DTR)."""
MAP_NAME = "weight_map.yaml"
ATOL = 1e-5
"""Tolerance of the floating-point outputs (DAN confidences) against DTR's."""

WORDS = ["coffee", "street", "house", "2026", "market", "london", "open", "42"]
WORDS_CASED = ["Coffee", "STREET", "house", "2026", "Market", "LONDON", "open", "42"]
IMAGE_SIZE = (48, 160)  # height, width of the rendered words
FONT_SIZE = 40
MARGIN = 4  # pixels around the text before resizing
HARD = [
    "blur",  # Gaussian blur, radius 2
    "noise",  # Gaussian noise, sigma 40
    "rotate+",  # rotated by 4 degrees
    "rotate-",  # rotated by -5 degrees
    "contrast",  # grey text on a grey ground (110 on 150)
    "bold",  # thick strokes
    "tight",  # cropped into the text by 2 pixels
    "blur+noise",  # blur, radius 1.5, then noise, sigma 25
]
"""Effects of the 8 harder samples, applied in turn to the 8 words."""
SEED = 45


def load_models() -> dict[str, dict[str, Any]]:
    data = yaml.safe_load(MODELS_FILE.read_text(encoding="utf-8"))
    models: dict[str, dict[str, Any]] = data["models"]
    return models


def select(models: dict[str, dict[str, Any]], names: list[str] | None) -> list[str]:
    if not names:
        return list(models)
    unknown = sorted(set(names) - set(models))
    if unknown:
        sys.exit(f"unknown models {unknown}; models.yaml lists {list(models)}")
    return names


def hub_revision(repo: str) -> str:
    from huggingface_hub import HfApi

    sha = HfApi().model_info(repo).sha
    if sha is None:
        sys.exit(f"{repo}: no revision")
    return sha


def hub_file(repo: str, filename: str, revision: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, filename, revision=revision))


def fixed_dtr_config(spec: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """The DTR configuration with the `fixes` of `models.yaml` applied (`module.argument`)."""
    config = copy.deepcopy(config)
    for target, value in spec.get("fixes", {}).items():
        module, _, arg = target.partition(".")
        config["modules"][module]["config"]["args"][arg] = value
    return config


# Stage 1: configs ------------------------------------------------------------------------


def cmd_configs(options: argparse.Namespace) -> None:
    from tysirai.core.compat.dtr import from_dtr

    models = load_models()
    for name in select(models, options.model):
        spec = models[name]
        if "hub" not in spec:
            print(f"{name}: config.json is written by hand (not a DTR model)")
            continue
        revision = hub_revision(spec["hub"])
        dtr = json.loads(hub_file(spec["hub"], "config.json", revision).read_text("utf-8"))
        conversion = from_dtr(fixed_dtr_config(spec, dtr))
        if conversion.notes != spec["dtr_notes"]:
            sys.exit(
                f"{name}: conversion notes {conversion.notes}, models.yaml has {spec['dtr_notes']}"
            )
        folder = CONFIGS / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_bytes(conversion.document.to_json().encode("utf-8"))
        print(f"{name}: config.json from {spec['hub']}@{revision[:12]}")


# Stage 2: stage --------------------------------------------------------------------------


def render_words(words: list[str], effects: list[str | None]) -> torch.Tensor:
    """The words as a float32 batch `(B, 3, H, W)` with integer values in [0, 255]: black text
    on a white ground, cropped to the text, resized, then made harder by `effects` (`HARD`,
    or None for a clean sample). Deterministic: the noise comes from a fixed seed."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    font = ImageFont.load_default(size=FONT_SIZE)
    height, width = IMAGE_SIZE
    rng = np.random.default_rng(SEED)
    images = []
    for word, effect in zip(words, effects, strict=True):
        ink, ground = ("#6e6e6e", "#969696") if effect == "contrast" else ("black", "white")
        stroke = 2 if effect == "bold" else 0
        margin = -2 if effect == "tight" else MARGIN
        left, top, right, bottom = font.getbbox(word, stroke_width=stroke)
        size = (right - left + 2 * margin, bottom - top + 2 * margin)
        image = Image.new("RGB", size, ground)
        ImageDraw.Draw(image).text(
            (margin - left, margin - top), word, fill=ink, font=font, stroke_width=stroke
        )
        if effect in ("rotate+", "rotate-"):
            angle = 4 if effect == "rotate+" else -5
            image = image.rotate(angle, Image.Resampling.BILINEAR, expand=True, fillcolor=ground)
        image = image.resize((width, height), Image.Resampling.BILINEAR)
        if effect in ("blur", "blur+noise"):
            image = image.filter(ImageFilter.GaussianBlur(2 if effect == "blur" else 1.5))
        pixels = np.array(image).astype(np.float64)
        if effect in ("noise", "blur+noise"):
            sigma = 40 if effect == "noise" else 25
            pixels += rng.normal(0.0, sigma, pixels.shape[:2])[..., None]  # grey noise
        pixels = np.clip(np.rint(pixels), 0, 255).astype(np.float32)
        images.append(torch.from_numpy(pixels).permute(2, 0, 1))
    return torch.stack(images).contiguous()


def correct(spec: dict[str, Any], words: list[str], labels: list[str]) -> int:
    """How many labels are the word (in lower case for a case-insensitive model)."""
    if not spec["case_sensitive"]:
        words = [w.lower() for w in words]
    return sum(a == b for a, b in zip(words, labels, strict=True))


def fidelity_words(spec: dict[str, Any]) -> tuple[list[str], list[str | None]]:
    """The 16 words of the fidelity set and the effect of each (None: clean)."""
    words = WORDS_CASED if spec["case_sensitive"] else WORDS
    return words + words, [None] * len(words) + list(HARD)


def converted_model(name: str, spec: dict[str, Any], weights: Path) -> Any:
    """The graph of `catalog/configs/str/<name>` with converted weights, loaded strictly: the Hub
    weights of a DTR model (DTR's weight map), or the original checkpoint of another model
    (`catalog/configs/str/<name>/weight_map.yaml`)."""
    from tysirai.core.compat.dtr import weight_map
    from tysirai.core.model import GraphModel
    from tysirai.models.remap import RemapError, WeightMap, apply_map, check_state
    from tysirai.models.safety import load_checkpoint

    model = GraphModel(CONFIGS / name / "config.json")
    if "hub" in spec:
        state = apply_map(load_file(weights), WeightMap.parse(weight_map(model.document)))
    else:
        wmap = WeightMap.parse(yaml.safe_load((CONFIGS / name / MAP_NAME).read_text("utf-8")))
        if spec.get("checkpoint_format") in ("lightning", "mmengine"):
            tensors = importlib.import_module("str_original").training_state(weights)
        else:
            tensors = load_checkpoint(weights, key=wmap.key)
        state = apply_map(tensors, wmap)
    problems = check_state(state, model.executor.state_dict())
    if problems:
        raise RemapError(problems)
    model.executor.load_state_dict(state, strict=True)
    return model.eval()


def license_text(spec: dict[str, Any]) -> tuple[str, str]:
    """The license file of the original repository (GitHub API), with the copyright line of
    `models.yaml` first when the file does not contain it; and the path of the file."""
    import base64
    import urllib.request

    repo = spec["code"].removeprefix("https://github.com/")
    request = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/license",
        headers={"Accept": "application/vnd.github+json", "User-Agent": "tysirai-scripts"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        data = json.loads(response.read())
    text = base64.b64decode(data["content"]).decode("utf-8")
    if spec["copyright"] not in text:
        text = f"{spec['copyright']}\n\n{text}"
    return text, f"{spec['code']}/blob/HEAD/{data['path']}"


def clear_stale(work: Path) -> None:
    """Remove the outputs made from an earlier staging, which must be made again from this one."""
    for stale in (REFERENCE, "dtr.json", DRAFT):
        (work / stale).unlink(missing_ok=True)


def cmd_stage(options: argparse.Namespace) -> None:
    from tysirai.hosts.integrity import sha256_file
    from tysirai.models.fidelity import run

    staging = Path(options.staging)
    models = load_models()
    for name in select(models, options.model):
        spec = models[name]
        if "hub" in spec:
            revision = hub_revision(spec["hub"])
            weights = hub_file(spec["hub"], "model.safetensors", revision)
            record: dict[str, Any] = {"hub": spec["hub"], "revision": revision}
        else:
            if not options.originals:
                print(f"{name}: not a DTR model; skipped (give --originals to stage it)")
                continue
            (weights,) = original_paths(spec, Path(options.originals))
            record = {"original": weights.name, "sha256": sha256_file(weights)}
        model = converted_model(name, spec, weights)
        folder = staging / name
        if folder.exists():
            shutil.rmtree(folder)
        model.save_pretrained(folder)
        work = staging / WORK / name
        work.mkdir(parents=True, exist_ok=True)
        clear_stale(work)
        if spec["kind"] == "hosted" and spec["code_license"] != "unknown":
            text, source = license_text(spec)
            (folder / "LICENSE").write_bytes(text.encode("utf-8"))
            record["license_file"] = source
        words, effects = fidelity_words(spec)
        inputs = {"images": render_words(words, effects)}
        save_file(inputs, work / "inputs.safetensors")
        record["words"], record["effects"] = words, effects
        (work / "stage.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        labels = run(model, inputs)["text:labels"]
        digest = sha256_file(folder / "model.safetensors")
        right = correct(spec, words, labels)
        print(f"{name}: staged, model.safetensors {digest}; {right}/{len(words)} read correctly")


# Stage 3: dtr ----------------------------------------------------------------------------


def import_dtr() -> Any:
    """DTR's `Pipeline` and `PipelineConfig`, from the folder in `DTR_SRC`."""
    src = os.environ.get("DTR_SRC")
    if not src:
        sys.exit("set DTR_SRC to the DeepTextRecognition package folder")
    path = Path(src)
    sys.path.insert(0, str(path.parent if (path / "__init__.py").is_file() else path))
    pipelines = importlib.import_module("DeepTextRecognition.pipelines.base_pipeline")
    morn = importlib.import_module("DeepTextRecognition.models.custom.morrn")

    def test_mode(self: Any, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        # MORAN's test mode, as str.CustomMORNModel@1 (enhance=0); DTR ran the training mode
        return self.morn(x, test=True, enhance=0)

    morn.CustomMORNModel.forward = test_mode
    return pipelines


def cmd_dtr(options: argparse.Namespace) -> None:
    pipelines = import_dtr()
    staging = Path(options.staging)
    models = load_models()
    for name in select(models, options.model):
        if "hub" not in models[name]:
            print(f"{name}: not a DTR model; use the reference stage")
            continue
        work = staging / WORK / name
        record = json.loads((work / "stage.json").read_text(encoding="utf-8"))
        hub, revision = record["hub"], record["revision"]
        dtr = json.loads(hub_file(hub, "config.json", revision).read_text("utf-8"))
        config = fixed_dtr_config(models[name], dtr)
        pipeline = pipelines.Pipeline(pipelines.PipelineConfig.from_dict(config))
        state = load_file(hub_file(hub, "model.safetensors", revision))
        pipeline.load_state_dict(state, strict=True)
        pipeline.eval()
        images = load_file(work / "inputs.safetensors")["images"]
        outputs: dict[str, list[Any]] = {}
        with torch.no_grad():
            for image in images:  # one at a time: DTR mixed the images of a batch (SRN)
                result = pipeline(image.clone())
                for key, value in result.items():
                    node, _, label = key.partition(":")
                    if node != "tokenizer":
                        sys.exit(f"{name}: unexpected DTR output {key}")
                    (item,) = value
                    if isinstance(item, torch.Tensor):
                        item = float(item.float())
                    outputs.setdefault(f"text:{label}", []).append(item)
        (work / "dtr.json").write_text(json.dumps(outputs, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: DTR labels {outputs['text:labels']}")


def cmd_reference(options: argparse.Namespace) -> None:
    """The outputs of the original code on the fidelity inputs, for models without `hub`."""
    src = os.environ.get("ORIGINAL_SRC")
    if not src:
        sys.exit("set ORIGINAL_SRC to the folder of the original code")
    sys.path.insert(0, str(Path(__file__).parent))
    runners = importlib.import_module("str_original")
    staging = Path(options.staging)
    models = load_models()
    for name in select(models, options.model):
        spec = models[name]
        if "hub" in spec:
            print(f"{name}: a DTR model; use the dtr stage")
            continue
        work = staging / WORK / name
        (checkpoint,) = original_paths(spec, Path(options.originals))
        images = load_file(work / "inputs.safetensors")["images"]
        predict = getattr(runners, spec["reference"]["runner"])(Path(src), checkpoint)
        outputs = predict(images)
        del predict  # the next model loads only after this one is released
        text = json.dumps(outputs, indent=2) + "\n"
        (work / REFERENCE).write_text(text, encoding="utf-8")
        print(f"{name}: original labels {outputs['text:labels']}")


# Stage 4: fidelity -----------------------------------------------------------------------


def card_draft(name: str, spec: dict[str, Any], folder: Path, tolerances: dict) -> dict:
    """The card of `name`, without `files` (hashed by `make_card`). A `rebuild` model also has
    no SHA-256 of its original files yet: they are left empty, for `finalize`."""
    from tysirai.core.graph import Graph
    from tysirai.models.cards import Interface

    graph = Graph.build(folder / "config.json")
    hosted = spec["kind"] == "hosted"
    draft: dict[str, Any] = {
        "card": "model-card/2",
        "name": f"{ORG}/{name}",
        "version": VERSION,
        "kind": spec["kind"],
        "task": graph.document.task,
        "interface": Interface.from_graph(graph).model_dump(),
        "lineage": {
            "paper": spec["paper"],
            "original_code": spec["code"],
            "original_weights": spec["download"][0]["url"],
            "training_data": [{"dataset": d} for d in spec["training_data"]],
        },
        "licenses": {
            "code": spec["code_license"],
            "weights": spec["weights_license"],
            "training_data": "unknown",
        },
        "fidelity": {"set": FIDELITY, "tolerances": tolerances},
    }
    url = spec["download"][0]["url"]
    if hosted:
        first = f"Weights converted from the original release ({url}) to TysirAI; outputs "
    else:
        first = (
            f"Weights rebuilt locally from the original release ({url}) with the weight map "
            "of this repository; outputs "
        )
    checked = (
        f"the original implementation ({spec['code']})"
        if "hub" not in spec
        else "the DeepTextRecognition (DTR) implementation"
    )
    draft["notes"] = [
        first + f"checked against {checked}.",
        *spec.get("card_notes", []),
    ]
    todo = ["files: SHA-256 of the model files (make_card: the card stage or finalize)"]
    if not hosted:
        sources = []
        for original in spec["originals"]:
            source = {"url": spec["download"][0]["url"], "sha256": ""}
            if original.get("prefix"):
                source["prefix"] = original["prefix"]
            sources.append(source)
        draft["rebuild"] = {"method": "remap", "sources": sources, "map": MAP_NAME}
        todo = [
            "rebuild.sources: sha256 is empty; the SHA-256 of each original file (finalize)",
            f"{MAP_NAME}: weight map from the original key names (finalize)",
            *todo,
        ]
    notes = [
        "code_license_note",
        "weights_license_note",
        "copyright",
        "copyright_note",
        "training_data_note",
        "dtr_notes",
        "notes",
    ]
    draft["draft"] = {
        "todo": todo,
        "original_files": [o["file"] for o in spec["originals"]],
        "download": spec["download"],
        "notes": {k: spec[k] for k in notes if spec.get(k)},
    }
    if hosted and spec["code_license"] != "unknown":
        draft["draft"]["license_file"] = "LICENSE: the license of the original repository"
    return draft


def cmd_fidelity(options: argparse.Namespace) -> None:
    from tysirai.core.model import GraphModel
    from tysirai.hosts.integrity import sha256_file
    from tysirai.models.cards import Tolerance
    from tysirai.models.fidelity import (
        EXPECTED,
        EXPECTED_JSON,
        check_fidelity,
        load_set,
        make_fidelity_set,
    )

    staging = Path(options.staging)
    models = load_models()
    failed = []
    for name in select(models, options.model):
        folder, work = staging / name, staging / WORK / name
        if not (work / "stage.json").is_file():
            print(f"{name}: not staged; skipped")
            continue
        original = "hub" not in models[name]
        source = "the original code" if original else "DTR"
        path = work / (REFERENCE if original else "dtr.json")
        reference = json.loads(path.read_text(encoding="utf-8"))
        model = GraphModel.from_pretrained(folder)
        inputs = load_file(work / "inputs.safetensors")
        target = folder / FIDELITY
        make_fidelity_set(model, inputs, target)
        _, ours = load_set(target)
        if set(ours) != set(reference):
            sys.exit(f"{name}: our outputs {sorted(ours)}, {source}: {sorted(reference)}")
        texts, tensors, tolerances = {}, {}, {}
        report = []
        for output, value in sorted(reference.items()):
            if isinstance(ours[output], torch.Tensor):
                want = torch.tensor(value, dtype=ours[output].dtype)
                gap = float((ours[output].double() - want.double()).abs().max())
                report.append(f"{output} max |diff| {gap:.3g}")
                if gap > ATOL:
                    failed.append(f"{name}: {output} differs from {source} by {gap:.3g}")
                tensors[output] = want
                tolerances[output] = {"atol": ATOL}
            else:
                differ = [
                    i for i, (a, b) in enumerate(zip(ours[output], value, strict=True)) if a != b
                ]
                report.append(f"{output} {len(value) - len(differ)}/{len(value)} equal")
                if differ:
                    failed.append(
                        f"{name}: {output} differs from {source} on inputs {differ}: ours "
                        f"{[ours[output][i] for i in differ]}, {source} "
                        f"{[value[i] for i in differ]}"
                    )
                texts[output] = value
                tolerances[output] = {}
        # the expected outputs are those of the reference (DTR or the original code)
        (target / EXPECTED).unlink(missing_ok=True)
        (target / EXPECTED_JSON).unlink(missing_ok=True)
        if tensors:
            save_file(tensors, target / EXPECTED)
        if texts:
            text = json.dumps(texts, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
            (target / EXPECTED_JSON).write_bytes(text.encode("utf-8"))
        checked = check_fidelity(model, target, {k: Tolerance(**v) for k, v in tolerances.items()})
        if not checked.ok:
            failed += [f"{name}: {r.name}: {r.detail}" for r in checked.failures]
        draft = card_draft(name, models[name], folder, tolerances)
        draft["draft"]["published_weights_sha256"] = sha256_file(folder / "model.safetensors")
        stage = json.loads((work / "stage.json").read_text(encoding="utf-8"))
        if original:
            draft["draft"]["converted_from"] = f"{stage['original']}, SHA-256 {stage['sha256']}"
        else:
            draft["draft"]["converted_from"] = f"{stage['hub']}@{stage['revision']}"
        if "license_file" in stage:
            draft["draft"]["license_file"] += f", from {stage['license_file']}"
        (folder / DRAFT).write_bytes(
            yaml.safe_dump(draft, sort_keys=False, allow_unicode=True, width=100).encode("utf-8")
        )
        status = "passes" if checked.ok else "FAILS"
        right = correct(models[name], stage["words"], reference["text:labels"])
        report.append(f"{source} reads {right}/{len(stage['words'])} correctly")
        print(f"{name}: {'; '.join(report)}; check_fidelity {status}")
    if failed:
        sys.exit("\n".join(failed))


# Later stage: keys and finalize (needs the original checkpoints) -------------------------


def original_paths(spec: dict[str, Any], originals: Path) -> list[Path]:
    paths = [originals / o["file"] for o in spec["originals"]]
    missing = [p.name for p in paths if not p.is_file()]
    if missing:
        sys.exit(f"missing original files {missing} in the folder given with --originals")
    return paths


def cmd_keys(options: argparse.Namespace) -> None:
    from tysirai.core.model import GraphModel
    from tysirai.models.safety import load_checkpoint

    models = load_models()
    for name in select(models, options.model):
        spec = models[name]
        for original, path in zip(
            spec["originals"], original_paths(spec, Path(options.originals)), strict=True
        ):
            prefix = original.get("prefix") or ""
            print(f"== {name}: {path.name} (prefix {prefix!r})")
            tensors = load_checkpoint(path, key=options.key)
            for key, t in tensors.items():
                print(f"  {prefix}{key} {list(t.shape)} {t.dtype}")
        print(f"== {name}: the graph")
        for key, t in GraphModel(CONFIGS / name / "config.json").executor.state_dict().items():
            print(f"  {key} {list(t.shape)} {t.dtype}")


def cmd_card(options: argparse.Namespace) -> None:
    from tysirai.core.model import GraphModel
    from tysirai.models.cards import CARD_NAME as CARD_FILE
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import check_fidelity, check_model

    staging = Path(options.staging)
    models = load_models()
    for name in select(models, options.model):
        if models[name]["kind"] != "hosted":
            print(f"{name}: a rebuild model; its card is made by finalize")
            continue
        folder, work = staging / name, staging / WORK / name
        if not (folder / DRAFT).exists() and not (work / DRAFT).exists():
            print(f"{name}: no card draft (run fidelity first); skipped")
            continue
        if (folder / DRAFT).exists():
            os.replace(folder / DRAFT, work / DRAFT)  # not a file of the model
        draft = yaml.safe_load((work / DRAFT).read_text(encoding="utf-8"))
        card = make_card(
            folder,
            name=draft["name"],
            version=draft["version"],
            kind="hosted",
            licenses=draft["licenses"],
            lineage=draft["lineage"],
            fidelity=draft["fidelity"],
            notes=draft["notes"],
            external=models[name].get("external"),
        )
        # The fidelity set is checked before the card is written: a folder whose model fails
        # its set never gets a card, so it cannot be published by mistake.
        model = GraphModel.from_pretrained(folder)
        report = check_fidelity(model, folder / FIDELITY, card.fidelity.tolerances)
        if not report.ok:
            (folder / CARD_FILE).unlink(missing_ok=True)
            sys.exit(f"{name}: fidelity fails: {[r.detail for r in report.failures]}")
        card.save(folder)
        check_card(folder)
        _, report = check_model(str(folder))
        if not report.ok:
            (folder / CARD_FILE).unlink(missing_ok=True)
            sys.exit(f"{name}: fidelity fails: {[r.detail for r in report.failures]}")
        print(f"{name}: tysirai_card.yaml written; card and fidelity set pass")


def cmd_finalize(options: argparse.Namespace) -> None:
    from tysirai.core.model import WEIGHTS_NAME
    from tysirai.hosts.integrity import sha256_file
    from tysirai.models.cards import check_card, make_card
    from tysirai.models.fidelity import check_model
    from tysirai.models.remap import WeightMap, rebuild

    staging = Path(options.staging)
    models = load_models()
    for name in select(models, options.model):
        spec = models[name]
        if spec["kind"] != "rebuild":
            print(f"{name}: a hosted model; its card is made by the card stage")
            continue
        folder, work = staging / name, staging / WORK / name
        wmap = CONFIGS / name / MAP_NAME
        if not wmap.is_file():
            # TODO: write catalog/configs/str/<name>/weight_map.yaml from the original key names
            # (python scripts/str_models.py keys ...), then run finalize again.
            sys.exit(f"{name}: TODO {wmap.relative_to(ROOT)} is missing; see the keys stage")
        WeightMap.load(wmap)
        paths = original_paths(spec, Path(options.originals))
        draft = yaml.safe_load((folder / DRAFT).read_text(encoding="utf-8"))
        for source, path in zip(draft["rebuild"]["sources"], paths, strict=True):
            source["sha256"] = sha256_file(path)
        # the folder becomes the rebuild repository: weights out, map in, draft out
        published = work / WEIGHTS_NAME
        if (folder / WEIGHTS_NAME).exists():
            os.replace(folder / WEIGHTS_NAME, published)
        shutil.copyfile(wmap, folder / MAP_NAME)
        os.replace(folder / DRAFT, work / DRAFT)
        card = make_card(
            folder,
            name=draft["name"],
            version=draft["version"],
            kind="rebuild",
            licenses=draft["licenses"],
            lineage=draft["lineage"],
            fidelity=draft["fidelity"],
            rebuild=draft["rebuild"],
            notes=draft["notes"],
        )
        card.save(folder)
        check_card(folder)
        rebuilt = work / "rebuilt"
        weights = rebuild(folder, paths, out=rebuilt)
        if sha256_file(weights) != sha256_file(published):
            sys.exit(f"{name}: the rebuilt weights differ from the staged ones")
        _, report = check_model(str(folder), weights=rebuilt)
        if not report.ok:
            sys.exit(f"{name}: fidelity fails: {[r.detail for r in report.failures]}")
        print(f"{name}: rebuild repository ready; rebuilt weights match, fidelity passes")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    stages = {
        "configs": (cmd_configs, "catalog/configs/str/<name>/config.json from the DTR configs"),
        "stage": (cmd_stage, "model folders from the Hub weights, and the fidelity inputs"),
        "dtr": (cmd_dtr, "DTR's outputs on the fidelity inputs (needs DTR_SRC)"),
        "reference": (cmd_reference, "outputs of the original code (needs ORIGINAL_SRC)"),
        "fidelity": (cmd_fidelity, "fidelity sets from DTR's outputs, and card drafts"),
        "card": (cmd_card, "cards of the hosted models"),
        "keys": (cmd_keys, "tensor names of the original files and of the graph"),
        "finalize": (cmd_finalize, "rebuild repositories from the original files"),
    }
    for command, (function, text) in stages.items():
        sub = commands.add_parser(command, help=text)
        sub.set_defaults(function=function)
        sub.add_argument("--model", action="append", help="only this model (repeatable)")
        if command not in ("configs", "keys"):
            sub.add_argument("--staging", required=True, help="folder of the model folders")
        if command in ("keys", "finalize", "reference"):
            sub.add_argument(
                "--originals", required=True, help="folder of the original files (not stored)"
            )
        if command == "stage":
            sub.add_argument("--originals", help="folder of the original files (not stored)")
        if command == "keys":
            sub.add_argument("--key", help="nested state dict of the files (state_dict)")
    options = parser.parse_args()
    options.function(options)


if __name__ == "__main__":
    main()
