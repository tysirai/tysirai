"""Make the folder of a new version of a model, with one build each under `backends/`
(`model-card/4`): its PyTorch build, and an ONNX or TensorFlow Lite build when asked for.

    python scripts/model_builds.py SOURCE OUT [--to onnx] [--to tflite] --version v2

SOURCE is the folder of a model with its weights and its fidelity set, in either layout. Its
PyTorch files are copied as they are. Each other build is the exported network (`tysirai export`)
in the graph of the PyTorch build, and must pass the same fidelity set, within the tolerances of
the card, when it is loaded from OUT. When one does not, OUT is deleted and the script says which
output differs. Nothing is published.

The PyTorch build also gets the list of its layers, `layers.json`. When the list cannot be made,
the card says why, and the folder is made all the same.

For maintainers: a user exports a model with `tysirai export`.

Built on: tysirai.models.export.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import tysirai
from tysirai.core.model import GraphModel
from tysirai.core.node import copy_node
from tysirai.hosts.integrity import sha256_file
from tysirai.models.cards import (
    BACKENDS,
    ModelCard,
    NoLayers,
    check_card,
    make_card,
)
from tysirai.models.export import ExportError, ExportResult, export
from tysirai.models.fidelity import check_model
from tysirai.models.layers import CONSTANTS, FILE

NODES = {"onnx": "onnx.Network@1", "tflite": "tflite.Network@1"}


def converted(model: GraphModel, made: ExportResult, kind: str) -> GraphModel:
    """`model` with the exported file in place of its network."""
    document = json.loads(model.document.to_json())
    nodes, about = document["nodes"], made.manifest
    name = about["network"][0] if len(about["network"]) == 1 else "network"
    for node in about["network"]:
        del nodes[node]
    if name in nodes:
        raise ValueError(f"the graph has a node {name!r} beside its network")
    ports: dict[str, Any] = {}
    renamed: dict[str, str] = {}
    for out in about["outputs"]:
        node, _, port = out["from"].partition(":")
        port = port if port not in ports else f"{node}_{port}"
        was = model.graph.output_port(out["from"])  # the same port, so the same interface
        about_port = {
            "dims": list(was.dims[1:]), "dtype": was.dtype, "semantic": was.semantic,
            "optional": was.optional,
        }  # fmt: skip
        ports[port] = {"name": out["name"], **{k: v for k, v in about_port.items() if v}}
        renamed[out["from"]] = f"{name}:{port}"
    for spec in nodes.values():
        spec["inputs"] = {k: renamed.get(v, v) for k, v in spec["inputs"].items()}
    document["outputs"] = {k: renamed.get(v, v) for k, v in document["outputs"].items()}
    params = (document.get("params") or {}).items()  # the file has the settings of its network
    document["params"] = {k: v for k, v in params if v.split(".")[0] not in about["network"]}
    if document.get("runtime"):
        document["runtime"] = _runtime(document["runtime"], nodes, renamed)
    args = {"file": about["file"], "input": about["input"]["name"], "outputs": ports}
    nodes[name] = {"type": NODES[kind], "args": args, "inputs": {"x": about["input"]["from"]}}
    build = GraphModel(document)
    for node in build.executor.keys:
        if node == name:
            build.executor.node(node).load_files(made.folder)
        else:
            copy_node(model.executor.node(node), build.executor.node(node))
    return build.eval()


def _runtime(runtime: dict[str, Any], kept: dict[str, Any], renamed: dict[str, str]) -> Any:
    """The serving profile without what it says about the nodes inside the exported network."""

    def there(port: str) -> bool:
        return ":" not in port or port in renamed or port.split(":")[0] in kept

    out = dict(runtime)
    out["edges"] = {
        renamed.get(k, k): v for k, v in (runtime.get("edges") or {}).items() if there(k)
    }
    out["taps"] = [renamed.get(k, k) for k in runtime.get("taps") or [] if there(k)]
    out["nodes"] = {k: v for k, v in (runtime.get("nodes") or {}).items() if k in kept}
    out["placement"] = {
        k: v
        for k, v in (runtime.get("placement") or {}).items()
        if any(n == k or n.startswith(f"{k}__") for n in kept)
    }
    return out


def add_builds(source: Path, out: Path, kinds: Sequence[str], version: str) -> ModelCard:
    """Write `out` from the model folder `source` with a build for each of `kinds`."""
    card = check_card(source)
    if card.build("torch").kind != "hosted":
        raise ValueError(f"{card.name}: its weights are not in the folder, so no build can be made")
    if card.fidelity is None:
        raise ValueError(f"{card.name}: a build needs a fidelity set to be checked on")
    out.mkdir(parents=True)  # never over another model
    try:
        _write(source, out, kinds, version, card)
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return ModelCard.load(out)


def _write(source: Path, out: Path, kinds: Sequence[str], version: str, card: ModelCard) -> None:
    assert card.fidelity is not None
    for rel in card.all_files():
        shared = rel.startswith((f"{BACKENDS}/", f"{card.fidelity.set}/", "LICENSE", "NOTICE"))
        target = out / rel if shared else out / BACKENDS / "torch" / rel
        if target.parent == out / BACKENDS / "torch" and target.name in (FILE, CONSTANTS):
            continue  # of the earlier version: the list names its model
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / rel, target)
    builds: dict[str, dict[str, Any]] = {
        name: build.model_dump(exclude={"files"}, exclude_none=True)
        for name, build in (card.backends or {"torch": card.build()}).items()
    }
    model = tysirai.load(f"file://{source}", backend="torch")
    for kind in kinds:
        with tempfile.TemporaryDirectory() as tmp:
            made = export(f"file://{source}", Path(tmp) / kind, to=kind, say=print)
            converted(model, made, kind).save_pretrained(out / BACKENDS / kind)
        differences = made.manifest["check"]["max_abs_diff"]
        builds[kind] = {"made_from": "torch", "max_abs_diff": differences}
    new = make_card(
        out, name=card.name, version=version, licenses=card.licenses, builds=builds,
        default_backend=card.backend(),
    )  # fmt: skip
    kept = ("lineage", "fidelity", "notes", "model_type", "external", "blueprint_note")
    new.model_copy(update={field: getattr(card, field) for field in kept}).save(out)
    for name in check_card(out).backends or {}:
        _, report = check_model(str(out), backend=name)
        if not report.ok:
            wrong = "; ".join(f"{r.name}: {r.detail}" for r in report.failures)
            raise ValueError(f"the build {name} does not pass the fidelity set: {wrong}")
    _add_layers(out)


def _add_layers(out: Path) -> None:
    """Write the list of the layers into the PyTorch build of `out`, or the reason into its card."""
    card = ModelCard.load(out)
    assert card.backends is not None
    files, reason = dict(card.backends["torch"].files), None
    with tempfile.TemporaryDirectory() as tmp:
        try:
            made = export(f"file://{out.resolve()}", Path(tmp) / "layers", to="layers", say=print)
        except ExportError as exc:
            reason = NoLayers(reason=str(exc).strip().splitlines()[0].strip())
        else:
            for file in sorted(made.folder.iterdir()):
                shutil.copyfile(file, out / BACKENDS / "torch" / file.name)
                files[file.name] = sha256_file(file)
    build = card.backends["torch"].model_copy(update={"files": files, "layers": reason})
    card.model_copy(update={"backends": {**card.backends, "torch": build}}).save(out)
    check_card(out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--to", action="append", default=[], choices=sorted(NODES))
    parser.add_argument("--version", required=True)
    args = parser.parse_args(argv)
    card = add_builds(args.source.resolve(), args.out, args.to, args.version)
    for name, build in (card.backends or {}).items():
        size = sum((args.out / BACKENDS / name / f).stat().st_size for f in build.files)
        print(f"{name}: {size / 1e6:.1f} MB, differences {build.max_abs_diff or '-'}")
        if build.layers is not None:
            print(f"{name}: no {FILE}: {build.layers.reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
