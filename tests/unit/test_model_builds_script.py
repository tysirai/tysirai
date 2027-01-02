"""`scripts/model_builds.py`: an ONNX build beside the PyTorch one."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

import tysirai
from tysirai.core.model import GraphModel, IntegrityError
from tysirai.hosts.exporters.huggingface import check_readme, export_readme
from tysirai.hosts.integrity import sha256_file
from tysirai.models.cards import check_card, make_card
from tysirai.models.export import ExportError, export
from tysirai.models.fidelity import (
    FidelityReport,
    OutputResult,
    check_model,
    make_fidelity_set,
)
from tysirai.nodes.exported import OnnxNetwork

pytest.importorskip("onnxscript")
pytest.importorskip("onnxruntime")
X = torch.linspace(-1, 1, 64).reshape(4, 16)


@pytest.fixture(scope="module")
def script() -> ModuleType:
    path = Path(__file__).parents[2] / "scripts" / "model_builds.py"
    spec = importlib.util.spec_from_file_location("model_builds", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _source(folder: Path, doc: dict[str, Any], atol: float = 1e-5) -> Path:
    torch.manual_seed(0)
    model = GraphModel(doc).eval()
    model.save_pretrained(folder)
    make_fidelity_set(model, {"x": X}, folder / "fidelity")
    tolerances = {name: {"atol": atol} for name in doc["outputs"]}
    licenses = {"code": "Apache-2.0", "weights": "Apache-2.0", "training_data": "unknown"}
    make_card(
        folder, name="lab/Toy", version="v1", licenses=licenses, notes=["A note."],
        fidelity={"set": "fidelity", "tolerances": tolerances},
    ).save(folder)  # fmt: skip
    return folder


def test_an_onnx_build_is_made_checked_and_loaded(
    script: ModuleType, classifier_doc: dict[str, Any], tmp_path: Path
) -> None:
    source, out = _source(tmp_path / "toy", classifier_doc), tmp_path / "new"
    card = check_card(source)
    (source / "LICENSE").write_text("Apache-2.0")
    files = {**card.files, "LICENSE": sha256_file(source / "LICENSE")}
    card.model_copy(update={"files": files}).save(source)
    script.add_builds(source, out, ["onnx"], "v2")
    card = check_card(out)
    assert "LICENSE" in card.files  # shared by the builds
    assert (card.version, card.default_backend, card.notes) == ("v2", "torch", ["A note."])
    assert card.build("onnx").made_from == "torch" and card.build("onnx").max_abs_diff
    page = export_readme(card)
    assert '(default) | PyTorch | - | `tysirai.load("hf://lab/Toy@v2")` |' in page
    assert "| `onnx` | ONNX Runtime | `" in page and check_readme(page, card) == []
    assert "## Builds" not in export_readme(check_card(source))
    assert set(card.build("onnx").files) >= {"config.json", "model.onnx", "model.safetensors"}
    for backend in ("torch", "onnx"):
        assert check_model(str(out), backend=backend)[1].ok
    name = f"file://{out.as_posix()}"
    model, other = tysirai.load(name), tysirai.load(name, backend="onnx")
    assert [n.type for n in other.document.nodes.values()] == ["onnx.Network@1"]
    for batch in (1, 3):  # any batch size
        torch.testing.assert_close(other(x=X[:batch]), model(x=X[:batch]), atol=1e-5, rtol=1e-5)
    again = other.save_pretrained(tmp_path / "again")
    assert (again / "model.onnx").read_bytes() == (out / "backends/onnx/model.onnx").read_bytes()
    with pytest.raises(RuntimeError, match=r"model\.onnx is not loaded"):
        GraphModel(other.document)(x=X)
    with pytest.raises(FileExistsError):
        script.add_builds(source, out, ["onnx"], "v2")


def test_a_build_of_a_model_with_a_serving_profile_and_another_default(
    script: ModuleType, classifier_doc: dict[str, Any], tmp_path: Path
) -> None:
    classifier_doc["params"] = {"classes": "head.num_classes"}
    classifier_doc["runtime"] = {
        "taps": ["head:logits", "act:out", "x"],
        "edges": {"head:logits": {}, "proj:out": {}},
        "placement": {"head": "cpu"},
    }
    source, out = _source(tmp_path / "toy", classifier_doc), tmp_path / "new"
    card = script.add_builds(source, out, ["onnx"], "v2")
    name = f"file://{out.as_posix()}"
    runtime = tysirai.load(name, backend="onnx").document.runtime
    assert runtime is not None and runtime.taps == ["network:logits", "x"]
    assert list(runtime.edges) == ["network:logits"] and not runtime.placement
    # only this build is here, as after `load(..., backend="onnx")`: it has no parameter
    alone = shutil.copytree(out, tmp_path / "alone")
    shutil.rmtree(alone / "backends" / "torch")
    assert check_card(alone, partial=True, backend="onnx").interface.params
    card.model_copy(update={"default_backend": "onnx"}).save(out)
    made = export(name, tmp_path / "again", to="onnx")  # the PyTorch build is exported
    assert made.manifest["network"] == ["proj", "act", "head"]


def test_a_new_version_has_the_list_of_its_layers(
    script: ModuleType,
    classifier_doc: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source, out = _source(tmp_path / "toy", classifier_doc), tmp_path / "new"
    build = script.add_builds(source, out, [], "v2").build("torch")
    assert "layers.json" in build.files and build.layers is None
    document = json.loads((out / "backends/torch/layers.json").read_text(encoding="utf-8"))
    assert document["model"] == "lab/Toy@v2" and document["operations"]
    assert (out / "backends/torch" / document["weights"]["main"]["file"]).is_file()
    assert check_model(str(out))[1].ok

    def fails(*args: Any, **kwargs: Any) -> None:
        raise ExportError("the decoder stops at a step of the image\n\nFor more help")

    monkeypatch.setattr(script, "export", fails)
    card = script.add_builds(out, tmp_path / "third", [], "v3")  # without the list of v2
    assert card.build("torch").layers.reason == "the decoder stops at a step of the image"
    assert "layers.json" not in card.build("torch").files
    assert not (tmp_path / "third/backends/torch/layers.json").exists()


@pytest.mark.parametrize("file", ["../outside.onnx", "/outside.onnx", "a/../../b.onnx"])
def test_a_network_outside_the_model_folder_is_refused(file: str, tmp_path: Path) -> None:
    (tmp_path / "outside.onnx").write_bytes(b"x")
    (tmp_path / "model").mkdir()
    node = OnnxNetwork(file, "x", {"y": {"name": "y"}})
    with pytest.raises(IntegrityError, match="invalid file path"):
        node.load_files(tmp_path / "model")
    node._data = b"x"
    with pytest.raises(IntegrityError, match="invalid file path"):
        node.save_files(tmp_path / "model")


@pytest.mark.skipif(
    shutil.which("onnx2tf") is None and not os.environ.get("TYSIRAI_TFLITE_TEST"),
    reason="needs onnx2tf on the PATH, or TYSIRAI_TFLITE_TEST=1 to run it with uvx",
)
def test_a_tflite_build_gives_the_same_outputs(
    script: ModuleType, classifier_doc: dict[str, Any], tmp_path: Path
) -> None:
    pytest.importorskip("ai_edge_litert")
    source, out = _source(tmp_path / "toy", classifier_doc), tmp_path / "new"
    card = script.add_builds(source, out, ["onnx", "tflite"], "v2")
    assert list(card.backends) == ["torch", "onnx", "tflite"]
    name = f"file://{out.as_posix()}"
    model, other = tysirai.load(name), tysirai.load(name, backend="tflite")
    assert [n.type for n in other.document.nodes.values()] == ["tflite.Network@1"]
    torch.testing.assert_close(other(x=X), model(x=X), atol=1e-5, rtol=1e-5)


def test_a_build_outside_the_tolerance_leaves_nothing(
    script: ModuleType,
    classifier_doc: dict[str, Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = _source(tmp_path / "toy", classifier_doc)
    report = FidelityReport([OutputResult("y", False, "off")])
    monkeypatch.setattr(script, "check_model", lambda *a, **k: (None, report))
    with pytest.raises(ValueError, match="build torch does not pass the fidelity set: y: off"):
        script.add_builds(source, tmp_path / "bad", ["onnx"], "v2")
    assert not (tmp_path / "bad").exists()
