"""`tysirai export`: the network of a graph to ONNX, checked on the fidelity set."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pytest
import torch
from typer.testing import CliRunner

from tysirai.api import load
from tysirai.cli.main import app
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor, Text
from tysirai.eval import evaluator
from tysirai.hosts.filesystem import FilesystemHost
from tysirai.models import export as export_module
from tysirai.models.cards import make_card
from tysirai.models.export import (
    MANIFEST,
    ExportError,
    export,
    find_cut,
    load_export,
    onnx_runner,
)
from tysirai.models.fidelity import make_fidelity_set
from tysirai.nodes.hub import HubEncoder

pytest.importorskip("onnxscript")
ort = pytest.importorskip("onnxruntime")

runner = CliRunner()
LICENSES = {"code": "Apache-2.0", "weights": "Apache-2.0", "training_data": "unknown"}


@register_node("exporttest.Scale@1")
class Scale(Node):
    """A processor without weights."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", "D")}
    outputs: ClassVar[dict[str, Port]] = {"out": Tensor("B", "D")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"out": inputs["x"] * 2}


@register_node("exporttest.Words@1")
class Words(Node):
    """A decoder: the argmax class as a word."""

    inputs: ClassVar[dict[str, Port]] = {"logits": Tensor("B", "K")}
    outputs: ClassVar[dict[str, Port]] = {"labels": Text("B", semantic="text")}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"labels": ["w" * (int(i) + 1) for i in inputs["logits"].argmax(-1)]}


@register_node("exporttest.Hub@1")
class Hub(HubEncoder):
    """An encoder whose weights are in another repository."""

    def weights(self) -> dict[str, torch.Tensor]:
        return {"1.weight": torch.linspace(-1, 1, 96).reshape(8, 12)}

    def build(self, weights: Any) -> torch.nn.Module:
        net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 8, bias=False))
        net.load_state_dict(weights)
        return net

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"features": self.load()(inputs["pixels"])}


@register_node("exporttest.Detector@1")
class Detector(Node):
    """A network that runs outside torch."""

    inputs: ClassVar[dict[str, Port]] = {"x": Tensor("B", 3, "H", "W")}
    outputs: ClassVar[dict[str, Port]] = {"out": Tensor("B", 3, "H", "W")}

    def external_size(self) -> dict[str, int]:
        return {"parameters": 1, "weights_bytes": 4}

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"out": inputs["x"] * 2}


def document(nodes: dict[str, Any] | None = None, outputs: dict[str, str] | None = None) -> dict:
    return {
        "schema": "graph/1",
        "task": "cls/toy",
        "inputs": {"x": "features"},
        "nodes": nodes
        or {
            "pre": {"type": "exporttest.Scale@1", "inputs": {"x": "x"}},
            "proj": {
                "type": "torch.nn.Linear",
                "args": {"in_features": 16, "out_features": 8},
                "inputs": {"x": "pre:out"},
            },
            "act": {"type": "torch.nn.ReLU", "inputs": {"x": "proj:out"}},
            "head": {
                "type": "cls.LinearHead@1",
                "args": {"in_features": 8, "num_classes": 3},
                "inputs": {"features": "act:out"},
            },
            "words": {"type": "exporttest.Words@1", "inputs": {"logits": "head:logits"}},
        },
        "outputs": outputs or {"text:labels": "words:labels", "cls:probs": "head:probs"},
    }


def published(tmp_path: Path, doc: dict | None = None, tolerances: dict | None = None) -> Path:
    """A model folder with its fidelity set and card."""
    torch.manual_seed(0)
    model = GraphModel(doc or document())
    path = model.save_pretrained(tmp_path / "toy")
    torch.manual_seed(1)
    make_fidelity_set(model, {"x": torch.randn(8, 16)}, path / "fidelity")
    make_card(
        path,
        name="tysirai/toy",
        version="v1",
        licenses=LICENSES,
        fidelity={"set": "fidelity", "tolerances": tolerances or {"cls:probs": {"atol": 1e-6}}},
    ).save(path)
    return path


def test_the_network_runs_from_the_first_weights_to_the_tensors_of_the_outputs() -> None:
    model = GraphModel(document())
    cut = find_cut(model.graph, model.executor)
    assert cut.start == "pre:out"
    assert cut.ends == ["head:logits", "head:probs"]  # the decoder reads the logits
    assert cut.nodes == ["proj", "act", "head"]
    assert cut.before == ["pre"] and cut.after == ["words"]
    given = find_cut(model.graph, model.executor, start="proj:out", ends=["head:logits"])
    assert given.nodes == ["act", "head"] and given.ends == ["head:logits", "head:probs"]


@register_node("exporttest.Fusion@1")
class Fusion(Node):
    """Text from two decoders and the probabilities, with a score."""

    inputs: ClassVar[dict[str, Port]] = {
        "a": Text("B"), "b": Text("B"), "probs": Tensor("B", "K")
    }  # fmt: skip
    outputs: ClassVar[dict[str, Port]] = {
        "labels": Text("B", semantic="text"), "score": Tensor("B", semantic="cls.probs")
    }  # fmt: skip

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"labels": inputs["a"], "score": inputs["probs"].amax(-1)}


def test_a_decoder_of_several_values_gives_an_end_for_each() -> None:
    nodes = document()["nodes"]
    nodes["more"] = {"type": "exporttest.Words@1", "inputs": {"logits": "act:out"}}
    read = {"a": "words:labels", "b": "more:labels", "probs": "head:probs"}
    nodes["fusion"] = {"type": "exporttest.Fusion@1", "inputs": read}
    model = GraphModel(
        document(nodes, {"text:labels": "fusion:labels", "cls:probs": "fusion:score"})
    )
    cut = find_cut(model.graph, model.executor)
    assert cut.ends == ["head:logits", "act:out", "head:probs"]
    assert cut.nodes == ["proj", "act", "head"] and set(cut.after) == {"words", "more", "fusion"}


@pytest.mark.parametrize(
    ("start", "ends", "message"),
    [
        ("nothing:out", (), "no node output"),
        ("y", (), "no graph input"),
        (None, ("words:labels",), "not a tensor"),
        ("head:logits", ("proj:out",), "reads the graph input 'x'"),
    ],
)
def test_a_wrong_cut_is_refused(start: str | None, ends: tuple, message: str) -> None:
    model = GraphModel(document())
    with pytest.raises(ExportError, match=message):
        find_cut(model.graph, model.executor, start, ends)


def test_a_graph_without_torch_weights_has_no_network() -> None:
    nodes = {
        "pre": {"type": "exporttest.Scale@1", "inputs": {"x": "x"}},
        "words": {"type": "exporttest.Words@1", "inputs": {"logits": "pre:out"}},
    }
    doc = document(nodes, {"text:labels": "words:labels"})
    model = GraphModel(doc)
    with pytest.raises(ExportError, match="no node has torch weights"):
        find_cut(model.graph, model.executor)


def test_export_writes_a_checked_onnx_file(tmp_path: Path) -> None:
    folder = published(tmp_path)
    result = export(f"file://{folder}", tmp_path / "out")
    manifest = json.loads((tmp_path / "out" / MANIFEST).read_text(encoding="utf-8"))
    assert manifest == result.manifest
    assert manifest["input"] == {
        "name": "input", "from": "pre:out", "shape": ["batch", 16], "dtype": "float32",
    }  # fmt: skip
    assert [o["from"] for o in manifest["outputs"]] == ["head:logits", "head:probs"]
    assert manifest["python"] == {"before": ["pre"], "after": ["words"]}
    assert all(r["ok"] for r in manifest["check"]["outputs"])
    assert manifest["check"]["samples"] == 8
    model = GraphModel.from_pretrained(folder).eval()
    x = torch.randn(5, 16)  # another batch size than the trace
    session = ort.InferenceSession(str(result.file), providers=["CPUExecutionProvider"])
    logits = session.run(["head_logits"], {"input": (x * 2).numpy()})[0]
    with torch.no_grad():
        want = model.executor.run({"x": x})
    assert want["outputs"]["cls:probs"].shape == (5, 3)
    assert torch.allclose(
        torch.from_numpy(logits).softmax(-1), want["outputs"]["cls:probs"], atol=1e-5
    )


def test_a_fidelity_set_outside_the_model_folder_is_refused(tmp_path: Path) -> None:
    from tysirai.models.cards import CARD_NAME

    folder = published(tmp_path)
    shutil.copytree(folder / "fidelity", tmp_path / "outside")
    card = folder / CARD_NAME
    card.write_text(
        card.read_text(encoding="utf-8").replace("set: fidelity", "set: ../outside"),
        encoding="utf-8",
    )
    with pytest.raises(ExportError, match="not a folder of the model"):
        export(f"file://{folder}", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def with_encoder(tmp_path: Path, *, detector: bool = False) -> Path:
    """A head on an encoder of another repository, maybe after a detector."""
    pinned = {"model": "someone/encoder", "revision": "a" * 40, "file": "enc.safetensors"}
    nodes: dict[str, Any] = {
        "enc": {
            "type": "exporttest.Hub@1",
            "args": {**pinned, "sha256": "b" * 64, "dtype": "float32"},
            "inputs": {"pixels": "det:out" if detector else "x"},
        },
        "head": {
            "type": "cls.LinearHead@1",
            "args": {"in_features": 8, "num_classes": 3},
            "inputs": {"features": "enc:features"},
        },
    }
    if detector:
        nodes["det"] = {"type": "exporttest.Detector@1", "inputs": {"x": "x"}}
    doc = {**document(nodes, {"cls:probs": "head:probs"}), "inputs": {"x": "image"}}
    torch.manual_seed(0)
    model = GraphModel(doc)
    path = model.save_pretrained(tmp_path / "toy")
    make_fidelity_set(model, {"x": torch.randn(4, 3, 2, 2)}, path / "fidelity")
    external = {"repository": "someone/encoder", "revision": "a" * 40, "license": "MIT"}
    make_card(
        path, name="tysirai/toy", version="v1", licenses=LICENSES, external=[external],
        fidelity={"set": "fidelity", "tolerances": {"cls:probs": {"atol": 1e-6}}},
    ).save(path)  # fmt: skip
    return path


def test_the_network_of_another_repository_is_in_the_file(tmp_path: Path) -> None:
    result = export(f"file://{with_encoder(tmp_path)}", tmp_path / "out")
    about = result.manifest
    assert about["network"] == ["enc", "head"] and about["input"]["from"] == "x"
    assert about["weights_of"] == [{
        "node": "enc", "repository": "someone/encoder", "commit": "a" * 40,
        "files": {"enc.safetensors": "b" * 64}, "license": "MIT",
    }]  # fmt: skip
    run = onnx_runner(result.file, ["input", *(o["name"] for o in about["outputs"])])
    assert run(np.zeros((2, 3, 2, 2), dtype=np.float32))[0].shape[0] == 2
    assert about["check"]["differ"] == []


def test_a_network_that_cannot_be_in_the_file_stops_the_export(tmp_path: Path) -> None:
    source = f"file://{with_encoder(tmp_path, detector=True)}"
    with pytest.raises(ExportError, match=r"\['det'\] keep a network of their own"):
        export(source, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    said: list[str] = []
    part = export(source, tmp_path / "out", start="det:out", say=said.append)
    assert part.manifest["left_out"] == ["det"] and part.manifest["network"] == ["enc", "head"]
    assert any("not in the file" in line for line in said)


def test_a_network_above_the_limit_of_one_file_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(export_module, "MAX_ONNX", 100)
    with pytest.raises(ExportError, match="GB of weights"):
        export(f"file://{with_encoder(tmp_path)}", tmp_path / "out")


def test_other_scores_behind_the_same_class_give_a_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = onnx_runner

    def moved(file: Any, names: list[str]) -> Any:
        run = real(file, names)
        return lambda x: [o + 2.5 if o.dtype == np.float32 else o for o in run(x)]

    monkeypatch.setattr(export_module, "onnx_runner", moved)
    doc = document(outputs={"text:labels": "words:labels"})
    source = published(tmp_path, doc, tolerances={})
    done = runner.invoke(app, ["export", f"file://{source}", "--out", str(tmp_path / "out")])
    assert done.exit_code == 0, done.output
    assert "warning: head:logits" in done.output and "2.5" in done.output
    check = json.loads((tmp_path / "out" / MANIFEST).read_text(encoding="utf-8"))["check"]
    assert check["equal"] and check["differ"] == ["head:logits"]


def test_an_end_given_by_hand_is_computed_for_the_export(tmp_path: Path) -> None:
    doc = document(outputs={"text:labels": "words:labels"})  # nothing asks the head for probs
    folder = published(tmp_path, doc, {"text:labels": {"atol": 0}})
    result = export(f"file://{folder}", tmp_path / "out", ends=["head:probs"])
    assert [o["from"] for o in result.manifest["outputs"]] == ["head:probs", "head:logits"]


def test_an_export_that_changes_the_outputs_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = published(tmp_path)
    run = ort.InferenceSession.run

    def wrong(self: Any, names: Any, feed: Any) -> list:
        return [-out for out in run(self, names, feed)]  # another class wins

    monkeypatch.setattr(ort.InferenceSession, "run", wrong)
    with pytest.raises(
        ExportError, match=r"changes the outputs: cls:probs: max \|diff\| .*text:labels"
    ):
        export(f"file://{folder}", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_command_prints_the_manifest(tmp_path: Path) -> None:
    folder = published(tmp_path)
    out = tmp_path / "out"
    result = runner.invoke(app, ["export", f"file://{folder}", "--out", str(out), "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["model"] == "tysirai/toy@v1"
    again = runner.invoke(app, ["export", f"file://{folder}", "--out", str(out)])
    assert again.exit_code == 1 and "not an empty folder" in " ".join(again.output.split())


def test_an_onnx_file_has_no_path_of_this_computer(tmp_path: Path) -> None:
    """The exporter of torch gives each node the Python stack that made it."""
    folder = published(tmp_path)
    data = export(f"file://{folder}", tmp_path / "out").file.read_bytes()
    assert b"stack_trace" not in data
    for path in (export_module.__file__, torch.__file__, str(Path.home())):
        assert path.encode() not in data


def test_tflite_without_onnx2tf_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = published(tmp_path)
    monkeypatch.setattr("tysirai.models.export.shutil.which", lambda name: None)
    with pytest.raises(ExportError, match="needs onnx2tf"):
        export(f"file://{folder}", tmp_path / "out", to="tflite")
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(
    shutil.which("onnx2tf") is None and not os.environ.get("TYSIRAI_TFLITE_TEST"),
    reason="needs onnx2tf on the PATH, or TYSIRAI_TFLITE_TEST=1 to run it with uvx",
)
def test_tflite_export_is_checked(tmp_path: Path) -> None:
    pytest.importorskip("ai_edge_litert")
    folder = published(tmp_path)
    result = export(f"file://{folder}", tmp_path / "out", to="tflite")
    manifest = result.manifest
    assert result.file.name == "model.tflite" and manifest["format"] == "tflite"
    assert manifest["onnx"]["file"] == "model.onnx" and (tmp_path / "out" / "model.onnx").is_file()
    assert all(r["ok"] for r in manifest["check"]["outputs"])
    assert "onnx2tf" in manifest["tools"]


@pytest.fixture
def exported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The export of a model published on a host of the user configuration."""
    root = tmp_path / "store"
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "config.yaml").write_text(
        json.dumps({"hosts": [{"name": "lab", "kind": "filesystem", "root": root.as_posix()}]}),
        encoding="utf-8",
    )
    FilesystemHost("lab", str(root)).publish(published(tmp_path), "tysirai/toy", "v1")
    return export("tysirai/toy@v1", tmp_path / "out").folder


def test_a_loaded_export_runs_the_file_between_the_python_nodes(exported: Path) -> None:
    original = load("tysirai/toy@v1")
    model = load_export(exported)
    assert model.export is not None and model.export["format"] == "onnx"
    assert model.card.name == "tysirai/toy" and model.provenance is not None
    x = torch.randn(5, 16)
    want = original(x=x)
    with torch.no_grad():  # the network of the graph is not what runs
        for weight in model.parameters():
            weight.zero_()
    model.executor.check_ports = True
    got = model(x=x)
    assert got["text:labels"] == want["text:labels"]
    assert torch.allclose(got["cls:probs"], want["cls:probs"], atol=1e-5)


def test_the_run_of_an_export_is_not_the_one_of_the_model(exported: Path) -> None:
    original, model = load("tysirai/toy@v1"), load_export(exported)
    identity = evaluator.model_identity(model)
    assert identity == {**evaluator.model_identity(original), "export": model.export["sha256"]}
    section = evaluator._model_section(model)
    assert section["name"] == "tysirai/toy@v1 (onnx export)"  # no board selects this name
    assert "engine" not in section["export"]
    with pytest.raises(ValueError, match="no overrides"):
        evaluator.load_model(f"file://{exported}", overrides={"head.num_classes": 3})


def test_a_changed_export_is_refused(exported: Path) -> None:
    file, manifest = exported / "model.onnx", exported / MANIFEST
    original, text = file.read_bytes(), manifest.read_text(encoding="utf-8")
    file.write_bytes(original + b"\0")
    with pytest.raises(ExportError, match="SHA-256"):
        load_export(exported)
    file.write_bytes(original)

    def changed(message: str, **fields: Any) -> None:
        manifest.write_text(json.dumps({**json.loads(text), **fields}), encoding="utf-8")
        with pytest.raises(ExportError, match=message):
            load_export(exported)

    source = json.loads(text)["provenance"]
    changed("other files", provenance={**source, "files": {}})
    changed("no published model", provenance=None)
    changed("its network is not", network=["proj"])
    changed("with a file beside it", file="../model.onnx")
    changed("not a valid export manifest", input=None)


def test_fp16_is_written_beside_the_checked_file(tmp_path: Path) -> None:
    folder = published(tmp_path)
    result = export(f"file://{folder}", tmp_path / "out", precision="fp16")
    manifest = result.manifest
    assert result.file.name == "model-fp16.onnx" and manifest["precision"] == "fp16"
    assert manifest["bytes"] == result.file.stat().st_size
    assert manifest["onnx"]["file"] == "model.onnx" and (tmp_path / "out" / "model.onnx").is_file()
    import onnx

    kinds = {w.data_type for w in onnx.load(result.file).graph.initializer}
    assert onnx.TensorProto.FLOAT16 in kinds and onnx.TensorProto.FLOAT not in kinds


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"precision": "int4"}, "expected one of"),
        ({"precision": "fp16", "to": "tflite"}, "for ONNX only"),
        ({"precision": "int8"}, "needs a calibration split"),
        ({"precision": "fp16", "calibrate": "a/b@v1:train"}, "others none"),
        ({"precision": "int8", "calibrate": "a/b@v1:train", "samples": 0}, "at least 1"),
        ({"precision": "int8", "calibrate": "train"}, "expected dataset@version:split"),
    ],
)
def test_wrong_precision_options_are_refused(
    tmp_path: Path, options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ExportError, match=message):
        export(f"file://{published(tmp_path)}", tmp_path / "out", **options)
    assert not (tmp_path / "out").exists()


def features(row: int) -> torch.Tensor:
    return torch.randn(1, 16, generator=torch.Generator().manual_seed(row))


@pytest.fixture
def split(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A registered split of 20 rows; the processor of the toy model reads 16 numbers, so the
    rows are turned into them here."""
    from datasets import Dataset

    rows = Dataset.from_dict({"sample_id": [f"s/{i}" for i in range(20)], "image": range(20)})
    source = SimpleNamespace(card=SimpleNamespace(name="lab/toy", version="v1"))
    monkeypatch.setattr("tysirai.data.loaders.resolve_split", lambda *a, **k: source)
    monkeypatch.setattr("tysirai.data.loaders.read_split", lambda *a, **k: rows)
    monkeypatch.setattr("tysirai.eval.protocol.scored_by", lambda *a: [])
    monkeypatch.setattr(
        export_module, "_pixels",
        lambda model, cut, rows: (2 * features(i).numpy() for i in rows["image"]),  # as Scale
    )  # fmt: skip


def test_int8_records_its_calibration_and_is_evaluated_apart(
    exported: Path, tmp_path: Path, split: Any
) -> None:
    def make(out: str, seed: int) -> dict[str, Any]:
        return export(
            "tysirai/toy@v1", tmp_path / out, precision="int8", calibrate="lab/toy:train",
            samples=5, seed=seed,
        ).manifest  # fmt: skip

    manifest = make("int8", 0)
    used = manifest["calibration"]
    assert (used["dataset"], used["split"], used["samples"]) == ("lab/toy@v1", "train", 5)
    assert len(set(used["ids"])) == 5
    assert manifest["check"]["equal"] is False  # the probabilities are not within 1e-4
    assert make("again", 0)["calibration"] == used != make("other", 1)["calibration"]
    model = load_export(tmp_path / "int8")
    assert evaluator._model_section(model)["name"] == "tysirai/toy@v1 (onnx int8 export)"
    x = torch.cat([features(int(i.removeprefix("s/"))) for i in used["ids"]])
    got, want = model(x=x)["cls:probs"], load("tysirai/toy@v1")(x=x)["cls:probs"]
    assert torch.allclose(got, want, atol=0.05)  # close on the samples of the calibration


def test_int8_is_not_calibrated_on_a_test_split(
    tmp_path: Path, split: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = published(tmp_path)

    def refused(part: str, message: str) -> None:
        with pytest.raises(ExportError, match=message):
            export(
                f"file://{folder}", tmp_path / "out", precision="int8",
                calibrate=f"lab/toy@v1:{part}",
            )  # fmt: skip
        assert not (tmp_path / "out").exists()

    refused("test_b", "named as a test split")
    monkeypatch.setattr("tysirai.eval.protocol.scored_by", lambda *a: ["toy/board@v1"])
    refused("curve", "tested on by toy/board@v1")


def test_a_reduced_file_with_values_that_are_not_finite_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = published(tmp_path)
    real = export_module._fp16

    def overflow(source: Path, file: Path) -> None:
        import onnx

        real(source, file)
        model = onnx.load(file)
        for weight in model.graph.initializer:
            if weight.data_type == onnx.TensorProto.FLOAT16:
                weight.raw_data = b"\x00\x7e" * (len(weight.raw_data) // 2)  # nan
        onnx.save(model, file)

    monkeypatch.setattr(export_module, "_fp16", overflow)
    with pytest.raises(ExportError, match="not finite"):
        export(f"file://{folder}", tmp_path / "out", precision="fp16")
    assert not (tmp_path / "out").exists()


def test_an_exported_file_is_timed_on_the_cpu_only(exported: Path) -> None:
    from tysirai.eval.latency import benchmark_latency

    with pytest.raises(evaluator.EvaluationError, match="runs on the CPU"):
        benchmark_latency(f"file://{exported}", device="cuda")


def test_a_file_that_fails_on_one_sample_alone_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trace covers batches of 2 and more, so a batch of 1 is checked apart."""
    folder = published(tmp_path)
    run = ort.InferenceSession.run

    def wrong(self: Any, names: Any, feed: Any) -> list:
        sign = -1 if len(feed["input"]) == 1 else 1
        return [sign * out for out in run(self, names, feed)]

    monkeypatch.setattr(ort.InferenceSession, "run", wrong)
    with pytest.raises(ExportError, match="changes the outputs"):
        export(f"file://{folder}", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_the_calibration_images_are_batches_of_one(tmp_path: Path) -> None:
    from PIL import Image

    model = GraphModel(document())
    cut = find_cut(model.graph, model.executor)
    rows = [{"image": Image.new("RGB", (5, 4), (1, 2, 3))}]
    (pixels,) = export_module._pixels(model, cut, rows)
    assert pixels.shape == (1, 3, 4, 5)  # one tensor, not a list: some processors need it
    assert pixels[0, :, 0, 0].tolist() == [2, 4, 6]  # through the node before the network


def test_int8_keeps_the_layer_normalization_in_float(tmp_path: Path) -> None:
    import onnx

    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.LayerNorm(8), torch.nn.Linear(8, 3))
    source, file = tmp_path / "net.onnx", tmp_path / "int8.onnx"
    torch.onnx.export(
        net, (torch.randn(2, 8),), str(source), dynamo=True, input_names=["input"],
        external_data=False, verbose=False,
    )  # fmt: skip
    export_module._int8(source, file, "input", iter(torch.randn(4, 2, 8).numpy()))
    nodes = onnx.load(file).graph.node
    made = {out: n.op_type for n in nodes for out in n.output}
    (norm,) = [n for n in nodes if n.op_type == "LayerNormalization"]
    assert all(made.get(name) != "DequantizeLinear" for name in norm.input[1:])  # its weights
    assert any(n.op_type == "QuantizeLinear" for n in nodes)
