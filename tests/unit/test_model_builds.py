"""Models with their builds under `backends/` (`model-card/4`): card, loading and its readers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

import tysirai
from tysirai.api import read_graph, rebuild_model
from tysirai.core.model import GraphModel
from tysirai.hosts.filesystem import FilesystemHost
from tysirai.hosts.integrity import sha256_file
from tysirai.models.cards import (
    CARD_NAME,
    CardError,
    ModelCard,
    build_folder,
    check_card,
    make_card,
)
from tysirai.models.fidelity import check_model, make_fidelity_set

LICENSES = {"code": "Apache-2.0", "weights": "Apache-2.0", "training_data": "unknown"}
X = torch.linspace(-1, 1, 64).reshape(4, 16)


@pytest.fixture
def model(classifier_doc: dict[str, Any]) -> GraphModel:
    torch.manual_seed(0)
    return GraphModel(classifier_doc).eval()


def _card(folder: Path, **more: Any) -> ModelCard:
    card = make_card(
        folder,
        name="lab/Toy",
        version="v1",
        licenses=LICENSES,
        fidelity={"set": "fidelity", "tolerances": {"cls:probs": {"atol": 1e-6}}},
        **more,
    )
    card.save(folder)
    return card


@pytest.fixture
def folder(tmp_path: Path, model: GraphModel) -> Path:
    """Two builds of one model. The second has other weights, so that a test sees which one ran."""
    path = tmp_path / "toy"
    model.save_pretrained(path / "backends/torch")
    other = GraphModel(model.document)
    with torch.no_grad():
        for p in other.parameters():
            p.zero_()
    other.save_pretrained(path / "backends/onnx")
    make_fidelity_set(model, {"x": X}, path / "fidelity")
    _card(path, builds={"onnx": {"made_from": "torch", "max_abs_diff": {"cls:probs": 1e-7}}})
    return path


def _edit(folder: Path, change: Any) -> None:
    data = yaml.safe_load((folder / CARD_NAME).read_text(encoding="utf-8"))
    change(data)
    (folder / CARD_NAME).write_text(yaml.safe_dump(data), encoding="utf-8")


def test_the_card_lists_each_build(folder: Path) -> None:
    card = check_card(folder)
    data = yaml.safe_load((folder / CARD_NAME).read_text(encoding="utf-8"))
    assert data["card"] == "model-card/4" and data["default_backend"] == "torch"
    assert "kind" not in data and sorted(data["files"])[0].startswith("fidelity/")
    assert set(data["backends"]["onnx"]) == {"kind", "made_from", "files", "max_abs_diff"}
    assert set(data["backends"]["torch"]["files"]) == {
        "config.json",
        "model.safetensors",
        "tysirai.json",
    }
    assert build_folder(folder, card, "onnx") == folder / "backends/onnx"
    assert ModelCard.load(folder) == card


def test_a_model_at_the_root_is_one_pytorch_build(tmp_path: Path, model: GraphModel) -> None:
    path = model.save_pretrained(tmp_path / "old")
    make_fidelity_set(model, {"x": X}, path / "fidelity")
    card = _card(path)
    text = (path / CARD_NAME).read_text(encoding="utf-8")
    assert text.startswith("card: model-card/3\nname: lab/Toy\nversion: v1\nkind: hosted\ntask:")
    assert "backend" not in text
    assert card.build("torch") == card.build() and card.build().files == card.files
    assert build_folder(path, card) == path
    with pytest.raises(ValueError, match="no build 'onnx'"):
        card.build("onnx")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(default_backend="jax"), "default_backend"),
        (lambda d: d.update(kind="hosted"), "belong to a build"),
        (lambda d: d.update(card="model-card/3", kind="hosted"), "format model-card/4"),
        (lambda d: d["backends"].update(coreml=d["backends"]["onnx"]), "coreml"),
        (lambda d: d["backends"]["onnx"].update(made_from="onnx"), "no other build"),
        (lambda d: d["backends"]["onnx"].update(kind="rebuild"), r"backends\.onnx\.kind"),
        (lambda d: d["backends"]["onnx"]["files"].pop("tysirai.json"), "present but not listed"),
    ],
)
def test_a_wrong_card_is_refused(folder: Path, change: Any, message: str) -> None:
    _edit(folder, change)
    with pytest.raises(CardError, match=message):
        check_card(folder)


def test_the_builds_have_one_interface(folder: Path, classifier_doc: dict[str, Any]) -> None:
    classifier_doc["outputs"].popitem()
    GraphModel(classifier_doc).save_pretrained(folder / "backends/onnx")
    _card(folder)
    with pytest.raises(CardError, match="another interface than the default"):
        check_card(folder)


def test_each_reader_takes_the_build_that_is_named(
    folder: Path, tmp_path: Path, model: GraphModel
) -> None:
    host = FilesystemHost("lab", str(tmp_path / "store"), cache=tmp_path / "cache")
    host.publish(folder, "lab/Toy", "v1")
    expected = model(x=X)["cls:probs"]
    for name, hosts in ((f"file://{folder.as_posix()}", None), ("lab/Toy@v1", [host])):
        default = tysirai.load(name, hosts=hosts)
        assert default.backend == "torch" and torch.equal(default(x=X)["cls:probs"], expected)
        other = tysirai.load(name, hosts=hosts, backend="onnx")
        assert other.backend == "onnx" and not torch.equal(other(x=X)["cls:probs"], expected)
        assert read_graph(name, hosts=hosts, backend="onnx") == read_graph(name, hosts=hosts)
        with pytest.raises(ValueError, match="no build 'jax'"):
            tysirai.load(name, hosts=hosts, backend="jax")
    assert check_model("lab/Toy@v1", hosts=[host])[1].ok
    assert not check_model(str(folder), backend="onnx")[1].ok  # its weights are others
    stack = tysirai.build(
        {
            "schema": "graph/1",
            "inputs": {"x": "features"},
            "nodes": {"toy": {"type": "graph", "source": "lab/Toy@v1", "inputs": {"x": "x"}}},
            "outputs": {"cls:probs": "toy:cls:probs"},
        },
        hosts=[host],
    )
    assert torch.equal(stack(x=X)["cls:probs"], expected)


def test_only_the_build_that_is_used_is_downloaded(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from tysirai.cli.main import app
    from tysirai.hosts import resolver

    host = FilesystemHost("lab", str(tmp_path / "store"), cache=tmp_path / "cache")
    host.publish(folder, "lab/Toy", "v1")
    monkeypatch.setattr(resolver, "open_hosts", lambda: [host])
    cached = tmp_path / "cache/lab/Toy/v1/backends"

    def call(*args: str) -> Any:
        return CliRunner().invoke(app, [*args, "--json"])

    assert call("models", "get", "lab/Toy@v1").exit_code == 0
    assert [p.name for p in cached.iterdir()] == ["torch"]
    assert check_card(cached.parent, partial=True).default_backend == "torch"
    with pytest.raises(CardError, match="listed but missing"):
        check_card(cached.parent, partial=True, backend="onnx")
    with pytest.raises(CardError, match="listed but missing"):
        check_card(cached.parent)  # a folder to publish needs every build
    assert call("models", "check", "lab/Toy@v1").exit_code == 0
    assert call("models", "check", "lab/Toy@v1", "--backend", "onnx").exit_code == 1
    assert sorted(p.name for p in cached.iterdir()) == ["onnx", "torch"]
    (cached / "onnx/model.safetensors").unlink()
    check_card(cached.parent, partial=True)  # a damaged build does not stop another one
    with pytest.raises(CardError, match=r"onnx/model\.safetensors: listed but missing"):
        check_card(cached.parent, partial=True, backend="onnx")
    assert call("models", "get", "lab/Toy@v1", "--backend", "onnx").exit_code == 0
    assert (cached / "onnx/model.safetensors").is_file()
    wrong = call("models", "get", "lab/Toy@v1", "--backend", "jax")
    assert wrong.exit_code != 0 and "no build 'jax'" in wrong.output


def test_a_model_with_one_build_refuses_another(tmp_path: Path, model: GraphModel) -> None:
    path = model.save_pretrained(tmp_path / "old")
    make_fidelity_set(model, {"x": X}, path / "fidelity")
    _card(path)
    host = FilesystemHost("lab", str(tmp_path / "store"), cache=tmp_path / "cache")
    host.publish(path, "lab/Toy", "v1")
    for read in (tysirai.api.fetch, tysirai.load, read_graph):
        with pytest.raises(ValueError, match="no build 'onnx'"):
            read("lab/Toy@v1", hosts=[host], backend="onnx")
        read("lab/Toy@v1", hosts=[host], backend="torch")


def test_an_evaluation_and_a_stack_take_the_named_build(
    folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai import service
    from tysirai.eval import evaluator

    name = f"file://{folder.as_posix()}"
    seen: list[Any] = []
    monkeypatch.setattr("tysirai.eval.protocol.load_protocol", lambda name: name)
    monkeypatch.setattr(evaluator, "evaluate", lambda model, *a, **k: seen.append(model))
    service.evaluate(name, "toy")
    service.evaluate(name, "toy", backend="onnx")
    assert seen[0] == name and seen[1].backend == "onnx"  # the evaluator loads a plain name
    with pytest.raises(service.ServiceError, match="no build 'jax'"):
        service.evaluate(name, "toy", backend="jax")

    host = FilesystemHost("lab", str(tmp_path / "store"), cache=tmp_path / "cache")
    host.publish(folder, "lab/Toy", "v1")
    doc = {
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": {"toy": {"type": "graph", "source": "lab/Toy@v1", "inputs": {"x": "x"}}},
        "outputs": {"cls:probs": "toy:cls:probs"},
    }
    stack = tysirai.build(doc, hosts=[host], backend="onnx")
    assert stack.backend == "toy=onnx" and tysirai.build(doc, hosts=[host]).backend == "torch"
    found = stack(x=X)["cls:probs"]
    assert torch.equal(found, seen[1](x=X)["cls:probs"])


def test_a_rebuild_build_makes_its_weights_in_its_own_folder(
    tmp_path: Path, model: GraphModel
) -> None:
    path = tmp_path / "toy"
    build = model.save_pretrained(path / "backends/torch")
    original = (build / "model.safetensors").replace(tmp_path / "original.safetensors")
    rules = {"schema": "weight-map/1", "rules": [{"cast": {"match": ".*", "dtype": "float32"}}]}
    (build / "map.yaml").write_text(yaml.safe_dump(rules), encoding="utf-8")
    source = {"url": "https://example.org/original", "sha256": sha256_file(original)}
    make_fidelity_set(model, {"x": X}, path / "fidelity")
    rebuild = {"method": "remap", "sources": [source], "map": "map.yaml"}
    _card(path, builds={"torch": {"rebuild": rebuild}})
    assert check_card(path).build().kind == "rebuild"
    host = FilesystemHost("lab", str(tmp_path / "store"), cache=tmp_path / "cache")
    host.publish(path, "lab/Toy", "v1")
    out = rebuild_model("lab/Toy@v1", [original], hosts=[host])
    assert out.parts[-3:] == ("v1", "backends", "torch")
    loaded = tysirai.load("lab/Toy@v1", hosts=[host])
    assert torch.equal(loaded(x=X)["cls:probs"], model(x=X)["cls:probs"])


def test_the_agent_tools_read_the_default_build(folder: Path) -> None:
    from tysirai.mcp_server import Tools

    told = Tools([folder]).describe(f"file://{folder.as_posix()}")
    assert told["card"]["backends"]["onnx"]["kind"] == "hosted"
    assert "files" not in told["card"]["backends"]["onnx"]
