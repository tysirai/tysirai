"""Command line interface."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tysirai.cli.main import app
from tysirai.core.model import GraphModel

runner = CliRunner()


def write(tmp_path: Path, doc: dict, name: str = "g.json") -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_help_lists_commands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("validate", "describe", "render"):
        assert cmd in result.output


def test_validate_ok(tmp_path: Path, classifier_doc: dict) -> None:
    result = runner.invoke(app, ["validate", str(write(tmp_path, classifier_doc))])
    assert result.exit_code == 0
    assert "valid" in result.output


def test_validate_invalid_names_node_and_field(tmp_path: Path, classifier_doc: dict) -> None:
    del classifier_doc["nodes"]["head"]["inputs"]["features"]
    result = runner.invoke(app, ["validate", "--json", str(write(tmp_path, classifier_doc))])
    assert result.exit_code == 1
    report = json.loads(result.output)
    assert not report["valid"]
    assert any("nodes.head.inputs.features" in e for e in report["errors"])


def test_validate_migrate_prints_current_schema(tmp_path: Path, classifier_doc: dict) -> None:
    old = {k: v for k, v in classifier_doc.items() if k != "nodes"}
    old["schema"] = "graph/0"
    old["nodes"] = [{"name": n, **s} for n, s in classifier_doc["nodes"].items()]
    result = runner.invoke(app, ["validate", "--migrate", str(write(tmp_path, old))])
    assert result.exit_code == 0
    assert json.loads(result.output)["schema"] == "graph/1"


def test_usage_error_exit_code(tmp_path: Path) -> None:
    result = runner.invoke(app, ["validate", str(tmp_path / "missing.json")])
    assert result.exit_code == 2


def test_describe_graph_and_saved_model(tmp_path: Path, classifier_doc: dict) -> None:
    result = runner.invoke(app, ["describe", "--json", str(write(tmp_path, classifier_doc))])
    assert result.exit_code == 0
    names = {s["name"] for s in json.loads(result.output)}
    assert {"x", "cls:logits", "cls:probs", "classes"} <= names
    folder = GraphModel(classifier_doc).save_pretrained(tmp_path / "m")
    result = runner.invoke(app, ["describe", str(folder)])
    assert result.exit_code == 0
    assert "cls:probs" in result.output


def test_render_dot_and_mermaid(tmp_path: Path, classifier_doc: dict) -> None:
    path = write(tmp_path, classifier_doc)
    dot = runner.invoke(app, ["render", str(path)])
    assert dot.exit_code == 0 and dot.output.startswith("digraph")
    out = tmp_path / "g.mmd"
    mm = runner.invoke(app, ["render", str(path), "-f", "mermaid", "-o", str(out)])
    assert mm.exit_code == 0
    assert out.read_text(encoding="utf-8").startswith("flowchart LR")


def test_validate_non_utf8_file(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_bytes(bytes([0xFF, 0xFE, 0x00]) + b"garbage")
    result = runner.invoke(app, ["validate", "--json", str(path)])
    assert result.exit_code == 1
    assert "cannot read file" in json.loads(result.output)["errors"][0]


def test_describe_builds_no_node(tmp_path: Path, classifier_doc: dict, monkeypatch) -> None:
    import tysirai.core.registry as registry

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("describe must not build nodes")

    monkeypatch.setattr(registry.NodeType, "build", fail)
    result = runner.invoke(app, ["describe", str(write(tmp_path, classifier_doc))])
    assert result.exit_code == 0


def test_describe_meta_not_utf8(tmp_path: Path, classifier_doc: dict) -> None:
    folder = GraphModel(classifier_doc).save_pretrained(tmp_path / "m")
    (folder / "tysirai.json").write_bytes(bytes([0xFF, 0xFE, 0x41]))
    result = runner.invoke(app, ["describe", str(folder)])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # handled, not a traceback
    assert "not valid UTF-8 JSON" in result.output


def test_render_to_missing_directory(tmp_path: Path, classifier_doc: dict) -> None:
    path = write(tmp_path, classifier_doc)
    out = tmp_path / "missing" / "g.dot"
    result = runner.invoke(app, ["render", str(path), "-o", str(out)])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # handled, not a traceback
    assert "cannot write" in result.output


def test_describe_unreadable_meta(tmp_path: Path, classifier_doc: dict, monkeypatch) -> None:
    import tysirai.core.model as model

    folder = GraphModel(classifier_doc).save_pretrained(tmp_path / "m")

    def deny(*args: object, **kwargs: object) -> str:
        raise PermissionError("denied")

    monkeypatch.setattr(model.Path, "read_text", deny)
    result = runner.invoke(app, ["describe", str(folder)])
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "denied" in result.output


def test_brackets_are_printed_as_text(tmp_path: Path, classifier_doc: dict) -> None:
    result = runner.invoke(app, ["describe", str(write(tmp_path, classifier_doc))])
    assert result.exit_code == 0
    assert "[cls.probs]" in result.output
    del classifier_doc["nodes"]["head"]["inputs"]["features"]
    classifier_doc["inputs"]["[x]"] = "features"
    bad = runner.invoke(app, ["validate", str(write(tmp_path, classifier_doc, "bad.json"))])
    assert bad.exit_code == 1
    assert "'[x]'" in bad.output


def test_emoji_codes_are_printed_as_text(tmp_path: Path, classifier_doc: dict) -> None:
    # File names cannot contain ':' on Windows, so the code goes through an error message.
    classifier_doc["inputs"][":smile:"] = "features"
    result = runner.invoke(app, ["validate", str(write(tmp_path, classifier_doc))])
    assert result.exit_code == 1
    assert "':smile:'" in result.output


@pytest.mark.parametrize("command", ["validate", "describe", "render"])
def test_unregistered_code_is_refused_unless_trusted(
    tmp_path: Path, classifier_doc: dict, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    import tysirai.core.registry as registry

    path = "torch.nn.modules.activation.ReLU"  # not a plain torch.nn class: untrusted
    classifier_doc["nodes"]["act"]["type"] = path
    file = str(write(tmp_path, classifier_doc))
    imported: list[str] = []
    real = registry.import_string
    monkeypatch.setattr(registry, "import_string", lambda p: imported.append(p) or real(p))
    refused = runner.invoke(app, [command, file])
    assert refused.exit_code == 1 and path in refused.output
    assert imported == []  # refused before anything is imported
    assert runner.invoke(app, [command, file, "--trust-code"]).exit_code == 0
    assert path in imported
