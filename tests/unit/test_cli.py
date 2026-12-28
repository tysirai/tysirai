"""Command line interface."""

from __future__ import annotations

import json
import sys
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


@pytest.mark.parametrize(
    ("node", "arg", "value", "expected"),
    [
        ("proj", "in_features", "16", "nodes.proj.args.in_features: expected int, got '16'"),
        ("head", "num_classes", 3.5, "nodes.head.args.num_classes: expected int, got 3.5"),
        ("proj", "in_features", True, "nodes.proj.args.in_features: expected int, got True"),
    ],
)
def test_validate_checks_the_types_of_the_arguments(
    tmp_path: Path, classifier_doc: dict, node: str, arg: str, value: object, expected: str
) -> None:
    classifier_doc["nodes"][node]["args"][arg] = value
    result = runner.invoke(app, ["validate", "--json", str(write(tmp_path, classifier_doc))])
    assert result.exit_code == 1 and expected in json.loads(result.output)["errors"]


def test_validate_shape_tries_each_node_on_the_sizes(tmp_path: Path, classifier_doc: dict) -> None:
    good = write(tmp_path, classifier_doc, "good.json")
    assert runner.invoke(app, ["validate", str(good), "--shape", "x=16"]).exit_code == 0
    classifier_doc["nodes"]["head"]["args"]["in_features"] = 7  # proj gives 8
    bad = write(tmp_path, classifier_doc, "bad.json")
    assert runner.invoke(app, ["validate", str(bad)]).exit_code == 0  # sizes are not known
    result = runner.invoke(app, ["validate", "--json", str(bad), "--shape", "x=16"])
    assert result.exit_code == 1
    (error,) = json.loads(result.output)["errors"]
    assert error.startswith("nodes.head: ") and "7 is required" in error
    assert runner.invoke(app, ["validate", str(good), "--shape", "x=a"]).exit_code == 2
    assert runner.invoke(app, ["validate", str(good), "--shape", "x=16x4"]).exit_code == 2


def test_a_node_that_cannot_be_built_is_named(classifier_doc: dict) -> None:
    from tysirai.core.graph import GraphError

    nodes = classifier_doc["nodes"]
    nodes["drop"] = {"type": "torch.nn.Dropout", "args": {"p": 2}, "inputs": {"x": "act:out"}}
    nodes["head"]["inputs"]["features"] = "drop:out"  # p: an int for a float is accepted here
    try:
        GraphModel(classifier_doc)
    except GraphError as exc:
        assert exc.errors[0].startswith("nodes.drop (torch.nn.Dropout): cannot be built: ")
    else:
        raise AssertionError("built")
    nodes["drop"]["args"]["p"] = 0.5
    nodes["proj"]["args"]["in_features"] = -1
    with pytest.raises(RuntimeError) as raised:
        GraphModel(classifier_doc)
    assert "while building node 'proj' (torch.nn.Linear)" in raised.value.__notes__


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


def test_short_help_on_root_and_subcommand() -> None:
    assert runner.invoke(app, ["-h"]).exit_code == 0
    assert runner.invoke(app, ["render", "-h"]).exit_code == 0
    assert runner.invoke(app, ["models", "get", "-h"]).exit_code == 0


def test_unknown_device_is_a_usage_error() -> None:
    result = runner.invoke(
        app, ["evaluate", "tysirai/none@v1", "--protocol", "x/y@v1", "--device", "gpu"]
    )
    assert result.exit_code == 2
    assert "unknown device" in result.output


@pytest.mark.parametrize(
    ("command", "option", "value"),
    [("evaluate", "--limit", "0"), ("evaluate", "--limit", "-1"),
     ("evaluate", "--batch-size", "0"), ("benchmark-latency", "--batch-size", "0")],
)  # fmt: skip
def test_a_count_below_one_is_a_usage_error(command: str, option: str, value: str) -> None:
    # refused before the model is looked up: the name does not exist (#688)
    result = runner.invoke(app, [command, "tysirai/none@v1", "--protocol", "x/y@v1", option, value])
    assert result.exit_code == 2, result.output
    assert "must be at least 1" in result.output


def test_mcp_without_its_extra_names_the_extra(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", None)  # an ImportError
    result = runner.invoke(app, ["mcp", "--root", str(tmp_path)])
    assert result.exit_code == 2 and "install 'tysirai[mcp]'" in " ".join(result.output.split())


@pytest.mark.parametrize("suffix", ["json", "yaml"])
def test_a_key_given_twice_is_refused(tmp_path: Path, classifier_doc: dict, suffix: str) -> None:
    twice = json.dumps(classifier_doc).replace('"nodes": {', '"nodes": {"proj": {}, ')
    (tmp_path / f"twice.{suffix}").write_text(twice, encoding="utf-8")  # JSON is YAML
    result = runner.invoke(app, ["validate", str(tmp_path / f"twice.{suffix}")])
    assert result.exit_code == 1 and "the key 'proj' is given twice" in result.output


def test_yaml_merge_keys_may_be_replaced(tmp_path: Path) -> None:
    from tysirai.core.schema import read_raw

    (tmp_path / "g.yaml").write_text("a: &a {x: 1, y: 2}\nb: {<<: *a, x: 3}\n", encoding="utf-8")
    assert read_raw(tmp_path / "g.yaml")["b"] == {"x": 3, "y": 2}
    shared = "a: &a {x: 1}\nb: {c: &c {<<: *a, x: 2}}\nd: {<<: *c}\n"  # `c` is merged twice
    (tmp_path / "g.yaml").write_text(shared, encoding="utf-8")
    assert read_raw(tmp_path / "g.yaml")["d"] == {"x": 2}


@pytest.mark.parametrize("merged", ["{x: 1, x: 2}", "[{x: 1, x: 2}]"])
def test_a_key_given_twice_in_a_merge_source_is_refused(tmp_path: Path, merged: str) -> None:
    from tysirai.core.schema import SchemaError, read_raw

    (tmp_path / "g.yaml").write_text(f"a: {{<<: {merged}}}\n", encoding="utf-8")
    with pytest.raises(SchemaError, match="the key 'x' is given twice"):
        read_raw(tmp_path / "g.yaml")


def test_close_names_for_node_type_and_protocol(tmp_path: Path, classifier_doc: dict) -> None:
    classifier_doc["nodes"]["head"]["type"] = "cls.LinearHed@1"
    result = runner.invoke(app, ["validate", "--json", str(write(tmp_path, classifier_doc))])
    (error,) = json.loads(result.output)["errors"]
    assert error.startswith(
        "nodes.head.type: unknown node type 'cls.LinearHed@1'; did you mean cls."
    )
    assert "cls.LinearHead@1" in error
    assert "trust" not in error  # a typo is not code to trust (#777)
    from tysirai.eval.protocol import ProtocolError, load_protocol

    with pytest.raises(ProtocolError, match="did you mean str/benchmark@v1"):
        load_protocol("str/benchmrk@v1")


def test_validate_checks_constructor_args(tmp_path: Path, classifier_doc: dict) -> None:
    args = classifier_doc["nodes"]["head"]["args"]
    args["num_clases"] = args.pop("num_classes")
    result = runner.invoke(app, ["validate", "--json", str(write(tmp_path, classifier_doc))])
    assert result.exit_code == 1
    assert any("nodes.head.args" in e for e in json.loads(result.output)["errors"])


def test_render_out_alias(tmp_path: Path, classifier_doc: dict) -> None:
    out = tmp_path / "g.dot"
    result = runner.invoke(app, ["render", str(write(tmp_path, classifier_doc)), "--out", str(out)])
    assert result.exit_code == 0 and out.read_text(encoding="utf-8").startswith("digraph")


def test_doctor_without_stack_prints_versions(monkeypatch) -> None:
    result = runner.invoke(app, ["doctor", "--device", "cpu"])
    assert result.exit_code == 0
    assert "versions: tysirai" in result.output
    from tysirai.doctor import _versions

    monkeypatch.setenv("TYSIRAI_CATALOG", "bad://user:secret@host/x")
    check = _versions()
    assert check.status == "warn" and "secret" not in check.detail


def test_evaluate_prints_each_metric_in_its_unit(monkeypatch) -> None:
    metrics = {"class_accuracy": 0.9123, "hd95": 12.5, "quadratic_kappa": 0.8, "mae": 4.25}
    result = {"complete": True, "reused": False, "id": "r", "path": "p"}
    result["metrics"] = {"averages": {"all": metrics}}
    monkeypatch.setattr("tysirai.cli.main.service.evaluate", lambda *a, **k: result)
    output = runner.invoke(app, ["evaluate", "m@v1", "--protocol", "x/y@v1"]).output
    for shown in ("91.23", "12.500", "0.800", "4.250"):
        assert shown in output


def test_one_process_is_the_main_process() -> None:
    from tysirai.cli.main import _main_process

    assert _main_process()  # the other processes of a launch print no result


def test_a_protocol_of_an_extra_catalog_is_found_first(tmp_path: Path) -> None:
    from tysirai.catalog.source import core_root
    from tysirai.eval.protocol import load_protocol

    core = core_root() / "protocols" / "str" / "benchmark-v1.yaml"
    mine = tmp_path / "protocols" / "lab" / "mine-v1.yaml"
    mine.parent.mkdir(parents=True)
    mine.write_text(
        core.read_text(encoding="utf-8").replace("str/benchmark", "lab/mine"), encoding="utf-8"
    )
    protocol = load_protocol("lab/mine@v1", [tmp_path])
    assert protocol.ref == "lab/mine@v1" and protocol.catalog == "local folder"
    # a name that the extra catalog does not have comes from the core catalog
    assert load_protocol("str/benchmark@v1", [tmp_path]).ref == "str/benchmark@v1"


def test_search_joins_the_words_and_shows_unknown_licenses(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []
    items = [
        {"kind": "dataset", "name": "a/D@v1", "title": "D", "tasks": ["t"], "license": "MIT"},
        {"kind": "model", "name": "a/M@v1", "board": "b", "task": None, "licenses_unknown": "gone"},
    ]
    monkeypatch.setattr("tysirai.service.search", lambda *args: asked.append(args) or items)
    result = runner.invoke(app, ["search", "face", "age", "--license", "MIT"])
    assert result.exit_code == 0 and asked == [("face age", None, "MIT")]
    assert "a/D@v1" in result.output and "a/M@v1" in result.output and "2 found" in result.output
    assert "license not checked: gone" in result.output
    used = {"name": "x/p@v1", "task": "t", "label": "age", "boards": ["b"]}
    items[0]["protocols"] = [used, {**used, "name": "x/q@v1", "boards": []}]
    result = runner.invoke(app, ["search"], env={"COLUMNS": "200"})
    assert "x/p@v1: age, t (board b)" in result.output
    assert "x/q@v1: age, t" in result.output and result.output.count("board b") == 1
    shown = runner.invoke(app, ["search", "--json"])
    assert json.loads(shown.output) == items and asked[-1] == ("", None, None)


def test_search_refuses_a_wrong_kind() -> None:
    assert runner.invoke(app, ["search", "--kind", "paper"]).exit_code == 2


def test_literature(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    index = {
        "schema": "literature-index/1",
        "topics": [{"topic": "age", "papers": 1, "values": 2, "dataset_names": ["A-Age"]}],
    }
    row = {"paper": "age/p", "method": "M", "dataset": "A-Age", "metric": "mae", "value": 2.5}
    row |= {"status": "no_board", "checked": False}
    table = {
        "schema": "literature-table/1",
        "papers": [{"id": "age/p", "title": "T", "year": 2020}],
        "results": [row, {**row, "method": None, "value": 3.0, "checked": True}],
    }
    write(tmp_path, index, "index.json")
    write(tmp_path, table, "age.json")
    monkeypatch.setenv("TYSIRAI_LITERATURE", tmp_path.as_uri())
    topics = runner.invoke(app, ["literature"])
    assert topics.exit_code == 0 and "age" in topics.output
    shown = runner.invoke(app, ["literature", "age"])
    assert shown.exit_code == 0 and "2.5" in shown.output
    assert "2 of 2 results, 1 not yet compared" in shown.output
    cut = runner.invoke(app, ["literature", "age", "--limit", "1", "--json"])
    assert json.loads(cut.output)["total"] == 2 and len(json.loads(cut.output)["results"]) == 1
    other = runner.invoke(app, ["literature", "age", "--dataset", "B"])
    assert other.exit_code == 0 and "it has: A-Age" in other.output
    # a filter without a topic would be ignored
    assert runner.invoke(app, ["literature", "--dataset", "A-Age"]).exit_code == 2
    assert runner.invoke(app, ["literature", "../age"]).exit_code == 2


def test_a_name_outside_the_code_page_of_a_redirected_output_is_printed(tmp_path: Path) -> None:
    import os
    import shutil
    import subprocess

    graph = tmp_path / "模型.json"
    shutil.copy(Path(__file__).parents[2] / "examples" / "classifier.json", graph)
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    done = subprocess.run(
        [sys.executable, "-m", "tysirai", "validate", str(graph)],
        capture_output=True, env=env, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    assert "模型.json" in done.stdout.decode("utf-8")  # a pipe gets UTF-8 (#806)
