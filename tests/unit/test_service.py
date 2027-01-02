"""Service functions: plain values, and the two kinds of errors.

The commands that print these values are tested through the CLI in the other test files; these
tests call the functions without the CLI.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from tysirai import service
from tysirai.catalog.names import Names
from tysirai.catalog.scanner import Registry
from tysirai.cli.main import app
from tysirai.eval.protocol import dataset_protocols, load_protocol
from tysirai.service import ServiceError, UsageError


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "home"
    monkeypatch.setenv("TYSIRAI_HOME", str(folder))
    return folder


def graph_file(tmp_path: Path, doc: dict) -> Path:
    path = tmp_path / "g.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


def test_validate_gives_the_document_or_the_errors(tmp_path: Path, classifier_doc: dict) -> None:
    good = service.validate(graph_file(tmp_path, classifier_doc))
    assert good["valid"] and good["errors"] == [] and good["document"]["nodes"]
    broken = dict(classifier_doc, nodes=[{"id": "x", "type": "no.Such@1"}])
    bad = service.validate(graph_file(tmp_path, broken))
    assert not bad["valid"] and bad["errors"] and bad["document"] is None


def test_describe_lists_the_slots(tmp_path: Path, classifier_doc: dict) -> None:
    result = service.describe(graph_file(tmp_path, classifier_doc))
    assert result["slots"] and {"kind", "name", "type", "semantic"} <= set(result["slots"][0])
    with pytest.raises(ServiceError) as caught:
        service.describe(tmp_path / "absent.json")
    assert not isinstance(caught.value, UsageError)


def test_render_text_and_wrong_format(tmp_path: Path, classifier_doc: dict) -> None:
    file = graph_file(tmp_path, classifier_doc)
    assert service.render(file, "mermaid")["text"].startswith("flowchart")
    out = tmp_path / "g.dot"
    result = service.render(file, "dot", out)
    assert result["written"] == str(out) and out.read_text(encoding="utf-8") == result["text"]
    assert result["text"].startswith("digraph")
    with pytest.raises(UsageError):
        service.render(file, "pdf")


@pytest.mark.parametrize(
    "call",
    [
        lambda: service.models_get("not a name"),
        lambda: service.models_rebuild("not a name", []),
        lambda: service.models_check("not a name"),
        lambda: service.evaluate("not a name", "str/benchmark@v1"),
        lambda: service.benchmark_latency("not a name"),
        lambda: service.export("not a name"),
    ],
    ids=["models_get", "models_rebuild", "models_check", "evaluate", "latency", "export"],
)
def test_a_malformed_model_name_is_a_usage_error(call) -> None:
    with pytest.raises(UsageError):
        call()


def test_data_functions(tmp_path: Path) -> None:
    rows = service.data_list()
    assert rows and {"name", "splits", "license", "allowed_uses", "local"} <= set(rows[0])
    assert all(row["local"] == [] for row in rows)  # nothing scanned in this home


def test_a_recipe_error_shows_no_credentials(tmp_path: Path) -> None:
    recipe = tmp_path / "r.yaml"  # pydantic repeats the refused value
    recipe.write_text("init: {from: {url: 'https://u:secret@h/x'}}\n", encoding="utf-8")
    with pytest.raises(service.UsageError) as err:
        service.train(recipe, tmp_path / "out")
    assert "secret" not in str(err.value) and "https://***@h/x" in str(err.value)
    found = service.data_scan([tmp_path])
    assert found["copies"] == []
    assert Path(found["registry"]).is_file() and Registry().copies == {}
    with pytest.raises(UsageError, match="not a folder"):
        service.data_scan([tmp_path / "absent"])


def test_train_and_run_refuse_a_wrong_file(tmp_path: Path) -> None:
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("schema: no-such-recipe/1\n", encoding="utf-8")
    with pytest.raises(UsageError):
        service.train(recipe, tmp_path / "out")
    pipeline = tmp_path / "p.yaml"
    pipeline.write_text("not: a pipeline\n", encoding="utf-8")
    with pytest.raises(UsageError):
        service.run(pipeline)
    assert not service.validate(tmp_path / "absent.json")["valid"]  # an error, not an exception


def test_doctor_gives_checks(tmp_path: Path, classifier_doc: dict) -> None:
    checks = service.doctor(graph_file(tmp_path, classifier_doc), device="cpu")
    assert checks and all(c["status"] in ("ok", "warn", "fail") for c in checks)


def test_runs_and_boards(tmp_path: Path) -> None:
    assert service.runs_list() == []
    report = service.runs_merge(tmp_path)  # an empty store: nothing to copy
    assert report["copied"] == [] and report["conflicts"] == []
    with pytest.raises(UsageError):
        service.runs_merge(tmp_path / "absent")
    with pytest.raises(UsageError, match="no-such-board"):
        service.leaderboard_build("no-such-board", tmp_path / "out")
    assert service.board_file("str").name == "str.yaml"


def test_catalog_functions() -> None:
    report = service.catalog_status(latest=False)
    assert "setting" in report and "latest" not in report
    assert service.catalog_refresh()


def test_problems_are_kept() -> None:
    error = ServiceError("2 problems", ["a", "b"])
    assert error.problems == ["a", "b"] and str(error) == "2 problems"


def test_search_and_catalog_items() -> None:
    boards = service.search(kind="board")
    assert boards and all(b["kind"] == "board" for b in boards)
    item = service.catalog_item(boards[0]["name"])
    assert item is not None and item["kind"] == "board" and "details" in item
    assert service.catalog_item("no/such@v1") is None
    with pytest.raises(UsageError, match="kind"):
        service.search(kind="paper")


def test_a_dataset_is_listed_with_its_protocols_and_their_boards() -> None:
    items = {i["name"]: i for i in service.search() if i["kind"] in ("dataset", "protocol")}
    found = {p["name"]: p for p in items["tysirai/RFMiD@v1"]["protocols"]}
    assert {p["task"] for p in found.values()} == {
        "medical/classification/multilabel",
        "medical/classification/multiclass",
    }
    assert found["retina/rfmid-risk@v1"] == {
        "name": "retina/rfmid-risk@v1",
        "task": "medical/classification/multiclass",
        "label": "disease_risk",
        "dataset": "tysirai/RFMiD@v1",
        "splits": ["test"],
        "boards": ["retina-rfmid-risk"],
    }
    folds = {p["name"]: p for p in items["tysirai/UTKFace@v2"]["protocols"]}["age/utkface@v2"]
    assert folds["boards"] == ["age"] and len(folds["splits"]) == len(set(folds["splits"]))
    assert items["tysirai/FACES@v1"]["protocols"] == []  # no protocol yet
    age = items["age/utkface@v2"]
    assert age["datasets"] == ["tysirai/UTKFace@v1"] and age["boards"] == ["age"]
    assert items["age/utkface@v1"]["boards"] == []


def test_a_protocol_with_an_old_name_is_listed_under_the_card() -> None:
    protocol = load_protocol("retina/rfmid@v1")
    old = protocol.model_copy(
        update={
            "datasets": [
                d.model_copy(update={"dataset": "tysirai/RFMiD-Cls@v1"}) for d in protocol.datasets
            ]
        }
    )
    found = dataset_protocols([old], Names(renamed={"tysirai/RFMiD-Cls": "tysirai/RFMiD"}))
    assert list(found) == ["tysirai/RFMiD"]
    assert found["tysirai/RFMiD"][0]["dataset"] == "tysirai/RFMiD-Cls@v1"


def test_literature_refuses_a_wrong_topic_or_status() -> None:
    with pytest.raises(UsageError, match="topic"):
        service.literature("../age")
    with pytest.raises(UsageError, match="status"):
        service.literature("age", status="reproduce")


@pytest.mark.parametrize(
    "wanted", [{"dataset": "A"}, {"metric": "mae"}, {"year": 2020}, {"status": "x"}, {"query": "a"}]
)
def test_literature_refuses_a_filter_without_a_topic(wanted: dict) -> None:
    with pytest.raises(UsageError, match="a filter needs a topic"):
        service.literature(**wanted)


def test_a_run_and_a_board_that_do_not_exist() -> None:
    with pytest.raises(service.NotFoundError):
        service.run_details("0123456789abcdef")
    with pytest.raises(service.NotFoundError):
        service.board("no-such-board")


def test_a_board_lists_its_local_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    found = service.board("str")
    model = found["models"][0]
    assert found["runs"] == [] and found["missing"] == found["models"]
    second = found["models"][1]
    row = {"id": "r1", "model": model, "protocol": found["protocols"][0], "limit": None}
    other = {"id": "r2", "model": model, "protocol": "other/x@v1", "limit": None}
    reused = {"id": "r4", "model": "x/y@v1", "models": ["x/y@v1", second]}
    reused["protocol"] = found["protocols"][0]
    broken = {"id": "r3", "error": "x"}
    monkeypatch.setattr(service, "runs_list", lambda: [row, other, broken, reused])
    found = service.board("str")
    assert [r["id"] for r in found["runs"]] == ["r1", "r4"] and found["unreadable"] == [broken]
    assert found["runs"][0]["primary"] == {}  # not in the store: no value
    assert model not in found["missing"] and second not in found["missing"]


def test_a_run_id_is_a_name_of_the_store(home: Path) -> None:
    outside = home.parent / "elsewhere"
    outside.mkdir()
    with pytest.raises(service.NotFoundError):
        service.run_details(str(outside))
    with pytest.raises(service.NotFoundError):
        service.run_details("../elsewhere")


def test_a_run_folder_linked_from_outside_the_store_is_refused(tmp_path, monkeypatch) -> None:
    from tysirai.runs.store import RunError, RunStore

    outside = tmp_path / "outside" / "abc"
    outside.mkdir(parents=True)
    store = RunStore(tmp_path / "runs")
    store.root.mkdir()
    try:
        (store.root / "abc").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("no symbolic links here")
    with pytest.raises(RunError, match="outside the run store"):
        store.get("abc")


def test_a_catalog_record_that_cannot_be_read_is_a_service_error(monkeypatch) -> None:
    item = {"kind": "dataset", "name": "gone@1"}
    monkeypatch.setattr(service, "_catalog_items", lambda: [item])

    def gone(_item):
        raise KeyError("gone")

    monkeypatch.setattr(service, "_details", gone)
    with pytest.raises(service.ServiceError, match="KeyError"):
        service.catalog_item("gone@1")


def test_a_catalog_that_cannot_be_fetched_is_a_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    from tysirai.catalog.source import CatalogUnavailableError
    from tysirai.eval import evaluator

    def offline(*args: object, **kwargs: object) -> None:
        raise CatalogUnavailableError("the catalog tysirai/catalog@v10 cannot be fetched")

    monkeypatch.setattr(evaluator, "evaluate", offline)
    # a service error, which the CLI prints in one line, not a traceback
    with pytest.raises(ServiceError, match="cannot be fetched") as raised:
        service.evaluate("tysirai/CRNN-STR@v1", "str/benchmark@v1", device="cpu")
    assert not isinstance(raised.value, UsageError)


def test_search_lists_the_protocols_of_an_extra_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.catalog import tiers
    from tysirai.catalog.source import core_root

    core = core_root() / "protocols" / "str" / "benchmark-v1.yaml"
    mine = tmp_path / "protocols" / "lab" / "mine-v1.yaml"
    mine.parent.mkdir(parents=True)
    mine.write_text(
        core.read_text(encoding="utf-8").replace("str/benchmark", "lab/mine"), encoding="utf-8"
    )
    config = SimpleNamespace(catalogs=[str(tmp_path)])
    monkeypatch.setattr(tiers, "load_config", lambda: config)
    names = [p["name"] for p in service.search(kind="protocol")]
    assert "lab/mine@v1" in names and "str/benchmark@v1" in names
    item = service.catalog_item("lab/mine@v1")
    assert item is not None and item["details"]["protocol"]


def test_the_ports_of_a_graph_being_drawn(monkeypatch: pytest.MonkeyPatch) -> None:
    import tysirai.core.registry as registry

    monkeypatch.setattr(registry, "import_string", lambda path: pytest.fail(f"imported {path}"))
    nodes = {
        "keep": {"type": "face.KeepOne@1"},
        "code": {"type": "some_package.Layer"},
        "gone": {"type": "graph", "source": "${m}"},
        "odd": 3,
    }
    drawn = service.design(
        {"schema": "graph/1", "slots": {"m": "file:///no/folder"}, "nodes": nodes}
    )
    assert {k: v["known"] for k, v in drawn["nodes"].items()} == {
        "keep": True, "code": False, "gone": False, "odd": False,
    }  # fmt: skip
    assert drawn["valid"] is False
    assert service.design({"nodes": [1]})["nodes"] == {}


def test_a_component_that_cannot_be_read_is_not_an_invalid_graph() -> None:
    stack = {
        "schema": "graph/1",
        "inputs": {"images": "image"},
        "nodes": {"m": {"type": "graph", "source": "file:///no/folder", "inputs": {}}},
        "outputs": {"y": "m:y"},
    }
    drawn = service.design(stack)
    assert drawn["valid"] is None and "cannot be read" in drawn["errors"][0]


def test_a_graph_runs_on_an_image(tmp_path: Path) -> None:
    image = pytest.importorskip("PIL.Image")
    from typing import ClassVar

    import torch

    from tysirai.core.node import Node
    from tysirai.core.registry import register_node
    from tysirai.core.types import Port, Tensor

    @register_node("servicetest.Look@1")
    class Look(Node):
        inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", semantic="image")}
        outputs: ClassVar[dict[str, Port]] = {
            "features": Tensor("B", 2, semantic="features"),
            "copy": Tensor("B", 3, "H", "W", semantic="image"),
        }

        def forward(self, **inputs: object) -> dict[str, object]:
            x = inputs["images"]
            assert isinstance(x, torch.Tensor)
            first = x[0, 0, 0, 0].float()
            return {"features": torch.stack([first, first / 0 - first / 0])[None], "copy": x}

    photo = image.new("RGB", (60, 40), (9, 0, 0))
    exif = photo.getexif()
    exif[0x0112] = 6  # a phone held upright
    photo.save(tmp_path / "a.png", exif=exif)
    graph = {
        "schema": "graph/1",
        "inputs": {"images": "image"},
        "nodes": {"n": {"type": "servicetest.Look@1", "inputs": {"images": "images"}}},
        "outputs": {"features": "n:features", "copy": "n:copy"},
    }
    ran = service.run_image(graph, tmp_path / "a.png", device="cpu")
    assert ran["size"] == [60, 40]  # turned as the page shows it
    assert ran["outputs"]["features"] == [[9.0, None]]  # NaN is not JSON
    assert ran["outputs"]["copy"]["shape"] == [1, 3, 60, 40]  # large: its shape
    with pytest.raises(service.UsageError, match="one input, of type image"):
        service.run_image({**graph, "inputs": {"x": "text"}}, tmp_path / "a.png")
    with pytest.raises(service.ServiceError):
        service.run_image(graph, tmp_path / "missing.png")


def test_sampling_takes_the_build_of_a_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai import api
    from tysirai.sampling import sample

    asked: list[Any] = []

    def load(name: str, *, backend: str | None = None, **_: Any) -> Any:
        asked.append(backend)
        raise ValueError("it has no build")

    monkeypatch.setattr(api, "load", load)
    with pytest.raises(service.UsageError, match="no build"):
        service.sample("lab/toy@v1", tmp_path / "out", n=1, device="cpu", backend="onnx")
    command = ["sample", "lab/toy@v1", "--out", str(tmp_path / "out"), "--n", "1"]
    result = CliRunner().invoke(app, [*command, "--device", "cpu", "--backend", "torch"])
    assert result.exit_code != 0 and asked == ["onnx", "torch"]
    loaded: Any = object()
    with pytest.raises(ValueError, match="when the model is loaded"):
        sample(loaded, tmp_path / "out", n=1, device="cpu", backend="onnx")
