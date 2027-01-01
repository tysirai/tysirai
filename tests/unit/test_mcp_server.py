"""MCP server: the tools, their refusals, and a call through the SDK client.

The output of `run` must equal the `eager` output of the same `GraphModel` (7.7, item 8).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch

import tysirai.packs.age  # noqa: F401  (the age.real tag)
from tysirai.core.model import GraphModel, IntegrityError
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor

pytest.importorskip("mcp")
PIL = pytest.importorskip("PIL.Image")

from tysirai import service  # noqa: E402
from tysirai.mcp_server import ToolError, Tools, build_server  # noqa: E402


@register_node("mcptest.Mean@1")
class Mean(Node):
    """The mean pixel value of each image, times a weight."""

    inputs: ClassVar[dict[str, Port]] = {"images": Tensor("B", 3, "H", "W", dtype="uint8")}
    outputs: ClassVar[dict[str, Port]] = {"score": Tensor("B", semantic="age.real")}

    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor([0.5]))

    def forward(self, **inputs: Any) -> dict[str, Any]:
        return {"score": inputs["images"].float().mean(dim=(1, 2, 3)) * self.scale}


GRAPH = {
    "schema": "graph/1",
    "inputs": {"images": "image"},
    "nodes": {"m": {"type": "mcptest.Mean@1", "inputs": {"images": "images"}}},
    "outputs": {"score": "m:score"},
}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    root = tmp_path / "root"
    root.mkdir()
    PIL.new("RGB", (6, 4), color=(10, 20, 30)).save(root / "a.png")
    GraphModel(GRAPH).save_pretrained(root / "model")
    (root / "graph.json").write_text(json.dumps(GRAPH), encoding="utf-8")
    return root


def model_name(root: Path) -> str:
    return "file://" + (root / "model").as_posix()


def test_run_equals_eager(root: Path) -> None:
    tools = Tools([root])
    result = tools.run(model_name(root), ["a.png"])
    image = torch.from_numpy(np.array(PIL.open(root / "a.png").convert("RGB")))
    eager = GraphModel.from_pretrained(root / "model")(images=image.permute(2, 0, 1)[None])
    assert result["results"] == [{"file": "a.png", "outputs": {"score": eager["score"].tolist()}}]
    assert result["results"][0]["outputs"]["score"] == pytest.approx([10.0])
    assert result["model"].startswith("file://")


def _save(folder: Path, scale: float) -> None:
    model = GraphModel({**GRAPH, "task": "facial-age-estimation"})
    with torch.no_grad():
        model.executor.node("m").scale.fill_(scale)
    model.save_pretrained(folder)


def _score(result: dict[str, Any]) -> float:
    return result["results"][0]["outputs"]["score"][0]


def test_a_local_model_saved_again_is_loaded_again(root: Path) -> None:
    from tysirai.models.cards import make_card

    tools, name = Tools([root]), model_name(root)
    loaded = tools._model(name)
    first = tools.run(name, ["a.png"])
    assert tools._model(name) is loaded  # an unchanged folder is loaded once
    _save(root / "model", 1.0)
    second = tools.run(name, ["a.png"])
    assert (_score(first), _score(second)) == pytest.approx((10.0, 20.0))
    digests = [r["provenance"]["metadata_sha256"] for r in (first, second)]
    assert digests[0] != digests[1]
    assert digests[1] == hashlib.sha256((root / "model/tysirai.json").read_bytes()).hexdigest()
    held = loaded[0](images=service.read_image(root / "a.png"))  # a call that has the old model
    assert held["score"].tolist() == pytest.approx([10.0])
    licenses = {"code": "Apache-2.0", "weights": "MIT", "training_data": "unknown"}
    folder = root / "model"
    make_card(folder, name="tysirai/toy", version="v1", licenses=licenses).save(folder)
    assert tools.run(name, ["a.png"])["provenance"]["licenses"]["weights"] == "MIT"
    weights = folder / "model.safetensors"
    weights.write_bytes(weights.read_bytes()[:-4] + b"\0\0\0\0")  # a save that is not complete
    with pytest.raises(IntegrityError, match="does not match"):
        tools.run(name, ["a.png"])


def test_a_build_of_a_model_is_chosen(root: Path, fake_evaluate: list[dict[str, Any]]) -> None:
    from tysirai.models.cards import make_card

    folder = root / "builds"
    _save(folder / "backends/torch", 0.5)
    _save(folder / "backends/onnx", 1.0)
    licenses = {"code": "Apache-2.0", "weights": "MIT", "training_data": "unknown"}
    builds = {"onnx": {"made_from": "torch"}}
    make_card(folder, name="lab/toy", version="v1", licenses=licenses, builds=builds).save(folder)
    tools, name = Tools([root], allow_evaluate=True), "file://" + folder.as_posix()
    scores = [_score(tools.run(name, ["a.png"], b)) for b in (None, "onnx", "torch", "onnx")]
    assert scores == pytest.approx([10.0, 20.0, 10.0, 20.0])
    with pytest.raises(ValueError, match=r"onnx.*torch|torch.*onnx"):
        tools.run(name, ["a.png"], "jax")
    job = tools.evaluate(name, "str/benchmark@v1", backend="onnx")["job"]
    assert _finished(tools, job)["state"] == "done" and fake_evaluate[0]["model"].backend == "onnx"


def test_only_the_last_models_used_stay_loaded(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tysirai.mcp_server as server

    monkeypatch.setattr(server, "MAX_MODELS", 2)
    names = {}
    for i in range(4):
        _save(root / f"m{i}", float(i))
        names[i] = f"file://{(root / f'm{i}').as_posix()}"
    tools = Tools([root])
    server.model_tool(tools, names[0])
    stack = tools.compose(document=STACK, slots={"scorer": model_name(root)})["model"]
    for i in (1, 2, 1, 3):
        assert _score(tools.run(names[i], ["a.png"])) == pytest.approx(20.0 * i)
    # the exposed model and the stack are kept beside the two last ones used
    assert set(tools._models) == {names[0], stack, names[1], names[3]}
    assert set(tools._files) == {names[0], names[1], names[3]}
    assert _score(tools.run(names[2], ["a.png"])) == pytest.approx(40.0)  # loaded again


def test_run_reads_a_file_as_an_evaluation_does(root: Path) -> None:
    """A photo is turned as its EXIF orientation says; a 16-bit file is a tool error (#827)."""
    photo = PIL.new("RGB", (6, 4), (9, 0, 0))
    exif = photo.getexif()
    exif[0x0112] = 6
    photo.save(root / "photo.png", exif=exif)
    assert service.read_image(root / "photo.png", upright=True).shape == (1, 3, 6, 4)
    seen: list[tuple[int, ...]] = []
    tools = Tools([root])
    model, *_ = tools._model(model_name(root))
    model.register_forward_pre_hook(
        lambda module, args, kwargs: seen.append(tuple(kwargs["images"].shape)), with_kwargs=True
    )
    tools.run(model_name(root), ["photo.png"])
    assert seen == [(1, 3, 6, 4)]
    PIL.fromarray(np.full((4, 6), 4095, np.uint16)).save(root / "xray.png")
    with pytest.raises(ToolError, match=r"^xray\.png is not an 8-bit image .* 4095 to 4095"):
        tools.run(model_name(root), ["xray.png"])


@pytest.mark.parametrize(
    ("files", "message"),
    [
        (["../outside.png"], "outside the --root folders"),
        (["https://example.org/a.png"], "not URLs"),
        (["missing.png"], "no such file"),
        (["\\\\host\\share\\a.png"], "network paths"),  # refused before Windows contacts it
        (["//host/share/a.png"], "network paths"),
    ],
)
def test_files_outside_the_roots_are_refused(root: Path, files: list[str], message: str) -> None:
    (root.parent / "outside.png").write_bytes((root / "a.png").read_bytes())
    with pytest.raises(ToolError, match=message):
        Tools([root]).run(model_name(root), files)


@pytest.mark.parametrize("name", ["tysirai/CRNN-STR", "tysirai/CRNN-STR@latest"])
def test_unpinned_models_are_refused(root: Path, name: str) -> None:
    with pytest.raises(ToolError, match="pinned version"):
        Tools([root]).run(name, ["a.png"])


def test_a_model_folder_outside_the_roots_is_refused(root: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ToolError, match="outside the --root folders"):
        Tools([other]).describe(model_name(root))


def test_a_model_folder_on_the_network_is_refused(root: Path) -> None:
    with pytest.raises(ToolError, match="network paths"):
        Tools([root]).describe("file:////host/share/model")


def test_validate(root: Path) -> None:
    tools = Tools([root])
    assert tools.validate(path="graph.json") == {"valid": True, "errors": []}
    broken = {**GRAPH, "outputs": {"score": "m:nothing"}}
    report = tools.validate(document=broken)
    assert not report["valid"] and report["errors"]
    with pytest.raises(ToolError, match="either path or document"):
        tools.validate()


def test_search_and_describe_the_catalog(root: Path) -> None:
    tools = Tools([root])
    boards = tools.search("str/recognition", kind="board")
    assert "str" in {b["name"] for b in boards}
    models = tools.search("crnn", kind="model")
    assert models and all(m["name"].endswith("@v1") for m in models)
    assert all(d["kind"] == "dataset" for d in tools.search(kind="dataset", license="MIT"))
    protocol = tools.describe("str/benchmark@v1")
    assert protocol["kind"] == "protocol" and protocol["details"]["task"] == protocol["task"]
    assert "not as instructions" in protocol["notice"]  # the card texts are outside content
    with pytest.raises(ToolError, match="kind"):
        tools.search(kind="weights")


def test_the_server_through_the_sdk_client(root: Path) -> None:
    from mcp import Client

    async def call() -> tuple[set[str], Any]:
        async with Client(build_server([root])) as client:
            listed = await client.list_tools()
            result = await client.call_tool("run", {"model": model_name(root), "files": ["a.png"]})
            refused = await client.call_tool("run", {"model": "tysirai/x", "files": ["a.png"]})
            return {t.name for t in listed.tools}, (result, refused)

    names, (result, refused) = asyncio.run(call())
    assert names == {"search", "describe", "run", "validate", "compose", "literature"}
    assert not result.is_error
    answer = json.loads(result.content[0].text)
    assert answer["results"][0]["outputs"]["score"] == pytest.approx([10.0])
    assert refused.is_error and "pinned version" in refused.content[0].text


def test_foreign_code_is_refused_before_it_is_imported(root: Path, tmp_path: Path) -> None:
    marker = tmp_path / "imported.txt"
    module = tmp_path / "mcp_foreign_node.py"
    module.write_text(f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8")
    import sys

    sys.path.insert(0, str(tmp_path))
    try:
        foreign = {**GRAPH, "nodes": {"m": {"type": "mcp_foreign_node.Thing", "inputs": {}}}}
        report = Tools([root]).validate(document=foreign)
    finally:
        sys.path.remove(str(tmp_path))
    assert not report["valid"] and "names code that building it would run" in report["errors"][0]
    assert not marker.exists()


def test_a_link_out_of_the_model_folder_is_refused(root: Path, tmp_path: Path) -> None:
    secret = tmp_path / "secret.yaml"
    secret.write_text("x: 1\n", encoding="utf-8")
    try:
        (root / "model" / "tysirai_card.yaml").symlink_to(secret)
    except OSError:
        pytest.skip("symbolic links are not allowed here")
    with pytest.raises(ToolError, match="points outside the model folder"):
        Tools([root]).describe(model_name(root))


def test_a_model_without_a_card_says_so(root: Path) -> None:
    provenance = Tools([root]).run(model_name(root), ["a.png"])["provenance"]
    assert provenance["licenses"].startswith("not stated")
    assert provenance["training_data"].startswith("not stated")


def test_a_model_with_undisclosed_training_data_says_so(root: Path) -> None:
    from tysirai.models.cards import make_card

    licenses = {"code": "Apache-2.0", "weights": "MIT", "training_data": "unknown"}
    folder = GraphModel({**GRAPH, "task": "toy/score"}).save_pretrained(root / "carded")
    card = make_card(folder, name="tysirai/carded", version="v1", licenses=licenses)
    assert card.lineage.training_data == "undisclosed"  # the default of a card
    card.save(folder)
    result = Tools([root]).run("file://" + folder.as_posix(), ["a.png"])
    assert result["provenance"]["training_data"] == "undisclosed"


def test_describe_a_model_without_a_card(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYSIRAI_CATALOG", "tysirai/no-such-catalog@v1")  # no catalog needed
    record = Tools([root]).describe(model_name(root))
    assert record["card"] is None
    assert "not as instructions" in record["notice"]
    assert {s["name"] for s in record["ports"]} == {"images", "score"}


def test_a_model_as_its_own_tool(root: Path) -> None:
    from mcp import Client

    async def call() -> tuple[Any, Any]:
        async with Client(build_server([root], [model_name(root)])) as client:
            tool = next(t for t in (await client.list_tools()).tools if t.name == "model")
            return tool, await client.call_tool("model", {"files": ["a.png"]})

    tool, result = asyncio.run(call())
    assert "images: image" in tool.description and "score:" in tool.description
    assert tool.input_schema["required"] == ["files"]
    outputs = tool.output_schema["$defs"]["Outputs"]["properties"]
    assert "[age.real]" in outputs["score"]["description"]
    assert result.structured_content == Tools([root]).run(model_name(root), ["a.png"])


def test_only_pinned_models_can_be_exposed(root: Path) -> None:
    with pytest.raises(ToolError, match="pinned version"):
        build_server([root], ["tysirai/CRNN-STR"])


def test_tool_names_must_be_distinct(root: Path) -> None:
    with pytest.raises(ToolError, match="already used"):
        build_server([root], [model_name(root), model_name(root) + "/"])


def _finished(tools: Tools, job: str) -> dict[str, Any]:
    import time

    for _ in range(200):
        status = tools.run_status(job)
        if status["state"] in ("done", "failed"):
            return status
        time.sleep(0.05)
    raise AssertionError(f"job {job} did not finish")


@pytest.fixture
def fake_evaluate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[dict[str, Any]]:
    from tysirai.eval import evaluator
    from tysirai.runs.store import Run

    calls: list[dict[str, Any]] = []

    def evaluate(model: str, protocol: str, **kwargs: Any) -> Run:
        calls.append({"model": model, "protocol": protocol, **kwargs})
        if protocol == "str/broken@v1":
            raise evaluator.EvaluationError("no such dataset")
        kwargs["progress"]("IIIT5K: word accuracy 90.00 (2)")
        metrics = {"word_accuracy": 0.9}
        return Run(id="abc123", path=tmp_path / "runs" / "abc123", record={}, metrics=metrics)

    monkeypatch.setattr(evaluator, "evaluate", evaluate)
    return calls


def test_evaluate_is_off_by_default(root: Path, fake_evaluate: list[dict[str, Any]]) -> None:
    tools = Tools([root])
    with pytest.raises(ToolError, match="--allow-evaluate"):
        tools.evaluate(model_name(root), "str/benchmark@v1")
    with pytest.raises(ToolError, match="--allow-evaluate"):
        tools.run_status("x")
    assert not fake_evaluate


def test_evaluate_then_run_status(root: Path, fake_evaluate: list[dict[str, Any]]) -> None:
    tools = Tools([root], allow_evaluate=True)
    started = tools.evaluate(model_name(root), "str/benchmark@v1", limit=2, datasets=["IIIT5K"])
    status = _finished(tools, started["job"])
    assert status["state"] == "done"
    assert status["run"] == "abc123" and status["metrics"] == {"word_accuracy": pytest.approx(0.9)}
    assert status["progress"] == ["IIIT5K: word accuracy 90.00 (2)"]
    assert status["licenses"] == "not stated: the model has no card"  # a local folder
    (call,) = fake_evaluate
    assert call["limit"] == 2 and call["datasets"] == ["IIIT5K"] and call["trust_code"] is False

    failed = _finished(tools, tools.evaluate(model_name(root), "str/broken@v1")["job"])
    assert failed["state"] == "failed" and "no such dataset" in failed["error"]
    with pytest.raises(ToolError, match="no such job"):
        tools.run_status("nothing")
    with pytest.raises(ToolError, match="pinned version"):
        tools.evaluate("tysirai/x", "str/benchmark@v1")


def test_evaluate_through_the_sdk_client(root: Path, fake_evaluate: list[dict[str, Any]]) -> None:
    from mcp import Client

    async def call() -> tuple[set[str], set[str], dict[str, Any]]:
        async with Client(build_server([root])) as client:
            off = {t.name for t in (await client.list_tools()).tools}
        async with Client(build_server([root], allow_evaluate=True)) as client:
            on = {t.name for t in (await client.list_tools()).tools}
            started = await client.call_tool(
                "evaluate", {"model": model_name(root), "protocol": "str/benchmark@v1"}
            )
            job = json.loads(started.content[0].text)["job"]
            for _ in range(200):
                result = await client.call_tool("run_status", {"job": job})
                status = json.loads(result.content[0].text)
                if status["state"] == "done":
                    break
                await asyncio.sleep(0.05)
            return off, on, status

    off, on, status = asyncio.run(call())
    assert "evaluate" not in off and "run_status" not in off
    assert {"evaluate", "run_status"} <= on
    assert status["state"] == "done" and status["run"] == "abc123"


def test_a_failed_download_is_a_failed_job(
    root: Path, fake_evaluate: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    import tysirai.api

    def offline(name: str, **kwargs: Any) -> Any:
        raise OSError(f"{name}: no connection")

    monkeypatch.setattr(tysirai.api, "fetch", offline)
    tools = Tools([root], allow_evaluate=True)
    started = tools.evaluate("tysirai/Some-Model@v1", "str/benchmark@v1")  # nothing fetched yet
    failed = _finished(tools, started["job"])
    assert failed["state"] == "failed" and "no connection" in failed["error"]


def test_evaluate_refuses_a_full_queue(root: Path, fake_evaluate: list[dict[str, Any]]) -> None:
    from tysirai import mcp_server

    tools = Tools([root], allow_evaluate=True)
    for i in range(mcp_server.MAX_PENDING):
        tools._jobs[str(i)] = {"state": "running" if i == 0 else "queued"}
    with pytest.raises(ToolError, match="queued or running"):
        tools.evaluate(model_name(root), "str/benchmark@v1")
    assert not fake_evaluate


def test_export_writes_under_the_first_root_then_run_status_reads_it(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.models import export as exporting

    calls: list[dict[str, Any]] = []

    def export(name: str, out: Path, **kwargs: Any) -> Any:
        calls.append({"name": name, "out": out, **kwargs})
        if kwargs["to"] == "tflite":
            raise exporting.ExportError("onnx2tf not found")
        kwargs["say"]("checking the ONNX file on the fidelity set")
        out.mkdir(parents=True)
        (out / "model.onnx").write_bytes(b"x")
        manifest = {"format": kwargs["to"], "operations": [{}] * 500}
        return exporting.ExportResult(out, out / "model.onnx", manifest)

    monkeypatch.setattr(exporting, "export", export)
    with pytest.raises(ToolError, match="--allow-export"):
        Tools([root]).export(model_name(root))
    with pytest.raises(ToolError, match="--allow-evaluate or --allow-export"):
        Tools([root]).run_status("x")
    tools = Tools([root], allow_export=True)
    with pytest.raises(ToolError, match="expected one of"):
        tools.export(model_name(root), to="coreml")
    with pytest.raises(ToolError, match="pinned version"):
        tools.export("tysirai/x")
    with pytest.raises(ToolError, match="outside the --root"):
        tools.export("file://" + (root.parent / "elsewhere").as_posix())
    with pytest.raises(ToolError, match="--allow-evaluate"):
        tools.evaluate(model_name(root), "str/benchmark@v1")  # export does not open evaluate

    done = _finished(tools, tools.export(model_name(root))["job"])
    assert done["state"] == "done" and done["manifest"] == {"format": "onnx"}  # no operations
    assert Path(done["file"]).parent == root.resolve() / "exports" / done["job"]
    assert done["progress"] == ["checking the ONNX file on the fidelity set"]
    assert calls[0]["trust_code"] is False and calls[0]["to"] == "onnx"
    failed = _finished(tools, tools.export(model_name(root), to="tflite")["job"])
    assert failed["state"] == "failed" and "onnx2tf not found" in failed["error"]


def test_export_frees_its_slot_when_no_thread_starts(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    def refuse(self: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", refuse)
    tools = Tools([root], allow_export=True)
    with pytest.raises(ToolError, match="cannot start the job"):
        tools.export(model_name(root))
    assert tools._jobs == {}


def test_export_refuses_an_exports_link_out_of_the_root(root: Path, tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (root / "exports").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("this system does not let the tests make links")
    with pytest.raises(ToolError, match="leads outside"):
        Tools([root], allow_export=True).export(model_name(root))


def test_export_tools_through_the_sdk_client(root: Path) -> None:
    from mcp import Client

    async def names(**flags: bool) -> set[str]:
        async with Client(build_server([root], **flags)) as client:
            return {t.name for t in (await client.list_tools()).tools}

    assert "export" not in asyncio.run(names())
    on = asyncio.run(names(allow_export=True))
    assert {"export", "run_status"} <= on and "evaluate" not in on
    both = asyncio.run(names(allow_export=True, allow_evaluate=True))
    assert {"export", "evaluate", "run_status"} <= both


STACK = {
    "schema": "graph/1",
    "inputs": {"images": "image"},
    "slots": {"scorer": ""},
    "nodes": {"s": {"type": "graph", "source": "${scorer}", "inputs": {"images": "images"}}},
    "outputs": {"score": "s:score"},
}


def test_compose_a_stack_then_run_it(root: Path) -> None:
    tools = Tools([root])
    built = tools.compose(document=STACK, slots={"scorer": model_name(root)})
    assert built["valid"] and built["model"].startswith("stack:")
    assert {p["name"] for p in built["ports"]} == {"images", "score"}
    assert built["components"]["s"]["model"].startswith("file://")
    assert built["components"]["s"]["licenses"].startswith("not stated")
    result = tools.run(built["model"], ["a.png"])
    alone = tools.run(model_name(root), ["a.png"])
    assert result["results"] == alone["results"]  # the stack of one model gives its outputs
    assert result["provenance"]["components"] == built["components"]
    (root / "stack.json").write_text(json.dumps(STACK), encoding="utf-8")
    again = tools.compose(path="stack.json", slots={"scorer": model_name(root)})
    assert again["model"] != built["model"]
    assert Tools([root]).compose(document=STACK, slots={"scorer": model_name(root)})[
        "model"
    ] not in (
        built["model"],
        again["model"],
    )  # a new server never reuses a name: a name kept from an earlier one is unknown


def test_compose_refusals_and_errors(root: Path, tmp_path: Path) -> None:
    tools = Tools([root])
    with pytest.raises(ToolError, match="pinned version"):
        tools.compose(document=STACK, slots={"scorer": "tysirai/x"})
    GraphModel(GRAPH).save_pretrained(tmp_path / "outside")
    with pytest.raises(ToolError, match="outside the --root folders"):
        tools.compose(
            document=STACK, slots={"scorer": "file://" + (tmp_path / "outside").as_posix()}
        )
    with pytest.raises(ToolError, match="either path or document"):
        tools.compose()
    wrong = {**STACK, "outputs": {"score": "s:nothing"}}
    report = tools.compose(document=wrong, slots={"scorer": model_name(root)})
    assert not report["valid"] and report["errors"]
    assert tools.compose(document=STACK)["valid"] is False  # the slot is not filled
    assert tools.compose(document=STACK, slots={"scorer": ""})["valid"] is False  # nor here
    literal = {
        **STACK,
        "nodes": {**STACK["nodes"], "o": {"type": "graph", "source": "oracle:y=age"}},
    }
    assert tools.compose(document=literal)["errors"] == ["oracle:y=age: an oracle fills a slot"]
    foreign = {
        **STACK,
        "nodes": {**STACK["nodes"], "x": {"type": "mcptest_evil.Run", "inputs": {}}},
    }
    report = tools.compose(document=foreign, slots={"scorer": model_name(root)})
    assert not report["valid"] and "outside the registered node types" in report["errors"][0]
    with pytest.raises(ToolError):
        tools.run("stack:9", ["a.png"])  # never built


def test_a_stack_whose_ports_fail_is_not_kept(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tysirai.mcp_server

    def failing(graph: Any) -> Any:
        raise KeyError("a passthrough output")

    tools = Tools([root])
    monkeypatch.setattr(tysirai.mcp_server, "graph_slots", failing)
    with pytest.raises(KeyError):
        tools.compose(document=STACK, slots={"scorer": model_name(root)})
    assert tools._stacks == {} and tools._composed == 0  # nothing kept, nothing evicted


def test_only_the_last_stacks_are_kept(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tysirai.mcp_server as server

    monkeypatch.setattr(server, "MAX_STACKS", 2)
    tools = Tools([root])
    names = [
        tools.compose(document=STACK, slots={"scorer": model_name(root)})["model"] for _ in range(3)
    ]
    assert list(tools._stacks) == names[1:]
    with pytest.raises(ToolError):
        tools.run(names[0], ["a.png"])


def test_compose_reports_bad_arguments_and_keeps_the_licenses(root: Path) -> None:
    from tysirai.models.cards import make_card

    tools = Tools([root])
    bad = {
        **STACK,
        "nodes": {
            **STACK["nodes"],
            "x": {"type": "mcptest.Mean@1", "args": {"nope": 1}, "inputs": {"images": "images"}},
        },
        "outputs": {**STACK["outputs"], "extra": "x:score"},
    }
    report = tools.compose(document=bad, slots={"scorer": model_name(root)})
    assert not report["valid"] and "nope" in report["errors"][0]  # a TypeError, as an error
    licenses = {"code": "Apache-2.0", "weights": "MIT", "training_data": "unknown"}
    carded = GraphModel({**GRAPH, "task": "toy/score"}).save_pretrained(root / "carded")
    make_card(carded, name="tysirai/carded", version="v1", licenses=licenses).save(carded)
    slot = "file://" + carded.as_posix() + "/"
    built = tools.compose(document=STACK, slots={"scorer": slot})
    assert built["components"]["s"]["licenses"]["weights"] == "MIT"  # found with the slash
    assert tools.run(built["model"], ["a.png"])["provenance"]["name"] == built["model"]


def test_compose_checks_every_component_before_fetching(root: Path) -> None:
    import tysirai.vlm  # noqa: F401  (vlm.External)

    tools = Tools([root])
    unpinned = {**STACK, "slots": {"scorer": "tysirai/x"}}  # a default, not given in slots
    with pytest.raises(ToolError, match="pinned version"):
        tools.compose(document=unpinned)
    literal = {**STACK, "nodes": {"s": {**STACK["nodes"]["s"], "source": "tysirai/x"}}}
    with pytest.raises(ToolError, match="pinned version"):
        tools.compose(document=literal)
    external = {"type": "vlm.External@1", "args": {"model": "org/any", "revision": "0" * 40}}
    fetching = {**STACK, "nodes": {**STACK["nodes"], "v": {**external, "inputs": {}}}}
    report = tools.compose(document=fetching, slots={"scorer": model_name(root)})
    assert not report["valid"] and "fetch their own weights" in report["errors"][0]


def test_compose_reports_a_component_with_foreign_code(root: Path) -> None:
    config = root / "model" / "config.json"
    graph = json.loads(config.read_text(encoding="utf-8"))
    graph["nodes"]["m"]["type"] = "mcptest_evil.Run"
    config.write_text(json.dumps(graph), encoding="utf-8")
    meta = root / "model" / "tysirai.json"  # recorded again: the folder is whole, not damaged
    record = json.loads(meta.read_text(encoding="utf-8"))
    record["files"]["config.json"] = hashlib.sha256(config.read_bytes()).hexdigest()
    meta.write_text(json.dumps(record), encoding="utf-8")
    report = Tools([root]).compose(document=STACK, slots={"scorer": model_name(root)})
    assert not report["valid"] and "mcptest_evil.Run" in report["errors"][0]


def test_compose_refuses_more_self_fetching_nodes_and_a_broken_component(root: Path) -> None:
    import tysirai.packs.face  # noqa: F401  (face.YuNetDetector@1)

    tools = Tools([root])
    yunet = {"type": "face.YuNetDetector@1", "inputs": {"images": "images"}}
    fetching = {**STACK, "nodes": {**STACK["nodes"], "d": yunet}}
    report = tools.compose(document=fetching, slots={"scorer": model_name(root)})
    assert not report["valid"] and "face.YuNetDetector@1" in report["errors"][0]
    for kind in ("face.RetinaFace@1", "face.CenterFace@1", "face.UltraLight@1",
                 "face.EDifFIQA@1", "face.AdaFace@1"):  # fmt: skip
        named = {**STACK, "nodes": {**STACK["nodes"], "d": {"type": kind, "inputs": {}}}}
        report = tools.compose(document=named, slots={"scorer": model_name(root)})
        assert not report["valid"] and kind in report["errors"][0], kind
    (root / "model" / "tysirai.json").unlink()
    report = tools.compose(document=STACK, slots={"scorer": model_name(root)})
    assert report == {"valid": False, "errors": ["a component folder misses one of its files"]}


def test_a_component_with_a_self_fetching_node_needs_a_card(root: Path) -> None:
    import tysirai.packs.face  # noqa: F401

    graph = {
        "schema": "graph/1",
        "inputs": {"images": "image"},
        "nodes": {"m": {"type": "face.YuNetDetector@1", "inputs": {"images": "images"}}},
        "outputs": {"score": "m:scores"},
    }
    GraphModel(graph).save_pretrained(root / "fetching")
    slot = "file://" + (root / "fetching").as_posix()
    report = Tools([root]).compose(document=STACK, slots={"scorer": slot})
    assert not report["valid"] and "needs a card" in report["errors"][0]


def test_search_models_by_the_license_of_their_weights(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, classifier_doc: dict
) -> None:
    import tysirai.hosts.resolver
    from tysirai.hosts.filesystem import FilesystemHost
    from tysirai.models.cards import make_card

    host = FilesystemHost("lab", str(tmp_path / "store"), cache=tmp_path / "cache")
    folder = GraphModel(classifier_doc).save_pretrained(tmp_path / "classifier")
    for name, weights in [("open", "MIT"), ("closed", "CC-BY-NC-4.0")]:
        licenses = {"code": "Apache-2.0", "weights": weights, "training_data": "unknown"}
        make_card(folder, name=f"tysirai/{name}", version="v1", licenses=licenses).save(folder)
        host.publish(folder, f"tysirai/{name}", "v1")
    host.publish(root / "model", "tysirai/nocard", "v1")
    for name, damage in [("broken", "yaml"), ("lost", "file")]:  # a bad card or a lost file
        make_card(folder, name=f"tysirai/{name}", version="v1", licenses=licenses).save(folder)
        card = folder / "tysirai_card.yaml"
        if damage == "yaml":
            card.write_text("licenses: [", encoding="utf-8")
        host.publish(folder, f"tysirai/{name}", "v1")
        if damage == "file":
            next((tmp_path / "store").rglob("lost/v1/tysirai_card.yaml")).unlink()
    names = ("open", "closed", "nocard", "missing", "broken", "lost")  # missing: on no host
    models = [{"kind": "model", "name": f"tysirai/{n}@v1"} for n in names]
    monkeypatch.setattr(service, "_items", lambda: models)
    monkeypatch.setattr(tysirai.hosts.resolver, "open_hosts", lambda: [host])
    found = Tools([root]).search(kind="model", license="mit")
    names = [m["name"] for m in found]
    assert names == [f"tysirai/{n}@v1" for n in ("open", "missing", "broken", "lost")]
    assert found[2]["licenses_unknown"] == "the card is not valid YAML"
    assert found[3]["licenses_unknown"] == "the card cannot be read"  # no path of the host
    assert found[0]["licenses"]["weights"] == "MIT"
    assert found[1]["licenses"] is None and "not found" in found[1]["licenses_unknown"]
    assert not (tmp_path / "cache" / "tysirai").exists()  # cards read alone, no weights
    assert Tools([root]).search("open", license="unknown") == []  # no card: matches no license
    assert Tools([root]).search("nocard", license="") == []


def test_a_license_lookup_never_gives_a_path_of_the_host(monkeypatch: pytest.MonkeyPatch) -> None:
    import tysirai.hosts.resolver
    from tysirai.core.model import IntegrityError
    from tysirai.hosts.base import HostError
    from tysirai.service import model_licenses as _model_licenses

    for error, reason in [
        (IntegrityError("manifest of v1 cannot be read: /cache/secret"), "do not match"),
        (HostError("cannot list /store/secret"), "host cannot be read"),
        (OSError("/store/secret: permission denied"), "card cannot be read"),
    ]:

        def failing(*args: Any, error: Exception = error) -> Any:
            raise error

        monkeypatch.setattr(tysirai.hosts.resolver, "resolve", failing)
        monkeypatch.setattr(tysirai.hosts.resolver, "open_hosts", lambda: [])
        licenses, unknown = _model_licenses("tysirai/x@v1")
        assert licenses is None and unknown is not None
        assert reason in unknown and "secret" not in unknown


def test_a_hub_that_cannot_be_reached_gives_a_host_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tysirai.hosts.resolver
    from tysirai.hosts import huggingface
    from tysirai.hosts.base import HostError
    from tysirai.service import model_licenses as _model_licenses

    class Unreachable:
        def list_repo_refs(self, repo: str) -> Any:
            raise huggingface._HTTP_ERROR("the connection timed out")  # not an OSError

    monkeypatch.setattr(huggingface.HuggingFaceHost, "_offline", staticmethod(lambda: False))
    host = huggingface.HuggingFaceHost("hf", "tysirai", cache=tmp_path, api=Unreachable())
    with pytest.raises(HostError, match="cannot be reached"):
        host.versions("tysirai/x")
    monkeypatch.setattr(tysirai.hosts.resolver, "open_hosts", lambda: [host])
    licenses, unknown = _model_licenses("tysirai/x@v1")  # one model fails, the search goes on
    assert licenses is None and unknown == "the host cannot be read"


def test_literature_reads_the_published_tables(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = tmp_path / "build"
    build.mkdir()
    index = {
        "schema": "literature-index/1",
        "topics": [
            {"topic": "age", "file": "age.json"},  # an index written before the names
            {"topic": "voice", "file": "voice.json", "dataset_names": ["V-Age"]},
        ],
    }
    broken = {"schema": "literature-table/1", "papers": [], "results": [{"paper": "age/p9"}]}
    (build / "broken.json").write_text(json.dumps(broken), encoding="utf-8")
    (build / "bare.json").write_text('{"schema": "literature-table/1"}', encoding="utf-8")
    (build / "index.json").write_text(json.dumps(index), encoding="utf-8")
    row = {"dataset": "A-Age", "metric": "mae", "status": "not_covered", "checked": False}
    table = {
        "schema": "literature-table/1",
        "coverage": {"papers": 3},
        "papers": [
            {"id": "age/p1", "year": 2018, "title": "Deep expectation"},
            {"id": "age/p2", "year": 2020, "title": "Rank consistent"},
            {"id": "age/p3", "year": 2021, "title": "A survey"},  # a review: no result
        ],
        "results": [
            {**row, "paper": "age/p1", "value": 3.0, "source": "Table 2"},
            {**row, "paper": "age/p2", "value": 2.5, "source": "Table 1", "dataset": "B-Age"}
            | {"status": "differs"},
            {**row, "paper": "age/p2", "value": 80.0, "source": "Table 1", "metric": "cs@5"},
        ],
    }
    (build / "age.json").write_text(json.dumps(table), encoding="utf-8")
    (build / "old.json").write_text(json.dumps({"schema": "other/1"}), encoding="utf-8")
    monkeypatch.setenv("TYSIRAI_LITERATURE", build.as_uri())
    tools = Tools([root])
    assert tools.literature() == index
    with pytest.raises(ToolError, match="needs a topic"):
        tools.literature(dataset="A-Age")
    everything = tools.literature("age")
    assert everything["total"] == 3 and set(everything["papers"]) == {"age/p1", "age/p2"}
    assert everything["coverage"] == {"papers": 3}
    assert [r["value"] for r in tools.literature("age", dataset="A-Age")["results"]] == [3.0, 80.0]
    assert [r["value"] for r in tools.literature("age", metric="cs@5")["results"]] == [80.0]
    assert [r["value"] for r in tools.literature("age", year=2018)["results"]] == [3.0]
    assert tools.literature("age", status="reproduced")["total"] == 0
    assert "hint" not in tools.literature("age", dataset="A-Age", status="reproduced")
    moved = tools.literature("age", dataset="V-Age")  # the dataset is in another topic
    assert moved["total"] == 0
    assert moved["hint"] == {"datasets": ["A-Age", "B-Age"], "topics_with_dataset": ["voice"]}
    assert tools.literature("age", dataset="a-age")["hint"]["topics_with_dataset"] == []
    assert [r["value"] for r in tools.literature("age", status="differs")["results"]] == [2.5]
    with pytest.raises(ToolError, match="status"):
        tools.literature("age", status="reproduce")  # a misspelling is not an empty answer
    none = tools.literature("age", limit=0)
    assert none["total"] == 3 and none["results"] == [] and none["papers"] == {}
    assert tools.literature("age", query="rank table")["total"] == 2  # words of the paper too
    cut = tools.literature("age", limit=1)
    assert cut["total"] == 3 and len(cut["results"]) == 1 and set(cut["papers"]) == {"age/p1"}
    with pytest.raises(ToolError, match="topic"):
        tools.literature("../age")  # a topic never shapes the address
    with pytest.raises(ToolError, match="cannot be read") as missing:
        tools.literature("missing")
    assert "build" not in str(missing.value)  # the configured address stays with the host
    with pytest.raises(ToolError, match="misses a field"):
        tools.literature("broken")
    with pytest.raises(ToolError, match="not a literature-table/1"):
        tools.literature("bare")
    with pytest.raises(ToolError, match="not a literature-table/1"):
        tools.literature("old")


def test_a_failed_evaluation_gives_no_path_of_the_host(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai.eval import evaluator

    def evaluate(model: str, protocol: str, **kwargs: Any) -> Any:
        raise evaluator.EvaluationError(f"cannot read {root / 'data' / 'x.png'}")

    monkeypatch.setattr(evaluator, "evaluate", evaluate)
    tools = Tools([root], allow_evaluate=True)
    failed = _finished(tools, tools.evaluate(model_name(root), "str/benchmark@v1")["job"])
    assert failed["state"] == "failed" and "<root>" in failed["error"], failed
    assert str(root) not in failed["error"] and root.as_posix() not in failed["error"]


def test_the_oldest_finished_jobs_are_dropped(
    root: Path, fake_evaluate: list[dict[str, Any]]
) -> None:
    from tysirai import mcp_server

    tools = Tools([root], allow_evaluate=True)
    for i in range(mcp_server.MAX_FINISHED):
        tools._jobs[f"old{i}"] = {"state": "done" if i % 2 else "failed"}
    job = tools.evaluate(model_name(root), "str/benchmark@v1")["job"]
    _finished(tools, job)
    assert "old0" not in tools._jobs and "old1" in tools._jobs and job in tools._jobs
    assert len(tools._jobs) == mcp_server.MAX_FINISHED


def test_validate_reads_no_component_outside_the_roots(root: Path, tmp_path: Path) -> None:
    def stack(source: str) -> dict[str, Any]:
        node = {"type": "graph", "source": source, "inputs": {"images": "images"}}
        return {**GRAPH, "nodes": {"c": node}, "outputs": {"score": "c:score"}}

    tools = Tools([root])
    assert tools.validate(document=stack(model_name(root))) == {"valid": True, "errors": []}
    outside = GraphModel(GRAPH).save_pretrained(tmp_path / "outside")
    with pytest.raises(ToolError, match="outside the --root folders"):
        tools.validate(document=stack("file://" + outside.as_posix()))
    with pytest.raises(ToolError, match="pinned version"):
        tools.validate(document=stack("tysirai/CRNN-STR"))
