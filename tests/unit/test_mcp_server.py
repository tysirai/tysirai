"""MCP server (TYSIR.md 7.7): the four tools, their refusals, and a call through the SDK client.

The output of `run` must equal the `eager` output of the same `GraphModel` (7.7, item 8).
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
import torch

import tysirai.packs.age  # noqa: F401  (the age.real tag)
from tysirai.core.model import GraphModel
from tysirai.core.node import Node
from tysirai.core.registry import register_node
from tysirai.core.types import Port, Tensor

pytest.importorskip("mcp")
PIL = pytest.importorskip("PIL.Image")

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


@pytest.mark.parametrize(
    ("files", "message"),
    [
        (["../outside.png"], "outside the --root folders"),
        (["https://example.org/a.png"], "not URLs"),
        (["missing.png"], "no such file"),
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
    assert names == {"search", "describe", "run", "validate"}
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
    assert not report["valid"] and "registered node types" in report["errors"][0]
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


def test_describe_a_model_without_a_card(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYSIRAI_CATALOG", "tysirai/no-such-catalog@v1")  # no catalog needed
    record = Tools([root]).describe(model_name(root))
    assert record["card"] is None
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


def test_search_models_by_the_license_of_their_weights(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, classifier_doc: dict
) -> None:
    import tysirai.hosts.resolver
    import tysirai.mcp_server as server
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
    monkeypatch.setattr(server, "_items", lambda: models)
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
    from tysirai.mcp_server import _model_licenses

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
    from tysirai.mcp_server import _model_licenses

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
