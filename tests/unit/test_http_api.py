"""HTTP API: the token, the errors, the endpoints, and the parity with
the command line."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import typer

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from tysirai import http_api, jobs, service
from tysirai.cli.main import app as cli
from tysirai.http_api import COOKIE, create_app, token_path, write_token

TOKEN = "test-token"

# Every command of the CLI, and where the HTTP API has it: an endpoint, a job of #495, or a
# launcher of a tool that is not an endpoint.
ENDPOINTS = {
    "validate": "POST /api/validate",
    "describe": "POST /api/describe",
    "render": "POST /api/render",
    "search": "GET /api/search",
    "literature": "GET /api/literature",
    "data list": "GET /api/datasets",
    "data show": "GET /api/datasets/{name:path}",
    "runs list": "GET /api/runs",
    "catalog status": "GET /api/catalog",
}
JOBS = {  # long commands: jobs (POST /api/jobs/{kind})
    "evaluate": "evaluate", "benchmark-latency": "benchmark_latency", "export": "export",
    "train": "train", "sample": "sample", "run": "run", "doctor": "doctor",
    "models get": "models_get",
    "models rebuild": "models_rebuild", "models save": "models_save",
    "models check": "models_check", "data scan": "data_scan",
    "data make": "data_make", "data overlap": "data_overlap",
    "data audit": "data_audit",
    "data download": "data_download", "data extract": "data_extract",
    "data prepare": "data_prepare", "data init": "data_init", "data folds": "data_folds",
    "runs folds": "runs_folds", "evaluate-suite": "evaluate_suite",
    "protocol check": "protocol_check",
    "protocol export": "protocol_export", "protocol import": "protocol_import",
    "runs merge": "runs_merge", "runs score": "runs_score",
    "runs combine": "runs_combine", "catalog refresh": "catalog_refresh",
    "leaderboard build": "leaderboard_build", "report": "report", "compare": "compare",
    "score": "score_file", "sweep": "sweep", "evaluate-checkpoints": "evaluate_checkpoints",
}  # fmt: skip
LAUNCHERS = {"mcp", "runs show", "api", "ui"}
BY_HAND = {"data publish"}
"""What sends data to others is only for a person at the command line."""


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    return TestClient(create_app(TOKEN), headers={"Authorization": f"Bearer {TOKEN}"})


def commands(group: typer.Typer, prefix: str = "") -> set[str]:
    found = {f"{prefix}{c.name or c.callback.__name__}".strip() for c in group.registered_commands}
    for sub in group.registered_groups:
        found |= commands(sub.typer_instance, f"{prefix}{sub.name} ")
    return found


def test_every_command_has_its_place() -> None:
    every = commands(cli)
    placed = set(ENDPOINTS) | set(JOBS) | LAUNCHERS | BY_HAND
    assert every - placed == set(), "a command without an endpoint, a job or a launcher"
    assert placed - every == set(), "a place for a command that is gone"


def test_every_job_kind_is_a_job() -> None:
    from tysirai import jobs

    # run_image is the job of the Design tab; on the command line, tysirai run reads files
    assert set(JOBS.values()) | {"run_image"} == set(jobs.KINDS)
    assert all(callable(getattr(service, kind)) for kind in jobs.KINDS)


def test_every_endpoint_of_the_table_exists(client: TestClient) -> None:
    routes = {(m, r.path) for r in client.app.routes for m in getattr(r, "methods", ())}
    for where in ENDPOINTS.values():
        method, path = where.split()
        assert (method, path) in routes, where


def test_a_call_needs_the_token(client: TestClient) -> None:
    bare = TestClient(client.app)
    health = bare.get("/api/health").json()  # the health check is open
    assert health["status"] == "ok" and health["service"] == "tysirai"
    refused = bare.get("/api/runs")
    assert refused.status_code == 401 and refused.json()["error"].startswith("a token")
    assert bare.get("/ui", params={"token": "t\u00e9st"}).status_code == 401  # not a 500
    assert bare.get("/api/runs", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert bare.get("/ui").status_code == 401
    assert bare.get("/ui?token=wrong").status_code == 401


@pytest.mark.parametrize("host", ["127.0.0.1?", "127.0.0.1#", "127.0.0.1/api/health?", "a@b/x?"])
def test_the_host_header_does_not_open_the_api(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    from starlette.datastructures import URL
    from starlette.requests import HTTPConnection

    # the URL of Starlette before 1.0.1, built from the header as it was sent
    old = property(lambda self: URL(f"http://{self.headers['host']}{self.scope['path']}"))
    monkeypatch.setattr(HTTPConnection, "url", old)
    bare = TestClient(client.app)
    assert bare.get("/api/runs", headers={"Host": host}).status_code == 401
    assert bare.post("/api/jobs/doctor", json={}, headers={"Host": host}).status_code == 401


def test_a_job_does_not_trust_code(client: TestClient) -> None:
    args = {"name": "x/y@v1", "protocol": "p/q@v1", "trust_code": True}
    answer = client.post("/api/jobs/evaluate", json=args)
    assert answer.status_code == 400 and "trust_code" in answer.json()["error"]


def test_the_page_link_sets_a_cookie(client: TestClient) -> None:
    bare = TestClient(client.app)
    answer = bare.get(f"/ui?token={TOKEN}", follow_redirects=False)
    assert answer.status_code == 303 and answer.headers["location"] == "/ui"
    assert bare.cookies.get(COOKIE) == TOKEN
    cookie = answer.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    page = bare.get("/ui")
    assert page.status_code == 200 and "<title>TysirAI</title>" in page.text
    assert bare.get("/api/runs").status_code == 200  # the cookie stands for the header


@pytest.mark.parametrize(
    ("origin", "status"),
    [
        ("http://testserver", 200),
        (None, 403),
        ("null", 403),
        ("http://testserver:9000", 403),
        ("http://127.0.0.1", 403),
        ("http://testserver.example.org", 403),
        ("http://[", 403),
    ],
)
def test_the_cookie_is_for_the_page_of_the_server(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, origin: str | None, status: int
) -> None:
    from tysirai import jobs

    calls: list[str] = []
    monkeypatch.setattr(jobs, "cancel", lambda job: calls.append(job) or {})
    bare = TestClient(client.app, cookies={COOKIE: TOKEN})
    headers = {} if origin is None else {"Origin": origin}
    assert bare.delete("/api/jobs/one", headers=headers).status_code == status
    assert calls == ["one"] * (status == 200)
    answer = bare.post("/api/jobs/none", headers=headers)  # no body and no type
    assert (answer.status_code == 403) is (status == 403)
    assert bare.get("/api/runs", headers=headers).status_code == 200  # changes nothing
    program = TestClient(client.app, headers={"Authorization": f"Bearer {TOKEN}"})
    assert program.delete("/api/jobs/two", headers=headers).status_code == 200


@pytest.mark.parametrize("kind", [None, "text/plain", "application/x-www-form-urlencoded"])
def test_a_body_is_json(client: TestClient, kind: str | None) -> None:
    headers = {} if kind is None else {"Content-Type": kind}
    answer = client.post("/api/jobs/doctor", content=b"{}", headers=headers)
    assert answer.status_code == 415 and "application/json" in answer.json()["error"]
    headers = {"Content-Type": "Application/JSON; charset=utf-8"}
    assert client.post("/api/jobs/none", content=b"{}", headers=headers).status_code != 415


def test_answers_equal_the_service_functions(client: TestClient) -> None:
    assert client.get("/api/runs").json() == service.runs_list()
    filtered = client.get("/api/runs", params={"dataset": "lab/Absent", "outdated": "true"})
    assert filtered.status_code == 200 and all("error" in r for r in filtered.json())
    assert client.get("/api/datasets").json() == service.data_list()
    dataset = service.data_list()[0]["name"]
    assert client.get(f"/api/datasets/{dataset}").json() == service.data_show(dataset)
    assert client.get("/api/search", params={"kind": "board"}).json() == service.search(
        kind="board"
    )
    name = service.search(kind="board")[0]["name"]
    assert client.get(f"/api/boards/{name}").json() == service.board(name)
    protocol = service.search(kind="protocol")[0]["name"]
    assert client.get(f"/api/items/{protocol}").json() == service.catalog_item(protocol)


def test_errors_have_their_status(client: TestClient) -> None:
    wrong = client.get("/api/search", params={"kind": "paper"})
    assert wrong.status_code == 400 and "kind" in wrong.json()["error"]
    assert client.get("/api/runs/0123456789abcdef").status_code == 404
    assert client.get("/api/boards/no-such-board").status_code == 404
    assert client.get("/api/items/no/such@v1").status_code == 404
    assert client.get("/api/datasets/no/such@v1").status_code == 404
    assert client.get("/api/boards/..%2Fsecret.yaml").status_code in (400, 404)
    named = client.get("/api/boards/str.yaml")  # a file name, not a catalog name
    assert named.status_code == 400 and "catalog name" in named.json()["error"]


def test_graphs_by_file_or_document(
    client: TestClient, tmp_path: Path, classifier_doc: dict
) -> None:
    file = tmp_path / "g.json"
    file.write_text(json.dumps(classifier_doc), encoding="utf-8")
    assert client.post("/api/validate", json={"path": str(file)}).json()["valid"]
    assert client.post("/api/validate", json={"document": classifier_doc}).json()["valid"]
    assert client.post("/api/validate", json={}).status_code == 400
    assert client.post("/api/describe", json={"path": str(file)}).json()["slots"]
    text = client.post("/api/render", json={"path": str(file)}).json()["text"]
    assert text.startswith("flowchart")
    assert all(node in text for node in classifier_doc["nodes"])
    assert client.post("/api/render", json={"path": str(file), "format": "png"}).status_code == 400


def test_wrong_requests_have_the_error_shape(client: TestClient) -> None:
    wrong = client.get("/api/literature", params={"year": "soon"})
    assert wrong.status_code == 400 and wrong.json()["error"] == "invalid request"
    assert any("year" in p for p in wrong.json()["problems"])
    alone = client.get("/api/literature", params={"dataset": "A-Age"})  # no topic
    assert alone.status_code == 400 and "needs a topic" in alone.json()["error"]
    big = client.post("/api/validate", content=b"{}", headers={"Content-Length": "999999999"})
    assert big.status_code == 413


def test_a_chunked_body_is_refused(client: TestClient) -> None:
    def chunks() -> Iterator[bytes]:
        yield b"{}"

    answer = client.post("/api/validate", content=chunks())  # sent with Transfer-Encoding
    assert answer.status_code == 411


def test_no_open_docs_pages(client: TestClient) -> None:
    bare = TestClient(client.app)
    assert bare.get("/docs").status_code == 404 and bare.get("/redoc").status_code == 404
    assert bare.get("/openapi.json").status_code == 404
    assert bare.get("/api/openapi.json").status_code == 401  # the schema needs the token
    assert "/api/runs" in client.get("/api/openapi.json").json()["paths"]


def test_the_token_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    path = write_token("abc", 8000)
    assert path == token_path(8000) and path.read_text(encoding="utf-8") == "abc"
    assert token_path(8001) != path  # one file per port
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600
    path.chmod(0o644)  # a file left by an earlier server
    write_token("def", 8000)
    assert path.read_text(encoding="utf-8") == "def"
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600


def test_the_page_opens_on_the_checked_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import webbrowser

    from typer.testing import CliRunner

    from tysirai.cli import main

    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    write_token("abc", 8000)
    opened: list[str] = []
    monkeypatch.setattr(main, "_api_answers", lambda port: True)
    monkeypatch.setattr(webbrowser, "open", opened.append)
    assert CliRunner().invoke(main.app, ["ui"]).exit_code == 0
    assert opened == ["http://127.0.0.1:8000/ui?token=abc"]  # the host of _api_answers


def test_the_api_stops_when_the_process_of_the_page_is_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lock = tmp_path / "ui.lock"
    code = (
        "import sys, time, filelock; held = filelock.FileLock(sys.argv[1]); held.acquire(); "
        "print('held', flush=True); time.sleep(60)"
    )
    stopped: list[int] = []
    monkeypatch.setattr(http_api.signal, "raise_signal", stopped.append)
    monkeypatch.setattr(http_api.time, "sleep", lambda seconds, wait=time.sleep: wait(0.05))
    with subprocess.Popen([sys.executable, "-c", code, str(lock)], stdout=subprocess.PIPE) as page:
        assert page.stdout is not None and page.stdout.readline().strip() == b"held"
        watch = threading.Thread(target=http_api._stop_when_free, args=(lock,), daemon=True)
        watch.start()
        watch.join(1)
        assert watch.is_alive() and not stopped
        page.kill()
    watch.join(30)
    assert stopped == [signal.SIGINT] * 2


@pytest.mark.skipif(os.name != "posix", reason="POSIX signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGHUP"])
def test_a_signal_ends_the_api_and_removes_its_token(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket

    from tysirai.cli.main import _api_answers

    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    command = [sys.executable, "-m", "tysirai", "api", "--port", str(port)]
    with subprocess.Popen(command) as api:
        try:
            deadline = time.monotonic() + 90  # the start imports torch
            while not _api_answers(port):
                assert api.poll() is None and time.monotonic() < deadline
                time.sleep(0.2)
            assert token_path(port).is_file()

            def ask() -> None:  # a signal that comes inside a request is not lost
                while api.poll() is None:
                    with contextlib.suppress(OSError):
                        _api_answers(port)

            for _ in range(4):
                threading.Thread(target=ask, daemon=True).start()
            time.sleep(0.5)
            api.send_signal(getattr(signal, name))
            assert api.wait(30) == 128 + signal.SIGTERM
        finally:
            api.kill()
    assert not token_path(port).exists()


def test_the_launcher_knows_a_free_port() -> None:
    import socket

    from tysirai.cli.main import _api_answers

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    assert _api_answers(port) is False  # nothing answers there


def test_job_endpoints_refuse_what_is_not_there(client: TestClient) -> None:
    assert client.get("/api/jobs").json() == []
    assert client.get("/api/jobs/nope").status_code == 404
    assert client.delete("/api/jobs/nope").status_code == 404
    assert client.post("/api/jobs/nope/commands", json={"line": "pause"}).status_code == 404
    assert client.post("/api/jobs/delete_all", json={}).status_code == 400


def test_a_command_reaches_its_job(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    sent = []
    monkeypatch.setattr(jobs, "command", lambda job_id, line: sent.append((job_id, line)) or {})
    assert client.post("/api/jobs/j1/commands", json={"line": "pause"}).status_code == 200
    assert sent == [("j1", "pause")]


def test_the_other_answers_equal_the_service_functions(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    graph = Path(__file__).resolve().parents[2] / "examples" / "classifier.json"
    body = {"path": str(graph)}
    assert client.post("/api/validate", json=body).json() == service.validate(graph)
    document = json.loads(graph.read_text(encoding="utf-8"))
    assert client.post("/api/validate", json={"document": document}).json() == service.validate(
        document
    )
    assert client.post("/api/describe", json=body).json() == service.describe(graph)
    assert client.post("/api/render", json={**body, "format": "mermaid"}).json() == (
        service.render(graph, "mermaid")
    )
    assert client.get("/api/catalog").json() == service.catalog_status()
    monkeypatch.setattr(service, "literature", lambda *a: {"args": list(a)})  # no network
    answer = client.get("/api/literature", params={"topic": "age", "year": 2020}).json()
    assert answer == {"args": ["age", None, None, 2020, None, "", 50]}


def test_the_canvas_files_need_the_token(client: TestClient) -> None:
    for name, kind in (("design.js", "text/javascript"), ("design.css", "text/css")):
        answer = client.get(f"/ui/{name}")
        assert answer.status_code == 200 and answer.headers["content-type"].startswith(kind)
        assert TestClient(client.app).get(f"/ui/{name}").status_code == 401
    assert client.get("/ui/index.html").status_code == 404
    assert client.get("/ui/..%2Fhttp_api.py").status_code == 404


def test_the_design_tab_has_its_nodes_and_ports(client: TestClient) -> None:
    listed = client.get("/api/nodes").json()
    types = {n["type"]: n for n in listed["nodes"]}
    assert "image" in listed["inputs"] and {"face.Align5@1", "face.Align5@2"} <= set(types)
    align = types["face.Align5@1"]
    assert align["doc"] and "landmarks" in align["inputs"]
    assert {"name": "crop_size", "type": "int", "required": False, "default": 112} in align["args"]
    graph = {"schema": "graph/1", "nodes": {"a": {"type": "face.Align5@1"}}}
    drawn = client.post("/api/design", json={"document": graph}).json()
    assert drawn["valid"] is False and drawn["errors"]  # unfinished, and still drawn
    assert "faces" in drawn["nodes"]["a"]["outputs"]
    linear = types["torch.nn.Linear"]
    assert linear["group"] == "layer" and ("in_features", "int") in [
        (a["name"], a["type"]) for a in linear["args"]
    ]
    assert types["cls.TimmBackbone@1"]["group"] == "backbone"


def test_the_design_tab_saves_and_lists_modules(client: TestClient) -> None:
    layer = {"type": "torch.nn.Linear", "args": {"in_features": 4, "out_features": 2}}
    graph = {
        "schema": "graph/1",
        "inputs": {"x": "tensor"},
        "nodes": {"fc": {**layer, "inputs": {"x": "x"}}},
        "outputs": {"out": "fc:out"},
    }
    assert client.post("/api/design", json={"document": graph}).json()["valid"] is False
    sized = {"document": graph, "part": True, "inputs": {"x": {"shape": [7, 4]}}}
    drawn = client.post("/api/design", json=sized).json()
    assert drawn["valid"] and drawn["nodes"]["fc"]["shapes"] == {"out": [7, 2]}
    sized["inputs"]["x"]["dtype"] = "nothing"
    assert client.post("/api/design", json=sized).status_code == 400
    body = {"name": "layer", "graph": graph, "settings": {"width": ["fc.out_features"]}}
    saved = client.post("/api/modules", json=body)
    assert saved.status_code == 201 and saved.json()["source"] == "module://layer@v1"
    assert client.get("/api/modules").json()[0]["settings"] == {"width": 2}
    assert client.get("/api/modules/layer/1").json() == saved.json()
    assert client.get("/api/modules/layer/2").status_code == 404
    assert client.post("/api/modules", json={**body, "name": "No name"}).status_code == 400


def test_the_design_tab_starts_a_training(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("accelerate")
    monkeypatch.setattr(jobs, "start", lambda kind, args, **more: {"id": kind, "args": args})
    graph = {
        "schema": "graph/1",
        "inputs": {"x": "features"},
        "nodes": {"head": {"type": "cls.LinearHead@1", "inputs": {"features": "x"},
                           "args": {"in_features": 4, "num_classes": 2}}},
        "outputs": {"y": "head:logits"},
    }  # fmt: skip
    recipe = {
        "data": {"train": [{"dataset": "a/B@v1", "split": "train"}], "target": "label"},
        "loss": {"type": "cross_entropy", "logits": "head:logits"},
        "optimizer": {"lr": 0.1}, "epochs": 1, "batch_size": 2,
    }  # fmt: skip
    answer = client.post("/api/design/train", json={"document": graph, "recipe": recipe})
    assert answer.status_code == 202 and answer.json()["id"] == "train"
    written = Path(answer.json()["args"]["recipe"])
    assert json.loads((written.parent / "graph.json").read_text(encoding="utf-8")) == graph
    refused = client.post(
        "/api/design/train", json={"document": graph, "recipe": {**recipe, "epochs": 0}}
    )
    assert refused.status_code == 400 and "epochs" in refused.json()["problems"][0]


def test_the_design_tab_starts_a_run_with_its_image(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    given = {}
    monkeypatch.setattr(
        jobs, "start", lambda kind, args, **more: given.update(more) or {"id": kind}
    )
    body = {"document": {"nodes": {}}, "image": "aW1hZ2U="}
    answer = client.post("/api/design/run", json=body)
    assert answer.status_code == 202 and answer.json() == {"id": "run_image"}
    assert given["upload"] == ("image", b"image")
    refused = client.post("/api/design/run", json={**body, "image": "no base64"})
    assert refused.status_code == 400 and "base64" in refused.json()["error"]


def test_a_second_start_on_a_port_in_use_keeps_the_token_of_the_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import socket

    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path))
    with socket.create_server(("127.0.0.1", 0)) as running:  # the first server has the port
        port = running.getsockname()[1]
        write_token("first", port)
        with pytest.raises(OSError):
            http_api.serve(port=port)
        assert token_path(port).read_text(encoding="utf-8") == "first"


def test_the_api_serves_on_the_port_it_took(tmp_path: Path) -> None:
    import socket

    from tysirai.cli.main import _api_answers

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = {**os.environ, "TYSIRAI_HOME": str(tmp_path)}
    command = [sys.executable, "-m", "tysirai", "api", "--port", str(port), "--host", "localhost"]
    with subprocess.Popen(command, env=env) as api:
        try:
            deadline = time.monotonic() + 90  # the start imports torch
            while not _api_answers(port):
                assert api.poll() is None and time.monotonic() < deadline
                time.sleep(0.2)
            assert (tmp_path / f"api-{port}.token").is_file()
            names = {
                a[4][0] for a in socket.getaddrinfo("localhost", port, type=socket.SOCK_STREAM)
            }
            for name in names:  # every address of the name listens, as with uvicorn alone
                socket.create_connection((name, port), timeout=5).close()
        finally:
            api.kill()
