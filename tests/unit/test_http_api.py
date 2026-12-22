"""HTTP API (TYSIR.md decision 62): the token, the errors, the endpoints, and the parity with
the command line."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import typer

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from tysirai import service
from tysirai.cli.main import app as cli
from tysirai.http_api import COOKIE, create_app, token_path, write_token

TOKEN = "test-token"

# Every command of the CLI, and where the HTTP API has it: an endpoint, a job of #495, or a
# launcher of a tool that is not an endpoint.
ENDPOINTS = {
    "validate": "POST /api/validate",
    "describe": "POST /api/describe",
    "render": "POST /api/render",
    "data list": "GET /api/datasets",
    "runs list": "GET /api/runs",
    "catalog status": "GET /api/catalog",
}
JOBS = {  # long commands: jobs of #495
    "evaluate", "benchmark-latency", "export", "train", "run", "doctor", "models get",
    "models rebuild", "models check", "data scan", "runs merge", "catalog refresh",
    "leaderboard build",
}  # fmt: skip
LAUNCHERS = {"mcp", "runs show", "api", "ui"}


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
    placed = set(ENDPOINTS) | JOBS | LAUNCHERS
    assert every - placed == set(), "a command without an endpoint, a job or a launcher"
    assert placed - every == set(), "a place for a command that is gone"


def test_every_endpoint_of_the_table_exists(client: TestClient) -> None:
    routes = {(m, r.path) for r in client.app.routes for m in getattr(r, "methods", ())}
    for where in ENDPOINTS.values():
        method, path = where.split()
        assert (method, path) in routes, where


def test_a_call_needs_the_token(client: TestClient) -> None:
    bare = TestClient(client.app)
    assert bare.get("/api/health").json()["status"] == "ok"  # the health check is open
    assert bare.get("/api/runs").status_code == 401
    assert bare.get("/api/runs", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert bare.get("/ui").status_code == 401
    assert bare.get("/ui?token=wrong").status_code == 401


def test_the_page_link_sets_a_cookie(client: TestClient) -> None:
    bare = TestClient(client.app)
    answer = bare.get(f"/ui?token={TOKEN}", follow_redirects=False)
    assert answer.status_code == 303 and answer.headers["location"] == "/ui"
    assert bare.cookies.get(COOKIE) == TOKEN
    page = bare.get("/ui")
    assert page.status_code == 200 and "<title>TysirAI</title>" in page.text
    assert bare.get("/api/runs").status_code == 200  # the cookie stands for the header


def test_answers_equal_the_service_functions(client: TestClient) -> None:
    assert client.get("/api/runs").json() == service.runs_list()
    assert client.get("/api/datasets").json() == service.data_list()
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
    assert client.get("/api/boards/..%2Fsecret.yaml").status_code in (400, 404)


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
    assert client.post("/api/render", json={"path": str(file), "format": "png"}).status_code == 400


def test_the_token_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    path = write_token("abc")
    assert path == token_path() and path.read_text(encoding="utf-8") == "abc"
