"""HTTP API: the service functions over HTTP, for programs and the page of `tysirai ui`
(TYSIR.md decision 62).

    tysirai api [--port 8000] [--host 127.0.0.1]

1. Each endpoint calls one function of `tysirai.service` and returns its value as JSON. A
   `UsageError` is 400, a `NotFoundError` 404, another `ServiceError` 500, each with `error`
   (the message) and `problems`.
2. Every call needs the token of the server, except `GET /api/health`: the header
   `Authorization: Bearer TOKEN`, or the cookie that `GET /ui?token=TOKEN` sets for the page.
   The token is made at start and written to `<home>/api.token` (`TYSIRAI_HOME`).
3. The server listens on 127.0.0.1 unless another host is given. It sends no dataset image.
4. This version has the read functions; the long commands (evaluate, train, export, downloads,
   scans) come as jobs (#495).

Built on: FastAPI, uvicorn (the `api` extra).
"""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel

from tysirai import __version__, service
from tysirai.service import NotFoundError, ServiceError, UsageError

TOKEN_FILE = "api.token"
COOKIE = "tysirai_token"
PAGE = Path(__file__).parent / "ui" / "index.html"


def token_path() -> Path:
    """Where the running server keeps its token, read by `tysirai ui` and by scripts."""
    from tysirai.hosts.config import home

    return home() / TOKEN_FILE


def write_token(token: str) -> Path:
    """Write the token, readable by the user only (where the system has such rights)."""
    path = token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(token, encoding="utf-8")
    os.chmod(path, 0o600)
    return path


class Document(BaseModel):
    """A graph given by its file on the server, or as the document itself."""

    path: str | None = None
    document: dict[str, Any] | None = None


class GraphFile(BaseModel):
    path: str


class Rendered(GraphFile):
    format: str = "mermaid"


def create_app(token: str) -> FastAPI:
    """The application, for one token."""
    app = FastAPI(
        title="TysirAI",
        version=__version__,
        description="The service functions of TysirAI (TYSIR.md decision 62).",
    )

    def check(request: Request) -> None:
        given = request.cookies.get(COOKIE)
        header = request.headers.get("authorization", "")
        if header.lower().startswith("bearer "):
            given = header[7:].strip()
        if not given or not secrets.compare_digest(given, token):
            raise HTTPException(401, "a token is needed: Authorization: Bearer TOKEN")

    @app.exception_handler(ServiceError)
    def service_error(request: Request, exc: ServiceError) -> JSONResponse:
        status = (
            404 if isinstance(exc, NotFoundError) else 400 if isinstance(exc, UsageError) else 500
        )
        return JSONResponse({"error": str(exc), "problems": exc.problems}, status_code=status)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    api = [Depends(check)]

    @app.get("/api/search", dependencies=api)
    def search(q: str = "", kind: str | None = None, license: str | None = None) -> Any:
        return service.search(q, kind, license)

    @app.get("/api/items/{name:path}", dependencies=api)
    def item(name: str) -> Any:
        found = service.catalog_item(name)
        if found is None:
            raise NotFoundError(f"no item {name} in the catalogs")
        return found

    @app.get("/api/catalog", dependencies=api)
    def catalog(latest: bool = False) -> Any:
        return service.catalog_status(latest=latest)

    @app.get("/api/datasets", dependencies=api)
    def datasets() -> Any:
        return service.data_list()

    @app.get("/api/runs", dependencies=api)
    def runs() -> Any:
        return service.runs_list()

    @app.get("/api/runs/{run_id}", dependencies=api)
    def run(run_id: str) -> Any:
        return service.run_details(run_id)

    @app.get("/api/boards/{name}", dependencies=api)
    def board(name: str) -> Any:
        if "/" in name or "\\" in name or name.endswith((".yaml", ".yml")):
            raise UsageError("a board is named by its catalog name, not a file")
        return service.board(name)

    @app.get("/api/literature", dependencies=api)
    def literature(
        topic: str | None = None,
        dataset: str | None = None,
        metric: str | None = None,
        year: int | None = None,
        status: str | None = None,
        q: str = "",
        limit: int = 50,
    ) -> Any:
        return service.literature(topic, dataset, metric, year, status, q, limit)

    @app.post("/api/validate", dependencies=api)
    def validate(body: Document) -> Any:
        if body.path is not None and body.document is None:
            return service.validate(Path(body.path))
        if body.document is not None and body.path is None:
            return service.validate(body.document)
        raise UsageError("give either path or document")

    @app.post("/api/describe", dependencies=api)
    def describe(body: GraphFile) -> Any:
        return service.describe(Path(body.path))

    @app.post("/api/render", dependencies=api)
    def render(body: Rendered) -> Any:
        if body.format not in ("dot", "mermaid"):
            raise UsageError("format: dot or mermaid (images are written by the command line)")
        return service.render(Path(body.path), body.format)

    @app.get("/ui", include_in_schema=False)
    def page(request: Request) -> Any:
        given = request.query_params.get("token")
        if given is not None:  # the link of `tysirai ui`: keep the token in a cookie, drop it
            if not secrets.compare_digest(given, token):
                raise HTTPException(401, "wrong token")
            answer = RedirectResponse("/ui", status_code=303)
            answer.set_cookie(COOKIE, token, httponly=True, samesite="strict")
            return answer
        check(request)
        return FileResponse(PAGE, media_type="text/html")

    return app


def serve(port: int = 8000, host: str = "127.0.0.1") -> None:
    """Make a token, write it, and serve the application until stopped."""
    import uvicorn

    token = secrets.token_urlsafe(32)
    path = write_token(token)
    try:
        uvicorn.run(create_app(token), host=host, port=port, log_level="warning")
    finally:
        if path.is_file() and path.read_text(encoding="utf-8") == token:
            path.unlink()  # the token of a stopped server is of no use
