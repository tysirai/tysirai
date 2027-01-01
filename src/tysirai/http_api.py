"""HTTP API: the service functions over HTTP, for programs and the page of `tysirai ui`.

    tysirai api [--port 8000] [--host 127.0.0.1]

1. Each endpoint calls one function of `tysirai.service` and returns its value as JSON. A
   `UsageError` is 400, a `NotFoundError` 404, another `ServiceError` 500, each with `error`
   (the message) and `problems`.
2. Every call needs the token of the server, except `GET /api/health`: the header
   `Authorization: Bearer TOKEN`, or the cookie that `GET /ui?token=TOKEN` sets for the page.
   The token is made at start and written to `<home>/api-PORT.token` (`TYSIRAI_HOME`); the
   token is checked before the body of a request is read, and a body is JSON
   (`Content-Type: application/json`) of at most `MAX_BODY`. With the cookie, a request that
   changes something has to come from the page of this server (`Origin`).
3. The server listens on 127.0.0.1 unless another host is given; it speaks plain HTTP, so
   another machine reaches it through an SSH tunnel. It sends no dataset image.
4. The long commands (evaluate, train, export, downloads, scans) are jobs (`tysirai.jobs`):
   `POST /api/jobs/{kind}` starts one with the arguments of its service function, `GET
   /api/jobs/{id}` gives its state, log and result, `DELETE /api/jobs/{id}` cancels it. A stream
   session (`run` with `stream: true`) takes live commands by `POST /api/jobs/{id}/commands`.

5. The Design tab: `GET /api/nodes` lists the node types, `POST /api/design` gives the errors of
   a graph and the ports of its nodes, `POST /api/design/run` starts a job that runs the graph
   on an uploaded image; the image is deleted when the job ends. `POST /api/design/train` writes
   the graph and a recipe to `<home>/designs/` and starts a job that trains it.
   `/api/modules` lists, gives and saves the modules of this machine (`tysirai.modules`).

Built on: FastAPI, uvicorn (the `api` extra).
"""

from __future__ import annotations

import base64
import os
import secrets
import signal
import socket
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from filelock import FileLock
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from tysirai import __version__, service
from tysirai.service import NotFoundError, ServiceError, UsageError
from tysirai.signals import exit_on_signals

COOKIE = "tysirai_token"
MAX_BODY = 10 * 1024 * 1024
"""Bytes of a request body; a graph document is far smaller."""
SERVICE = "tysirai"
"""The name in the health answer, so `tysirai ui` knows the server is ours."""
PAGE = Path(__file__).parent / "ui" / "index.html"
CANVAS = {"design.js": "text/javascript", "design.css": "text/css"}
"""The files of the Design tab beside the page, built from `ui/` of the repository."""


def token_path(port: int) -> Path:
    """Where the server on `port` keeps its token, read by `tysirai ui` and by scripts; one
    file per port, so two servers of one home do not take each other's token."""
    from tysirai.hosts.config import home

    return home() / f"api-{port}.token"


def write_token(token: str, port: int) -> Path:
    """Write the token, readable by the user only (where the system has such rights)."""
    path = token_path(port)
    path.parent.mkdir(parents=True, exist_ok=True)
    # a new file, created with its mode: an earlier file would keep its own mode at the open
    path.unlink(missing_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write(token)
    return path


class Document(BaseModel):
    """A graph given by its file on the server, or as the document itself."""

    path: str | None = None
    document: dict[str, Any] | None = None


class GraphFile(BaseModel):
    path: str


class Design(BaseModel):
    document: dict[str, Any]


class InputSize(BaseModel):
    """The size of a graph input without the batch, and its dtype when its type has none."""

    shape: list[int]
    dtype: str | None = None


class Drawn(Design):
    """A graph, and the sizes of its inputs for the shape preview."""

    inputs: dict[str, InputSize] | None = None
    part: bool = False
    """The graph is a module that is being edited."""


class NewModule(BaseModel):
    """A graph to save as the next version of a module, and the arguments of its settings."""

    name: str
    graph: dict[str, Any]
    settings: dict[str, list[str]] = {}
    doc: str = ""


class DesignTraining(Design):
    """A graph and the recipe that trains it, without its `recipe` and `model`."""

    recipe: dict[str, Any]
    device: str | None = None


class ImageRun(Design):
    """A graph and the image to run it on, as base64 text."""

    image: str
    device: str | None = None


class Command(BaseModel):
    line: str


class Rendered(GraphFile):
    format: str = "mermaid"


def create_app(token: str, max_jobs: int = 1) -> FastAPI:
    """The application, for one token; at most `max_jobs` jobs run at once."""
    app = FastAPI(
        title="TysirAI",
        version=__version__,
        description="The service functions of TysirAI.",
        docs_url=None,  # the pages would load scripts from a CDN on the origin of the token
        redoc_url=None,
        openapi_url="/api/openapi.json",  # under /api/: it needs the token
    )

    def allowed(given: str | None) -> bool:
        # bytes: compare_digest refuses str with characters outside ASCII
        return given is not None and secrets.compare_digest(given.encode(), token.encode())

    def header_token(request: Request) -> str | None:
        header = request.headers.get("authorization", "")
        return header[7:].strip() if header.lower().startswith("bearer ") else None

    def given_token(request: Request) -> str | None:
        header = header_token(request)
        return header if header is not None else request.cookies.get(COOKIE)

    def own_page(request: Request) -> bool:
        """Whether a browser sent the request from a page of this address, port included."""
        try:
            origin = urlsplit(request.headers.get("origin", "")).netloc
        except ValueError:
            return False
        return origin != "" and origin == request.headers.get("host")

    def refused(status: int, message: str) -> JSONResponse:
        return JSONResponse({"error": message, "problems": []}, status_code=status)

    @app.middleware("http")
    async def guard(request: Request, call_next: Any) -> Response:
        """The token, the origin, and the size and type of the body, before the body is read."""
        path = request.scope["path"]  # what the router reads; the URL holds the Host header
        if path.startswith("/api/") and path != "/api/health":
            if not allowed(given_token(request)):
                return refused(401, "a token is needed: Authorization: Bearer TOKEN")
            reads = request.method in ("GET", "HEAD", "OPTIONS")
            if not reads and header_token(request) is None and not own_page(request):
                return refused(403, "the request does not come from the page of this server")
            if "transfer-encoding" in request.headers:  # a chunked body has no length to check
                return refused(411, "send the request body with a Content-Length")
            size = request.headers.get("content-length", "0")
            if not size.isdigit() or int(size) > MAX_BODY:
                return refused(413, f"a request body is at most {MAX_BODY} bytes")
            kind = request.headers.get("content-type", "").partition(";")[0].strip().lower()
            if int(size) > 0 and kind != "application/json":
                return refused(415, "send the request body as JSON: Content-Type: application/json")
        answer: Response = await call_next(request)
        return answer

    @app.exception_handler(RequestValidationError)
    def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        problems = [
            f"{'.'.join(str(p) for p in e.get('loc', ()))}: {e.get('msg')}" for e in exc.errors()
        ]
        return JSONResponse({"error": "invalid request", "problems": problems}, status_code=400)

    @app.exception_handler(StarletteHTTPException)
    def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return JSONResponse({"error": str(exc.detail), "problems": []}, status_code=exc.status_code)

    @app.exception_handler(ServiceError)
    def service_error(request: Request, exc: ServiceError) -> JSONResponse:
        status = (
            404 if isinstance(exc, NotFoundError) else 400 if isinstance(exc, UsageError) else 500
        )
        return JSONResponse({"error": str(exc), "problems": exc.problems}, status_code=status)

    @app.get("/api/health")
    def health() -> dict[str, str]:
        return {"service": SERVICE, "status": "ok", "version": __version__}

    @app.get("/api/search")
    def search(q: str = "", kind: str | None = None, license: str | None = None) -> Any:
        return service.search(q, kind, license)

    @app.get("/api/items/{name:path}")
    def item(name: str) -> Any:
        found = service.catalog_item(name)
        if found is None:
            raise NotFoundError(f"no item {name} in the catalogs")
        return found

    @app.get("/api/catalog")
    def catalog(latest: bool = False) -> Any:
        return service.catalog_status(latest=latest)

    @app.get("/api/datasets")
    def datasets() -> Any:
        return service.data_list()

    @app.get("/api/datasets/{name:path}")
    def dataset(name: str) -> Any:
        return service.data_show(name)

    @app.get("/api/runs")
    def runs(
        dataset: str | None = None,
        model: str | None = None,
        protocol: str | None = None,
        outdated: bool = False,
    ) -> Any:
        return service.runs_list(dataset=dataset, model=model, protocol=protocol, outdated=outdated)

    @app.get("/api/runs/{run_id}")
    def run(run_id: str) -> Any:
        return service.run_details(run_id)

    @app.get("/api/boards/{name}")
    def board(name: str) -> Any:
        if "/" in name or "\\" in name or name.endswith((".yaml", ".yml")):
            raise UsageError("a board is named by its catalog name, not a file")
        return service.board(name)

    @app.get("/api/literature")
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

    @app.post("/api/validate")
    def validate(body: Document) -> Any:
        if body.path is not None and body.document is None:
            return service.validate(Path(body.path))
        if body.document is not None and body.path is None:
            return service.validate(body.document)
        raise UsageError("give either path or document")

    @app.post("/api/describe")
    def describe(body: GraphFile) -> Any:
        return service.describe(Path(body.path))

    @app.post("/api/render")
    def render(body: Rendered) -> Any:
        if body.format not in ("dot", "mermaid"):
            raise UsageError("format: dot or mermaid (images are written by the command line)")
        return service.render(Path(body.path), body.format)

    @app.get("/api/nodes")
    def nodes() -> Any:
        return service.nodes_list()

    @app.post("/api/design")
    def design(body: Drawn) -> Any:
        inputs = body.model_dump()["inputs"]
        return service.design(body.document, inputs, part=body.part)

    @app.get("/api/modules")
    def modules() -> Any:
        return service.modules_list()

    @app.get("/api/modules/{name}/{version}")
    def module(name: str, version: int) -> Any:
        return service.module_get(name, version)

    @app.post("/api/modules", status_code=201)
    def save_module(body: NewModule) -> Any:
        return service.module_save(body.name, body.graph, body.settings, body.doc)

    @app.post("/api/design/train", status_code=202)
    def design_train(body: DesignTraining) -> Any:
        from tysirai import jobs

        args = {**service.save_design(body.document, body.recipe), "device": body.device}
        return jobs.start("train", args, slots=max_jobs)

    @app.post("/api/design/run", status_code=202)
    def design_run(body: ImageRun) -> Any:
        from tysirai import jobs

        try:
            image = base64.b64decode(body.image, validate=True)
        except ValueError as exc:
            raise UsageError(f"image: not base64 text ({exc})") from None
        args = {"document": body.document, "device": body.device}
        return jobs.start("run_image", args, slots=max_jobs, upload=("image", image))

    @app.post("/api/jobs/{kind}", status_code=202)
    def start_job(kind: str, args: dict[str, Any] | None = None) -> Any:
        from tysirai import jobs

        return jobs.start(kind, args or {}, slots=max_jobs)

    @app.get("/api/jobs")
    def list_jobs() -> Any:
        from tysirai import jobs

        return jobs.list_jobs()

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str) -> Any:
        from tysirai import jobs

        return jobs.get(job_id)

    @app.post("/api/jobs/{job_id}/commands")
    def job_command(job_id: str, body: Command) -> Any:
        from tysirai import jobs

        return jobs.command(job_id, body.line)

    @app.delete("/api/jobs/{job_id}")
    def cancel_job(job_id: str) -> Any:
        from tysirai import jobs

        return jobs.cancel(job_id)

    @app.get("/ui", include_in_schema=False)
    def page(request: Request) -> Any:
        given = request.query_params.get("token")
        if given is not None:  # the link of `tysirai ui`: keep the token in a cookie, drop it
            if not allowed(given):
                raise HTTPException(401, "wrong token")
            answer = RedirectResponse("/ui", status_code=303)
            answer.set_cookie(COOKIE, token, httponly=True, samesite="strict")
            return answer
        if not allowed(given_token(request)):
            raise HTTPException(401, "open the link that tysirai ui prints")
        return FileResponse(PAGE, media_type="text/html")

    @app.get("/ui/{name}", include_in_schema=False)
    def canvas(name: str, request: Request) -> Any:
        if not allowed(given_token(request)):
            raise HTTPException(401, "open the link that tysirai ui prints")
        if name not in CANVAS:
            raise HTTPException(404, f"no file {name}")
        # asked again at each load: a new version of the package has a new file
        return FileResponse(
            PAGE.with_name(name), media_type=CANVAS[name], headers={"Cache-Control": "no-cache"}
        )

    return app


def _stop_when_free(lock: Path) -> None:
    """Stop this process as Ctrl+C does once `lock` is free: the system frees it when the
    process that holds it ends, also when that process is killed."""
    FileLock(str(lock)).acquire(poll_interval=0.5)
    signal.raise_signal(signal.SIGINT)
    time.sleep(5)  # a request still open would keep the server: the second Ctrl+C ends it
    signal.raise_signal(signal.SIGINT)


def serve(
    port: int = 8000, host: str = "127.0.0.1", max_jobs: int = 1, while_locked: Path | None = None
) -> None:
    """Make a token, write it, and serve the application until stopped, or until the lock file
    `while_locked` is free."""
    import uvicorn

    # uvicorn stops on Ctrl+Break too, then raises it again. Only here: for another command it
    # is the way out on Windows when Ctrl+C hangs
    exit_on_signals("SIGBREAK")
    # uvicorn does not handle SIGHUP, and an exception raised inside a request is caught as the
    # error of that request: it is given to uvicorn as SIGTERM. Under nohup it stays ignored
    hangup = getattr(signal, "SIGHUP", None)
    if hangup is not None and signal.getsignal(hangup) is not signal.SIG_IGN:
        signal.signal(hangup, lambda *_: signal.raise_signal(signal.SIGTERM))
    token = secrets.token_urlsafe(32)
    path = token_path(port)
    # the port first: a second start on a port in use stops here, and the token file of the
    # server that has the port stays (#811). Every address of the name (localhost: 127.0.0.1
    # and ::1), as uvicorn binds them; create_server sets no SO_REUSEADDR on Windows
    found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
    addresses = dict.fromkeys((family, address[:2]) for family, _, _, _, address in found)
    listening: list[socket.socket] = []
    try:
        for family, address in addresses:
            listening.append(socket.create_server(address, family=family))
    except OSError:
        for sock in listening:
            sock.close()
        raise
    try:
        write_token(token, port)
        if while_locked is not None:
            threading.Thread(target=_stop_when_free, args=(while_locked,), daemon=True).start()
        config = uvicorn.Config(create_app(token, max_jobs), log_level="warning")
        uvicorn.Server(config).run(sockets=listening)
    finally:
        for sock in listening:
            sock.close()
        if path.is_file() and path.read_text(encoding="utf-8") == token:
            path.unlink()  # the token of a stopped server is of no use
