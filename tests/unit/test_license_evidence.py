"""The evidence of the license terms: its file and `scripts/license_evidence.py` (#739)."""

from __future__ import annotations

import hashlib
import importlib.util
import shutil
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml

from tysirai.catalog.evidence import load_evidence

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "license_evidence", ROOT / "scripts" / "license_evidence.py"
)
assert _spec and _spec.loader
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

FIXED = "/raw/" + "a" * 40 + "/LICENSE"


@pytest.fixture
def site() -> Iterator[tuple[str, dict[str, bytes]]]:
    """A local server and its pages, by path; another path is not found."""
    pages: dict[str, bytes] = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = pages.get(self.path)
            self.send_response(404 if body is None else 200 if body != b"busy" else 503)
            self.end_headers()
            self.wfile.write(body or b"")

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", pages
    server.shutdown()
    server.server_close()


def _catalog(tmp_path: Path, licenses: list[dict[str, Any]], **changes: Any) -> Path:
    folder = tmp_path / "catalog" / "models" / "Toy"
    folder.mkdir(parents=True, exist_ok=True)
    data = {"evidence": "evidence/1", "card": "lab/Toy@v1", "licenses": licenses, **changes}
    (folder / "evidence.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    return tmp_path / "catalog"


def test_a_saved_page_is_verified(
    tmp_path: Path, site: tuple[str, dict[str, bytes]], capsys: pytest.CaptureFixture[str]
) -> None:
    base, pages = site
    pages |= {"/terms": b"research only", FIXED: b"MIT", "/other": b"x", "/busy": b"y"}
    entries = []
    for path, kind in ((FIXED, "license_file"), ("/terms", "web_page"), ("/other", "web_page"),
                       ("/busy", "web_page")):  # fmt: skip
        args = ["save", base + path, "--to", str(tmp_path / "copies"), "--of", "code"]
        assert script.main([*args, "--kind", kind]) == 0
        entries += yaml.safe_load(capsys.readouterr().out)
    digest = hashlib.sha256(b"MIT").hexdigest()
    assert entries[0]["sha256"] == digest
    assert (tmp_path / "copies" / digest).read_bytes() == b"MIT"
    catalog = _catalog(tmp_path, entries)
    assert script.main(["verify", "--catalog", str(catalog)]) == 0
    assert capsys.readouterr().out.count("same: ") == 4
    pages |= {"/terms": b"other terms", "/busy": b"busy"}
    del pages["/other"]
    assert script.main(["verify", "--catalog", str(catalog)]) == 0  # a page may change
    states = [line.partition(": ")[0] for line in capsys.readouterr().out.splitlines()]
    assert states == ["same", "changed", "missing", "not reached (HTTP 503)"]
    pages[FIXED] = b"GPL"
    assert script.main(["verify", "--catalog", str(catalog)]) == 1
    assert "ERROR changed: lab/Toy@v1 code" in capsys.readouterr().out


def test_a_copy_is_not_saved_in_a_repository(tmp_path: Path) -> None:
    (tmp_path / "text").write_text("signed", encoding="utf-8")
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    args = ["save", str(tmp_path / "text"), "--of", "data", "--kind", "agreement", "--to"]
    assert script.main([*args, str(tmp_path / "repo" / "a")]) == 1
    assert not (tmp_path / "repo" / "a").exists()
    assert script.main([*args, str(tmp_path / "private")]) == 0


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"kind": "web_page"}, "needs its address"),
        ({"kind": "web_page", "url": "https://me:pass@example.org/"}, "user or a password"),
        ({"kind": "web_page", "url": "file:///etc/hosts"}, "http or https"),
        ({"kind": "email", "of": "data"}, "of its code"),
    ],
)
def test_a_wrong_entry_is_refused(tmp_path: Path, entry: dict[str, str], message: str) -> None:
    whole = {"of": "code", "checked": "2026-12-27", "sha256": "0" * 64, **entry}
    with pytest.raises(ValueError, match=message):
        load_evidence(_catalog(tmp_path, [whole]))


def test_evidence_is_of_the_card_of_its_folder_and_does_not_change_it(tmp_path: Path) -> None:
    from tysirai.catalog.cards import load_catalog
    from tysirai.runs.store import canonical_hash

    source = ROOT / "catalog" / "datasets" / "PatchCamelyon-Cls"
    folder = tmp_path / "datasets" / "PatchCamelyon-Cls"
    shutil.copytree(source, folder)
    (folder / "evidence.yaml").unlink(missing_ok=True)

    def card() -> str:
        (found,) = load_catalog(tmp_path / "datasets").values()
        return canonical_hash(found.model_dump(mode="json"))  # as in the id of a run

    before = card()
    entry = {"of": "data", "kind": "email", "checked": "2026-12-27", "sha256": "0" * 64}
    data = {"evidence": "evidence/1", "card": "tysirai/PatchCamelyon-Cls@v1", "licenses": [entry]}
    (folder / "evidence.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    assert card() == before and len(load_evidence(tmp_path)) == 1
    data["card"] = "tysirai/PatchCamelyon-Cls@v9"
    (folder / "evidence.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match="the card is"):
        load_evidence(tmp_path)


def test_the_evidence_of_the_catalog_is_valid() -> None:
    load_evidence(ROOT / "catalog")
