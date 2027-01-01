"""The version of the literature tables (#779), on a fake of the Hub."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from tysirai import service

INDEX = {"schema": "literature-index/1", "topics": [{"topic": "age", "papers": 1, "values": 1}]}
AGE = {
    "schema": "literature-table/1",
    "papers": [{"id": "p", "year": 2020, "title": "T"}],
    "results": [
        {"paper": "p", "dataset": "A", "metric": "mae", "value": 2.5, "status": "no_board"}
    ],
}


class Hub:
    """The dataset repository with v1 and the version of the release; `calls` counts requests."""

    def __init__(self, tmp: Path) -> None:
        self.tmp, self.calls = tmp, 0
        self.tables = {
            f"tables/{n}.json": json.dumps(d).encode() for n, d in [("index", INDEX), ("age", AGE)]
        }

    def list_repo_refs(self, repo: str, repo_type: str) -> Any:
        assert (repo, repo_type) == ("tysirai/literature", "dataset")
        self.calls += 1
        released = service.LITERATURE.partition("@")[2]
        return SimpleNamespace(
            tags=[SimpleNamespace(name=v, target_commit=f"commit-{v}") for v in ("v1", released)]
        )

    def hf_hub_download(self, repo: str, name: str, revision: str, repo_type: str) -> str:
        assert (name, repo_type) == ("manifest.json", "dataset")
        files = {rel: hashlib.sha256(data).hexdigest() for rel, data in self.tables.items()}
        path = self.tmp / revision
        path.write_text(json.dumps({"version": revision[7:], "files": files}), encoding="utf-8")
        return str(path)

    def snapshot_download(self, repo: str, *, repo_type: str, local_dir: str, **_: Any) -> None:
        assert repo_type == "dataset"
        for rel, data in self.tables.items():
            path = Path(local_dir) / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Hub:
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("TYSIRAI_LITERATURE", raising=False)
    made = Hub(tmp_path)
    monkeypatch.setattr("tysirai.hosts.huggingface.HfApi", lambda **_: made)
    return made


def test_the_tables_are_the_version_of_the_release(hub: Hub) -> None:
    assert service.LITERATURE.startswith("tysirai/literature@v")
    assert service.literature()["version"] == service.LITERATURE
    calls = hub.calls
    answer = service.literature("age")
    assert answer["version"] == service.LITERATURE and answer["total"] == 1
    assert hub.calls == calls  # from the cache, without the Hub


def test_the_latest_version_is_asked_for_by_name(hub: Hub, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYSIRAI_LITERATURE", "tysirai/literature")
    assert service.literature("age")["version"] == service.LITERATURE


def test_a_changed_table_is_not_read(hub: Hub, tmp_path: Path) -> None:
    service.literature()
    (file,) = (tmp_path / "cache").rglob("age.json")
    file.write_text(json.dumps({**AGE, "results": []}), encoding="utf-8")
    assert service.literature("age")["total"] == 1  # downloaded again


def test_a_wrong_name_and_a_missing_topic(hub: Hub, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(service.ServiceError, match="cannot be read"):
        service.literature("gaze")
    monkeypatch.setenv("TYSIRAI_LITERATURE", "tysirai/literature@v9")
    with pytest.raises(service.ServiceError, match="v9"):
        service.literature()
    monkeypatch.setenv("TYSIRAI_LITERATURE", "literature")
    with pytest.raises(service.UsageError):
        service.literature()
