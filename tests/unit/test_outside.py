"""Repositories of other libraries at one commit, on an in-memory fake of the Hub."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

pytest.importorskip("huggingface_hub")
from huggingface_hub import constants
from huggingface_hub.errors import (
    GatedRepoError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from tysirai.hosts.base import HostError, NotFoundError, OutsideReader
from tysirai.hosts.config import PublisherError
from tysirai.hosts.integrity import IntegrityError
from tysirai.hosts.outside import (
    INDEX,
    PICKLE,
    WEIGHTS,
    HuggingFaceRepositories,
    fetch_outside,
)

OLD, NEW = "a" * 40, "b" * 40
CONFIG = b'{"model_type": "vit"}'
SMALL = {"config.json": CONFIG, "README.md": b"# A model", WEIGHTS: b"weights"}


def _err(cls: type[Exception]) -> Exception:
    exc = cls.__new__(cls)
    Exception.__init__(exc, "refused")
    return exc


class FakeHub:
    """Repositories as commits, newest last, with the calls that the host makes."""

    def __init__(self, **files: Any) -> None:
        self.commits = {OLD: SMALL, NEW: {**SMALL, **files}}
        self.calls: list[str] = []
        self.gated, self.license, self.id = False, "apache-2.0", "lab/Model"

    def model_info(self, repo: str, revision: str | None, files_metadata: bool) -> Any:
        self.calls.append("info")
        if repo.casefold() != "lab/model":
            raise _err(RepositoryNotFoundError)
        if (commit := revision or NEW) not in self.commits:
            raise _err(RevisionNotFoundError)
        siblings = [
            SimpleNamespace(
                rfilename=rel,
                size=len(data),
                lfs=SimpleNamespace(sha256=hashlib.sha256(data).hexdigest())
                if rel.endswith((".safetensors", ".bin"))
                else None,
            )
            for rel, data in self.commits[commit].items()
        ]
        card = SimpleNamespace(license=self.license, license_name="own-terms")
        return SimpleNamespace(id=self.id, sha=commit, siblings=siblings, card_data=card)

    def hf_hub_download(self, repo: str, rel: str, revision: str, local_dir: str) -> str:
        self.calls.append(rel)
        if self.gated:
            raise _err(GatedRepoError)
        path = Path(local_dir) / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.commits[revision][rel])
        return str(path)


@pytest.fixture
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("TYSIRAI_PUBLISHERS", raising=False)
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    return tmp_path / "cache"


def _host(hub: FakeHub, cache: Path) -> HuggingFaceRepositories:
    return HuggingFaceRepositories(api=hub, cache=cache)


def _names(folder: Path) -> list[str]:
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*"))


def test_settings_and_weights_only_and_no_code(
    cache: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    hub = FakeHub(
        **{"modeling.py": b"import os", "pytorch_model.bin": b"pickle", "onnx/model.onnx": b"x",
           "chat_template.jinja": b"{{ x }}", "merges.txt": b"a b", "tokenizer.model": b"\x00",
           "qwen.tiktoken": b"YQ== 0", "sentencepiece.bpe.model": b"\x01"}
    )  # fmt: skip
    host = _host(hub, cache)
    assert isinstance(host, OutsideReader)
    folder, found = fetch_outside("lab/model", host=host)
    assert _names(folder) == [
        "chat_template.jinja", "config.json", "merges.txt", WEIGHTS, "qwen.tiktoken",
        "sentencepiece.bpe.model", "tokenizer.model",
    ]  # fmt: skip
    assert (found.host, found.repo, found.commit) == ("huggingface", "lab/Model", NEW)
    assert found.license == "apache-2.0"
    assert {*_names(folder)} <= {*found.sha256}  # also those that the Hub does not give
    assert found.sha256["config.json"] == hashlib.sha256(CONFIG).hexdigest()
    said = capsys.readouterr()
    assert f"lab/Model@{NEW} from huggingface, license apache-2.0" in said.err and not said.out


def test_a_fetched_commit_needs_no_network(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hub = FakeHub()
    folder, found = fetch_outside("lab/Model", host=_host(hub, cache))
    hub.calls.clear()
    assert fetch_outside("lab/Model", NEW, host=_host(hub, cache)) == (folder, found)
    assert hub.calls == []
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    assert fetch_outside("lab/Model", host=_host(hub, cache)) == (folder, found)
    with pytest.raises(HostError, match="offline"):
        fetch_outside("lab/Model", OLD, host=_host(hub, cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    fetch_outside("lab/Model", OLD, host=_host(hub, cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    with pytest.raises(HostError, match="name one"):  # two commits: which one is not guessed
        fetch_outside("lab/Model", host=_host(hub, cache))


@pytest.mark.parametrize("rel", ["config.json", WEIGHTS])
def test_a_changed_file_in_the_cache_is_fetched_again(
    cache: Path, rel: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = FakeHub()
    folder, _ = fetch_outside("lab/Model", NEW, host=_host(hub, cache))
    right = (folder / rel).read_bytes()
    (folder / rel).write_bytes(b"changed")
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    with pytest.raises(IntegrityError, match=rel):
        fetch_outside("lab/Model", NEW, host=_host(hub, cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    fetch_outside("lab/Model", NEW, host=_host(hub, cache))
    assert (folder / rel).read_bytes() == right


def test_weights_that_are_not_those_of_the_host_are_refused(cache: Path) -> None:
    hub = FakeHub()
    info = hub.model_info

    def other(*args: Any, **kwargs: Any) -> Any:
        found = info(*args, **kwargs)
        next(s for s in found.siblings if s.rfilename == WEIGHTS).lfs.sha256 = "0" * 64
        return found

    hub.model_info = other  # type: ignore[method-assign]
    with pytest.raises(IntegrityError, match=WEIGHTS):
        fetch_outside("lab/Model", host=_host(hub, cache))
    assert not list(cache.rglob(WEIGHTS)) and not list(cache.rglob(".tmp-*"))


def test_weights_in_parts(cache: Path) -> None:
    index = {"weight_map": {"a": "model-1.safetensors", "b": "model-2.safetensors"}}
    hub = FakeHub()
    hub.commits[NEW] = {
        "config.json": CONFIG, INDEX: json.dumps(index).encode(), "model-1.safetensors": b"1",
        "model-2.safetensors": b"2", "other.safetensors": b"3",
    }  # fmt: skip
    folder, _ = fetch_outside("lab/Model", host=_host(hub, cache))
    assert _names(folder) == ["config.json", "model-1.safetensors", "model-2.safetensors", INDEX]
    hub.calls.clear()
    (folder / "model-2.safetensors").unlink()
    fetch_outside("lab/Model", NEW, host=_host(hub, cache))
    assert hub.calls == ["model-2.safetensors"]  # a stopped download goes on


def test_a_pickle_file_is_taken_only_without_safe_weights(
    cache: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    hub = FakeHub()
    hub.commits[NEW] = {"config.json": CONFIG, PICKLE: b"pickle", "tf_model.h5": b"x"}
    folder, found = fetch_outside("lab/Model", host=_host(hub, cache))
    assert _names(folder) == ["config.json", PICKLE]
    assert found.sha256[PICKLE] == hashlib.sha256(b"pickle").hexdigest()
    assert "read without running it" in capsys.readouterr().err
    hub.commits[OLD] = hub.commits[NEW]
    monkeypatch.setattr("tysirai.models.safety.MAX_PICKLE_BYTES", 5)
    with pytest.raises(HostError, match="is read up to"):  # before its download
        fetch_outside("lab/Model", OLD, host=_host(hub, cache))
    assert hub.calls.count(PICKLE) == 1


@pytest.mark.parametrize(
    ("index", "message"),
    [
        (b"[]", "cannot be read"),
        (b'{"weight_map": {"a": "../x.safetensors"}}', "not a part"),
        (b'{"weight_map": {"a": "model.bin"}}', "not a part"),
        (b'{"weight_map": {"a": "gone.safetensors"}}', "not there"),
        (b'{"weight_map": {}}', "names no file"),
    ],
)
def test_a_wrong_index_is_refused(cache: Path, index: bytes, message: str) -> None:
    hub = FakeHub()
    hub.commits[NEW] = {"config.json": CONFIG, INDEX: index}
    with pytest.raises(HostError, match=message):
        fetch_outside("lab/Model", host=_host(hub, cache))


@pytest.mark.parametrize(
    ("files", "message"),
    [
        ({"config.json": CONFIG, "model.pt": b"x", "a.h5": b"x"}, r"it has \['a.h5', 'model.pt'\]"),
        ({"config.json": CONFIG, "pytorch_model.bin.index.json": b"{}"}, "no weights"),
        ({"adapter_config.json": b"{}", "adapter_model.safetensors": b"x"}, "only an adapter"),
        ({"README.md": b"x"}, "no config.json"),
    ],
)
def test_a_repository_without_a_usable_model(
    cache: Path, files: dict[str, bytes], message: str
) -> None:
    hub = FakeHub()
    hub.commits[NEW] = files
    with pytest.raises(HostError, match=message):
        fetch_outside("lab/Model", host=_host(hub, cache))
    assert hub.calls == ["info"]  # nothing was downloaded


def test_the_refusals_of_the_host_say_what_to_do(cache: Path) -> None:
    hub = FakeHub()
    hub.gated = True
    with pytest.raises(HostError, match=r"accept its terms on https://huggingface.co/lab/Model"):
        fetch_outside("lab/Model", host=_host(hub, cache))
    with pytest.raises(NotFoundError, match="not on Hugging Face, or it is private"):
        fetch_outside("lab/Other", host=_host(hub, cache))
    with pytest.raises(NotFoundError, match="does not have this commit"):
        fetch_outside("lab/Model", "c" * 40, host=_host(hub, cache))
    for commit in ("main", "v1", "abc123", NEW.upper()):
        with pytest.raises(ValueError, match="full commit"):
            fetch_outside("lab/Model", commit, host=_host(hub, cache))
    for name in ("Model", "../x", "a/b/c", "a/.."):
        with pytest.raises((ValueError, IntegrityError)):
            fetch_outside(name, host=_host(hub, cache))


def test_the_allowed_publishers_hold(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYSIRAI_PUBLISHERS", "other")
    hub = FakeHub()
    with pytest.raises(PublisherError):
        fetch_outside("lab/Model", host=_host(hub, cache))
    assert hub.calls == []
    monkeypatch.setenv("TYSIRAI_PUBLISHERS", "lab")
    hub.id = "moved/Model"  # the Hub follows a renamed repository
    with pytest.raises(PublisherError):
        fetch_outside("lab/Model", host=_host(hub, cache))
    assert hub.calls == ["info"]


@pytest.mark.parametrize(
    ("license", "shown"), [("other", "own-terms"), (["mit", "bsd"], "mit, bsd"), (None, None)]
)
def test_the_license_as_the_repository_states_it(cache: Path, license: Any, shown: Any) -> None:
    hub = FakeHub()
    hub.license = license
    assert _host(hub, cache).find("lab/Model").license == shown
