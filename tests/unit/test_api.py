"""Loading models by logical name: `tysirai.load`, `tysirai.fetch`, `tysirai models get`."""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

import tysirai
from tysirai.api import UnpinnedVersionWarning, fetch, load
from tysirai.cli.main import app
from tysirai.core.model import GraphModel, IntegrityError, UntrustedCodeError, untrusted_types
from tysirai.hosts import NotFoundError
from tysirai.hosts.filesystem import FilesystemHost
from tysirai.hosts.names import RefError

runner = CliRunner()


@pytest.fixture
def saved(tmp_path: Path, classifier_doc: dict) -> Path:
    torch.manual_seed(0)
    return GraphModel(classifier_doc).save_pretrained(tmp_path / "saved")


@pytest.fixture
def store(tmp_path: Path, saved: Path) -> FilesystemHost:
    host = FilesystemHost("lab", str(tmp_path / "store"), cache=tmp_path / "cache")
    host.publish(saved, "tysirai/toy", "v1")
    return host


@pytest.fixture
def configured(
    tmp_path: Path, store: FilesystemHost, monkeypatch: pytest.MonkeyPatch
) -> FilesystemHost:
    """The store as the only host of the user configuration, for the command line."""
    home = tmp_path / "home"
    home.mkdir()
    root = (tmp_path / "store").as_posix()
    (home / "config.yaml").write_text(
        f"hosts:\n  - {{name: lab, kind: filesystem, root: '{root}'}}\n", encoding="utf-8"
    )
    monkeypatch.setenv("TYSIRAI_HOME", str(home))
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cli-cache"))
    return store


def test_load_by_name_matches_a_local_load(saved: Path, store: FilesystemHost) -> None:
    model = load("tysirai/toy@v1", hosts=[store])
    local = GraphModel.from_pretrained(saved)
    x = torch.randn(4, 16)
    assert torch.equal(model(x=x)["cls:probs"], local(x=x)["cls:probs"])
    assert model.loaded_from == "tysirai/toy@v1"
    assert model.provenance is not None and model.provenance["host"] == "lab"
    assert set(model.provenance["files"]) == {"config.json", "model.safetensors", "tysirai.json"}


def test_package_level_functions() -> None:
    assert tysirai.load is load and tysirai.fetch is fetch
    with pytest.raises(AttributeError):
        _ = tysirai.missing  # type: ignore[attr-defined]


def test_unpinned_name_warns_and_records_the_version(tmp_path: Path, store: FilesystemHost) -> None:
    store.publish(tmp_path / "saved", "tysirai/toy", "v2")
    with pytest.warns(UnpinnedVersionWarning, match=r"tysirai/toy@v2"):
        model = load("tysirai/toy", hosts=[store])
    assert model.loaded_from == "tysirai/toy@v2"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, resolved = fetch("tysirai/toy@latest", hosts=[store])
    assert resolved is not None and resolved.version == "v2"


def test_hosts_are_tried_in_order(tmp_path: Path, store: FilesystemHost) -> None:
    empty = FilesystemHost("empty", str(tmp_path / "empty"), cache=tmp_path / "c2")
    folder, resolved = fetch("tysirai/toy@v1", hosts=[empty, store])
    assert resolved is not None and resolved.host == "lab"
    assert (folder / "model.safetensors").is_file()


def test_errors(store: FilesystemHost, tmp_path: Path) -> None:
    with pytest.raises(NotFoundError, match="tysirai/toy@v9"):
        load("tysirai/toy@v9", hosts=[store])
    with pytest.raises(RefError):
        load("not a name", hosts=[store])
    with pytest.raises(RefError, match="version tags"):
        fetch("hf://tysirai/toy@main")
    with pytest.raises(FileNotFoundError):
        fetch(f"file://{tmp_path / 'nothing'}")


def test_damaged_files(store: FilesystemHost, tmp_path: Path) -> None:
    folder, _ = fetch("tysirai/toy@v1", hosts=[store])
    (folder / "config.json").write_text("{}", encoding="utf-8")
    model = load("tysirai/toy@v1", hosts=[store])  # a damaged cache is fetched again
    assert model.loaded_from == "tysirai/toy@v1"
    (folder / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "store" / "tysirai" / "toy" / "v1" / "config.json").write_text(
        "{}", encoding="utf-8"
    )
    with pytest.raises(IntegrityError):  # a damaged host copy is rejected
        load("tysirai/toy@v1", hosts=[store])


def test_file_address(saved: Path) -> None:
    model = load(f"file://{saved}")
    assert model.loaded_from == f"file://{saved}"


def test_cli_models_get(configured: FilesystemHost) -> None:
    result = runner.invoke(app, ["models", "get", "tysirai/toy@v1"])
    assert result.exit_code == 0, result.output
    assert "name: tysirai/toy@v1" in result.output and "host: lab" in result.output
    result = runner.invoke(app, ["models", "get", "--json", "tysirai/toy@v1"])
    record = json.loads(result.output)
    assert record["name"] == "tysirai/toy@v1" and record["host"] == "lab"
    assert (Path(record["folder"]) / "tysirai.json").is_file()


def test_cli_models_get_unpinned_and_errors(configured: FilesystemHost) -> None:
    result = runner.invoke(app, ["models", "get", "tysirai/toy"])
    assert result.exit_code == 0
    assert "has no version" in result.output and "name: tysirai/toy@v1" in result.output
    assert runner.invoke(app, ["models", "get", "tysirai/none@v1"]).exit_code == 1
    assert runner.invoke(app, ["models", "get", "bad name"]).exit_code == 2


def test_hf_address(
    saved: Path, tmp_path: Path, hub_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from test_huggingface_host import FakeHub

    import tysirai.hosts.huggingface as hfmod

    hub = FakeHub()
    monkeypatch.setattr(hfmod, "HfApi", lambda token=None: hub)
    monkeypatch.setenv("TYSIRAI_CACHE", str(tmp_path / "cache"))
    hfmod.HuggingFaceHost("hf", "lab", cache=tmp_path / "pub", api=hub).publish(
        saved, "lab/toy", "v1"
    )
    with pytest.warns(UnpinnedVersionWarning, match=r"Write hf://lab/toy@v1 "):
        model = load("hf://lab/toy")
    assert model.loaded_from == "hf://lab/toy@v1"
    assert (tmp_path / "cache" / "addresses" / "hf" / "lab" / "toy" / "v1").is_dir()


@pytest.fixture
def hub_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "dl"
    path.mkdir()
    monkeypatch.setenv("FAKE_HUB_DIR", str(path))
    return path


def test_cli_models_get_checks_the_model(configured: FilesystemHost, tmp_path: Path) -> None:
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "config.json").write_text("{}", encoding="utf-8")
    configured.publish(broken, "tysirai/broken", "v1")  # valid host checksums, not a model
    result = runner.invoke(app, ["models", "get", "tysirai/broken@v1"])
    assert result.exit_code == 1


def test_untrusted_code_is_refused(
    tmp_path: Path, classifier_doc: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    host = FilesystemHost("lab", str(tmp_path / "store"), cache=tmp_path / "cache")
    path = "torch.nn.modules.activation.ReLU"  # not a plain torch.nn class: untrusted
    classifier_doc["nodes"]["act"]["type"] = path
    host.publish(GraphModel(classifier_doc).save_pretrained(tmp_path / "m"), "tysirai/m", "v1")
    import tysirai.core.registry as registry

    imported: list[str] = []
    real = registry.import_string
    monkeypatch.setattr(registry, "import_string", lambda p: imported.append(p) or real(p))
    with pytest.raises(UntrustedCodeError, match=re.escape(path)):
        load("tysirai/m@v1", hosts=[host])
    assert imported == []  # refused before anything is imported
    model = load("tysirai/m@v1", hosts=[host], trust_code=True)
    assert model.loaded_from == "tysirai/m@v1" and path in imported


def test_untrusted_types(classifier_doc: dict) -> None:
    from tysirai.core.schema import load_document

    assert untrusted_types(load_document(classifier_doc)) == []  # torch.nn and registered
    classifier_doc["nodes"]["proj"]["type"] = "torch.nn.functional.linear"
    classifier_doc["nodes"]["act"]["build"] = "factory"
    assert untrusted_types(load_document(classifier_doc)) == [
        "torch.nn.ReLU",
        "torch.nn.functional.linear",
    ]


def test_host_manifest_must_cover_the_model(saved: Path, tmp_path: Path) -> None:
    host = FilesystemHost("lab", str(tmp_path / "store"), cache=tmp_path / "cache")
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "config.json").write_bytes((saved / "config.json").read_bytes())
    host.publish(partial, "tysirai/partial", "v1")
    with pytest.raises(IntegrityError, match="does not list"):
        load("tysirai/partial@v1", hosts=[host])


def test_cli_models_get_needs_the_model_files_in_the_manifest(
    configured: FilesystemHost, saved: Path, tmp_path: Path
) -> None:
    import shutil

    partial = tmp_path / "partial"
    partial.mkdir()
    shutil.copy(saved / "config.json", partial / "config.json")
    configured.publish(partial, "tysirai/partial", "v1")
    cached = tmp_path / "cli-cache" / "hosts" / "lab" / "tysirai" / "partial" / "v1"
    cached.mkdir(parents=True)
    for name in ("config.json", "model.safetensors", "tysirai.json"):  # a warm, complete cache
        shutil.copy(saved / name, cached / name)
    result = runner.invoke(app, ["models", "get", "tysirai/partial@v1"])
    assert result.exit_code == 1 and "does not list" in result.output
