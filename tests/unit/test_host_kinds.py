"""Kinds of hosts from an installed package (#1147): a real one, `labstore`, made on disk."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
import test_corruptions as corruptions
import torch
import yaml
from test_corruptions import run_on

import tysirai
from tysirai.catalog.tiers import CatalogError
from tysirai.core.model import GraphModel
from tysirai.eval.evaluator import evaluate
from tysirai.eval.protocol import Protocol
from tysirai.hosts.base import FileReader, HostError, NoteReader, NotFoundError, Publisher
from tysirai.hosts.config import ConfigError, PublisherError, load_config
from tysirai.hosts.filesystem import FilesystemHost
from tysirai.hosts.kinds import installed
from tysirai.hosts.names import RefError, parse_ref
from tysirai.hosts.resolver import open_hosts
from tysirai.models.cards import make_card
from tysirai.runs.store import RunStore

__all__ = ["run_on"]  # a fixture

SERVER = "https://store.secret.example.org"
CODE = """
from pathlib import Path
from pydantic import BaseModel, ConfigDict
from tysirai.hosts.filesystem import FilesystemHost

class LabStore:
    scheme = "labstore"

    class Settings(BaseModel):
        server: str
        root: Path
        down: bool = False

    def __init__(self, name, settings):
        self.name, self.settings = name, settings
        self.files = FilesystemHost(name, str(settings.root))

    @classmethod
    def open(cls, name, settings):
        return cls(name, settings)

    def _up(self):
        if self.settings.down:
            raise ConnectionError(f"{self.settings.server} refused the connection")

    def versions(self, repo):
        self._up()
        return self.files.versions(repo)

    def resolve(self, repo, version=None):
        self._up()
        return self.files.resolve(repo, version)

    def fetch(self, resolved, files=None):
        self._up()
        return self.files.fetch(resolved, files)
"""


def install(site: Path, package: str, kind: str = "labstore", code: str = CODE) -> None:
    """`package` as pip leaves it: a module and its `dist-info`."""
    (site / f"{package}.py").write_text(code, encoding="utf-8")
    info = site / f"{package}-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {package}\nVersion: 1.0\n")
    (info / "entry_points.txt").write_text(f"[tysirai.hosts]\n{kind} = {package}:LabStore\n")


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "site"
    folder.mkdir()
    monkeypatch.syspath_prepend(str(folder))
    for name in ("labpkg", "otherpkg"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("TYSIRAI_PUBLISHERS", raising=False)
    return folder


def configure(home: Path, *hosts: dict[str, Any], **settings: Any) -> None:
    home.mkdir(exist_ok=True)
    text = yaml.safe_dump({"hosts": list(hosts), **settings})
    (home / "config.yaml").write_text(text, encoding="utf-8")


@pytest.fixture
def lab(site: Path, tmp_path: Path, classifier_doc: dict[str, Any]) -> dict[str, Any]:
    """The host `lab` in config.yaml, with `my-lab/Toy@v1`."""
    install(site, "labpkg")
    folder = tmp_path / "toy"
    GraphModel(classifier_doc).save_pretrained(folder)
    licenses = {"code": "Apache-2.0", "weights": "Apache-2.0", "training_data": "unknown"}
    make_card(folder, name="my-lab/Toy", version="v1", licenses=licenses).save(folder)
    FilesystemHost("x", str(tmp_path / "store")).publish(folder, "my-lab/Toy", "v1")
    host = {
        "name": "lab", "kind": "labstore", "organizations": ["my-lab"],
        "server": SERVER, "root": str(tmp_path / "store"),
    }  # fmt: skip
    configure(tmp_path / "home", host)
    return host


def test_a_model_loads_by_name_and_by_address(lab: dict[str, Any], classifier_doc: Any) -> None:
    x = torch.ones(2, 16)
    named, addressed = tysirai.load("my-lab/Toy@v1"), tysirai.load("labstore://my-lab/Toy")
    assert addressed.loaded_from == "labstore://my-lab/Toy@v1"
    assert str(parse_ref(addressed.loaded_from)) == addressed.loaded_from
    for key, value in named(x=x).items():
        assert torch.equal(value, addressed(x=x)[key])
    for model in (named, addressed):
        assert (model.provenance["host"], model.provenance["host_kind"]) == ("lab", "labstore")
        assert "secret" not in str(model.provenance)
    stack = tysirai.build(
        {
            "schema": "graph/1", "task": classifier_doc["task"], "inputs": {"x": "features"},
            "slots": {"toy": "my-lab/Toy@v1"},
            "nodes": {"toy": {"type": "graph", "source": "${toy}", "inputs": {"x": "x"}}},
            "outputs": {"probs": "toy:cls:probs"},
        }
    )  # fmt: skip
    assert stack.component_provenance["toy"]["host_kind"] == "labstore"


def test_the_host_answers_only_for_its_organizations(lab: dict[str, Any]) -> None:
    (store,) = open_hosts()
    assert isinstance(store, FileReader)  # from whole versions, as the class has no `read_file`
    assert not isinstance(store, NoteReader) and not isinstance(store, Publisher)
    assert store.read_file(store.resolve("my-lab/Toy"), "config.json").startswith(b"{")
    for repo in ("tysirai/CRNN-STR", "other/Toy"):
        with pytest.raises(NotFoundError, match="serves"):
            store.resolve(repo)
    with pytest.raises(HostError, match=r"add 'other' to `organizations` of the host 'lab'"):
        tysirai.load("labstore://other/Toy@v1")
    with pytest.raises(HostError, match="add a host whose kind has this scheme"):
        tysirai.load("elsewhere://my-lab/Toy@v1")


def test_the_server_is_not_in_the_first_line_of_an_error(
    lab: dict[str, Any], tmp_path: Path
) -> None:
    with pytest.raises(NotFoundError):
        tysirai.load("my-lab/Nothing@v1")
    configure(tmp_path / "home", {**lab, "down": True})
    with pytest.raises(HostError) as caught:
        tysirai.load("my-lab/Toy@v1")
    first, _, rest = str(caught.value).partition("\n")
    assert first == "host 'lab' failed for my-lab/Toy (ConnectionError)"
    assert SERVER in rest  # for the user, who wrote it in config.yaml


def test_an_allowed_publisher_holds_for_these_addresses(
    lab: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TYSIRAI_PUBLISHERS", "tysirai")
    with pytest.raises(PublisherError, match=r"labstore://my-lab/Toy@v1.*'my-lab'"):
        tysirai.load("labstore://my-lab/Toy@v1")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"colour": "red"}, r"\['colour'\] are not settings of the kind 'labstore'"),
        ({"token_env": "LAB_TOKEN"}, r"\['token_env'\] are not settings"),
        ({"server": ["hunter2"]}, r"host 'lab': server: Input should be a valid string"),
        ({"kind": "labstor"}, r"no kind of host 'labstor'; installed are .*'labstore'"),
    ],
)
def test_a_wrong_setting_names_the_host(
    lab: dict[str, Any], tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    configure(tmp_path / "home", {**lab, **change})
    with pytest.raises(HostError, match=message) as caught:
        open_hosts()
    assert "hunter2" not in str(caught.value)  # a value can be a password


@pytest.mark.parametrize(
    ("host", "message"),
    [
        ({"kind": "labstore"}, "needs 'organizations'"),
        ({"kind": "labstore", "organizations": ["TysirAI"]}, "'tysirai' come only from"),
        ({"kind": "filesystem", "root": "x", "server": "y"}, r"\['server'\] are not settings"),
        ({"kind": "huggingface", "organizations": ["a"]}, r"\['organizations'\] are not"),
    ],
)
def test_the_configuration_is_checked_without_the_package(
    site: Path, tmp_path: Path, host: dict[str, Any], message: str
) -> None:
    configure(tmp_path / "home", {"name": "lab", **host})
    with pytest.raises(ConfigError, match=message):
        load_config()


def test_a_package_is_imported_only_when_its_kind_is_named(site: Path, tmp_path: Path) -> None:
    install(site, "labpkg", code="raise RuntimeError('imported')")
    configure(tmp_path / "home", {"name": "a", "kind": "filesystem", "root": str(tmp_path)})
    assert len(open_hosts()) == 1 and installed()[-1] == "labstore"


def test_two_packages_cannot_share_a_kind_or_a_scheme(
    lab: dict[str, Any], site: Path, tmp_path: Path
) -> None:
    install(site, "otherpkg", kind="otherstore")
    configure(tmp_path / "home", lab, {**lab, "name": "two", "kind": "otherstore"})
    with pytest.raises(HostError, match=r"'labstore' and 'otherstore' both have .* labstore://"):
        open_hosts()
    points = site / "otherpkg-1.0.dist-info" / "entry_points.txt"
    points.write_text("[tysirai.hosts]\nlabstore = otherpkg:LabStore\n")
    sys.path_importer_cache.clear()
    with pytest.raises(HostError, match=r"several packages .*\['labpkg', 'otherpkg'\]"):
        open_hosts()


def test_an_address_is_not_for_published_files(lab: dict[str, Any]) -> None:
    from tysirai.data.dataset import open_dataset
    from tysirai.eval.protocol import Features, Prefix

    address = "labstore://my-lab/Toy@v1"
    with pytest.raises(ValueError, match="address of your own host"):
        Features(model=address, output="a:b")
    with pytest.raises(ValueError, match="expected org/name@v1"):
        Prefix(model=address, output="a:b")
    with pytest.raises((CatalogError, RefError, ValueError)):
        open_dataset(address, download=True)  # and no other host is asked


@pytest.mark.parametrize("text", ["s3://org/name", "https://org/name@v1", "labstore://org/name@main",
                                  "labstore://org", "labstore://user:pw@org/name"])  # fmt: skip
def test_other_addresses_are_refused(text: str) -> None:
    with pytest.raises(RefError) as caught:
        parse_ref(text)
    assert "pw" not in str(caught.value)


def test_an_evaluation_ends_with_its_leak_check(run_on: Any, site: Path, tmp_path: Path) -> None:
    install(site, "labpkg")
    folder = tmp_path / "light"
    corruptions.model().save_pretrained(folder)
    licenses = {"code": "Apache-2.0", "weights": "Apache-2.0", "training_data": "unknown"}
    make_card(folder, name="my-lab/Light", version="v1", licenses=licenses).save(folder)
    FilesystemHost("x", str(tmp_path / "store")).publish(folder, "my-lab/Light", "v1")
    host = {"name": "lab", "kind": "labstore", "organizations": ["my-lab"], "server": SERVER}
    configure(tmp_path / "home", {**host, "root": str(tmp_path / "store")})
    runs = [
        evaluate(
            name, Protocol.parse(corruptions.PROTOCOL), device="cpu", catalogs=run_on.catalogs,
            store=RunStore(tmp_path / "runs-of-hosts"),
        )
        for name in ("labstore://my-lab/Light@v1", "my-lab/Light@v1")
    ]  # fmt: skip
    record = runs[0].record
    assert record["model"]["provenance"]["host_kind"] == "labstore"
    assert all(found["status"] for found in record["leak_check"].values())
    text = (runs[0].path / "run.json").read_text(encoding="utf-8")
    assert "secret" not in text and str(tmp_path.name) not in text
    assert runs[1].id == runs[0].id  # the same files, so the same run
