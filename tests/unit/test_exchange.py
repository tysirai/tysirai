"""Export and import of a protocol: the same samples on the other side, nothing else accepted."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import test_listed_cards as toy
import yaml
from test_listed_cards import AGE, catalog, write  # noqa: F401  (a fixture)
from typer.testing import CliRunner

from tysirai import service
from tysirai.catalog.protocols import needed
from tysirai.cli.main import app
from tysirai.eval.protocol import find_source, load_protocol

NAME = "lab/Toy/age@v2"


@pytest.fixture
def sender(catalog: Path) -> Path:  # noqa: F811
    toy.make_card(catalog)
    toy.make_protocols(catalog)
    file = catalog / "Toy/protocols.yaml"
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    del data["loop@v1"]
    data["age@v1"] |= AGE | {"old_names": ["age/old@v1"]}
    face = {"from": "image", "graph": "prefixes/face.json", "output": "faces", "found": "found"}
    write(file, data | {"fields": {"face": face, "other": face}})
    write(catalog / "Toy/prefixes/face.json", "{}")
    return catalog


@pytest.fixture
def receiver(sender: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[[], Path]:
    """Call it after the export: a computer with no catalog of its own."""

    def become() -> Path:
        home = tmp_path / "home2"
        monkeypatch.setenv("TYSIRAI_HOME", str(home))
        return home

    return become


def test_the_other_side_gets_the_same_samples(
    sender: Path, receiver: Callable[[], Path], tmp_path: Path
) -> None:
    out = tmp_path / "age.zip"
    plan = service.protocol_export(NAME, out)
    assert plan["written"] is None and not out.exists() and plan["test_sets"] == {"fold1": 1}
    assert service.protocol_export(NAME, out, yes=True)["files"] == plan["files"]
    with pytest.raises(service.ServiceError, match="exists"):
        service.protocol_export(NAME, out, yes=True)
    source = find_source(NAME)
    assert source is not None
    codes, identity = needed(source), load_protocol(NAME).identity()
    with zipfile.ZipFile(out) as z:
        text = b"".join(z.read(n) for n in z.namelist()).decode(errors="ignore")
        only = yaml.safe_load(z.read("Toy/protocols.yaml"))
        assert "Toy/prefixes/face.json" in z.namelist()
    assert set(only) == {"protocols", "dataset", "fields", "age@v2"}
    assert set(only["fields"]) == {"face"}
    assert not any(Path(p).name in text for p in toy.FILES)  # the names are hidden in the card

    home = receiver()
    with pytest.raises(service.NotFoundError):
        service.data_show("lab/Toy")
    done = CliRunner().invoke(app, ["protocol", "import", str(out)])
    assert done.exit_code == 0 and "file names    hidden" in done.output
    assert (home / "protocols/lab/Toy/age@v2/Toy/card.yaml").is_file()
    theirs = find_source(NAME)
    assert theirs is not None and needed(theirs) == codes
    assert load_protocol(NAME).identity() == identity
    assert load_protocol("age@v2").ref == NAME
    assert [p["name"] for p in service.data_show("lab/Toy")["protocols"]] == ["age@v2"]
    service.data_scan([tmp_path / "data"])  # the card came with the protocol
    (copy,) = service.data_scan([tmp_path / "data"], protocol=NAME)["copies"]
    assert copy["found"] == copy["needed"] == 1
    assert service.protocol_import(out)["folder"] is None  # known already
    assert service.protocol_export(NAME, tmp_path / "again.zip")["test_sets"] == {"fold1": 1}


def test_an_import_beside_the_same_card(
    sender: Path, receiver: Callable[[], Path], tmp_path: Path
) -> None:
    out = tmp_path / "age.zip"
    service.protocol_export(NAME, out, yes=True)
    file = sender / "Toy/protocols.yaml"
    data = yaml.safe_load(file.read_text(encoding="utf-8"))
    del data["age@v2"]
    write(file, data)
    before = file.read_bytes()
    assert service.protocol_import(out)["folder"]  # the catalog has the card, not the protocol
    assert file.read_bytes() == before and load_protocol(NAME).ref == NAME
    assert load_protocol("age@v2").ref == NAME
    names = [p["name"] for p in service.data_show("lab/Toy")["protocols"]]
    assert "age@v2" in names and "age@v1" in names


def test_an_import_beside_another_version_of_the_card(sender: Path, tmp_path: Path) -> None:
    out = tmp_path / "age.zip"
    service.protocol_export(NAME, out, yes=True)
    (sender / "Toy/protocols.yaml").unlink()
    tree, card = sender / "Toy/files.yaml", sender / "Toy/card.yaml"
    old = hashlib.sha256(tree.read_bytes()).hexdigest()
    new = write(tree, tree.read_bytes().replace(b"lab/Toy@v2", b"lab/Toy@v3"))
    text = card.read_text(encoding="utf-8").replace(old, new)
    write(card, text.replace("version: v2", "version: v3"))
    assert service.protocol_import(out)["folder"]
    source = find_source(NAME)
    assert source is not None and source.found.card.version == "v2"
    assert load_protocol(NAME).ref == load_protocol("age@v2").ref == NAME
    assert service.protocol_import(out)["folder"] is None


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"age@v2": {"extends": "age@v1", "clip": [0, 90]}}, "another protocol lab/Toy/age@v2"),
        ("card", "another card of lab/Toy@v2"),
        ("benchmark", "another benchmark age/toy@v1"),
    ],
)
def test_a_name_with_another_content_is_refused(
    sender: Path, tmp_path: Path, change: Any, message: str
) -> None:
    out = tmp_path / "age.zip"
    service.protocol_export(NAME, out, yes=True)
    file = sender / "Toy/protocols.yaml"
    if change == "card":
        toy.make_card(sender, title="Another")
    elif change == "benchmark":
        file = sender / "benchmarks/age/toy-v1.yaml"
        write(file, yaml.safe_load(file.read_text(encoding="utf-8")) | {"title": "Another"})
    else:
        write(file, yaml.safe_load(file.read_text(encoding="utf-8")) | change)
    with pytest.raises(service.ServiceError, match=message):
        service.protocol_import(out)
    assert not list((tmp_path / "home/protocols").rglob("card.yaml"))


def _add(name: str, data: bytes) -> Callable[[dict[str, bytes], dict[str, Any]], None]:
    def change(files: dict[str, bytes], manifest: dict[str, Any]) -> None:
        files[name] = data
        manifest["files"][name] = hashlib.sha256(data).hexdigest()

    return change


def _rewrite(files: dict[str, bytes], manifest: dict[str, Any]) -> None:
    changed = files["Toy/protocols.yaml"].replace(b"fold: 1", b"fold: 0")
    assert changed != files["Toy/protocols.yaml"]
    _add("Toy/protocols.yaml", changed)(files, manifest)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_add("../out.yaml", b""), "invalid file path"),
        (_add("Toy/helper.py", b"import os"), "has only"),
        (_add("Other/card.yaml", b""), "not a file of an export"),
        (_add("Toy/a.yaml:b.yaml", b""), "not a file of an export"),
        (_add("Toy/a.tsv.gz", b"no gzip"), "a.tsv.gz"),
        (lambda files, manifest: files.update({"Toy/x.yaml": b""}), "not those that"),
        (lambda files, manifest: files.update({"Toy/card.yaml": b"x"}), "does not match"),
        (lambda files, manifest: manifest.update(protocol="../../x@v1"), "export.json"),
        (_rewrite, "does not measure here"),
    ],
)
def test_a_changed_file_is_refused(
    sender: Path, receiver: Callable[[], Path], tmp_path: Path, change: Any, message: str
) -> None:
    out, bad = tmp_path / "age.zip", tmp_path / "bad.zip"
    service.protocol_export(NAME, out, yes=True)
    with zipfile.ZipFile(out) as z:
        files = {name: z.read(name) for name in z.namelist()}
    manifest = json.loads(files.pop("export.json"))
    change(files, manifest)
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("export.json", json.dumps(manifest))
        for name, data in files.items():
            z.writestr(name, data)
    home = receiver()
    with pytest.raises(service.ServiceError, match=message):
        service.protocol_import(bad)
    assert not [p for p in home.rglob("*") if p.is_file()] and not (tmp_path / "out.yaml").exists()


def test_too_much_after_unpacking(
    sender: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "age.zip"
    service.protocol_export(NAME, out, yes=True)
    monkeypatch.setattr("tysirai.eval.exchange.LIMIT", 100)
    with pytest.raises(service.ServiceError, match="more than"):
        service.protocol_import(out)
    shutil.copy(out, tmp_path / "text.zip")
    (tmp_path / "text.zip").write_text("no zip", encoding="utf-8")
    with pytest.raises(service.ServiceError, match="cannot read"):
        service.protocol_import(tmp_path / "text.zip")
