"""Host interfaces: names, configuration, integrity."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tysirai.hosts import (
    IntegrityError,
    Publisher,
    Resolved,
    Store,
    check_files,
    load_config,
    manifest,
    parse_ref,
)
from tysirai.hosts.config import ConfigError, default_config
from tysirai.hosts.names import RefError, check_version, redact_text, version_number

WINDOWS = os.name == "nt"  # file:///C:/x is a drive path only on Windows


@pytest.mark.parametrize(
    "text",
    [
        "tysirai/CRNN-STR@v1",
        "tysirai/CRNN-STR@latest",
        "tysirai/CRNN-STR",
        "tysirai/TPS-ResNet-BiLSTM-Attn-STR@v12",
        "hf://Bekhouche/CRNN-STR",
        "hf://tysirai/CRNN-STR@abc123",
        "file:///data/models/crnn",
    ],
)
def test_names_round_trip(text: str) -> None:
    assert str(parse_ref(text)) == text


@pytest.mark.parametrize(
    ("text", "path"),
    [
        ("file:///C:/data/model", "C:/data/model" if WINDOWS else "/C:/data/model"),
        ("file:///c:\\data\\model", "c:\\data\\model" if WINDOWS else "/c:\\data\\model"),
        ("file://C:/data/model", "C:/data/model"),
        ("file:///data/models/crnn", "/data/models/crnn"),
    ],
)
def test_file_address_with_a_drive_letter(text: str, path: str) -> None:
    assert parse_ref(text).path == path


def test_logical_parts() -> None:
    ref = parse_ref("tysirai/CRNN-STR@v3")
    assert (ref.kind, ref.org, ref.name, ref.version, ref.repo) == (
        "logical",
        "tysirai",
        "CRNN-STR",
        "v3",
        "tysirai/CRNN-STR",
    )
    assert parse_ref("tysirai/CRNN-STR").version is None
    assert parse_ref("tysirai/CRNN-STR").with_version("v2").version == "v2"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "CRNN-STR",
        "tysirai/CRNN-STR@1",
        "tysirai/CRNN-STR@v0",
        "tysirai/CRNN STR",
        "tysirai/CRNN-STR\n",
        "a/b/c",
        "s3://bucket/x",
        "file://",
        "hf://onlyorg",
        " tysirai/x",
    ],
)
def test_malformed_names(text: str) -> None:
    with pytest.raises(RefError):
        parse_ref(text)


@pytest.mark.parametrize("scheme", ["bad", "https", "hf", " bad"])
def test_an_error_shows_no_credentials_of_an_address(scheme: str) -> None:
    with pytest.raises(RefError) as err:
        parse_ref(f"{scheme}://user:secret@host/x?token=secret")
    assert "secret" not in str(err.value) and f"{scheme}://***@host/x" in str(err.value)


def test_a_message_shows_no_credentials_of_its_urls() -> None:
    text = "GET http://u:secret@h/x failed? see https://u:secret@h\nand mail a@b.c"
    assert redact_text(text) == "GET http://***@h/x failed? see https://***@h\nand mail a@b.c"
    assert redact_text("not a folder: https:\\u:secret@h\\x") == "not a folder: https:\\***@h\\x"
    for kept in ("tysirai/CRNN-STR@v1", "hf://org/name@v1", "C:\\a@b\\x", "file:///data/a@b"):
        assert redact_text(kept) == kept


def test_a_broken_configuration_shows_no_credentials(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("catalog: 'https://u:secret@h/x\n", encoding="utf-8")
    with pytest.raises(ConfigError) as err:
        load_config(path)
    assert "secret" not in str(err.value) and "https://***@h/x" in str(err.value)


@pytest.mark.parametrize("text", ["/data/model", "./runs/model", "~/model", "C:\\runs\\m", "a/b/c"])
def test_a_path_as_name_points_to_file_address(text: str) -> None:
    with pytest.raises(RefError, match="file://"):
        parse_ref(text)
    with pytest.raises(RefError) as err:
        parse_ref("not a name")
    assert "file://" not in str(err.value)


def test_versions() -> None:
    assert check_version("v7") == "v7"
    assert version_number("v12") == 12
    for bad in ("latest", "v0", "1", "v1.0"):
        with pytest.raises(RefError):
            check_version(bad)


def test_default_config_without_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path))
    config = load_config()
    assert [(h.name, h.kind) for h in config.hosts] == [
        ("local", "filesystem"),
        ("hf", "huggingface"),
    ]
    assert config.hosts[0].root == str(tmp_path / "store")
    assert config.hosts[1].namespace == "tysirai"
    assert default_config() == config


def test_config_file_order_and_expansion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "hosts:\n"
        "  - {name: lab, kind: filesystem, root: ~/lab-store}\n"
        "  - {name: hf, kind: huggingface, namespace: tysirai, token_env: HF_TOKEN}\n",
        encoding="utf-8",
    )
    config = load_config()
    assert [h.name for h in config.hosts] == ["lab", "hf"]
    assert "~" not in (config.hosts[0].root or "")
    assert config.hosts[1].token_env == "HF_TOKEN"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("hosts:\n  - {name: a, kind: ftp}\n", "kind"),
        ("hosts:\n  - {name: a, kind: filesystem}\n", "needs 'root'"),
        ("hosts:\n  - {name: a, kind: huggingface, root: /x}\n", "only for filesystem"),
        ("hosts:\n  - {name: a, kind: huggingface, token: secret}\n", "token"),
        (
            "hosts:\n  - {name: a, kind: huggingface}\n  - {name: a, kind: huggingface}\n",
            "unique",
        ),
        ("- just a list\n", "mapping"),
        ("[]\n", "mapping"),
    ],
)
def test_bad_config(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_config(path)


def test_missing_explicit_config(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_manifest_and_check(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.bin").write_bytes(b"\x00\x01")
    files = manifest(tmp_path)
    assert list(files) == ["a.txt", "sub/b.bin"]
    check_files(tmp_path, files)
    (tmp_path / "a.txt").write_text("changed", encoding="utf-8")
    with pytest.raises(IntegrityError, match=r"a\.txt does not match"):
        check_files(tmp_path, files)
    with pytest.raises(IntegrityError, match="missing"):
        check_files(tmp_path, {"gone.txt": "0" * 64})
    with pytest.raises(IntegrityError, match="outside"):
        check_files(tmp_path / "sub", {"../a.txt": "0" * 64})


def test_protocols_are_structural(tmp_path: Path) -> None:
    class Dummy:
        name = "dummy"

        def versions(self, repo: str) -> list[str]:
            return []

        def resolve(self, repo: str, version: str | None = None) -> Resolved:
            return Resolved(repo, "v1", self.name)

        def fetch(self, resolved: Resolved) -> Path:
            return tmp_path

        def publish(self, folder: Path, repo: str, version: str) -> Resolved:
            return Resolved(repo, version, self.name)

    assert isinstance(Dummy(), Store)
    assert isinstance(Dummy(), Publisher)


def test_config_file_without_hosts_has_the_default_hosts(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("", encoding="utf-8")
    assert load_config(path).hosts == default_config().hosts
    path.write_text("data_roots: [/data]\n", encoding="utf-8")
    assert load_config(path).hosts == default_config().hosts
    path.write_text("hosts: []\n", encoding="utf-8")
    assert load_config(path).hosts == []


def test_manifest_rejects_links_outside(tmp_path: Path) -> None:
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    folder = tmp_path / "f"
    folder.mkdir()
    (folder / "inside.txt").write_text("y", encoding="utf-8")
    try:
        (folder / "link.txt").symlink_to(outside)
        (folder / "inner.txt").symlink_to(folder / "inside.txt")
    except OSError:
        pytest.skip("symbolic links are not available")
    with pytest.raises(IntegrityError, match="outside"):
        manifest(folder)
    (folder / "link.txt").unlink()
    files = manifest(folder)
    assert set(files) == {"inner.txt", "inside.txt"}
    check_files(folder, files)
