"""What the card publisher reads from an earlier published card: its manifests and its name."""

from __future__ import annotations

import gzip
import hashlib
import importlib.util
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from tysirai.catalog.names import Names

pytest.importorskip("huggingface_hub")
SPEC = importlib.util.spec_from_file_location(
    "publish_dataset_cards",
    Path(__file__).resolve().parents[2] / "scripts" / "publish_dataset_cards.py",
)
assert SPEC is not None and SPEC.loader is not None
publish = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(publish)


def test_the_manifests_of_an_earlier_card() -> None:
    card = (
        b"version: v1\n"
        b"variants:\n"
        b"  a:\n"
        b"    manifest: {path: ./m/a.tsv, sha256: x}\n"
        b"  b: {}\n"
        b"  c: 3\n"
        b"  d: {manifest: {path: n.tsv}}\n"
    )
    assert publish._earlier_card(card) == ("v1", {"m/a.tsv": "x"})
    assert publish._earlier_card(None) == (None, {})
    assert publish._earlier_card(b"name: x\n") == (None, {})
    assert publish._earlier_card(b"variants: [1]\n") == (None, {})


class _Hub:
    """The tags of one repository, each with the bytes of its card."""

    def __init__(self, **tags: bytes) -> None:
        self.tags = tags

    def create_tag(self, repo: str, *, tag: str, revision: str, **_: Any) -> None:
        self.tags.setdefault(tag, self.tags[revision])  # exist_ok: an existing tag stays

    def delete_tag(self, repo: str, *, tag: str, **_: Any) -> None:
        del self.tags[tag]


NAMES = Names.model_validate({"names": "names/1", "renamed": {"org/Faces-Age": "org/Faces"}})
OLD, NEW, OTHER = b"name: org/Faces-Age\n", b"name: org/Faces\n", b"name: org/Other\n"


def _free(monkeypatch: pytest.MonkeyPatch, hub: _Hub, *, apply: bool = True) -> bool:
    monkeypatch.setattr(publish, "_remote", lambda repo, file, tag: hub.tags.get(tag))
    freed: bool = publish._free_tag_of_old_name(hub, "org/Faces", "v1", NAMES, apply=apply)
    return freed


def test_the_tag_of_a_card_with_the_old_name_is_freed(monkeypatch: pytest.MonkeyPatch) -> None:
    hub = _Hub(v1=OLD)
    assert _free(monkeypatch, hub, apply=False) and hub.tags == {"v1": OLD}  # only said
    assert _free(monkeypatch, hub) and hub.tags == {"v1-old-name": OLD}
    hub = _Hub(**{"v1": OLD, "v1-old-name": OLD})  # interrupted before the tag was deleted
    assert _free(monkeypatch, hub) and hub.tags == {"v1-old-name": OLD}


def test_the_tag_of_any_other_card_stays(monkeypatch: pytest.MonkeyPatch) -> None:
    for card in (NEW, OTHER, b"- 1\n"):
        hub = _Hub(v1=card)
        assert not _free(monkeypatch, hub) and hub.tags == {"v1": card}
    hub = _Hub(**{"v1": OLD, "v1-old-name": OTHER})
    with pytest.raises(SystemExit, match="holds another card"):
        _free(monkeypatch, hub)
    assert hub.tags["v1"] == OLD


def test_a_card_with_a_cluster_file_is_not_a_changed_card(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    catalog = Path(__file__).resolve().parents[2] / "catalog"
    shutil.copytree(catalog / "datasets" / "SLAKE", tmp_path / "datasets" / "SLAKE")
    assert (tmp_path / "datasets" / "SLAKE" / "clusters.tsv").is_file()
    monkeypatch.setattr(publish, "_tags", lambda api, repo: None)  # no page yet
    monkeypatch.setattr(publish.HubCard, "validate", lambda self, repo_type: None)
    monkeypatch.setattr("sys.argv", ["publish", str(tmp_path / "datasets")])
    publish.main()
    assert "tysirai/SLAKE@v1" in capsys.readouterr().out


def _format_3(catalog: Path) -> dict[str, bytes]:
    """The card `lab/Toy@v2` of the format 3, with an alternative and two protocols; the files
    that its page gets."""
    files = {
        "files.yaml": b"files: files/1\ncard: lab/Toy@v2\n"
        b'tree: [{path: "{age}_*.jpg", field: image, labels: in the name}]\n',
        "manifests/release.tsv.gz": gzip.compress(b"path\tsize\tsha256\n20_a.jpg\t1\t" + b"a" * 64),
        "manifests/crops.tsv.gz": gzip.compress(
            b"path\tsize\tsha256\tsample\nc/20_a.jpg\t1\t" + b"b" * 64 + b"\t"
        ),
    }
    digest = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    crops = {
        "what": "crops",
        "url": "https://example.org/crops",
        "by": "somebody",
        "same_as_official": False,
        "checked": "2027-01-01",
        "field": "image_cropped",
        "files": {
            "list": "manifests/crops.tsv.gz",
            "sha256": digest.pop("manifests/crops.tsv.gz"),
            "tree": ["c/*.jpg"],
        },
    }
    terms = {"redistribution": "unstated", "commercial": "unstated", "checked": "2027-01-01"}
    card = {
        "card": "dataset-card/3",
        "name": "lab/Toy",
        "version": "v2",
        "title": "Toy",
        "tasks": ["facial-age-estimation"],
        "lineage": {"paper": "none", "source": "https://example.org/toy"},
        "license": {"name": "unknown", **terms},
        "acquire": {"access": "open", "source": "https://example.org/toy"},
        "governance": {"access": "public", "allowed_uses": ["research"]},
        "samples": {"id": "{path}", "media": {"image": "image"}},
        "layers": {"age": {"type": "age.real", "scheme": "years", "range": [1, 116]}},
        "splits": {"all": {"size": 1}},
        "files": {
            "format": "image-folder",
            "list": "manifests/release.tsv.gz",
            "names": "readable",
        },
        "sha256": digest,
        "alternatives": {"crops": crops},
    }
    protocols = (
        "protocols: protocols/1\ndataset: lab/Toy@v2\n"
        "age@v1: {data: {split: all}, inputs: {images: image}, target: age}\n"
        "age@v2: {extends: age@v1, status: draft}\n"
    )
    files["card.yaml"] = yaml.safe_dump(card, sort_keys=False).encode()
    for name, data in {**files, "protocols.yaml": protocols.encode()}.items():
        (catalog / "Toy" / name).parent.mkdir(parents=True, exist_ok=True)
        (catalog / "Toy" / name).write_bytes(data)
    return files


def test_a_card_of_the_format_3_is_published_with_the_files_it_names(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    files = _format_3(tmp_path / "datasets")
    (tmp_path / "datasets" / "Toy" / "copies.tsv.gz").write_bytes(gzip.compress(b"group\tpath\n"))
    sent: dict[str, bytes] = {}

    class Api:
        def create_repo(self, *_: Any, **__: Any) -> None: ...
        def create_tag(self, *_: Any, **__: Any) -> None: ...
        def create_commit(self, *_: Any, operations: list[Any], **__: Any) -> Any:
            sent.update({op.path_in_repo: op.path_or_fileobj for op in operations})
            return SimpleNamespace(oid="0")

    monkeypatch.setattr(publish, "HfApi", Api)
    monkeypatch.setattr(publish, "_tags", lambda api, repo: None)  # no page yet
    monkeypatch.setattr(publish.HubCard, "validate", lambda self, repo_type: None)
    monkeypatch.setattr("sys.argv", ["publish", str(tmp_path / "datasets"), "--apply"])
    publish.main()
    readme = sent.pop("README.md").decode()
    assert sent == files  # not protocols.yaml and copies.tsv.gz, which can change under a version
    assert "catalog/blob/main/datasets/Toy/copies.tsv.gz)" in readme
    assert "| `lab/Toy/age@v1` | `facial-age-estimation` | `age` | `all` |" in readme
    assert "age@v2" not in readme  # a draft
    version, listed = publish._earlier_card(files["card.yaml"])
    assert version == "v2" and listed.keys() == files.keys() - {"card.yaml"}
