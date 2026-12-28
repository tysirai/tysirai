"""What the card publisher reads from an earlier published card: its manifests and its name."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path
from typing import Any

import pytest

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
