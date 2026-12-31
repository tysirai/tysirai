"""Copies that have only a part of the media and layers of their card (#907)."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path
from typing import Any

import pytest

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.scanner import Registry, scan
from tysirai.data.loaders import DataNotFoundError, load_dataset, resolve_split
from tysirai.models.cards import CardError
from tysirai.runs.store import canonical_hash

NAME = "tysirai/Toy-Drive"
FILE = "data/test-00000-of-00001.parquet"
CARD: dict[str, Any] = {
    "name": NAME,
    "version": "v1",
    "title": "Toy drive",
    "tasks": ["str/recognition"],
    "license": {
        "name": "CC0-1.0",
        "redistribution": "allowed",
        "commercial": "allowed",
        "checked": "2026-12-28",
    },
    "acquire": {"access": "open", "source": "https://example.org"},
    "governance": {"access": "public", "allowed_uses": ["research"]},
    "samples": {"id": "{split}/{row}", "media": {"note": "text", "clip": "audio"}},
    "layers": {"word": {"type": "text.labels", "scheme": "a word"}},
    "splits": {"test": {"size": 2}},
    "variants": {},
}
FULL = {"note": "note", "clip": "clip", "word": "word"}
ROWS = {"note": ["a", "b"], "clip": [b"0", b"1"], "word": ["x", "y"]}


def variant(columns: dict[str, str], sha: str = "0" * 64, **more: Any) -> dict[str, Any]:
    return {
        "format": "parquet",
        "columns": columns,
        "splits": {"test": [FILE]},
        "files": {FILE: sha},
        **more,
    }


def card(**variants: Any) -> dict[str, Any]:
    return copy.deepcopy(CARD) | {"variants": variants}


def only(*names: str) -> dict[str, str]:
    return {name: name for name in names}


@pytest.fixture
def copies(tmp_path: Path) -> dict[str, Any]:
    """A catalog with a full and a partial variant, and a function that registers copies."""
    pq = pytest.importorskip("pyarrow.parquet")
    pa = pytest.importorskip("pyarrow")
    variants = {}
    for name, columns, more in (
        ("notes-only", only("note", "word"), {"without": ["clip"]}),
        ("full", FULL, {}),
    ):
        path = tmp_path / name / FILE
        path.parent.mkdir(parents=True)
        pq.write_table(pa.table({c: ROWS[c] for c in columns}), path)
        variants[name] = variant(columns, hashlib.sha256(path.read_bytes()).hexdigest(), **more)
    catalog = tmp_path / "catalog"
    toy = DatasetCard.parse(card(**variants))
    toy.save(catalog / "Toy-Drive")
    registry = Registry(tmp_path / "registry.sqlite")

    def register(*names: str) -> dict[str, Any]:
        for name in names:
            found = scan([tmp_path / name], [toy], registry)
            registry.update(found, [tmp_path / name])
        return {"registry": registry, "catalogs": [catalog]}

    return {"register": register}


def test_a_missing_field_must_be_named() -> None:
    assert DatasetCard.parse(card(part=variant(only("note", "word"), without=["clip"])))
    for wrong, message in (
        (variant(only("note", "word")), r"no column for \['clip'\]"),
        (variant(only("note"), without=["clip"]), r"no column for \['word'\]"),
        (variant(FULL, without=["clip"]), r"\['clip'\] have a column"),
        (variant(FULL, without=["radar"]), r"\['radar'\] are not media or layers"),
        (variant(only("word"), without=["note", "clip"]), "no media"),
    ):
        with pytest.raises(CardError, match=message):
            DatasetCard.parse(card(part=wrong))


def test_a_card_without_the_field_keeps_its_hash() -> None:
    data = DatasetCard.parse(card(full=variant(FULL))).model_dump(mode="json")
    assert "without" not in data["variants"]["full"]
    given = DatasetCard.parse(card(full=variant(FULL, without=[]))).model_dump(mode="json")
    assert canonical_hash(given) == canonical_hash(data)


def test_a_partial_copy_is_read_without_the_missing_field(copies: dict[str, Any]) -> None:
    pytest.importorskip("datasets")
    where = copies["register"]("notes-only")
    data = load_dataset(f"{NAME}@v1", "test", needs=["note", "word"], **where)
    assert data.column_names == ["sample_id", "note", "word"]
    assert data["sample_id"][:] == ["test/0", "test/1"]


def test_a_missing_field_is_refused_by_name(copies: dict[str, Any]) -> None:
    where = copies["register"]("notes-only")
    with pytest.raises(DataNotFoundError) as info:
        resolve_split(f"{NAME}@v1", "test", needs=["clip", "word"], **where)
    assert "'notes-only' is without ['clip']" in str(info.value)
    assert "Variants that have them: ['full']" in str(info.value)


def test_a_copy_with_the_needed_fields_is_chosen(copies: dict[str, Any]) -> None:
    where = copies["register"]("notes-only", "full")
    assert resolve_split(f"{NAME}@v1", "test", needs=["note"], **where).copy.variant == "notes-only"
    assert resolve_split(f"{NAME}@v1", "test", needs=["clip"], **where).copy.variant == "full"
