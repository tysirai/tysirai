"""One dataset under several names (#891): renamed cards, versions with the same samples, and
datasets made from another one."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from tysirai.catalog.benchmarks import test_parts as benchmarks_of  # not a test
from tysirai.catalog.cards import CardError, DatasetCard
from tysirai.catalog.names import NAMES_FILE, Names, NamesError, load_names
from tysirai.catalog.scanner import Copy, Registry
from tysirai.catalog.tiers import CatalogError, all_cards, find_card, list_cards
from tysirai.runs.leaderboard.build import _training

NAMES = {
    "names": "names/1",
    "renamed": {"lab/Toy-Age": "lab/Toy", "lab/Toy-STR": "lab/Toy"},
    "same_samples": {"lab/Toy": [["v1", "v2"]]},
    "derived_from": {"lab/Crops": ["lab/Toy"], "lab/Small-Crops": ["lab/Crops"]},
}


def card(name: str, version: str = "v1") -> DatasetCard:
    return DatasetCard.parse(
        {
            "name": name,
            "version": version,
            "title": "Toy",
            "tasks": ["face/age/real"],
            "license": {
                "name": "unknown",
                "redistribution": "unstated",
                "commercial": "unstated",
                "checked": "2026-12-28",
            },
            "acquire": {"access": "open", "source": "https://example.org/toy"},
            "governance": {"access": "public", "allowed_uses": ["research"]},
            "samples": {"id": "{path}", "media": {"image": "image"}},
            "layers": {"age": {"type": "age.real", "scheme": "years"}},
            "splits": {"b": {"size": 3}},
        }
    )


@pytest.fixture
def core(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A core catalog with the card `lab/Toy@v1` and its names."""
    root = tmp_path / "core"
    card("lab/Toy").save(root / "datasets" / "Toy")
    (root / "catalog.yaml").write_text("schema: catalog/1\n", encoding="utf-8")
    (root / NAMES_FILE).write_text(yaml.safe_dump(NAMES), encoding="utf-8")
    monkeypatch.setenv("TYSIRAI_CATALOG", "file://" + root.as_posix())
    monkeypatch.setenv("TYSIRAI_HOME", str(tmp_path / "home"))
    return root


def test_the_relations_of_two_names() -> None:
    names = Names.model_validate(NAMES)
    assert (
        names.current("lab/Toy-Age@v1") == "lab/Toy" and names.current("lab/Other") == "lab/Other"
    )
    assert names.all("lab/Toy-Age") == ["lab/Toy", "lab/Toy-Age", "lab/Toy-STR"]
    assert names.same("lab/Toy-Age@v1", "lab/Toy@v3") and not names.same("lab/Toy", "lab/Crops")
    assert names.same_version("lab/Toy-Age@v1", "lab/Toy@v2")  # labels added in v2
    assert not names.same_version("lab/Toy@v1", "lab/Toy@v3")
    assert names.related("lab/Small-Crops", "lab/Toy-Age") and names.related("lab/Toy", "lab/Crops")
    assert not names.related("lab/Toy", "lab/Toy-Age") and not names.related("lab/Toy", "lab/Other")


@pytest.mark.parametrize(
    "wrong",
    [
        {"renamed": {"lab/A": "lab/B", "lab/B": "lab/C"}},
        {"renamed": {"lab/A": "lab/B"}, "derived_from": {"lab/C": ["lab/A"]}},
        {"derived_from": {"lab/A": ["lab/B"], "lab/B": ["lab/A"]}},
        {"renamed": {"lab/A@v1": "lab/B"}},
        {"rename": {}},
    ],
)
def test_a_wrong_file_is_refused(core: Path, wrong: dict[str, Any]) -> None:
    (core / NAMES_FILE).write_text(yaml.safe_dump(wrong), encoding="utf-8")
    with pytest.raises(NamesError, match=NAMES_FILE):
        load_names()


def test_a_card_is_found_by_its_old_name(core: Path, tmp_path: Path) -> None:
    for name in ("lab/Toy@v1", "lab/Toy-Age@v1", "lab/Toy-STR"):
        assert find_card(name).card.name == "lab/Toy"
        assert find_card(name, [core / "datasets"]).card.name == "lab/Toy"
    with pytest.raises(CatalogError, match="no catalog"):
        find_card("lab/Crops@v1")
    with pytest.raises(CatalogError, match="not found"):
        find_card("lab/Toy-Age@v2")
    # a private catalog that still has the old name comes first, as it did before the rename
    private = tmp_path / "private"
    card("lab/Toy-Age").save(private / "Toy-Age")
    (tmp_path / "home").mkdir()
    (tmp_path / "home" / "config.yaml").write_text(
        f"catalogs: [{private.as_posix()}]\n", encoding="utf-8"
    )
    assert find_card("lab/Toy@v1").catalog == private
    assert find_card("lab/Toy-Age@v1").catalog == private
    assert find_card("lab/Toy-STR@v1").catalog == private


def test_an_earlier_version_stays_in_a_folder_with_its_name(core: Path) -> None:
    toy = core / "datasets" / "Toy"
    card("lab/Toy").save(toy / "v1")
    card("lab/Toy", "v2").save(toy)
    for name, version, folder in (
        ("lab/Toy@v1", "v1", toy / "v1"),
        ("lab/Toy-Age@v1", "v1", toy / "v1"),  # an old name
        ("lab/Toy@v2", "v2", toy),
        ("lab/Toy", "v2", toy),
        ("lab/Toy@latest", "v2", toy),
    ):
        found = find_card(name)
        assert (found.card.version, found.folder) == (version, folder)
    with pytest.raises(CatalogError, match=r"\['v1', 'v2'\]"):
        find_card("lab/Toy@v3")
    assert [f.card.version for f in list_cards().values()] == ["v2"]
    assert sorted(c.version for c in all_cards()) == ["v1", "v2"]  # the scanner knows both

    card("lab/Toy", "v3").save(toy / "v3")
    with pytest.raises(CardError, match="no later version of lab/Toy"):
        all_cards()
    card("lab/Toy").save(toy / "v3")
    with pytest.raises(CardError, match="does not match lab/Toy@v1"):
        all_cards()


def test_a_catalog_without_the_file_has_no_other_names(core: Path) -> None:
    (core / NAMES_FILE).unlink()
    assert load_names() == Names()
    with pytest.raises(CatalogError, match="no catalog"):
        find_card("lab/Toy-Age@v1")


def test_a_copy_scanned_under_the_old_name_is_still_found(core: Path, tmp_path: Path) -> None:
    registry = Registry(tmp_path / "registry.sqlite")
    old = Copy("lab/Toy-Age", "v1", "release", str(tmp_path), splits_ok=["b"])
    registry.copies[old.key] = old
    assert registry.find("lab/Toy", "v1", "b") == [old]
    assert registry.find("lab/Toy", "v2", "b") == []
    new = Copy("lab/Toy", "v1", "release", str(tmp_path), splits_ok=["b"])
    registry.copies[new.key] = new
    assert registry.find("lab/Toy", "v1", "b") == [new]


def test_a_benchmark_on_the_old_name_holds_for_the_new_one(
    core: Path, write_benchmark: Any
) -> None:
    write_benchmark(core, ["a/0"])  # on lab/Toy-STR@v1, its test part is the split b
    assert benchmarks_of("lab/Toy@v1", "b") == ["toy/split@v1"]
    assert benchmarks_of("lab/Toy-Age@v2", "b") == ["toy/split@v1"]
    assert benchmarks_of("lab/Toy@v3", "b") == [] and benchmarks_of("lab/Crops", "b") == []


@pytest.mark.parametrize(
    ("trained", "part", "overlap"),
    [
        ("lab/Toy-Age@v1", None, True),  # another task of the tested dataset
        ("lab/Toy-Age", None, True),
        ("lab/Toy-STR@v1", "train", False),  # a part that the evaluator keeps apart
        ("lab/Toy@v2", "train", False),  # the same samples with more labels
        ("lab/Toy@v3", "train", True),
        ("lab/Crops@v1", None, True),  # made from the tested dataset
        ("lab/Other@v1", None, None),
    ],
)
def test_the_overlap_of_a_board_row(
    core: Path, write_benchmark: Any, trained: str, part: str | None, overlap: bool | None
) -> None:
    write_benchmark(core, ["a/0"])
    item = SimpleNamespace(dataset=trained, benchmark=part and "toy/split@v1", part=part)
    model: Any = SimpleNamespace(lineage=SimpleNamespace(training_data=[item]))
    tested = SimpleNamespace(datasets=[SimpleNamespace(dataset="lab/Toy@v1")])
    parts: Any = [SimpleNamespace(protocol=tested)]
    assert _training(model, parts) == {"training": [trained], "test_overlap": overlap}
