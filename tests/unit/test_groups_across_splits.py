"""Groups that are in more than one split, from the card and its lists only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from tysirai.catalog.cards import DatasetCard
from tysirai.catalog.groups import NotListed, groups_across_splits, shared_groups

PATIENT = {"unit": "patient", "pattern": "^([^/]+)/"}


def make_card(folder: Path, clusters: str | None = None, **change: Any) -> DatasetCard:
    splits = {"train": ["ann/1.png", "bob/1.png", "bob/2.png"], "test": ["bob/3.png", "eve/1.png"]}
    card: dict[str, Any] = {
        "card": "dataset-card/2",
        "name": "lab/Toy",
        "version": "v1",
        "title": "Toy",
        "tasks": ["image-classification"],
        "license": {
            "name": "CC0-1.0",
            "redistribution": "allowed",
            "commercial": "allowed",
            "checked": "2026-12-31",
        },
        "acquire": {"access": "open"},
        "governance": {"access": "public", "allowed_uses": ["research"]},
        "samples": {"id": "{path}", "media": {"image": "image"}, "cluster": PATIENT},
        "layers": {"label": {"type": "category", "scheme": "toy"}},
        "splits": {s: {"size": len(p)} for s, p in splits.items()},
        "variants": {
            "release": {
                "format": "image-folder",
                "columns": {"image": "path", "label": "label"},
                "splits": splits,
                "files": {p: "0" * 64 for paths in splits.values() for p in paths},
            }
        },
    }
    card |= change
    (folder / "card.yaml").write_text(yaml.safe_dump(card, sort_keys=False), encoding="utf-8")
    if clusters is not None:
        (folder / "clusters.tsv").write_text(clusters, encoding="utf-8")
    return DatasetCard.load(folder / "card.yaml")


def test_every_pair_of_splits_is_compared() -> None:
    pairs = shared_groups({"a": ["x", "y"], "b": ["y", "y", "z"], "c": ["w"]})
    assert [(p.one, p.two, len(p.groups), p.rows) for p in pairs] == [
        ("a", "b", 1, [0, 1]),
        ("a", "c", 0, []),
        ("b", "c", 0, []),
    ]


def test_the_groups_named_by_the_sample_ids(tmp_path: Path) -> None:
    (pair,) = groups_across_splits(make_card(tmp_path))
    assert (pair.one, pair.two, pair.groups, pair.rows) == ("train", "test", {"bob"}, [0])


def test_the_groups_of_a_file_beside_the_card(tmp_path: Path) -> None:
    rows = ["train/0\ts1", "train/1\ts1", "train/2\ts2", "test/0\ts2", "test/1\ts2"]
    card = make_card(
        tmp_path,
        "\n".join(["sample_id\tslide", *rows]) + "\n",
        samples={"id": "{split}/{row}", "media": {"image": "image"}},
    )
    (pair,) = groups_across_splits(card)
    assert (pair.groups, pair.rows) == ({"s2"}, [0, 1])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"samples": {"id": "{path}", "media": {"image": "image"}}}, "names no groups"),
        ({"variants": {}}, "no list"),
        ({"splits": {"train": {"size": 3}, "test": {"size": 9}}}, "one line for each sample"),
        (
            {
                "samples": {
                    "id": "{path}",
                    "media": {"image": "image"},
                    "cluster": PATIENT | {"pattern": "^(ann|bob)/"},
                }
            },
            "a listed sample has no group$",
        ),
    ],
)
def test_a_card_that_cannot_answer(tmp_path: Path, change: dict[str, Any], message: str) -> None:
    with pytest.raises(NotListed, match=message):
        groups_across_splits(make_card(tmp_path, **change))
