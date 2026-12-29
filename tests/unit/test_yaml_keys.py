"""A key given twice in a YAML file is refused, or named for a published file (#924)."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml

import tysirai
from tysirai.catalog.cards import CardError, DatasetCard
from tysirai.core.schema import RepeatedKeyError, load_yaml
from tysirai.eval.protocol import Protocol, ProtocolError
from tysirai.models.cards import _read_card
from tysirai.models.remap import WeightMap
from tysirai.runs.leaderboard.spec import BoardError, load_board
from tysirai.train.pairs import PairsRecipe
from tysirai.train.probe import load_probe_recipe

SOURCE = Path(tysirai.__file__).parent
PEEKS = {"api.py", "service.py", "train/pairs.py", "train/probe.py"}
"""Files that read the kind of a file with `yaml.safe_load`; its reader then refuses the key."""


@pytest.mark.parametrize(
    ("read", "error"),
    [
        (DatasetCard.load, CardError),
        (Protocol.load, ProtocolError),
        (load_board, BoardError),
        (load_probe_recipe, RepeatedKeyError),
        (PairsRecipe.load, RepeatedKeyError),
    ],
)
@pytest.mark.parametrize(
    "text", ["name: a\nname: b\n", "name: a\nmore:\n  - {x: 1}\n  - name: 1\n    name: 2\n"]
)
def test_a_key_given_twice_is_refused(
    tmp_path: Path, read: Callable[[Path], Any], error: type[Exception], text: str
) -> None:
    file = tmp_path / "file.yaml"
    file.write_text(text, encoding="utf-8")
    with pytest.raises(error, match=r"'name' is given twice \(line \d\)") as caught:
        read(file)
    assert "file.yaml" in str(caught.value)


def test_a_merge_may_give_a_key_again() -> None:
    text = "base: &b {x: 1, y: 2}\nmore:\n  <<: *b\n  x: 3\n"
    assert load_yaml(text)["more"] == {"x": 3, "y": 2}


def test_a_published_file_with_a_repeated_key_is_read_with_a_warning(tmp_path: Path) -> None:
    card = tmp_path / "card.yaml"
    card.write_text("name: a\nname: b\n", encoding="utf-8")
    with pytest.warns(UserWarning, match=r"card.yaml: the key 'name' .* the last value is used"):
        assert _read_card(card)[0] == {"name": "b"}
    wmap = tmp_path / "weight_map.yaml"
    wmap.write_text("key: a\nkey: b\nrules: []\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="'key' is given twice"):
        assert WeightMap.load(wmap).key == "b"


def test_the_code_reads_yaml_with_load_yaml() -> None:
    """`yaml.safe_load` drops the first value of a repeated key without a word."""
    found = {
        file.relative_to(SOURCE).as_posix(): len(re.findall(r"yaml\.safe_load\(", text))
        for file in SOURCE.rglob("*.py")
        if "yaml.safe_load(" in (text := file.read_text(encoding="utf-8"))
    }
    assert found == dict.fromkeys([*PEEKS, "core/schema/graph.py"], 1)


def test_the_files_of_the_packs_have_no_repeated_key() -> None:
    files = [*SOURCE.rglob("*.yaml"), *SOURCE.rglob("*.yml")]
    assert files
    for file in files:
        assert load_yaml(file.read_text(encoding="utf-8"), file) == yaml.safe_load(
            file.read_text(encoding="utf-8")
        )
