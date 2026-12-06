"""The manifests that the card publisher reads from an earlier published card."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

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
