"""One scorer per family of metrics, and every protocol of the catalog has one."""

from __future__ import annotations

from pathlib import Path

import pytest

from tysirai.eval.metrics.card import FAMILIES, in_family
from tysirai.eval.protocol import Protocol, load_protocol
from tysirai.eval.scorers import SCORERS, score_records

PROTOCOLS = sorted((Path(__file__).parents[2] / "catalog" / "protocols").rglob("*.yaml"))


def test_every_family_has_a_scorer() -> None:
    assert set(SCORERS) == set(FAMILIES)
    from tysirai.eval.evaluator import _DATASET_RECORDS, _RECORDS

    # and its prediction records are made by one function, per batch or per dataset
    assert set(_RECORDS) | set(_DATASET_RECORDS) == set(FAMILIES)
    assert not set(_RECORDS) & set(_DATASET_RECORDS)


@pytest.mark.parametrize("path", PROTOCOLS, ids=lambda p: p.stem)
def test_the_metrics_of_a_protocol_are_of_its_family(path: Path) -> None:
    protocol = Protocol.load(path)
    assert all(in_family(protocol.family, m) for m in protocol.metrics)


def test_text_records_are_scored_as_by_the_protocol() -> None:
    protocol = load_protocol("str/benchmark@v1")
    entry = protocol.datasets[0]
    records = [
        {"sample_id": "a", "prediction": "Hello", "label": "hello"},
        {"sample_id": "b", "prediction": "wrld", "label": "world"},
    ]
    scores, line = score_records(protocol, entry, records)
    assert scores == protocol.score(entry, ["Hello", "wrld"], ["hello", "world"])
    assert scores.as_dict() == {"n": 2, "word_accuracy": 0.5, "one_minus_ned": 0.9}
    assert line == "word accuracy 50.00 (2)"


def test_number_records_are_scored_as_by_the_protocol() -> None:
    protocol = load_protocol("age/fg-net@v1")
    records = [
        {"sample_id": "a", "prediction": 30.0, "label": 32, "found": True},
        {"sample_id": "b", "prediction": None, "label": 40, "found": True},
        {"sample_id": "c", "prediction": 20.0, "label": 20, "found": False},
    ]
    scores, line = score_records(protocol, protocol.datasets[0], records)
    assert (scores.n, scores.total, scores.get("mae")) == (1, 3, 2.0)
    assert line == "mae 2 (1 of 3 scored)"
