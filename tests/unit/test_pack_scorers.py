"""Scorers of a pack (decision 62, item 12): the epsilon-error of the age pack, a metric added
by an outside package, the refusal of a scorer from another package, and the board values."""

from __future__ import annotations

import math
import sys
from importlib.metadata import EntryPoint
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

from tysirai.eval.metrics import card
from tysirai.eval.protocol import Protocol, ProtocolError
from tysirai.eval.scorers import score_records
from tysirai.packs.age.metrics import epsilon_error

ROOT = Path(__file__).resolve().parents[2]
APPA = ROOT / "catalog" / "protocols" / "age" / "appa-real-v1.yaml"


def _old_epsilon(predictions: np.ndarray, means: np.ndarray, stds: np.ndarray) -> float:
    """The core function of v0.1.5, kept here as the oracle of the move to the pack."""
    diff = predictions - means
    with np.errstate(divide="ignore", invalid="ignore"):
        errors = np.where(
            stds > 0, 1 - np.exp(-(diff**2) / (2 * stds**2)), (diff != 0).astype(float)
        )
    return float(errors.mean())


def _records(x: list[Any], mu: list[float], sigma: list[float], found: list[bool]) -> list[dict]:
    return [
        {"sample_id": str(i), "prediction": p, "label": m, "label_std": s, "found": f}
        for i, (p, m, s, f) in enumerate(zip(x, mu, sigma, found, strict=True))
    ]


@pytest.fixture
def appa() -> Protocol:
    return Protocol.load(APPA)  # mae, epsilon_error and cs@5; prefix, clip [0, 120]


def test_epsilon_error_of_the_pack_gives_the_values_of_the_core(appa: Protocol) -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        n = int(rng.integers(5, 60))
        x = rng.uniform(-20, 150, n)
        mu = rng.uniform(0, 100, n)
        sigma = np.where(rng.random(n) < 0.1, 0.0, rng.uniform(0.5, 10, n))
        found = rng.random(n) > 0.1
        scores, _ = score_records(
            appa, appa.datasets[0], _records(list(x), list(mu), list(sigma), list(found))
        )
        keep = found
        oracle = _old_epsilon(np.clip(x[keep], 0, 120), mu[keep], sigma[keep])
        assert scores.get("epsilon_error") == pytest.approx(oracle, abs=1e-12)
        assert scores.as_dict()["epsilon_error"] == scores.get("epsilon_error")
        assert list(scores.as_dict())[4:7] == ["mae", "epsilon_error", "cs@5"]  # as in v0.1.5
        assert scores.n == int(keep.sum())  # the scores of the family are still there


def test_epsilon_error_against_its_formula(appa: Protocol) -> None:
    # x = mu + sigma: 1 - exp(-1/2); x = mu: 0; sigma = 0 and x != mu: 1; no face, no prediction
    records = _records([12.0, 20.0, 5.0, 30.0, None], [10.0, 20.0, 4.0, 1.0, 1.0],
                       [2.0, 3.0, 0.0, 1.0, 1.0], [True, True, True, False, True])  # fmt: skip
    assert epsilon_error(appa, records) == [1 - math.exp(-0.5), 0.0, 1.0, None, None]
    scores, _ = score_records(appa, appa.datasets[0], records)
    assert scores.get("epsilon_error") == pytest.approx((1 - math.exp(-0.5) + 1) / 3)
    with pytest.raises(ValueError, match="negative"):
        epsilon_error(appa, _records([1.0], [1.0], [-1.0], [True]))
    with pytest.raises(ValueError, match="finite"):
        epsilon_error(appa, _records([1.0], [1.0], [math.inf], [True]))


@pytest.fixture
def outside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An outside package with the card `squared_error` and its scorer."""
    folder = tmp_path / "outside_metrics"
    folder.mkdir()
    (folder / "__init__.py").write_text(
        "def squared(protocol, records):\n"
        "    return [None if r['prediction'] is None else (r['prediction'] - r['label']) ** 2\n"
        "            for r in records]\n",
        encoding="utf-8",
    )
    mae = yaml.safe_load((Path(card.__file__).parent / "cards" / "mae.yaml").read_text("utf-8"))
    mae |= {"name": "squared_error", "title": "Squared error", "per_sample": "squared_error",
            "scorer": "outside_metrics:squared"}  # fmt: skip
    (folder / "squared_error.yaml").write_text(yaml.safe_dump(mae), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "outside_metrics", raising=False)  # from an earlier test
    points = [EntryPoint(name="outside", value="outside_metrics", group="tysirai.metrics")]
    monkeypatch.setattr(card, "entry_points", lambda group: points)
    card._registry.cache_clear()
    yield folder
    card._registry.cache_clear()


def _protocol(metrics: list[str]) -> Protocol:
    data = yaml.safe_load(APPA.read_text(encoding="utf-8"))
    data.pop("target_std")
    return Protocol.parse(data | {"metrics": metrics, "primary": metrics[0]})


def test_an_outside_metric_is_scored_end_to_end(outside: Path) -> None:
    protocol = _protocol(["mae", "squared_error"])
    assert protocol.pack_metrics == ["squared_error"]
    records = _records([12.0, 20.0, None], [10.0, 17.0, 1.0], [0.0] * 3, [True] * 3)
    scores, _ = score_records(protocol, protocol.datasets[0], records)
    assert scores.get("squared_error") == pytest.approx((4 + 9) / 2)  # missing: excluded
    assert scores.get("mae") == pytest.approx(2.5)


def test_metric_names_are_checked_against_the_cards(outside: Path) -> None:
    with pytest.raises(ProtocolError, match="no metric of the number family"):
        _protocol(["mae", "rmse"])
    with pytest.raises(ProtocolError, match="at least one metric that the family scores"):
        _protocol(["squared_error"])


def test_a_scorer_outside_the_package_of_its_card_is_refused(outside: Path) -> None:
    text = (outside / "squared_error.yaml").read_text(encoding="utf-8")
    (outside / "squared_error.yaml").write_text(
        text.replace("outside_metrics:squared", "os:system"), encoding="utf-8"
    )
    card._registry.cache_clear()
    found = card.metric_cards()["squared_error"]
    with pytest.raises(ValueError, match="not in the package"):
        card.scorer_of(found)


def test_board_values_of_a_pack_metric_come_from_its_scorer(outside: Path) -> None:
    from tysirai.runs.leaderboard.build import _per_sample, _statistic

    protocol = _protocol(["mae", "squared_error"])
    assert _statistic(protocol, "squared_error") == "per_sample"
    records = _records([12.0, 20.0, None], [10.0, 17.0, 1.0], [0.0] * 3, [True] * 3)
    run = SimpleNamespace(id="r1", predictions=lambda dataset: records)
    where = {"test": SimpleNamespace(ref="r1", protocol=protocol)}
    ids, values = _per_sample("b", {"r1": run}, where, ["test"], {"test": 1.0},
                              "squared_error", 6.5)  # fmt: skip
    assert ids == [["0", "1", "2"]]
    assert values[0][:2] == [4.0, 9.0] and math.isnan(values[0][2])


def test_epsilon_error_with_a_tiny_sigma(appa: Protocol) -> None:
    # no division by an underflowed `sigma**2`
    records = _records([21.0, 20.0], [20.0, 20.0], [1e-200] * 2, [True] * 2)
    assert epsilon_error(appa, records) == [1.0, 0.0]


def test_review_cases_of_pack_metrics(outside: Path) -> None:
    from tysirai.runs.leaderboard.build import _coverage

    # `missing: wrong` needs a finite worst bound, and counts a penalty as no answer
    data = yaml.safe_load((outside / "squared_error.yaml").read_text(encoding="utf-8"))
    with pytest.raises(ValueError, match="finite worst bound"):
        card.MetricCard.model_validate(data | {"missing": "wrong", "range": [0, math.inf]})
    values = card.PackValues([1.0, 0.0, 0.0])
    values.answered = [True, False, False]
    assert _coverage("number", values) == [1, 3]
    # a pack metric named after a field of the family scores is refused
    (outside / "n.yaml").write_text(yaml.safe_dump(data | {"name": "n"}), encoding="utf-8")
    card._registry.cache_clear()
    protocol = _protocol(["mae", "n"])
    with pytest.raises(ValueError, match="fields of the number scores"):
        score_records(protocol, protocol.datasets[0], _records([1.0], [1.0], [0.0], [True]))
