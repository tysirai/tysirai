"""Zoo test: every model of every board, from its host at its pinned version, against its
fidelity set (TYSIR.md 13, step 0.6).

A change of the core or of a node that changes an output of a published model fails here.
The models are downloaded, so the test runs only with `TYSIRAI_ZOO=1` (the `zoo` job of CI,
which keeps the downloads in its cache). It runs on CPU: the fidelity sets were made on CPU.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tysirai.models.fidelity import check_model
from tysirai.runs.leaderboard import load_board

BOARDS = sorted((Path(__file__).parents[2] / "boards").glob("*.yaml"))
MODELS = sorted({name for path in BOARDS for name in load_board(path).models})

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(os.environ.get("TYSIRAI_ZOO") != "1", reason="set TYSIRAI_ZOO=1"),
]


def test_the_boards_have_models() -> None:
    assert BOARDS and MODELS


@pytest.mark.parametrize("name", MODELS)
def test_published_model_matches_its_fidelity_set(name: str) -> None:
    card, report = check_model(name)
    assert card.fidelity is not None
    failures = [f"{r.name}: {r.detail}" for r in report.failures]
    assert report.ok, f"{name}: " + "; ".join(failures)
