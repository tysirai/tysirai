"""Zoo test: every model of every board, from its host at its pinned version, against its
fidelity set (TYSIR.md 13, step 0.6).

A change of the core or of a node that changes an output of a published model fails here.
The models are downloaded, so the test runs only with `TYSIRAI_ZOO=1` (the `zoo` job of CI,
which keeps the downloads in its cache). It runs on CPU: the fidelity sets were made on CPU.
VLMs are skipped: their weights are several gigabytes and their fidelity sets were made on a
GPU, so they are checked on the lab GPU server. Rebuild models are skipped: their weights are not
published, so CI has none to check. Models whose graph loads weights from a gated repository
(the histopathology encoders) are skipped without `HF_TOKEN`: CI has no account that accepted
the gates.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tysirai.models.fidelity import check_model

ENABLED = os.environ.get("TYSIRAI_ZOO") == "1"
BOARDS = sorted((Path(__file__).parents[2] / "catalog" / "boards").glob("*.yaml"))


def _models() -> list[str]:
    """The models of every board; read only when the zoo test is enabled, so a broken board
    specification cannot stop the other test jobs."""
    if not ENABLED:
        return []
    from tysirai.runs.leaderboard import load_board

    return sorted({name for path in BOARDS for name in load_board(path).models})


MODELS = _models()

pytestmark = [
    pytest.mark.network,
    pytest.mark.skipif(not ENABLED, reason="set TYSIRAI_ZOO=1"),
]


def _gated(repository: str) -> bool:
    """Whether a Hub repository is gated; its metadata is public without a token. A repository
    that is not on the Hub (the face detectors name their GitHub sources) is not gated."""
    from huggingface_hub import model_info
    from huggingface_hub.errors import RepositoryNotFoundError

    try:
        return bool(model_info(repository).gated)
    except RepositoryNotFoundError:
        return False


def test_the_boards_have_models() -> None:
    assert BOARDS and MODELS


@pytest.mark.parametrize("name", MODELS or ["<disabled>"])
def test_published_model_matches_its_fidelity_set(name: str) -> None:
    from tysirai.api import fetch
    from tysirai.models.cards import ModelCard

    folder, _ = fetch(name)
    card = ModelCard.load(folder)
    if card.model_type == "vlm":
        pytest.skip("a VLM: checked on the lab GPU server")
    if card.kind == "rebuild":
        pytest.skip("weights not published: checked where they are rebuilt from the original")
    gated = [e.repository for e in card.external if _gated(e.repository)]
    if gated and not os.environ.get("HF_TOKEN"):
        pytest.skip(f"weights from the gated repositories {gated}: checked with a token")
    card, report = check_model(name)
    assert card.fidelity is not None
    failures = [f"{r.name}: {r.detail}" for r in report.failures]
    assert report.ok, f"{name}: " + "; ".join(failures)
