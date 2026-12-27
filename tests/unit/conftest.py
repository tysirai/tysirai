"""The unit tests write under temporary folders, never into the caches of the user (#770)."""

from __future__ import annotations

import os
import tempfile

import pytest

# `datasets` reads its cache folder once, when it is imported: set before any test module is
_DATASETS = tempfile.TemporaryDirectory(prefix="tysirai-tests-", ignore_cleanup_errors=True)
os.environ["HF_DATASETS_CACHE"] = _DATASETS.name


@pytest.fixture(autouse=True)
def closed_caches(
    monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory
) -> None:
    """The home, the cache and the run store of each test. The Hub cache stays the one of the
    user: the small pinned models of a few tests are downloaded once."""
    root = tmp_path_factory.mktemp("caches")
    for name in ("TYSIRAI_HOME", "TYSIRAI_CACHE", "TYSIRAI_RUNS"):
        monkeypatch.setenv(name, str(root / name.lower()))
