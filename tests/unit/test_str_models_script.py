"""scripts/str_models.py: the fidelity and card steps skip the models that were not staged, so a
run without --model does not stop at a model outside DTR whose original checkpoint is absent."""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "str_models.py"
_spec = importlib.util.spec_from_file_location("str_models", SCRIPT)
assert _spec is not None and _spec.loader is not None
str_models = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(str_models)

MODELS = {"DTR-A": {"kind": "hosted", "hub": "x/a"}, "Other-B": {"kind": "hosted"}}


@pytest.mark.parametrize(
    ("command", "message"),
    [("cmd_fidelity", "not staged; skipped"), ("cmd_card", "no card draft")],
)
def test_unstaged_models_are_skipped(
    command: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(str_models, "load_models", lambda: MODELS)
    getattr(str_models, command)(argparse.Namespace(staging=str(tmp_path), model=None))
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in lines] == list(MODELS)
    assert all(message in line for line in lines)


def test_restaging_removes_the_outputs_of_the_earlier_staging(tmp_path: Path) -> None:
    kept = ["inputs.safetensors", "stage.json"]
    stale = [str_models.REFERENCE, "dtr.json", str_models.DRAFT]
    for name in kept + stale:
        (tmp_path / name).write_text("x", encoding="utf-8")
    str_models.clear_stale(tmp_path)
    str_models.clear_stale(tmp_path)  # nothing left to remove: no error
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(kept)
