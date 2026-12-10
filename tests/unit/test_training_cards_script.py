"""The training record that `scripts/training_cards.py` builds from a run folder."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

pytest.importorskip("huggingface_hub")
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "training_cards.py"
_spec = importlib.util.spec_from_file_location("training_cards", SCRIPT)
assert _spec is not None and _spec.loader is not None
training_cards = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(training_cards)


def _run(folder: Path, last_step: int) -> Path:
    env = {"gpu": "NVIDIA L4", "cuda": "13.2", "python": "3.11.17", "machine": "x86_64"}
    env["libraries"] = {"torch": "2.15.0"}
    (folder / "train.json").write_text(json.dumps({"steps": 4, "environment": env}))
    (folder / "recipe.json").write_text(json.dumps({"recipe": "recipe/1", "steps": 4}))
    lines = [{"step": s, "loss": 1.0 / s, "lr": 1.0} for s in range(1, last_step + 1)]
    (folder / "log.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return folder


def test_the_record_of_a_run(tmp_path: Path) -> None:
    doc = training_cards.record(_run(tmp_path, 4), "org/m", "v1", "recipes/r.yaml", "a" * 40)
    assert (doc["model"], doc["version"], doc["code_commit"]) == ("org/m", "v1", "a" * 40)
    assert doc["environment"] == {
        "GPU": "NVIDIA L4",
        "CUDA": "13.2",
        "PyTorch": "2.15.0",
        "Python": "3.11.17",
    }  # versions only: no host name and no path
    assert doc["loss"]["final"] == 0.25
    assert doc["loss"]["mean_last_1000"] == pytest.approx((1 + 1 / 2 + 1 / 3 + 1 / 4) / 4)
    assert str(tmp_path) not in json.dumps(doc)


def test_a_run_that_stopped_early_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="does not reach the 4 steps"):
        training_cards.record(_run(tmp_path, 3), "org/m", "v1", "recipes/r.yaml", "a" * 40)


def test_a_cpu_run_has_no_gpu_or_cuda(tmp_path: Path) -> None:
    run = _run(tmp_path, 4)
    train = json.loads((run / "train.json").read_text())
    train["environment"].update(gpu=None, cuda=None)
    (run / "train.json").write_text(json.dumps(train))
    doc = training_cards.record(run, "org/m", "v1", "recipes/r.yaml", "a" * 40)
    assert doc["environment"] == {"PyTorch": "2.15.0", "Python": "3.11.17"}
