"""scripts/str_original.py: the Lightning checkpoint reader runs no pickled code."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import torch

SCRIPT = Path(__file__).parents[2] / "scripts" / "str_original.py"
_spec = importlib.util.spec_from_file_location("str_original", SCRIPT)
assert _spec is not None and _spec.loader is not None
str_original = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(str_original)

CALLS: list[str] = []


def record(text: str) -> str:
    CALLS.append(text)
    return text


class Payload:
    def __reduce__(self) -> tuple[object, tuple[str]]:
        return record, ("ran",)


def test_reads_the_state_dict_and_runs_no_pickled_code(tmp_path: Path) -> None:
    path = tmp_path / "x.ckpt"
    weight = torch.arange(6.0).view(2, 3)
    torch.save({"state_dict": {"w": weight}, "optimizer": Payload(), "hp": {"a": 1}}, path)
    CALLS.clear()
    data = str_original.training_checkpoint(path)
    assert CALLS == []
    assert torch.equal(str_original.training_state(path)["w"], weight)
    assert data["hp"] == {"a": 1}


def test_a_legacy_file_runs_no_pickled_code_in_its_header(tmp_path: Path) -> None:
    """The non-ZIP format reads its header (the magic number) with the pickle module's `load`."""
    import pickle

    path = tmp_path / "legacy.ckpt"
    path.write_bytes(pickle.dumps(Payload()))
    CALLS.clear()
    with pytest.raises(Exception) as refused:  # not a checkpoint: refused after reading
        str_original.training_checkpoint(path)
    assert not isinstance(refused.value, AttributeError)  # the reader ran
    assert CALLS == []


def test_refuses_a_state_dict_with_other_values(tmp_path: Path) -> None:
    path = tmp_path / "x.ckpt"
    torch.save({"state_dict": {"w": Payload()}}, path)
    with pytest.raises(ValueError, match="other than tensors"):
        str_original.training_checkpoint(path)
