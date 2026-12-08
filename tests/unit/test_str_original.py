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


ABINET_STUB = '''
import torch

NULL = "~"
CHARS = NULL + "abc"


class Charset:
    null_char = NULL

    def get_text(self, indexes, padding=False, trim=False):
        return "".join(CHARS[int(i)] for i in indexes)


class ABINetIterModel(torch.nn.Module):
    """Alignment logits spell the expected labels, language logits spell 'ccc'."""

    def __init__(self, config):
        super().__init__()
        self.alignment = torch.nn.Module()
        self.alignment.charset = Charset()
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, pixels):
        n = pixels.shape[0]
        def spell(rows):
            out = torch.zeros(n, 4, len(CHARS))
            for b, row in enumerate(rows[:n]):
                for t, c in enumerate(row):
                    out[b, t, CHARS.index(c)] = 1.0
            return out
        alignment = spell(["ab~c", "abca"])  # a null, then none
        language = spell(["cccc", "cccc"])
        return {"logits": alignment}, {"logits": language}, {"logits": language}
'''


def test_abinet_reads_the_last_alignment_cut_at_the_first_null(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    import tysirai.models.safety as safety

    src = tmp_path / "abinet"
    (src / "modules").mkdir(parents=True)
    (src / "modules" / "__init__.py").write_text("", encoding="utf-8")
    (src / "modules" / "model_abinet_iter.py").write_text(ABINET_STUB, encoding="utf-8")
    monkeypatch.setattr(safety, "load_checkpoint", lambda path, key=None: {"w": torch.zeros(1)})
    monkeypatch.setattr(sys, "path", list(sys.path))
    names = ("fastai", "fastai.vision", "matplotlib", "matplotlib.colors", "matplotlib.pyplot")
    names += ("modules", "modules.model_abinet_iter")
    for name in names:  # removed or restored when the test ends
        if name in sys.modules:
            monkeypatch.setitem(sys.modules, name, sys.modules[name])
        else:
            monkeypatch.setitem(sys.modules, name, None)
            monkeypatch.delitem(sys.modules, name)
    predict = str_original.abinet_original(src, tmp_path / "unused.pth")
    images = [torch.randint(0, 255, (3, 32, 100), dtype=torch.uint8) for _ in range(2)]
    assert predict(images)["text:labels"] == ["ab", "abca"]
