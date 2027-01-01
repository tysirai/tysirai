"""Safe loading of original checkpoints and conversion to safetensors."""

from __future__ import annotations

import builtins
import collections
import pickle
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch
from packaging.version import Version
from safetensors import safe_open
from safetensors.torch import save_file

import tysirai.models.safety as safety
from tysirai.models.safety import (
    UnsafeCheckpointError,
    convert,
    load_checkpoint,
    scan_checkpoint,
)

safe_torch = pytest.mark.skipif(
    Version(torch.__version__).release < safety.SAFE_TORCH.release,
    reason="pickle checkpoints are refused with torch below 2.6",
)


class Evil:
    """Pickles to a call of `eval` that would create a marker file when unpickled."""

    def __init__(self, marker: Path) -> None:
        self.marker = marker

    def __reduce__(self):
        return (builtins.eval, (f"open({str(self.marker)!r}, 'w').close()",))


def rebuild() -> int:
    return 1


class Odd:
    """Pickles to a call of a function that is neither dangerous nor known to be innocuous."""

    def __reduce__(self):
        return (rebuild, ())


class Trap(torch.nn.Module):
    """A network whose code leaves a marker file when it runs on unpickling."""

    marker: Path | None = None

    def __init__(self) -> None:
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3), torch.nn.BatchNorm2d(2))
        self.head = torch.nn.Linear(2, 3)
        self.register_buffer("scratch", torch.ones(1), persistent=False)

    def __setstate__(self, state: dict) -> None:
        if Trap.marker is not None:
            Trap.marker.touch()
        super().__setstate__(state)


def state() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    weight = torch.randn(4, 3)
    return {
        "w": weight,
        "w_t": weight.t(),  # shares memory with w, not contiguous
        "b": torch.zeros(3, dtype=torch.float16),
        "steps": torch.tensor([7], dtype=torch.int64),
    }


@safe_torch
def test_pickle_with_unsafe_import_is_refused(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    torch.save({"w": torch.ones(2), "x": Evil(marker)}, tmp_path / "evil.pt")
    with pytest.raises(UnsafeCheckpointError, match=r"eval"):
        convert(tmp_path / "evil.pt", tmp_path / "evil.safetensors")
    assert not marker.exists()
    assert not (tmp_path / "evil.safetensors").exists()


class Legacy:
    """Pickles a tensor with the rebuilder of torch before 0.4, as old checkpoints do."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor

    def __reduce__(self):
        t = self.tensor
        storage = t.untyped_storage()
        typed = torch.TypedStorage(wrap_storage=storage, dtype=t.dtype, _internal=True)
        args = (typed, t.storage_offset(), tuple(t.size()), t.stride())
        return (torch._utils._rebuild_tensor, args)


@safe_torch
def test_legacy_tensor_rebuilder_is_accepted(tmp_path: Path) -> None:
    weight = torch.arange(6.0).reshape(2, 3)
    path = tmp_path / "old.pth"
    torch.save({"state_dict": {"w": Legacy(weight)}}, path, _use_new_zipfile_serialization=False)
    assert torch.equal(load_checkpoint(path, key="state_dict")["w"], weight)


def test_suspicious_import_is_refused(tmp_path: Path) -> None:
    torch.save({"x": Odd()}, tmp_path / "odd.bin")
    with pytest.raises(UnsafeCheckpointError, match=r"test_safety\.rebuild"):
        scan_checkpoint(tmp_path / "odd.bin")


@safe_torch
def test_torch_refuses_what_the_scan_lets_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.save({"x": Odd()}, tmp_path / "odd.pt")
    monkeypatch.setattr(safety, "_scan", lambda data, path, module=False: [])
    with pytest.raises(UnsafeCheckpointError, match=r"refused by torch\.load"):
        load_checkpoint(tmp_path / "odd.pt")


@safe_torch
def test_not_a_checkpoint_is_refused(tmp_path: Path) -> None:
    (tmp_path / "junk.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(UnsafeCheckpointError, match=r"refused by torch\.load"):
        load_checkpoint(tmp_path / "junk.pt")
    (tmp_path / "empty.zip").write_bytes(b"PK\x05\x06" + bytes(18))  # a zip with no pickle
    with pytest.raises(UnsafeCheckpointError, match="cannot be scanned"):
        load_checkpoint(tmp_path / "empty.zip")


@safe_torch
@pytest.mark.parametrize("legacy", [False, True])
def test_safe_checkpoint_converts_with_identical_tensors(tmp_path: Path, legacy: bool) -> None:
    original = state()
    torch.save(
        {"state_dict": collections.OrderedDict(original), "epoch": 3},
        tmp_path / "model.pt",
        _use_new_zipfile_serialization=not legacy,
    )
    out = tmp_path / "model.safetensors"
    convert(tmp_path / "model.pt", out, key="state_dict")
    with safe_open(out, framework="pt") as f:
        assert f.metadata() == {"format": "pt", "source": "model.pt"}
        assert set(f.keys()) == set(original)
        for name, tensor in original.items():
            got = f.get_tensor(name)
            assert got.dtype == tensor.dtype and got.shape == tensor.shape
            assert torch.equal(got, tensor)
    assert not list(tmp_path.glob(".*.tmp"))


@safe_torch
@pytest.mark.parametrize("legacy", [False, True])
def test_pth_tar_is_read_as_a_torch_file(tmp_path: Path, legacy: bool) -> None:
    torch.save(
        {"state_dict": state(), "epoch": 3},
        tmp_path / "model.pth.tar",
        _use_new_zipfile_serialization=not legacy,
    )
    got = load_checkpoint(tmp_path / "model.pth.tar", key="state_dict")
    assert set(got) == set(state()) and torch.equal(got["w"], state()["w"])


@safe_torch
@pytest.mark.parametrize("legacy", [False, True])
def test_pickled_module_is_read_without_running_its_classes(
    tmp_path: Path, legacy: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(0)
    net = Trap()
    path = tmp_path / "net.pt"
    torch.save({"model": net}, path, _use_new_zipfile_serialization=not legacy)
    with pytest.raises(UnsafeCheckpointError, match="not innocuous"):
        load_checkpoint(path, key="model")
    monkeypatch.setattr(Trap, "marker", tmp_path / "ran")
    got = load_checkpoint(path, key="model", module=True)
    assert not (tmp_path / "ran").exists()
    want = net.state_dict()  # the non-persistent buffer is left out, as here
    assert got.keys() == want.keys()
    assert all(torch.equal(got[k], want[k]) for k in want)


@safe_torch
def test_module_mode_still_refuses_dangerous_imports(tmp_path: Path) -> None:
    marker = tmp_path / "ran"
    torch.save({"model": Evil(marker)}, tmp_path / "evil.pt")
    with pytest.raises(UnsafeCheckpointError, match="dangerous"):
        load_checkpoint(tmp_path / "evil.pt", module=True)
    assert not marker.exists()


@safe_torch
def test_module_mode_refuses_torchscript(tmp_path: Path) -> None:
    # the layout `torch.load` tests for; torch 2.16 has no `torch.jit.save` to write one
    torch.save({"w": torch.ones(2)}, tmp_path / "net.pt")
    with zipfile.ZipFile(tmp_path / "net.pt", "a") as archive:
        archive.writestr("net/constants.pkl", pickle.dumps(()))
    with pytest.raises(UnsafeCheckpointError, match="TorchScript"):
        load_checkpoint(tmp_path / "net.pt", module=True)


@safe_torch
def test_module_mode_refuses_what_the_scan_did_not_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.save({"model": Trap()}, tmp_path / "net.pt")
    monkeypatch.setattr(safety, "_scan", lambda data, name, module=False: [])
    with pytest.raises(UnsafeCheckpointError, match="is not allowed"):
        load_checkpoint(tmp_path / "net.pt", key="model", module=True)


@safe_torch
def test_nested_key_and_non_tensors(tmp_path: Path) -> None:
    torch.save({"model": {"ema": {"w": torch.ones(2)}}, "epoch": 3}, tmp_path / "c.ckpt")
    assert torch.equal(load_checkpoint(tmp_path / "c.ckpt", key="model.ema")["w"], torch.ones(2))
    with pytest.raises(ValueError, match=r"\['epoch', 'model'\]; select a state dict"):
        load_checkpoint(tmp_path / "c.ckpt")
    with pytest.raises(KeyError, match=r"no 'model\.none'"):
        load_checkpoint(tmp_path / "c.ckpt", key="model.none")


def test_safetensors_is_read_directly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    save_file({"w": torch.ones(2, 2)}, tmp_path / "model.safetensors")

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("a safetensors file was scanned or unpickled")

    monkeypatch.setattr(safety, "_scan", fail)
    monkeypatch.setattr(torch, "load", fail)
    assert torch.equal(load_checkpoint(tmp_path / "model.safetensors")["w"], torch.ones(2, 2))


def test_output_must_be_safetensors(tmp_path: Path) -> None:
    torch.save({"w": torch.ones(2)}, tmp_path / "m.pt")
    with pytest.raises(ValueError, match=r"must be a \.safetensors file"):
        convert(tmp_path / "m.pt", tmp_path / "m.bin")


def test_old_torch_refuses_pickles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.save({"w": torch.ones(2)}, tmp_path / "m.pt")
    monkeypatch.setattr(torch, "__version__", "2.5.1+cpu")
    with pytest.raises(UnsafeCheckpointError, match="CVE-2025-32434"):
        load_checkpoint(tmp_path / "m.pt")
    save_file({"w": torch.ones(2)}, tmp_path / "m.safetensors")
    assert set(load_checkpoint(tmp_path / "m.safetensors")) == {"w"}


@safe_torch
def test_load_reads_the_bytes_it_scanned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "m.pt"
    torch.save({"w": torch.ones(2)}, path)
    real = safety._scan

    def then_swap(data: bytes, where: Path, module: bool = False) -> list[str]:
        found = real(data, where, module)
        torch.save({"x": Odd()}, path)  # replaced after the scan
        return found

    monkeypatch.setattr(safety, "_scan", then_swap)
    assert set(load_checkpoint(path)) == {"w"}


@safe_torch
def test_names_must_be_strings(tmp_path: Path) -> None:
    torch.save({1: torch.ones(2), "1": torch.zeros(2)}, tmp_path / "m.pt")
    with pytest.raises(ValueError, match=r"not strings: \['1'\]"):
        load_checkpoint(tmp_path / "m.pt")


@safe_torch
def test_staging_file_is_private(tmp_path: Path) -> None:
    torch.save({"w": torch.ones(2)}, tmp_path / "m.pt")
    other = tmp_path / ".m.safetensors.tmp"  # staging of another conversion
    other.write_bytes(b"busy")
    convert(tmp_path / "m.pt", tmp_path / "m.safetensors")
    assert other.read_bytes() == b"busy"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        ".m.safetensors.tmp",
        "m.pt",
        "m.safetensors",
    ]


@safe_torch
def test_size_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.save({"w": torch.ones(256)}, tmp_path / "m.pt")
    monkeypatch.setattr(safety, "_scan", lambda data, path: pytest.fail("scanned"))
    with pytest.raises(UnsafeCheckpointError, match="larger than 100 bytes"):
        load_checkpoint(tmp_path / "m.pt", max_bytes=100)
    monkeypatch.undo()
    size = (tmp_path / "m.pt").stat().st_size
    assert set(load_checkpoint(tmp_path / "m.pt", max_bytes=size)) == {"w"}


@safe_torch
@pytest.mark.parametrize("legacy", [False, True])
def test_numpy_scalars_of_a_training_checkpoint_load(tmp_path: Path, legacy: bool) -> None:
    """An optimizer state or a log with numpy scalars, as the ABINet release holds."""
    weight = torch.randn(3, 2)
    path = tmp_path / "train.pth"
    state = {"model": {"w": weight}, "opt": {"lr": np.float64(0.1), "step": np.int64(7)}}
    torch.save(state, path, _use_new_zipfile_serialization=not legacy)
    torch.testing.assert_close(load_checkpoint(path, key="model")["w"], weight)


@safe_torch
def test_a_numpy_array_is_still_refused(tmp_path: Path) -> None:
    path = tmp_path / "array.pth"
    torch.save({"model": {"w": torch.zeros(1)}, "extra": np.zeros(3)}, path)
    with pytest.raises(UnsafeCheckpointError):
        load_checkpoint(path, key="model")


@safe_torch
def test_the_callers_safe_globals_stay(tmp_path: Path) -> None:
    path = tmp_path / "train.pth"
    torch.save({"model": {"w": torch.zeros(1)}, "step": np.int64(7)}, path)
    with torch.serialization.safe_globals([np.dtype]):
        load_checkpoint(path, key="model")
        assert np.dtype in torch.serialization.get_safe_globals()
    assert np.dtype not in torch.serialization.get_safe_globals()


def test_a_torch_below_the_advised_version_warns(tmp_path, monkeypatch):
    path = tmp_path / "m.pt"
    torch.save({"w": torch.zeros(1)}, path)
    monkeypatch.setattr(safety, "ADVISED_TORCH", Version("999"))
    with pytest.warns(UserWarning, match="CVE-2026-24747") as caught:
        load_checkpoint(path)
    assert len([w for w in caught if "CVE-2026-24747" in str(w.message)]) == 1


def test_a_count_of_zero_flops_is_not_kept(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tysirai.eval import evaluator

    monkeypatch.setattr(evaluator, "complexity", lambda model, inputs: {"flops": 0})
    store = SimpleNamespace(root=tmp_path)
    inputs = {"image": torch.zeros(1, 3, 4, 4)}
    assert evaluator._complexity(store, {"m": "x"}, None, inputs, "p")["flops"] == 0
    assert not list(tmp_path.rglob("*.json"))


def test_a_kept_count_of_zero_flops_is_measured_again(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from tysirai.eval import evaluator

    store = SimpleNamespace(root=tmp_path)
    inputs = {"image": torch.zeros(1, 3, 4, 4)}
    monkeypatch.setattr(evaluator, "complexity", lambda model, inputs: {"flops": 5})
    evaluator._complexity(store, {"m": "x"}, None, inputs, "p")
    (kept,) = tmp_path.rglob("*.json")
    kept.write_text('{"flops": 0}', encoding="utf-8")  # as an earlier version kept it
    assert evaluator._complexity(store, {"m": "x"}, None, inputs, "p")["flops"] == 5


@safe_torch
def test_old_format_meets_the_restricted_unpickler_of_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.save({"x": Trap()}, tmp_path / "old.pt", _use_new_zipfile_serialization=False)
    monkeypatch.setattr(safety, "_scan", lambda data, name, module=False: [])  # the second barrier
    with pytest.raises(UnsafeCheckpointError, match="refused by torch"):
        load_checkpoint(tmp_path / "old.pt")


@safe_torch
@pytest.mark.parametrize("module", [False, True])
def test_a_zip_file_is_what_torch_calls_one(tmp_path: Path, module: bool) -> None:
    """An old checkpoint with a zip archive after it: a zip file for Python, not for torch."""
    weights = {"w": torch.arange(3.0)}
    torch.save(weights, tmp_path / "old.pt", _use_new_zipfile_serialization=False)
    with zipfile.ZipFile(tmp_path / "old.pt", "a") as archive:
        archive.writestr("net/constants.pkl", b"\x80\x02).")
    assert zipfile.is_zipfile(tmp_path / "old.pt")
    with (tmp_path / "old.pt").open("rb") as file:
        assert not torch.serialization._is_zipfile(file)
    found = load_checkpoint(tmp_path / "old.pt", module=module)
    assert torch.equal(found["w"], weights["w"])


@safe_torch
@pytest.mark.parametrize("module", [False, True])
def test_a_damaged_zip_file_is_refused(tmp_path: Path, module: bool) -> None:
    torch.save({"w": torch.ones(3)}, tmp_path / "net.pt")
    raw = (tmp_path / "net.pt").read_bytes()
    (tmp_path / "net.pt").write_bytes(raw[: len(raw) // 2])
    with pytest.raises(UnsafeCheckpointError, match="damaged zip file"):
        load_checkpoint(tmp_path / "net.pt", module=module)
