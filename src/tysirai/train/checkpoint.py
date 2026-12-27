"""Checkpoints of a training run, for exact resume.

A checkpoint is a folder `checkpoints/step-<N>/` with the weights (`model.safetensors`) and
the rest of the state (`state.pt`: step, optimizer, schedule, random states, and the gradient
scaler of fp16 runs; in a run on several processes, the random states of each process),
written to a
temporary folder first and renamed, so an interrupted save leaves the last good checkpoint.
`state.pt` holds tensors and plain values only and is read with `weights_only=True`: no
pickled object is ever loaded.

A run sharded with FSDP2 writes the same files: the full weights and the full optimizer state,
gathered from every process (`full_state`) and written by the main one, so its checkpoints and
its model read like those of a run on one GPU. Its optimizer state is keyed by parameter name,
not by index.

Built on: safetensors, torch.
"""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from tysirai.devices import get_rng_states, set_rng_states

WEIGHTS = "model.safetensors"
STATE = "state.pt"


def save(
    folder: Path,
    step: int,
    model: nn.Module,
    optimizer: Any,
    schedule: Any,
    scaler: Any = None,
    device: Any = None,
    processes: list[dict[str, Any]] | None = None,
    full: tuple[dict[str, Any], dict[str, Any]] | None = None,
    keep: set[str] | None = None,
) -> Path:
    """Write the checkpoint of `step` under `folder`; return its path. The random state of
    `device` (the device of the run) must be read, or no checkpoint is written. `processes`
    holds the random states of each process of the run (`process_rng`), by process index.
    `full` holds the weights and the optimizer state of a sharded run (`full_state`). `keep`
    names the weights written, when not all of them are trained (adapters)."""
    target = folder / f"step-{step:09d}"
    tmp = folder / f".step-{step:09d}.tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    # copies: cuDNN packs LSTM weights into one shared buffer, which save_model refuses
    tensors = full[0] if full is not None else model.state_dict()
    weights = {
        k: v.detach().to("cpu").contiguous().clone()
        for k, v in tensors.items()
        if keep is None or k in keep
    }
    save_file(weights, str(tmp / WEIGHTS))
    rng = get_rng_states(device)
    state = {
        "step": step,
        "optimizer": full[1] if full is not None else optimizer.state_dict(),
        "schedule": schedule.state_dict(),
        "rng": torch.get_rng_state(),
        "device_rng": rng,  # every available accelerator type
        "cuda_rng": rng.get("cuda", []),  # still read by TysirAI 0.1.0
        "scaler": scaler.state_dict() if scaler is not None else {},
        "processes": processes or [],
    }
    torch.save(state, tmp / STATE)
    shutil.rmtree(target, ignore_errors=True)
    tmp.rename(target)
    return target


class DamagedCheckpointError(ValueError):
    """The files of a checkpoint cannot be read (cut by a full disk, or a bad copy)."""


def latest(folder: Path) -> Path | None:
    """The checkpoint with the highest step, if any."""
    found = newest_first(folder)
    return found[0] if found else None


def newest_first(folder: Path) -> list[Path]:
    """The checkpoints of `folder` that have their state file, from the highest step down."""
    return sorted((p for p in folder.glob("step-*") if (p / STATE).is_file()), reverse=True)


def process_rng(device: Any = None) -> dict[str, Any]:
    """The random states of this process, as `save` keeps them for each process."""
    return {"rng": torch.get_rng_state(), "device_rng": get_rng_states(device)}


def load(
    checkpoint: Path,
    model: nn.Module,
    optimizer: Any,
    schedule: Any,
    scaler: Any = None,
    process: int = 0,
    count: int = 1,
    sharded: nn.Module | None = None,
    strict: bool = True,
) -> int:
    """Restore the state of a checkpoint for process `process` of `count`; return its step.
    A run resumed on another number of processes than it had is not exact: a process without
    states of its own takes those of the main process, with a warning. `sharded` is the module
    of a run sharded with FSDP2 (the one the optimizer was prepared with): every process then
    reads the full state and keeps its shard, so the checkpoint folder must be readable from
    every process. `strict=False` reads a checkpoint that holds some of the weights (`save`
    with `keep`); the others keep their values."""
    try:  # both files are read before anything is restored
        weights: dict[str, Any] = load_file(str(checkpoint / WEIGHTS))
        state = torch.load(checkpoint / STATE, map_location="cpu", weights_only=True)
    except Exception as exc:  # safetensors, pickle and OS errors of a cut file
        raise DamagedCheckpointError(f"{checkpoint.name}: {type(exc).__name__}: {exc}") from exc
    if sharded is not None:
        from torch.distributed.checkpoint.state_dict import (
            StateDictOptions,
            set_model_state_dict,
            set_optimizer_state_dict,
        )

        options = StateDictOptions(full_state_dict=True)
        set_model_state_dict(model, weights, options=options)
        set_optimizer_state_dict(sharded, _inner(optimizer), state["optimizer"], options=options)
    else:
        unexpected = model.load_state_dict(weights, strict=strict).unexpected_keys
        if unexpected:
            raise ValueError(f"{checkpoint}: weights the model does not have: {unexpected[:5]}")
        optimizer.load_state_dict(state["optimizer"])
    schedule.load_state_dict(state["schedule"])
    if scaler is not None and state.get("scaler"):
        scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["rng"])
    # checkpoints written before device_rng hold the CUDA states as cuda_rng
    set_rng_states(state.get("device_rng", {"cuda": state.get("cuda_rng", [])}))
    saved = state.get("processes") or []
    if len(saved) != count and (saved or count > 1):
        warnings.warn(
            f"{checkpoint.name}: written by {max(len(saved), 1)} processes, resumed on {count}; "
            "the random draws differ from those of an uninterrupted run",
            stacklevel=2,
        )
    if process < len(saved):
        torch.set_rng_state(saved[process]["rng"])
        set_rng_states(saved[process]["device_rng"])
    return int(state["step"])


def full_state(
    model: nn.Module, sharded: nn.Module, optimizer: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The full weights of `model` and the full optimizer state of a run sharded with FSDP2,
    on the CPU of the main process (empty on the others). Every process must call it: the
    shards are gathered."""
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
        get_optimizer_state_dict,
    )

    options = StateDictOptions(full_state_dict=True, cpu_offload=True)
    weights = get_model_state_dict(model, options=options)
    return weights, get_optimizer_state_dict(sharded, _inner(optimizer), options=options)


def _inner(optimizer: Any) -> Any:
    """The torch optimizer under the wrapper of accelerate, if any."""
    return getattr(optimizer, "optimizer", optimizer)
