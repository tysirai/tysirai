"""Objectives: training without a target, where the loss owns the forward pass (#878).

An objective is a callable `(run, batch, draws) -> loss`. `batch` holds the data in the space of
the model, `run(x, t)` gives the output of the network for the noisy batch `x` at the times `t`
(one per row), and `draws` holds one CPU random generator per row, seeded from the seed, the
epoch and the row, so the draws do not depend on the device, the batch or the processes.

1. `flow_matching`: `x_t = (1 - t) x + t noise`, `t` uniform in [0, 1], and the network gives the
   velocity `noise - x`. The noise is at `t = 1`, as in diffusers.
2. `ddpm`: the network gives the noise that the noise schedule of diffusers added at the step `t`,
   an integer from 0 (data) to `steps - 1` (noise).

Another package adds its own with an entry point of the group `tysirai.objectives`: its name is
the `type` of the recipe, and it names a class or a function that takes the settings and returns
the callable. An attribute `times`, `{"data": 0, "noise": 1}`, is written to `generation.json`.

Built on: torch, diffusers (the noise schedules of `ddpm`).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from importlib.metadata import entry_points
from typing import Any

import torch
from torch.nn import functional as F

__all__ = ["OBJECTIVES", "ObjectiveError", "make_objective"]

Run = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
Draws = Sequence[torch.Generator]


class ObjectiveError(ValueError):
    """The objective does not exist, or its settings or the model do not fit it."""


def _noise(batch: torch.Tensor, draws: Draws) -> torch.Tensor:
    return torch.stack([torch.randn(batch.shape[1:], generator=g) for g in draws]).to(batch.device)


def _error(given: torch.Tensor, wanted: torch.Tensor) -> torch.Tensor:
    if given.shape != wanted.shape:  # the mean squared error would broadcast it
        raise ObjectiveError(
            f"the network gives {tuple(given.shape)} for a batch of {tuple(wanted.shape)}"
        )
    return F.mse_loss(given.float(), wanted.float())


class FlowMatching:
    times: Mapping[str, float] = {"data": 0, "noise": 1}

    def __call__(self, run: Run, batch: torch.Tensor, draws: Draws) -> torch.Tensor:
        t = torch.stack([torch.rand((), generator=g) for g in draws]).to(batch.device)
        noise = _noise(batch, draws)
        at = t.view(-1, *[1] * (batch.dim() - 1))
        return _error(run((1 - at) * batch + at * noise, t), noise - batch)


class DDPM:
    def __init__(self, schedule: str = "linear", steps: int = 1000) -> None:
        if schedule not in ("linear", "cosine"):
            raise ValueError(f"schedule: linear or cosine, got {schedule!r}")
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 2:
            raise ValueError(f"steps: a whole number from 2, got {steps!r}")
        if schedule == "linear" and steps <= 20:  # the last step would add a noise of 1 or more
            raise ValueError(
                f"steps: more than 20 for the linear schedule, got {steps}; cosine takes fewer"
            )
        self.schedule, self.steps = schedule, steps
        self.times = {"data": 0, "noise": steps - 1}
        # the two numbers are made for 1,000 steps: with fewer, the last step would not be noise
        scale = 1000 / steps
        self.betas = (0.0001 * scale, 0.02 * scale) if schedule == "linear" else None
        """The first and the last beta of `linear`, written to `generation.json`."""

    @cached_property
    def scheduler(self) -> Any:
        try:
            from diffusers import DDPMScheduler
        except ImportError as exc:
            raise ImportError(f"{exc}; ddpm needs the generate extra") from None
        if self.betas is None:
            return DDPMScheduler(num_train_timesteps=self.steps, beta_schedule="squaredcos_cap_v2")
        start, end = self.betas
        return DDPMScheduler(num_train_timesteps=self.steps, beta_start=start, beta_end=end)

    def __call__(self, run: Run, batch: torch.Tensor, draws: Draws) -> torch.Tensor:
        t = torch.stack([torch.randint(self.steps, (), generator=g) for g in draws])
        t, noise = t.to(batch.device), _noise(batch, draws)
        return _error(run(self.scheduler.add_noise(batch, noise, t), t), noise)


OBJECTIVES: dict[str, Callable[..., Any]] = {"flow_matching": FlowMatching, "ddpm": DDPM}
"""The objectives of TysirAI, by the `type` of the recipe."""


def make_objective(kind: str, settings: Mapping[str, Any]) -> Any:
    """The objective `kind`, of TysirAI or of an installed package, with its settings."""
    found = OBJECTIVES.get(kind)
    if found is None:
        points = [p for p in entry_points(group="tysirai.objectives") if p.name == kind]
        if len(points) != 1:
            why = "several packages have one" if points else "it is not installed"
            raise ObjectiveError(
                f"objective.type {kind!r}: {why}; TysirAI has {sorted(OBJECTIVES)}"
            )
        found = points[0].load()
    try:
        return found(**settings)
    except (TypeError, ValueError) as exc:  # an unknown setting, or a wrong value
        raise ObjectiveError(f"objective {kind}: {exc}") from exc
