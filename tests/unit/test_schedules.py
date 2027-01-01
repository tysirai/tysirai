"""The schedules of a recipe against those of PyTorch, step by step."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from test_trainer import _data, _losses, _recipe
from torch.optim import lr_scheduler

from tysirai.core.model import GraphModel
from tysirai.hosts.exporters.huggingface import _schedule
from tysirai.train.recipe import Schedule
from tysirai.train.trainer import TrainingError, _lr_factor, train

LR = 0.1


def _rates(make: Any, steps: int) -> list[float]:
    optimizer = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=LR)
    schedule, rates = make(optimizer), []
    for _ in range(steps):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        schedule.step()
    return rates


@pytest.mark.parametrize("steps", [1, 2, 3, 4, 7, 100, 101])
@pytest.mark.parametrize(
    ("fields", "theirs"),
    [
        (
            {"name": "step", "milestones": [1, 3, 60], "factor": 0.5},
            lambda o, n: lr_scheduler.MultiStepLR(o, [1, 3, 60], gamma=0.5),
        ),
        (
            {"name": "one_cycle"},
            lambda o, n: lr_scheduler.OneCycleLR(o, LR, total_steps=n, cycle_momentum=False),
        ),
    ],
)
def test_the_rates_are_those_of_torch(
    tmp_path: Path, fields: dict[str, Any], theirs: Any, steps: int
) -> None:
    factor = _lr_factor(_recipe(tmp_path, schedule=fields), steps)
    ours = [LR * factor(i) for i in range(steps)]
    assert ours == pytest.approx(_rates(lambda o: theirs(o, steps), steps), rel=1e-9)


@pytest.mark.parametrize("restarts", [1, 3])
def test_the_restarts_are_those_of_torch_after_the_warmup(tmp_path: Path, restarts: int) -> None:
    fields = {"name": "cosine", "restarts": restarts, "warmup_steps": 5}
    part = 20
    total = 5 + part * (restarts + 1)
    factor = _lr_factor(_recipe(tmp_path, schedule=fields), total)
    want = _rates(lambda o: lr_scheduler.CosineAnnealingWarmRestarts(o, T_0=part), total - 5)
    assert [LR * factor(i) for i in range(5, total)] == pytest.approx(want, rel=1e-9)
    assert [factor(i) for i in range(5)] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0])
    assert [factor(5 + part * k) for k in range(restarts + 1)] == [1.0] * (restarts + 1)
    with pytest.raises(TrainingError, match="restarts"):
        _lr_factor(_recipe(tmp_path, schedule=fields), 5 + restarts)


def test_the_steps_count_the_warmup(tmp_path: Path) -> None:
    fields = {"name": "step", "milestones": [4, 6], "warmup_steps": 2}
    factor = _lr_factor(_recipe(tmp_path, schedule=fields), 8)
    want = [0.5, 1, 1, 1, 0.1, 0.1, 0.01, 0.01]
    assert [factor(i) for i in range(8)] == pytest.approx(want)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"name": "step"}, "needs milestones"),
        ({"name": "step", "milestones": []}, "at least 1"),
        ({"name": "step", "milestones": [6, 3]}, "in order"),
        ({"name": "step", "milestones": [3, 3]}, "in order"),
        ({"name": "step", "milestones": [0, 3]}, "greater than or equal to 1"),
        ({"name": "step", "milestones": [3], "factor": 0}, "greater than 0"),
        ({"name": "step", "milestones": [3], "restarts": 2}, "only for cosine"),
        ({"name": "cosine", "milestones": [3]}, "only for step"),
        ({"name": "linear", "factor": 0.1}, "only for step"),
        ({"name": "one_cycle", "restarts": 2}, "only for cosine"),
        ({"name": "one_cycle", "warmup_steps": 2}, "has its own rise"),
        ({"name": "cosine", "restarts": 0}, "greater than or equal to 1"),
    ],
)
def test_fields_that_do_not_fit_are_refused(fields: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Schedule.model_validate(fields)


def test_an_older_schedule_is_written_as_before(tmp_path: Path) -> None:
    for name in ("constant", "cosine", "linear"):
        recipe = _recipe(tmp_path, schedule={"name": name, "warmup_steps": 2})
        for mode in ("json", "python"):
            written = recipe.model_dump(mode=mode, by_alias=True)["schedule"]
            assert written == {"name": name, "warmup_steps": 2}
    step = Schedule(name="step", milestones=[3])
    assert step.model_dump() == {
        "name": "step", "warmup_steps": 0, "milestones": [3], "factor": 0.1
    }  # fmt: skip
    assert Schedule.model_validate(step.model_dump()) == step


def test_the_model_page_gives_the_schedule() -> None:
    assert _schedule(Schedule(name="cosine", warmup_steps=2)) == "`cosine`, 2 warmup steps"
    step = Schedule(name="step", milestones=[3000, 6000])
    assert _schedule(step) == "`step`, 0 warmup steps, times 0.1 at the steps 3000, 6000"
    assert _schedule(Schedule(name="cosine", restarts=3)).endswith(", 3 restarts")


@pytest.mark.parametrize(
    "fields",
    [
        {"name": "step", "milestones": [3, 7], "warmup_steps": 2},
        {"name": "one_cycle"},
        {"name": "cosine", "restarts": 2},
    ],
)
def test_a_stopped_run_continues_exactly(tmp_path: Path, fields: dict[str, Any]) -> None:
    recipe = _recipe(tmp_path, steps=12, schedule=fields)
    whole = train(recipe, tmp_path / "whole", data=_data(), device="cpu")
    train(recipe, tmp_path / "parts", data=_data(), device="cpu", stop_after=5)
    parts = train(recipe, tmp_path / "parts", data=_data(), device="cpu", resume=True)
    assert _losses(tmp_path / "parts") == _losses(tmp_path / "whole")
    a = GraphModel.from_pretrained(whole).state_dict()
    b = GraphModel.from_pretrained(parts).state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)
