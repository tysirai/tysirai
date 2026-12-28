"""`betas` and `eps` of Adam and AdamW in a recipe (#883)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

pytest.importorskip("accelerate")
pytest.importorskip("datasets")

from test_trainer_groups import recipe, run, weights
from test_trainer_parallel import _rows

from tysirai.train import trainer
from tysirai.train.recipe import Optimizer, set_fields

OLD = {"lr": 0.05, "weight_decay": 0.1, "momentum": 0.9, "rho": 0.9, "eps": 1e-6, "groups": [],
       "no_decay": []}  # fmt: skip
"""The fields of an optimizer in the `recipe.json` of a run made before `betas`."""


def test_the_steps_are_those_of_a_plain_loop(tmp_path: Path) -> None:
    changed = {"betas": [0.5, 0.9], "eps": 1e-3}
    made = recipe(tmp_path, changed, batch_size=16, steps=8, schedule={"name": "constant"})
    model, _ = trainer._model(made, False)
    plain = torch.optim.AdamW(
        model.parameters(), lr=0.05, betas=(0.5, 0.9), eps=1e-3, weight_decay=0.1
    )
    rows = _rows()  # one batch
    images = torch.stack([torch.from_numpy(np.array(i)).permute(2, 0, 1) for i in rows["image"]])
    labels = torch.tensor(rows["label"])
    for _ in range(8):
        plain.zero_grad()
        scores = model.executor.run({"images": images})["values"]["head:logits"]
        torch.nn.functional.cross_entropy(scores, labels).backward()
        plain.step()
    trained = weights(run(made, tmp_path / "run"))
    default = weights(run(recipe(tmp_path, batch_size=16, steps=8, schedule={"name": "constant"}),
                          tmp_path / "default"))  # fmt: skip
    expected = dict(model.executor.named_parameters())
    assert trained.keys() == expected.keys()
    for name, value in trained.items():
        torch.testing.assert_close(value, expected[name].detach(), rtol=1e-4, atol=1e-5)
    assert any(not torch.allclose(trained[n], default[n], atol=1e-3) for n in trained)


@pytest.mark.parametrize("name", ["adam", "adamw"])
@pytest.mark.parametrize("fields", [{"lr": 0.05}, {**OLD}, {"lr": 0.05, "betas": None}])
def test_the_defaults_are_those_of_torch(tmp_path: Path, name: str, fields: Any) -> None:
    made = recipe(tmp_path, {"name": name, **fields})
    model, _ = trainer._model(made, False)
    group = trainer._optimizer(made, model)[0].param_groups[0]
    torchs = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[name](model.parameters())
    assert {k: group[k] for k in ("betas", "eps")} == {
        k: torchs.defaults[k] for k in ("betas", "eps")
    }


def test_a_recipe_is_the_same_after_it_is_saved() -> None:
    for fields in ({"betas": [0.9, 0.99], "eps": 1e-6}, {"name": "adadelta"}, {"name": "sgd"}, {}):
        made = Optimizer.model_validate({"lr": 0.05, **fields})
        assert Optimizer.model_validate_json(made.model_dump_json()) == made
    assert Optimizer(name="adadelta", lr=1.0).eps == 1e-6


def test_a_run_saved_before_betas_resumes(tmp_path: Path) -> None:
    out = run(recipe(tmp_path), tmp_path / "run", stop_after=6)
    saved = json.loads((out / "recipe.json").read_text(encoding="utf-8"))
    saved["optimizer"] = {"name": "adamw", **OLD}
    (out / "recipe.json").write_text(json.dumps(saved), encoding="utf-8")
    run(recipe(tmp_path), out, resume=True)
    whole = weights(run(recipe(tmp_path), tmp_path / "whole"))
    assert all(torch.equal(v, whole[n]) for n, v in weights(out).items())


@pytest.mark.parametrize("name", ["sgd", "adadelta"])
def test_betas_are_refused_for_another_optimizer(name: str) -> None:
    with pytest.raises(ValueError, match=f"betas: {name} has none"):
        Optimizer.model_validate({"name": name, "lr": 0.1, "betas": [0.9, 0.99]})


@pytest.mark.parametrize("betas", [[0.9, 1.0], [-0.1, 0.9], [0.9], [0.9, True], 0.9])
def test_wrong_betas_are_refused(betas: Any) -> None:
    with pytest.raises(ValueError, match="betas"):
        Optimizer.model_validate({"lr": 0.1, "betas": betas})


def test_a_sweep_sets_the_betas() -> None:
    data = {"optimizer": {"name": "adamw", "lr": 0.1}}
    made = set_fields(data, {"optimizer.betas": [0.9, 0.99]})
    assert Optimizer.model_validate(made["optimizer"]).betas == (0.9, 0.99)
