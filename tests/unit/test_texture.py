"""`texture.Histograms@1` and the number labels of `probe/1` recipes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from tysirai.core.model import GraphModel
from tysirai.nodes.texture import TextureHistograms, pyramid
from tysirai.train.probe import ProbeRecipe, _fisher, _fit_number, fit_probe, load_probe_recipe

PACK = Path(__file__).parents[2] / "src" / "tysirai" / "packs" / "age"


def images(n: int = 2, size: int = 64) -> torch.Tensor:
    return torch.from_numpy(np.random.default_rng(0).integers(0, 256, (n, 3, size, size), np.uint8))


def test_the_histograms_of_every_descriptor() -> None:
    node = TextureHistograms(["lbp", "bsif", "lpq"], pyramid(3))
    found = node(images=images())["features"]
    assert found.shape == (2, 3 * (1 + 4 + 9) * 256)
    assert torch.allclose(found.view(2, -1, 256).sum(-1), torch.ones(2, 3 * 14))
    assert torch.equal(found[:1], node(images=images()[:1])["features"])  # one image at a time


def test_the_codes_of_lbp() -> None:
    gray = images(1, 32)[:, :1].repeat(1, 3, 1, 1)
    found = TextureHistograms(["lbp"], [[32, 32, 2, 2]])(images=gray)["features"].view(4, 256)
    x = np.pad(gray[0, 0].numpy().astype(int), 1, mode="reflect")
    around = ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
    centre = x[1:-1, 1:-1]
    codes = sum(
        (x[1 + dy : 33 + dy, 1 + dx : 33 + dx] >= centre) << i for i, (dy, dx) in enumerate(around)
    )
    want = np.bincount(codes[16:, :16].ravel(), minlength=256) / 256  # the third block
    assert np.allclose(found[2].numpy(), want)


def test_a_flat_area_does_not_depend_on_rounding() -> None:
    flat = torch.tensor([37, 101, 203], dtype=torch.uint8)[None, :, None, None].expand(1, 3, 50, 50)
    found = TextureHistograms(["lbp", "bsif", "lpq"], pyramid(3))(images=flat)["features"]
    assert torch.equal(found.view(-1, 256)[:, 255], torch.ones(42))  # every response counts as 0


def test_the_box_is_a_crop() -> None:
    grids = [[32, 32, 1, 1]]
    part = TextureHistograms(["bsif"], grids, box=(0.25, 0.0, 0.75, 0.5))(images=images())
    whole = TextureHistograms(["bsif"], grids)(images=images()[:, :, :32, 16:48])
    assert torch.equal(part["features"], whole["features"])


@pytest.mark.parametrize(
    "args",
    [
        {"descriptors": [], "grids": [[32, 32, 1, 1]]},
        {"descriptors": ["hog"], "grids": [[32, 32, 1, 1]]},
        {"descriptors": ["lbp", "lbp"], "grids": [[32, 32, 1, 1]]},
        {"descriptors": ["lbp"], "grids": [[32, 32, 8, 1]]},
        {"descriptors": ["lbp"], "grids": [[32, 32, 1, 1]], "box": (0.5, 0, 0.5, 1)},
    ],
)
def test_bad_arguments(args: dict) -> None:
    with pytest.raises(ValueError, match=r"descriptors|grids|box"):
        TextureHistograms(**args)


NUMBER = {
    "recipe": "probe/1",
    "model": "encoder.json",
    "features": "texture:features",
    "labels": "number",
    "output": "age:years",
    "semantic": "age.real",
    "select": "mae",
    "data": {"train": [{"dataset": "lab/Faces@v1", "split": "train"}]},
}


def test_the_svr_keeps_the_features_that_matter() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(0)
    x = rng.random((300, 40)).astype(np.float32)
    y = 20 + 30 * x[:, 3] + 15 * x[:, 7]
    assert set(np.argsort(-_fisher(x, y, 5))[:2]) == {3, 7}
    spec = ProbeRecipe.model_validate({**NUMBER, "keep": 0.05, "epsilon": 0.1})
    weights, bias = _fit_number(x, y, spec, 100.0)
    assert set(np.flatnonzero(weights[0])) == {3, 7}
    assert np.abs(x @ weights[0] + bias - y).mean() < 0.2


@pytest.mark.parametrize(
    "change",
    [
        {"classes": 3},
        {"select": "accuracy"},
        {"output": None},
        {"labels": "multiclass", "classes": 3, "select": "accuracy", "output": None},
        {"labels": "multiclass", "classes": 3, "select": "accuracy", "output": None,
         "semantic": None, "keep": 0.5},
    ],
)  # fmt: skip
def test_number_recipes_are_checked(change: dict) -> None:
    ProbeRecipe.model_validate(NUMBER)
    with pytest.raises(ValidationError):
        ProbeRecipe.model_validate({**NUMBER, **change})


@pytest.mark.parametrize("name", ["lbp-bsif-svr", "pml-svr"])
def test_the_recipes_of_the_pack(name: str) -> None:
    spec = load_probe_recipe(PACK / "recipes" / f"{name}.yaml")
    graph = json.loads((PACK / "graphs" / Path(spec.model).name).read_text(encoding="utf-8"))
    found = GraphModel(graph)(images=images(1, 224))["features"]
    assert found.shape == (1, 256 * {"lbp-bsif-svr": 26, "pml-svr": 280}[name])


def test_a_number_probe_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("datasets")
    from test_probe import dataset  # the colour patches: the class number is the target

    from tysirai.train import features as cached

    catalog = dataset(tmp_path, monkeypatch)
    spec = ProbeRecipe.model_validate(
        {
            **NUMBER,
            "model": str(tmp_path / "encoder.json"),
            "features": "enc:features",
            "interval": 1,
            "epsilon": 0,
            "data": {**NUMBER["data"], "train": [{"dataset": "lab/Colours@v1", "split": "train"}],
                     "target": "colour", "prefix": "toy/faces@v1"},
            "C": [1.0, 100.0],
            "holdout": 0.25,
        }
    )  # fmt: skip

    class Found:  # a prefix that gives the image back, and finds nothing in the dark ones
        prefix_found = True

        class prefix:
            not_found = "drop"
            then = ()
            output, found, valid = "faces", "found", None

        inputs = ("images",)

    class Before(torch.nn.Module):
        class graph:
            nodes: ClassVar[dict] = {}

        def forward(self, images: list[torch.Tensor]) -> dict:
            faces = torch.stack(list(images))
            return {"faces": faces, "found": faces.float().mean((1, 2, 3)) > 90}

    monkeypatch.setattr(cached, "_prefix", lambda name: (Found, Before()))
    from tysirai.eval import evaluator

    identity = evaluator.model_identity
    monkeypatch.setattr(
        evaluator, "model_identity", lambda m: {} if isinstance(m, Before) else identity(m)
    )
    folder = fit_probe(spec, tmp_path / "out", catalogs=[catalog])
    record = json.loads((tmp_path / "out" / "probe.json").read_text(encoding="utf-8"))
    assert record["train_rows"] + record["rows_without_prefix_output"] == 60
    assert 0 < record["rows_without_prefix_output"] < 60
    scores = record["select"]["scores"]
    assert str(record["C"]) == min(scores, key=scores.get)  # the lowest error, not the highest
    model = GraphModel.from_pretrained(folder)
    assert set(model.document.outputs) == {"age:years"}
    assert model.document.nodes["probe"].type == "reg.LinearSVR@1"
    out = model(images=torch.full((2, 3, 8, 8), 120, dtype=torch.uint8))["age:years"]
    assert out.shape == (2,) and torch.isfinite(out).all()
