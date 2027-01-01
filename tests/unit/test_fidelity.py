"""Fidelity sets: making them, checking a model against them, `tysirai models check`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from typer.testing import CliRunner

from tysirai.cli.main import app
from tysirai.core.model import GraphModel
from tysirai.models.cards import CardError, ModelCard, Tolerance, check_card, make_card
from tysirai.models.fidelity import (
    EXPECTED,
    INPUTS,
    FidelityError,
    _compare,
    check_fidelity,
    check_model,
    make_fidelity_set,
)

runner = CliRunner()
LICENSES = {"code": "Apache-2.0", "weights": "Apache-2.0", "training_data": "unknown"}


@pytest.fixture
def model(classifier_doc: dict) -> GraphModel:
    torch.manual_seed(0)
    return GraphModel(classifier_doc)


def inputs(n: int = 4) -> dict[str, torch.Tensor]:
    torch.manual_seed(1)
    return {"x": torch.randn(n, 16)}


@pytest.fixture
def folder(tmp_path: Path, model: GraphModel) -> Path:
    """A published toy model with its fidelity set and card."""
    path = model.save_pretrained(tmp_path / "toy")
    make_fidelity_set(model, inputs(), path / "fidelity")
    make_card(
        path,
        name="tysirai/toy",
        version="v1",
        licenses=LICENSES,
        fidelity={"set": "fidelity", "tolerances": {"cls:probs": {"atol": 1e-6}}},
    ).save(path)
    return path


def change_one_weight(folder: Path) -> None:
    """Change one weight of a model folder and keep its checksums consistent."""
    model = GraphModel.from_pretrained(folder)
    with torch.no_grad():
        model.executor.nodes["proj"].module.weight[0, 0] += 0.5
    model.save_pretrained(folder)
    card = make_card(
        folder,
        name="tysirai/toy",
        version="v1",
        licenses=LICENSES,
        fidelity={"set": "fidelity", "tolerances": {"cls:probs": {"atol": 1e-6}}},
    )
    card.save(folder)


def test_toy_model_passes_and_fails_after_one_weight(folder: Path) -> None:
    card, report = check_model(str(folder))
    assert report.ok and [r.name for r in report.results] == ["cls:logits", "cls:probs"]
    assert card.fidelity is not None
    change_one_weight(folder)
    _card, report = check_model(str(folder))
    assert not report.ok
    assert [r.name for r in report.failures] == ["cls:logits", "cls:probs"]
    assert "beyond atol 0, rtol 0" in report.failures[0].detail


def test_check_prints_the_comparison_of_the_card(folder: Path) -> None:
    made = {
        "script": "scripts/toy.py",
        "commit": "0" * 40,
        "original": "toy 1.0",
        "inputs": "4 images",
        "max_difference": {"cls:probs": 6e-8},
    }
    for comparison, told in (
        (made, "toy 1.0, 4 images, largest difference: cls:probs 6e-08"),
        ({"not_compared": "no original code"}, "not compared: no original code"),
    ):
        card = ModelCard.load(folder).model_dump(mode="json", exclude_none=True)
        card["lineage"]["comparison"] = comparison
        ModelCard.model_validate(card).save(folder)
        result = runner.invoke(app, ["models", "check", str(folder)])
        assert result.exit_code == 0, result.output
        assert told in " ".join(result.output.split())
        result = runner.invoke(app, ["models", "check", "--json", str(folder)])
        assert json.loads(result.stdout)["comparison"] == comparison


def test_cli_exit_codes(folder: Path) -> None:
    result = runner.invoke(app, ["models", "check", str(folder)])
    assert result.exit_code == 0, result.output
    assert "fidelity set passed" in result.output
    assert "the card records no comparison" in result.output
    change_one_weight(folder)
    result = runner.invoke(app, ["models", "check", str(folder)])
    assert result.exit_code == 1
    assert "fidelity check failed: cls:logits, cls:probs" in result.output
    result = runner.invoke(app, ["models", "check", "--json", str(folder)])
    assert result.exit_code == 1
    data = json.loads(result.stdout)
    assert data["ok"] is False and data["name"] == "tysirai/toy@v1"
    assert [r["name"] for r in data["results"] if not r["ok"]] == ["cls:logits", "cls:probs"]


def test_a_tolerance_of_an_image_output() -> None:
    want = torch.tensor([0, 100, 255], dtype=torch.uint8)
    got = torch.tensor([3, 97, 255], dtype=torch.uint8)
    assert _compare("faces", got, want, Tolerance(atol=3)).ok
    assert not _compare("faces", got, want, Tolerance(atol=2)).ok
    assert not _compare("faces", got, want, Tolerance()).ok
    assert not _compare("faces", got, want, None).ok


def test_tolerance_applies_to_floats(model: GraphModel, tmp_path: Path) -> None:
    make_fidelity_set(model, inputs(), tmp_path / "set")
    with torch.no_grad():
        model.executor.nodes["head"].fc.bias += 1e-7
    assert not check_fidelity(model, tmp_path / "set").ok
    loose = {"cls:logits": Tolerance(atol=1e-5), "cls:probs": Tolerance(atol=1e-5)}
    assert check_fidelity(model, tmp_path / "set", loose).ok


def test_exact_outputs() -> None:
    labels = torch.tensor([1, 2, 3])
    assert _compare("y", labels, labels.clone(), Tolerance(atol=10)).ok
    bad = _compare("y", torch.tensor([1, 2, 4]), labels, Tolerance(atol=10))
    assert not bad.ok and bad.detail == "1 values differ"  # tolerances never apply to labels
    assert _compare("text", ["abc", "de"], ["abc", "de"], None).ok
    bad = _compare("text", ["abc", "dx"], ["abc", "de"], None)
    assert bad.detail == '["abc", "dx"], expected ["abc", "de"]'
    assert "dtype" in _compare("y", labels.float(), labels, None).detail
    assert "shape" in _compare("y", labels[:2], labels, None).detail


def test_text_outputs_are_stored_as_json(model: GraphModel, tmp_path: Path) -> None:
    class Words(torch.nn.Module):
        def forward(self, **inputs: torch.Tensor) -> dict:
            out = model(**inputs)
            out["words"] = ["a" * int(i) for i in out["cls:logits"].argmax(-1)]
            return out

    wrapper = Words()
    wrapper.slots = model.slots  # type: ignore[attr-defined]
    wrapper.training = False
    folder = make_fidelity_set(wrapper, inputs(), tmp_path / "set")  # type: ignore[arg-type]
    data = json.loads((folder / "expected.json").read_text(encoding="utf-8"))
    assert set(data) == {"words"} and len(data["words"]) == 4
    assert check_fidelity(wrapper, folder).ok  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("given", "message"),
    [
        ({"x": torch.randn(3, 16)}, "4 to 16 samples"),
        ({"x": torch.randn(17, 16)}, "4 to 16 samples"),
        ({"x": torch.randn(4, 16, dtype=torch.float64)}, "must be float32"),
        ({"y": torch.randn(4, 16)}, r"takes \['x'\]"),
    ],
)
def test_invalid_inputs(model: GraphModel, tmp_path: Path, given: dict, message: str) -> None:
    with pytest.raises(FidelityError, match=message):
        make_fidelity_set(model, given, tmp_path / "set")


def test_model_failure_is_a_failed_check(model: GraphModel, tmp_path: Path) -> None:
    folder = make_fidelity_set(model, inputs(), tmp_path / "set")
    from safetensors.torch import save_file

    save_file({"x": torch.randn(4, 5)}, folder / INPUTS)  # wrong width for the model
    report = check_fidelity(model, folder)
    assert not report.ok and report.results[0].name == "<run>"


def test_card_requires_the_files_of_the_set(folder: Path) -> None:
    (folder / "fidelity" / EXPECTED).unlink()
    make_card(
        folder,
        name="tysirai/toy",
        version="v1",
        licenses=LICENSES,
        fidelity={"set": "fidelity", "tolerances": {"cls:probs": {"atol": 1e-6}}},
    ).save(folder)
    with pytest.raises(CardError, match=r"expected\.safetensors or expected\.json is missing"):
        check_card(folder)


def test_weights_only_for_rebuild_models(folder: Path, tmp_path: Path) -> None:
    rebuilt = GraphModel.from_pretrained(folder).save_pretrained(tmp_path / "rebuilt")
    with pytest.raises(FidelityError, match="only for a rebuild model"):
        check_model(str(folder), weights=rebuilt)


def test_transposed_inputs_are_saved(model: GraphModel, tmp_path: Path) -> None:
    torch.manual_seed(2)
    folder = make_fidelity_set(model, {"x": torch.randn(16, 4).t()}, tmp_path / "set")
    assert check_fidelity(model, folder).ok


def test_json_types_are_exact() -> None:
    assert not _compare("y", [True, False], [1, 0], None).ok
    assert not _compare("y", [1.0], [1], None).ok
    assert _compare("y", {"a": [1, "b"]}, {"a": [1, "b"]}, None).ok


def test_set_must_cover_every_output(model: GraphModel, tmp_path: Path) -> None:
    folder = make_fidelity_set(model, inputs(), tmp_path / "set")
    from safetensors.torch import load_file, save_file

    expected = load_file(folder / EXPECTED)
    save_file({"cls:logits": expected["cls:logits"]}, folder / EXPECTED)
    report = check_fidelity(model, folder)
    assert [(r.name, r.detail) for r in report.failures] == [
        ("cls:probs", "not in the fidelity set")
    ]


def test_loaded_inputs_are_checked(model: GraphModel, tmp_path: Path) -> None:
    folder = make_fidelity_set(model, inputs(), tmp_path / "set")
    from safetensors.torch import save_file

    save_file({"x": torch.randn(1, 16)}, folder / INPUTS)
    with pytest.raises(FidelityError, match="4 to 16 samples"):
        check_fidelity(model, folder)


def test_run_restores_modes_and_settings(model: GraphModel, tmp_path: Path) -> None:
    model.train()
    model.executor.nodes["head"].eval()  # a frozen part
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        make_fidelity_set(model, inputs(), tmp_path / "set")
        assert torch.is_deterministic_algorithms_warn_only_enabled()
    finally:
        torch.use_deterministic_algorithms(False)
    assert model.training and not model.executor.nodes["head"].training


def test_inputs_are_saved_unchanged(classifier_doc: dict, tmp_path: Path) -> None:
    classifier_doc["nodes"]["act"] = {
        "type": "torch.nn.LeakyReLU",
        "args": {"negative_slope": 0.1, "inplace": True},
        "inputs": {"x": "x"},  # works in place on the graph input
    }
    classifier_doc["nodes"]["proj"]["inputs"] = {"x": "act:out"}
    classifier_doc["nodes"]["head"]["inputs"] = {"features": "proj:out"}
    model = GraphModel(classifier_doc)
    given = inputs()
    original = given["x"].clone()
    folder = make_fidelity_set(model, given, tmp_path / "set")
    from safetensors.torch import load_file

    assert torch.equal(given["x"], original)
    assert torch.equal(load_file(folder / INPUTS)["x"], original)
    assert check_fidelity(model, folder).ok


def test_aliased_outputs_are_saved(model: GraphModel, tmp_path: Path) -> None:
    class Twice(torch.nn.Module):
        def forward(self, **kw: torch.Tensor) -> dict:
            logits = model(**kw)["cls:logits"]
            return {"a": logits, "b": logits}

    twice = Twice()
    twice.slots = model.slots  # type: ignore[attr-defined]
    folder = make_fidelity_set(twice, inputs(), tmp_path / "set")  # type: ignore[arg-type]
    assert check_fidelity(twice, folder).ok  # type: ignore[arg-type]


def test_other_graph_is_refused_before_it_is_built(
    folder: Path, tmp_path: Path, classifier_doc: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    import tysirai.models.cards as cards

    real = cards.check_card
    monkeypatch.setattr(
        cards,
        "check_card",
        lambda path, **kw: real(path, **kw).model_copy(update={"kind": "rebuild"}),
    )
    classifier_doc["nodes"]["head"]["args"]["num_classes"] = 4
    other = GraphModel(classifier_doc).save_pretrained(tmp_path / "other")

    def fail(*args: object, **kwargs: object) -> None:
        raise AssertionError("the other graph was built")

    monkeypatch.setattr(GraphModel, "from_pretrained", fail)
    with pytest.raises(FidelityError, match="its graph differs"):
        check_model(str(folder), weights=other)


NAN, INF = float("nan"), float("inf")


@pytest.mark.parametrize(
    ("got", "want", "detail"),
    [
        (
            [1.0, NAN, 3.0],
            [1.0, 2.0, 3.0],
            "1 of 3 values are NaN or infinite where the fidelity set has others",
        ),
        (
            [NAN, NAN, NAN],
            [1.0, 2.0, 3.0],
            "3 of 3 values are NaN or infinite where the fidelity set has others",
        ),
        (
            [INF, INF, -INF],
            [1.0, 2.0, 3.0],
            "3 of 3 values are NaN or infinite where the fidelity set has others",
        ),
        (
            [NAN, -INF, 3.0],
            [INF, INF, 3.0],
            "2 of 3 values are NaN or infinite where the fidelity set has others",
        ),
        (
            [1.0, 2.0, 3.0],
            [NAN, INF, 3.0],
            "2 of 3 values are finite where the fidelity set has NaN or infinity",
        ),
        (
            [NAN, 2.0, 3.0],
            [1.0, NAN, 3.0],
            "1 of 3 values are finite where the fidelity set has NaN or infinity",
        ),
    ],
)
def test_nan_and_infinite_values_are_counted(
    got: list[float], want: list[float], detail: str
) -> None:
    found = _compare("y", torch.tensor(got), torch.tensor(want), Tolerance(atol=1e-3, rtol=0.1))
    assert not found.ok and found.max_abs_diff is None  # not a difference of 0
    assert detail in found.detail and "max |diff|" not in found.detail


def test_the_same_nan_and_infinite_values_pass() -> None:
    values = torch.tensor([NAN, INF, -INF, 1.0])
    found = _compare("y", values, values.clone(), None)
    assert found.ok and found.max_abs_diff == 0 and found.detail == ""
    near = _compare("y", values + torch.tensor([0, 0, 0, 0.5]), values, Tolerance(atol=0.1))
    assert near.max_abs_diff == 0.5 and near.detail == "max |diff| 0.5 beyond atol 0.1, rtol 0"
    assert _compare("y", torch.full((3,), NAN), torch.full((3,), NAN), None).ok


def test_a_difference_too_large_for_a_float_is_not_a_number() -> None:
    big = torch.tensor([1e308, 1.0], dtype=torch.float64)
    found = _compare("y", big, -big, Tolerance(atol=1.0))
    assert not found.ok and found.max_abs_diff is None  # JSON has no infinity
    assert found.detail == "max |diff| inf beyond atol 1, rtol 0"
