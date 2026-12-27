"""Files and options read from the user: a key given twice (#807), small numbers given with
`--set` (#809), a byte order mark in a prediction file (#812)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from tysirai.cli.main import _fields
from tysirai.eval.from_file import read_prediction_file
from tysirai.train.recipe import Recipe
from tysirai.train.sweep import SweepError, run_sweep

RECIPE = {
    "recipe": "recipe/1",
    "model": "./graph.json",
    "data": {"train": [{"dataset": "toy/Text@v1", "split": "train"}]},
    "loss": {"type": "ctc", "logits": "cols:logits"},
    "optimizer": {"name": "adam", "lr": 0.1},
    "steps": 10,
    "batch_size": 4,
}


def test_a_key_given_twice_in_a_recipe_or_a_sweep_is_refused(tmp_path: Path) -> None:
    text = yaml.safe_dump(RECIPE, sort_keys=False)
    file = tmp_path / "recipe.yaml"
    file.write_text(text, encoding="utf-8-sig")  # a byte order mark is read too
    assert Recipe.load(file).optimizer.lr == 0.1
    file.write_text(text + "optimizer: {name: sgd, lr: 5.0}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'optimizer' is given twice"):
        Recipe.load(file)
    file.write_text(text, encoding="utf-8")
    sweep = tmp_path / "sweep.yaml"
    twice = "sweep: sweep/1\nrecipe: recipe.yaml\ngrid: {steps: [1]}\ngrid: {steps: [2]}\n"
    sweep.write_text(twice, encoding="utf-8")
    with pytest.raises(SweepError, match="'grid' is given twice"):
        run_sweep(sweep, tmp_path / "out", runner=lambda command, log: 0)


def test_set_reads_a_value_as_json_first() -> None:
    values = _fields(["a=1e-05", "b=1e+16", "c=0.1", "d=adam", "e=[1, 2]", "f=true", "g=x y"])
    assert values == {"a": 1e-05, "b": 1e16, "c": 0.1, "d": "adam", "e": [1, 2], "f": True,
                      "g": "x y"}  # fmt: skip
    assert isinstance(values["a"], float)  # PyYAML alone gives the text '1e-05'


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_a_prediction_file_with_a_byte_order_mark_is_read(tmp_path: Path, encoding: str) -> None:
    protocol = SimpleNamespace(datasets=[SimpleNamespace(name="A")], family="text",
                               ref="demo/text@v1")  # fmt: skip
    file = tmp_path / "predictions.jsonl"
    file.write_text('{"sample_id": "1", "prediction": "a"}\n', encoding=encoding)
    assert read_prediction_file(file, protocol) == {  # type: ignore[arg-type]
        "A": [{"sample_id": "1", "prediction": "a"}]
    }


def test_a_text_with_a_unicode_line_separator_is_read_back(tmp_path: Path) -> None:
    from tysirai.eval.evaluator import _read_jsonl, _write_jsonl
    from tysirai.eval.scorers import RecordFile
    from tysirai.runs.store import Run

    (tmp_path / "predictions").mkdir()
    file = tmp_path / "predictions" / "A.jsonl"
    records = [{"sample_id": str(i), "prediction": f"one{c}two", "label": "x"}
               for i, c in enumerate("\u2028\u2029\u0085")]  # fmt: skip
    _write_jsonl(file, records)
    assert list(RecordFile(file)) == records
    assert Run("id", tmp_path, {}, {}).predictions("A") == records
    assert _read_jsonl(file) == records
    protocol = SimpleNamespace(datasets=[SimpleNamespace(name="A")], family="text",
                               ref="demo/text@v1")  # fmt: skip
    assert read_prediction_file(file, protocol)["A"] == records  # type: ignore[arg-type]
