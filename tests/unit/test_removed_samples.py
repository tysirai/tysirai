"""The samples of `removed.tsv` of a card are in no split, fold or part (#1059)."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pytest
import test_listed_cards as toy
import yaml
from test_listed_cards import catalog, photos, write  # noqa: F401  (fixtures)
from test_own_protocol import GENDER, own

from tysirai import service
from tysirai.catalog.cards import CardError, DatasetCard, RemovedList
from tysirai.catalog.selection import Selection
from tysirai.core.model import GraphModel
from tysirai.data.loaders import (
    DataNotFoundError,
    RemovedSamplesWarning,
    load_dataset,
    resolve_split,
)
from tysirai.eval.evaluator import evaluate
from tysirai.train.recipe import training_data

HEAD = "sample\treason\tversion\n"


def remove(photos: Path, *rows: str) -> None:  # noqa: F811
    write(photos / "Toy/removed.tsv", HEAD + "".join(f"{r}\n" for r in rows))


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("sample\treason\nx\terror\n", "first line"),
        (HEAD, "no sample"),
        (f"{HEAD}x\terror\n", "line 2: expected"),
        (f"{HEAD}x\tasked by a person\t1\n", "line 2: the reason"),
        (f"{HEAD}x\terror\t0\n", "line 2: the version"),
        (f"{HEAD}x\terror\t1\nx\twithdrawn\t2\n", "line 3: a sample is listed twice"),
    ],
)
def test_a_wrong_list_is_refused(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        RemovedList.read(text)
    assert RemovedList.read(f"{HEAD}x\terror\t1\ny\twithdrawn\t3\n").version == 3


def test_a_removed_sample_is_in_no_set(photos: Path, tmp_path: Path) -> None:  # noqa: F811
    first, second = list(toy.FILES)[:2]
    parts = own(tmp_path, data={"split": "all", "parts": {"train": 0.5, "test": 0.5}, "seed": 1},
                inputs={"images": "image"}, target="age")  # fmt: skip
    before = {part: set(load_dataset(parts, part)["sample_id"]) for part in ("train", "test")}
    folds = [f"age/toy@v1#{n}" for n in (0, 1)]
    of_folds = {f: set(load_dataset("lab/Toy@v2", f)["sample_id"]) for f in folds}
    assert first in set().union(*of_folds.values()) and first in set().union(*before.values())

    remove(photos, f"{toy.code(first)}\twithdrawn\t1", f"{toy.code(second)}\terror\t2")
    with pytest.warns(RemovedSamplesWarning, match=r"all: 2 samples .*version 2\)") as said:
        data = load_dataset("lab/Toy@v2", "all")
    assert not any(first in str(w.message) or toy.code(first) in str(w.message) for w in said)
    assert set(data["sample_id"]) == toy.FILES.keys() - {first, second}
    assert resolve_split("lab/Toy@v2", "all").size == len(data) == 4
    assert of_folds[folds[0]] == {first, second}
    with pytest.raises(DataNotFoundError, match="leaves out every sample"):
        load_dataset("lab/Toy@v2", folds[0])
    remove(photos, f"{toy.code(first)}\twithdrawn\t1")
    assert set(load_dataset("lab/Toy@v2", folds[0])["sample_id"]) == {second}
    assert set(load_dataset("lab/Toy@v2", folds[1])["sample_id"]) == of_folds[folds[1]]
    remove(photos, f"{toy.code(first)}\twithdrawn\t1", f"{toy.code(second)}\terror\t2")
    for part, ids in before.items():  # the others stay in their part
        assert set(load_dataset(parts, part)["sample_id"]) == ids - {first, second}
    chosen = resolve_split("lab/Toy@v2", f"all?{Selection.read({'age': [20, 23]}, {}, 0)}")
    assert chosen.size == 2 and not {first, second} & (chosen.chosen or set())
    whole = own(tmp_path, data={"split": "all"}, inputs={"images": "image"}, target="age")
    assert service.protocol_check(whole)["sets"]["all"]["samples"] == 4

    (tmp_path / "data/toy" / first).unlink()  # the file can go from the disk too
    service.data_scan([tmp_path / "data"])
    assert len(load_dataset("lab/Toy@v2", "all")) == 4
    assert service.protocol_check(whole)["sets"]["all"]["samples"] == 4


def test_the_list_names_files_of_the_card(photos: Path) -> None:  # noqa: F811
    remove(photos, "0123456789abcdef\terror\t1")
    with pytest.raises(CardError, match=r"removed\.tsv: 1 samples are not codes"):
        DatasetCard.load(photos / "Toy")


def test_a_run_records_the_list(photos: Path, tmp_path: Path) -> None:  # noqa: F811
    entry: dict[str, Any] = {
        "inputs": {"images": "image"}, "target": "gender", "task": "t",
        "prediction": "gender:probs", "classes": ["a", "b"], "metrics": ["accuracy"],
    }  # fmt: skip
    path = tmp_path / "my.yaml"
    write(path, {
        "protocols": "protocols/1", "dataset": "lab/Toy@v2",
        "mine@v1": {**entry, "data": {"split": "all"}},
    })  # fmt: skip
    model = GraphModel(GENDER)
    before = evaluate(model, f"{path}#mine@v1", device="cpu")
    assert "removed" not in before.record["identity"]["data"][0]

    remove(photos, f"{toy.code(next(iter(toy.FILES)))}\twithdrawn\t1")
    after = evaluate(model, f"{path}#mine@v1", device="cpu")
    assert after.id != before.id
    assert after.record["identity"]["data"][0]["removed"] == {"version": 1, "samples": 1}
    assert after.metrics["datasets"]["all"]["n"] == 5
    with pytest.raises(service.ServiceError):  # the samples are not the same
        service.compare([before.id, after.id])


def test_a_trained_model_records_the_version(photos: Path) -> None:  # noqa: F811
    split = {"dataset": "lab/Toy@v2", "split": "all", "ids": None}
    assert training_data("m", "scratch", [split], [])["data"] == [split]
    remove(photos, f"{toy.code(next(iter(toy.FILES)))}\terror\t1")
    assert training_data("m", "scratch", [split], [split])["selected_on"] == [
        {**split, "removed": 1}
    ]


def test_a_row_of_a_parquet_file(
    catalog: Path, tmp_path: Path  # noqa: F811
) -> None:  # fmt: skip
    datasets = pytest.importorskip("datasets")
    file = tmp_path / "rows/data/test.parquet"
    file.parent.mkdir(parents=True)
    datasets.Dataset.from_dict({"label": [5, 6, 7], "question": ["a", "b", "c"]}).to_parquet(
        str(file)
    )
    toy.make_card(catalog)
    card = yaml.safe_load((catalog / "Toy/card.yaml").read_text(encoding="utf-8"))
    for name in ("files", "sha256"):
        del card[name]
    variant = {
        "format": "parquet", "columns": {"question": "question", "label": "label"},
        "files": {"data/test.parquet": toy.sha(file.read_bytes())},
        "splits": {"test": ["data/test.parquet"]},
    }  # fmt: skip
    layer = {"label": {"type": "cls.label", "scheme": "a number"}}
    card |= {
        "card": "dataset-card/2", "name": "lab/Rows",
        "samples": {"id": "{split}/{row}", "media": {"question": "text"}},

        "layers": layer, "splits": {"test": {"size": 3}}, "variants": {"release": variant},
    }  # fmt: skip
    write(catalog / "Rows/card.yaml", card)
    service.data_scan([tmp_path / "rows"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RemovedSamplesWarning)
        assert load_dataset("lab/Rows@v2", "test")["label"][:] == [5, 6, 7]
    # an id of another split is not counted here
    write(catalog / "Rows/removed.tsv", f"{HEAD}test/1\terror\t1\ntrain/0\terror\t1\n")
    with pytest.warns(RemovedSamplesWarning, match="test: 1 samples"):
        data = load_dataset("lab/Rows@v2", "test")
    assert (data["sample_id"][:], data["label"][:]) == (["test/0", "test/2"], [5, 7])
    assert resolve_split("lab/Rows@v2", "test").size == 2
    assert (
        resolve_split("lab/Rows@v2", f"test?{Selection.read({'label': [6, 7]}, {}, 0)}").size == 1
    )
