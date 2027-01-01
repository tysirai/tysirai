"""`train --check` and `evaluate --check` (#733), on a local dataset and a graph file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

pytest.importorskip("accelerate")
datasets = pytest.importorskip("datasets")
PIL = pytest.importorskip("PIL.Image")

from tysirai.catalog.cards import DatasetCard  # noqa: E402
from tysirai.catalog.scanner import Registry, scan  # noqa: E402
from tysirai.cli.main import app  # noqa: E402
from tysirai.hosts.integrity import sha256_file  # noqa: E402

GRAPH = {
    "schema": "graph/1",
    "task": "image/classification",
    "inputs": {"images": "image"},
    "nodes": {
        "prepare": {
            "type": "cls.ImagePreprocess@1",
            "args": {"resize": 4, "crop": 4},
            "inputs": {"images": "images"},
        },
        "flat": {"type": "torch.nn.Flatten", "inputs": {"x": "prepare:pixels"}},
        "head": {
            "type": "cls.LinearHead@1",
            "args": {"in_features": 48, "num_classes": 3},
            "inputs": {"features": "flat:out"},
        },
    },
    "outputs": {"cls:logits": "head:logits"},
}


@pytest.fixture
def place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> Path:
    """A home with one registered dataset of three classes, and a recipe for it; a parameter
    gives other training labels."""
    labels = getattr(request, "param", None)
    home = tmp_path / "home"
    for name, value in {
        "TYSIRAI_HOME": home, "TYSIRAI_RUNS": tmp_path / "runs", "TYSIRAI_CACHE": tmp_path / "c",
        "HF_DATASETS_CACHE": tmp_path / "hf",
    }.items():  # fmt: skip
        monkeypatch.setenv(name, str(value))
    copy, files = tmp_path / "data" / "Toy", {}
    for split, n in {"train": 12, "val": 6}.items():
        rel = f"data/{split}-00000-of-00001.parquet"
        rows = {
            "image": [PIL.new("RGB", (4, 4), color=(60 * (i % 3),) * 3) for i in range(n)],
            "label": labels if split == "train" and labels else [i % 3 for i in range(n)],
        }
        kinds = datasets.Features({"image": datasets.Image(), "label": datasets.Value("int64")})
        (copy / "data").mkdir(parents=True, exist_ok=True)
        datasets.Dataset.from_dict(rows, features=kinds).to_parquet(str(copy / rel))
        files[split] = rel
    card = DatasetCard.parse({
        "name": "lab/Toy", "version": "v1", "title": "Toy", "tasks": ["image/classification"],
        "license": {"name": "unknown", "redistribution": "unstated", "commercial": "unstated",
                    "checked": "2026-12-03"},
        "acquire": {"access": "open", "source": "https://example.org"},
        "governance": {"access": "public", "allowed_uses": ["research"]},
        "samples": {"id": "{split}/{row}", "media": {"image": "image"}},
        "layers": {"label": {"type": "class.labels", "scheme": "toy"}},
        "splits": {"train": {"size": 12}, "val": {"size": 6}},
        "variants": {"parquet": {
            "format": "parquet", "columns": {"image": "image", "label": "label"},
            "splits": {k: [v] for k, v in files.items()},
            "files": {v: sha256_file(copy / v) for v in files.values()},
        }},
    })  # fmt: skip
    card.save(tmp_path / "catalog" / "Toy")
    home.mkdir()
    config = {"catalogs": [str(tmp_path / "catalog")]}
    (home / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    registry = Registry()
    registry.update(scan([copy], [card], registry), [copy])
    registry.save()
    (tmp_path / "graph.json").write_text(json.dumps(GRAPH), encoding="utf-8")
    return tmp_path


def _recipe(place: Path, **changes: Any) -> str:
    split = {"dataset": "lab/Toy@v1"}
    recipe = {
        "recipe": "recipe/1",
        "model": "./graph.json",
        "data": {"train": [{**split, "split": "train"}], "val": [{**split, "split": "val"}],
                 "media": "image", "target": "label"},
        "loss": {"type": "cross_entropy", "logits": "head:logits"},
        "optimizer": {"name": "adam", "lr": 0.01},
        "epochs": 1,
        "batch_size": 4,
        "select": {"metric": "f1_macro", "mode": "max"},
        **changes,
    }  # fmt: skip
    (place / "recipe.yaml").write_text(yaml.safe_dump(recipe), encoding="utf-8")
    return str(place / "recipe.yaml")


def _train(place: Path, recipe: str, *more: str) -> tuple[int, dict[str, list[dict[str, Any]]]]:
    command = ["train", recipe, "--out", str(place / "out"), "--device", "cpu", "--check"]
    result = CliRunner().invoke(app, [*command, "--json", *more])
    assert result.stdout.startswith("["), result.output
    by: dict[str, list[dict[str, Any]]] = {}
    for c in json.loads(result.stdout):
        by.setdefault(c["area"], []).append(c)
    assert not (place / "runs").exists()
    return result.exit_code, by


def test_a_recipe_that_passes_the_check_trains(place: Path) -> None:
    recipe = _recipe(place)
    code, by = _train(place, recipe)
    assert code == 0, [c for cs in by.values() for c in cs if c["status"] != "ok"]
    assert [c["status"] for c in by["one batch"] + by["disk"]] == ["ok", "ok"]
    assert not (place / "out").exists()
    groups = {"name": "adam", "lr": 0.01, "groups": [{"nodes": ["head"], "lr_scale": 0.1}]}
    grouped = _train(place, _recipe(place, optimizer=groups))[1]["parameter group"]
    assert [c["detail"].partition(":")[0] for c in grouped] == ["head"]
    assert "lr 0.001, weight decay 0" in grouped[0]["detail"]
    recipe = _recipe(place)
    command = ["train", recipe, "--out", str(place / "out"), "--device", "cpu"]
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize("place", [[0] * 11 + [1], [0] * 9 + [1, 2, 2]], indirect=True)
def test_the_check_shows_the_shares_of_the_classes(
    place: Path, request: pytest.FixtureRequest
) -> None:
    missing = request.node.callspec.params["place"].count(2) == 0
    by = _train(place, _recipe(place, select={"metric": "accuracy"}))[1]
    (found,) = by["classes"]
    shares = "0: 91.7%, 1: 8.3%, 2: 0.0%" if missing else "0: 75.0%, 2: 16.7%, 1: 8.3%"
    assert shares in found["detail"]
    assert found["status"] == ("warn" if missing else "ok")  # 11 times, and 9 times
    if missing:
        assert found["fix"].startswith("select balanced_accuracy or f1_macro;")
    assert _train(place, _recipe(place))[1]["classes"][0]["status"] == "ok"  # by f1_macro
    loss = {"type": "cross_entropy", "logits": "head:logits", "class_weight": "balanced"}
    code, by = _train(place, _recipe(place, loss=loss))
    if missing:  # a run would stop at its first step
        assert code == 1 and "class 2 has no training row" in by["classes"][0]["detail"]
    else:
        assert code == 0 and by["class weights"][0]["detail"] == "0: 0.444, 1: 4, 2: 2"


@pytest.mark.parametrize("place", [[0] * 11 + [1]], indirect=True)
def test_the_check_names_a_metric_that_two_classes_have(place: Path) -> None:
    text = (place / "graph.json").read_text(encoding="utf-8")
    assert text.count('"num_classes": 3') == 1
    text = text.replace('"num_classes": 3', '"num_classes": 2')
    (place / "graph.json").write_text(text, encoding="utf-8")
    rows = [{"dataset": "lab/Toy@v1", "split": "train"}]  # the val split has a third class
    data = {"train": rows, "val": rows, "media": "image", "target": "label"}
    by = _train(place, _recipe(place, data=data, select={"metric": "accuracy"}))[1]
    (found,) = by["classes"]
    assert found["status"] == "warn" and found["fix"].startswith("select balanced_accuracy; see")


def test_the_check_names_the_trained_weights_without_decay(
    place: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`no_decay: [model]`: a frozen weight is not in the optimizer, so it is not named."""
    from tysirai.nodes.heads import LinearHead

    monkeypatch.setattr(LinearHead, "no_weight_decay", lambda self: {"fc.weight"}, raising=False)
    nodes = {
        **GRAPH["nodes"],
        "mid": {"type": "cls.LinearHead@1", "args": {"in_features": 48, "num_classes": 48},
                "inputs": {"features": "flat:out"}},
        "head": {**GRAPH["nodes"]["head"], "inputs": {"features": "mid:logits"}},
    }  # fmt: skip
    (place / "graph.json").write_text(json.dumps({**GRAPH, "nodes": nodes}), encoding="utf-8")
    optimizer = {"name": "adamw", "lr": 0.01, "weight_decay": 0.1, "no_decay": ["model"]}
    said = []
    for freeze in ([], ["mid"]):
        code, by = _train(place, _recipe(place, optimizer=optimizer, freeze=freeze))
        assert code == 0, by
        said.append(by["no weight decay"][0]["detail"])
    assert "mid" in said[0] and "head" in said[0]
    assert "mid" not in said[1] and "head" in said[1]


def test_the_check_counts_the_checkpoints_of_the_run(
    place: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai import check
    from tysirai.train.recipe import Recipe

    size = 2**30
    for changes, number, fix in [
        ({"epochs": 50}, 50, "set checkpoint_keep in the recipe"),  # one after each validation
        ({"epochs": 50, "seeds": [1, 2]}, 100, "set checkpoint_keep in the recipe"),
        ({"epochs": 50, "validate_every": 0.5}, 100, "set checkpoint_keep in the recipe"),
        ({"epochs": 50, "checkpoint_keep": 2}, 3, "free some space"),
        # saved by time too: as many as are kept
        ({"epochs": 1, "checkpoint_keep": 2, "checkpoint_minutes": 5}, 3, "free some space"),
        ({"epochs": None, "steps": 7, "checkpoint_every": 2}, 5, "set checkpoint"),  # 2 3 4 6 7
    ]:
        recipe = Recipe.load(_recipe(place, **changes))
        found = check._disk(recipe, 12, size, (number + 1) * size, place / "new")
        assert found.status == "fail" and (found.fix or "").startswith(fix[:14])
        assert found.detail.startswith(f"{number} checkpoints of 1024 MB and room for one more")
        assert check._disk(recipe, 12, size, (number + 1) * size + 1, place / "new").status == "ok"


def test_an_output_on_a_drive_that_does_not_exist(
    place: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tysirai import check

    assert check._existing(place / "new/run") == place
    with monkeypatch.context() as patch:  # the parent of a drive is the drive itself
        patch.setattr(Path, "exists", lambda self: False)
        assert check._existing(place / "new/run") is None
    monkeypatch.setattr(check, "_existing", lambda out: None)
    code, by = _train(place, _recipe(place))
    assert code == 1 and [c["status"] for c in by["disk"]] == ["fail"]
    assert "does not exist" in by["disk"][0]["detail"]


def test_the_check_says_how_many_rows_the_ids_keep(place: Path) -> None:
    split = {"dataset": "lab/Toy@v1"}
    lists = {"some.txt": ("train", 8), "few.txt": ("val", 3)}
    for name, (part, n) in lists.items():
        (place / name).write_text("".join(f"{part}/{i}\n" for i in range(n)), encoding="utf-8")
    train = [{**split, "split": "train", "ids": "./some.txt"}, {**split, "split": "train"}]
    data = {"train": train, "val": [{**split, "split": "val", "ids": "./few.txt"}],
            "media": "image", "target": "label", "id": "sample_id"}  # fmt: skip
    code, checks = _train(place, _recipe(place, data=data, epochs=None, steps=10))
    assert code == 0, checks
    assert [c["detail"] for c in checks["ids"]] == [
        "some.txt keeps 8 of the 12 rows of lab/Toy@v1 train",
        "few.txt keeps 3 of the 6 rows of lab/Toy@v1 val",
    ]
    assert [c["detail"] for c in checks["training rows"]] == ["20, read in 2 epochs"]

    (place / "some.txt").write_text("train/0\ntrain/0\n", encoding="utf-8")
    code, checks = _train(place, _recipe(place, data=data))
    assert code == 1 and "listed more than once" in checks["one batch"][0]["detail"]

    code, checks = _train(place, _recipe(place))
    assert code == 0 and "ids" not in checks
    assert checks["data"][0]["detail"] == "lab/Toy@v1 train: 12 rows"


def test_the_check_warns_of_one_draw_for_the_whole_run(place: Path) -> None:
    recipe = yaml.safe_load(Path(_recipe(place)).read_text(encoding="utf-8"))
    for redraw, warned in (("per_run", True), ("per_epoch", False)):
        data = {**recipe["data"], "augment": {"hflip": 0.5, "redraw": redraw}}
        code, found = _train(place, _recipe(place, data=data, steps=None, epochs=3))
        assert code == 0 and ("augment" in found) == warned


@pytest.mark.parametrize("place", [[0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 5, 1]], indirect=True)
def test_a_label_further_in_the_data_fails_the_check_and_the_run(place: Path) -> None:
    recipe = _recipe(place, select=None, data={
        "train": [{"dataset": "lab/Toy@v1", "split": "train"}], "media": "image",
        "target": "label",
    })  # fmt: skip
    code, by = _train(place, recipe)
    assert by["one batch"][0]["status"] == "ok"  # the first rows have good labels
    (targets,) = by["targets"]
    assert code == 1 and targets["status"] == "fail", targets
    assert "sample 'train/10': label 5 does not fit" in targets["detail"]
    assert "head:logits has 3 classes, so the labels are 0 to 2" in targets["detail"]
    command = ["train", recipe, "--out", str(place / "out"), "--device", "cpu"]
    result = CliRunner().invoke(app, command)
    assert result.exit_code == 2 and "sample 'train/10': label 5" in result.output, result.output
    attempt = json.loads((place / "out" / "attempts.jsonl").read_text().splitlines()[-1])
    assert attempt["error"]["category"] == "invalid"  # a fault of the data, not of the code


def test_class_targets_refuse_what_cross_entropy_cannot_take() -> None:
    from tysirai.train.recipe import Recipe
    from tysirai.train.trainer import TrainingError, check_targets

    recipe = Recipe.model_validate({
        "recipe": "recipe/1", "model": "./graph.json",
        "data": {"train": [{"dataset": "lab/Toy@v1", "split": "train"}], "target": "label"},
        "loss": {"type": "cross_entropy", "logits": "head:logits"},
        "optimizer": {"name": "adam", "lr": 0.01}, "steps": 1, "batch_size": 2,
    })  # fmt: skip
    for labels, expected in [([0, 1, True], "row 2: label True"), ([0, -1], "row 1: label -1"),
                             ([0, 1.0], "row 1: label 1.0"), ([0, 1, 2], None)]:  # fmt: skip
        rows = {"label": labels}  # a mapping of columns, as a Dataset gives them
        if expected is None:
            check_targets(rows, recipe, None, (2, 3))
            continue
        with pytest.raises(TrainingError, match=expected):
            check_targets(rows, recipe, None, (2, 3))
    with_ids = recipe.model_copy(update={"data": recipe.data.model_copy(update={"id": "key"})})
    rows = datasets.Dataset.from_dict({"label": [0, 7], "key": ["a/0", "a/1"]})
    with pytest.raises(TrainingError, match="sample 'a/1': label 7"):
        check_targets(rows, with_ids, None, (2, 3))


def test_a_wrong_score_name_fails_before_any_epoch(place: Path) -> None:
    code, by = _train(place, _recipe(place, select={"metric": "f1", "mode": "max"}))
    (one,) = by["one batch"]
    assert code == 1 and one["status"] == "fail"
    assert "'f1' is not a score" in one["detail"] and "f1_macro" in one["detail"]


def test_the_problems_are_reported_in_one_call(place: Path) -> None:
    missing = {"train": [{"dataset": "lab/Toy@v1", "split": "nope"}], "media": "image",
               "target": "label"}  # fmt: skip
    recipe = _recipe(place, data=missing, batch_size=6, device_batch_size=4, select=None,
                     loss={"type": "cross_entropy", "logits": "head:nope"})  # fmt: skip
    (place / "out").mkdir()
    (place / "out" / "file").write_text("x", encoding="utf-8")
    code, by = _train(place, recipe)
    assert code == 1
    texts = {"data": "no split 'nope'", "model": "no output 'head:nope'",
             "batch size": "not a multiple", "output": "is not empty"}  # fmt: skip
    for area, text in texts.items():
        (found,) = by[area]
        assert found["status"] == "fail" and text in found["detail"], found
    assert by["one batch"][0]["status"] == "not checked"
    assert [p.name for p in (place / "out").iterdir()] == ["file"]


def test_a_model_that_is_not_in_the_cache_is_not_checked(place: Path) -> None:
    from huggingface_hub import constants

    from tysirai.hosts import pinned

    before = constants.HF_HUB_OFFLINE
    init = {"from": {"url": "https://example.org/w.pth", "sha256": "0" * 64},
            "map": {"schema": "weight-map/1", "rules": []}}  # fmt: skip
    code, by = _train(place, _recipe(place, init=init))
    assert code == 0 and by["model"][0]["status"] == "not checked", by["model"]
    assert by["one batch"][0]["status"] == "not checked"
    assert before == constants.HF_HUB_OFFLINE and pinned._offline is False


def test_what_is_not_in_the_cache_is_said_without_blaming_the_setting(
    place: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#768: the check itself turns the downloads off, HF_HUB_OFFLINE is not set."""
    monkeypatch.setenv("TYSIRAI_CACHE", str(place / "empty"))
    monkeypatch.setenv("TYSIRAI_CATALOG", "tysirai/catalog@v11")
    command = ["evaluate", "tysirai/Nothing@v1", "--protocol", "no/such@v1", "--check", "--json"]
    result = CliRunner().invoke(app, command)
    by = {c["area"]: c for c in json.loads(result.stdout)}
    assert "HF_HUB_OFFLINE" not in result.stdout
    assert "this check downloads nothing" in by["model"]["detail"]
    assert "tysirai models get" in by["model"]["fix"]
    assert "tysirai catalog refresh" in by["protocol"]["fix"]


def test_the_check_of_an_evaluation(place: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    result = CliRunner().invoke(
        app, ["evaluate", "tysirai/Nothing@v1", "--protocol", "no/such@v1", "--check", "--json"]
    )
    by = {c["area"]: c["status"] for c in json.loads(result.stdout)}
    assert result.exit_code == 1 and by["protocol"] == "fail" and by["model"] == "not checked"
    assert by["one batch"] == by["run"] == "not checked"
    text = CliRunner().invoke(
        app, ["evaluate", "tysirai/Nothing@v1", "--protocol", "no/such@v1", "--check"]
    )
    assert "4 of" in text.stdout and "checks were not made" in text.stdout
