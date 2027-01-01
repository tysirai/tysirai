"""The ranking of a sweep and its random search (#944)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from tysirai import service
from tysirai.cli.main import app
from tysirai.train.sweep import SweepError, SweepFile, config_name, random_values, run_sweep

RECIPE: dict[str, Any] = {
    "recipe": "recipe/1",
    "model": "./graph.json",
    "data": {
        "train": [{"dataset": "toy/Text@v1", "split": "train"}],
        "val": [{"dataset": "toy/Text@v1", "split": "val"}],
    },
    "loss": {"type": "cross_entropy", "logits": "head:logits"},
    "optimizer": {"name": "adam", "lr": 0.1},
    "steps": 10,
    "batch_size": 4,
    "select": {"metric": "accuracy"},
}
LR = "optimizer.lr"


def write(tmp_path: Path, spec: dict[str, Any], **recipe: Any) -> Path:
    data = {k: v for k, v in {**RECIPE, **recipe}.items() if v is not None}
    (tmp_path / "recipe.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    file = tmp_path / "sweep.yaml"
    text = yaml.safe_dump({"sweep": "sweep/1", "recipe": "recipe.yaml", "retries": 0, **spec})
    file.write_text(text, encoding="utf-8")
    return file


def trainer(scores: dict[Any, Any]) -> Any:
    """A runner that writes the files of a finished training. `scores`: the learning rate to its
    score, or to one per seed; None is a run that fails."""

    def finish(folder: Path, score: Any, metric: str) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        files = {
            "train.json": {"selected": {"epoch": 1, "step": 10}},
            "recipe.json": {"select": {"metric": metric}},
            "val.jsonl": {"epoch": 1, "step": 10, metric: score},
        }
        for name, data in files.items():
            (folder / name).write_text(json.dumps(data) + "\n", encoding="utf-8")

    def run(command: list[str], log: Path) -> int:
        recipe = yaml.safe_load(Path(command[4]).read_text(encoding="utf-8"))
        metric = recipe.get("select", {"metric": "accuracy"})["metric"]
        folder = Path(command[command.index("--out") + 1])
        (lr,) = [json.loads(c.split("=")[1]) for c in command if c.startswith(LR)]
        given = scores[lr]
        parts = dict(zip(recipe["seeds"], given, strict=True)) if "seeds" in recipe else {}
        for seed, score in parts.items():
            if score is not None:
                finish(folder / f"seed-{seed}", score, metric)
        if not parts and given is not None:
            finish(folder, given, metric)
        return int(None in (parts.values() if parts else [given]))

    return run


def ranked(tmp_path: Path, scores: dict[Any, Any], **recipe: Any) -> dict[str, Any]:
    file = write(tmp_path, {"grid": {LR: list(scores)}}, **recipe)
    summary = run_sweep(file, tmp_path / "out", runner=trainer(scores))
    assert json.loads((tmp_path / "out" / "sweep.json").read_text(encoding="utf-8")) == summary
    found: dict[str, Any] = summary["ranking"]
    return found


def name(lr: float) -> str:
    return config_name({LR: lr})


@pytest.mark.parametrize(
    ("select", "order"),
    [({"metric": "accuracy"}, [0.2, 0.3, 0.1]), ({"metric": "mae"}, [0.1, 0.3, 0.2])],
)
def test_the_best_configuration_is_first(
    tmp_path: Path, select: dict[str, str], order: list[float]
) -> None:
    loss = {"type": "l1" if select["metric"] == "mae" else "cross_entropy", "logits": "head:logits"}
    found = ranked(tmp_path, {0.1: 0.5, 0.2: 0.9, 0.3: 0.7}, select=select, loss=loss)
    assert found["metric"] == select["metric"]
    assert found["mode"] == ("min" if select["metric"] == "mae" else "max")
    assert [r["name"] for r in found["ranked"]] == [name(lr) for lr in order]
    assert [r["rank"] for r in found["ranked"]] == [1, 2, 3]
    assert {r["close"] for r in found["ranked"]} == {None}  # one run each: it cannot tell
    assert found["not_ranked"] == [] and found["problem"] is None


def test_equal_scores_have_one_rank(tmp_path: Path) -> None:
    found = ranked(tmp_path, {0.1: 0.5, 0.2: 0.9, 0.3: 0.9})
    assert [(r["name"], r["rank"]) for r in found["ranked"]] == [
        (name(0.2), 1), (name(0.3), 1), (name(0.1), 3)
    ]  # fmt: skip


def test_with_seeds_the_means_are_ranked_and_close_ones_are_named(tmp_path: Path) -> None:
    scores = {
        0.1: [0.80, 0.90, 0.85],  # mean 0.85; the best single seed is here
        0.2: [0.86, 0.87, 0.88],  # mean 0.87, the first
        # lower by 0.005 to 0.025: more than two standard errors (0.012), less than two standard
        # deviations (0.02)
        0.3: [0.855, 0.845, 0.865],
    }
    found = ranked(tmp_path, scores, seeds=[0, 1, 2])
    assert [r["name"] for r in found["ranked"]] == [name(0.2), name(0.3), name(0.1)]
    first = found["ranked"][0]
    assert first["value"] == pytest.approx(0.87)
    assert (first["lowest"], first["highest"], first["seeds"]) == (0.86, 0.88, 3)
    assert [r["close"] for r in found["ranked"]] == [None, False, True]


def test_a_failed_configuration_is_listed_with_its_seeds(tmp_path: Path) -> None:
    scores = {0.1: [0.8, 0.8, 0.8], 0.2: [0.9, 0.9, None], 0.3: [None, None, None]}
    found = ranked(tmp_path, scores, seeds=[0, 1, 2])
    assert [r["name"] for r in found["ranked"]] == [name(0.1)]
    assert found["not_ranked"] == [
        {"name": name(0.2), "why": "failed, 2 of 3 seeds finished"},
        {"name": name(0.3), "why": "failed, 0 of 3 seeds finished"},
    ]


def test_a_score_that_is_not_a_number_is_not_ranked(tmp_path: Path) -> None:
    found = ranked(tmp_path, {0.1: 0.5, 0.2: float("nan")})
    assert [r["name"] for r in found["ranked"]] == [name(0.1)]
    assert found["not_ranked"] == [{"name": name(0.2), "why": "no score"}]


def test_without_select_there_is_a_reason_and_no_ranking(tmp_path: Path) -> None:
    found = ranked(tmp_path, {0.1: 0.5, 0.2: 0.9}, select=None)
    assert found["ranked"] == [] and "select" in found["problem"]


@pytest.mark.parametrize(
    ("field", "values"),
    [
        ("data.val.0.split", ["val", "dev"]),
        ("select.metric", ["accuracy", "f1_macro"]),
        ("data.target", ["text", "other"]),
        ("data.val_limit", [3, 5]),
    ],
)
def test_scores_of_different_validations_are_not_ranked(
    tmp_path: Path, field: str, values: list[str]
) -> None:
    file = write(tmp_path, {"grid": {field: values, LR: [0.1]}})
    summary = run_sweep(file, tmp_path / "out", runner=trainer({0.1: 0.5}))
    found = summary["ranking"]
    assert found["ranked"] == [] and field.split(".0")[0] in found["problem"]


def test_other_seeds_or_other_rows_of_an_ids_file_are_not_ranked(tmp_path: Path) -> None:
    seeds = write(tmp_path, {"grid": {"seeds": [[0, 1], [0, 2]], LR: [0.1]}})
    found = run_sweep(seeds, tmp_path / "a", runner=lambda *a: 1)["ranking"]
    assert found["ranked"] == [] and "differ in seeds" in found["problem"]
    # `data.id` names the column that an ids file selects by: it matters only with one
    ids = {"grid": {"data.id": ["name", "number"], LR: [0.1]}}
    (tmp_path / "val.txt").write_text("1\n", encoding="utf-8")
    val = [{"dataset": "toy/Text@v1", "split": "val", "ids": "val.txt"}]
    listed = write(tmp_path, ids, data={**RECIPE["data"], "val": val})
    found = run_sweep(listed, tmp_path / "b", runner=trainer({0.1: 0.5}))["ranking"]
    assert found["ranked"] == [] and "differ in data.id" in found["problem"]
    plain = run_sweep(write(tmp_path, ids), tmp_path / "c", runner=trainer({0.1: 0.5}))
    assert len(plain["ranking"]["ranked"]) == 2


def test_the_command_prints_the_ranking(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    scores = {
        0.1: [0.80, 0.90, 0.85],
        0.2: [0.86, 0.87, 0.88],
        0.3: [0.85, 0.86, 0.87],
        0.4: [0.9, 0.9, None],
    }
    file, out = write(tmp_path, {"grid": {LR: list(scores)}}, seeds=[0, 1, 2]), tmp_path / "out"

    def run(command: list[str], log: Path) -> int:
        code: int = trainer(scores)(command, log)
        return code

    monkeypatch.setattr("tysirai.train.sweep._Processes.run", lambda self, c, log: run(c, log))
    result = CliRunner().invoke(app, ["sweep", str(file), "--out", str(out)])
    assert result.exit_code == 1  # one failed, as before
    lines = result.stdout.splitlines()
    assert lines[4].startswith("3 of 4 configurations complete")
    text = "\n".join(lines[5:])
    assert f"1     {name(0.2)}  0.2           0.8700 (0.8600 to 0.8800)" in text
    assert "accuracy, mean (lowest to highest) of the seeds" in text
    assert f"Not ranked: {name(0.4)} (failed, 2 of 3 seeds finished)" in text
    assert f"Close to the first: {name(0.1)}" in text
    assert "best of 3" in text and "did not use" in text

    monkeypatch.setattr("tysirai.train.sweep._Processes.run", lambda *a: pytest.fail("it trains"))
    for given in ([str(file)], []):  # the sweep file is not read
        again = CliRunner().invoke(app, ["sweep", *given, "--out", str(out), "--show"])
        assert again.stdout == result.stdout and again.exit_code == 1
    without = CliRunner().invoke(app, ["sweep", "--out", str(out)])
    assert without.exit_code == 2 and "sweep file" in without.output
    # a device of another computer does not matter either: nothing trains
    assert service.sweep(None, out, show=True, devices=["cuda:99"])["ranking"]["ranked"]


def test_one_run_per_configuration_cannot_tell_which_are_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    file = write(tmp_path, {"grid": {LR: [0.1, 0.2]}})
    run = trainer({0.1: 0.5, 0.2: 0.6})
    monkeypatch.setattr("tysirai.train.sweep._Processes.run", lambda self, c, log: run(c, log))
    result = CliRunner().invoke(app, ["sweep", str(file), "--out", str(tmp_path / "out")])
    assert "cannot tell" in result.stdout and "`seeds`" in result.stdout


def test_show_needs_a_sweep_that_ran(tmp_path: Path) -> None:
    file, out = write(tmp_path, {"grid": {LR: [0.1]}}), tmp_path / "out"
    with pytest.raises(service.ServiceError, match=r"no sweep.json"):
        service.sweep(file, out, show=True)
    out.mkdir()
    old = {"sweep": "sweep.yaml", "recipe": "recipe.yaml", "configurations": []}  # before #944
    (out / "sweep.json").write_text(json.dumps(old), encoding="utf-8")
    assert "again" in service.sweep(file, out, show=True)["ranking"]["problem"]
    for wrong in ("[1]", '{"configurations": [], "ranking": {}}', '{"configurations": [{}]}'):
        (out / "sweep.json").write_text(wrong, encoding="utf-8")
        with pytest.raises(service.ServiceError, match=r"not the summary of a sweep"):
            service.sweep(file, out, show=True)


def test_the_last_summary_stays_until_the_next_one_is_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ranked(tmp_path, {0.1: 0.5})
    before = (tmp_path / "out" / "sweep.json").read_text(encoding="utf-8")

    def stopped(source: Path, target: Path) -> None:
        assert json.loads(source.read_text(encoding="utf-8"))["ranking"]["ranked"]
        assert target.read_text(encoding="utf-8") == before
        raise OSError("stopped")

    monkeypatch.setattr("tysirai.train.sweep.replace", stopped)
    with pytest.raises(OSError, match="stopped"):
        ranked(tmp_path, {0.1: 0.5, 0.2: 0.6})


SPACE: dict[str, Any] = {
    LR: {"log_uniform": [1.0e-5, 1.0e-2]},
    "optimizer.weight_decay": {"uniform": [0, 0.1]},
    "batch_size": [32, 64],
}


def drawn(n: int, seed: int = 0, space: dict[str, Any] = SPACE) -> list[dict[str, Any]]:
    data = {"sweep": "sweep/1", "recipe": "r", "sample": {"n": n, "seed": seed}, "space": space}
    return random_values(SweepFile.model_validate(data))


def test_a_random_search_draws_the_same_values_everywhere() -> None:
    first = drawn(20)
    assert drawn(40)[:20] == first and drawn(20) == first and drawn(20, seed=1) != first
    assert len({config_name(v) for v in first}) == 20
    # written down: another computer or Python version gives these
    assert first[0] == {LR: 4.475e-05, "optimizer.weight_decay": 0.006216, "batch_size": 32}
    assert [list(v) for v in first] == [list(SPACE)] * 20


def test_the_values_follow_their_ranges() -> None:
    many = drawn(2000)
    rates = [v[LR] for v in many]
    assert all(1e-5 <= r <= 1e-2 for r in rates)
    assert sum(r < 10**-3.5 for r in rates) / 2000 == pytest.approx(0.5, abs=0.04)
    decay = [v["optimizer.weight_decay"] for v in many]
    assert all(0 <= d <= 0.1 for d in decay)
    assert sum(decay) / 2000 == pytest.approx(0.05, abs=0.003)
    assert sum(v["batch_size"] == 32 for v in many) / 2000 == pytest.approx(0.5, abs=0.04)


def test_a_drawn_value_is_used_once() -> None:
    small = {"batch_size": [8, 16], "steps": [1, 2]}
    assert len({config_name(v) for v in drawn(4, space=small)}) == 4
    with pytest.raises(SweepError, match="fewer than 5 different"):
        drawn(5, space=small)
    with pytest.raises(SweepError, match="batch_size: each value once"):
        drawn(1, space={"batch_size": [8, 8]})
    with pytest.raises(SweepError, match="lr: each value once"):  # one number, written twice
        drawn(1, space={LR: [1, 1.0]})
    assert drawn(1, space={"data.val_on_test": [True, 1]})  # not a number and its text


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"grid": {"steps": [1]}}, "grid, or sample and space"),
        ({"sample": None}, "grid, or sample and space"),
        ({"space": None}, "grid, or sample and space"),
        ({"space": {LR: {"uniform": [1, 1]}}}, "below"),
        ({"space": {LR: {"log_uniform": [0, 1]}}}, "above 0"),
        ({"space": {LR: {"uniform": [0, 1], "log_uniform": [1, 2]}}}, "uniform or log_uniform"),
        ({"space": {LR: {"uniform": [0, float("inf")]}}}, "finite"),
    ],
)
def test_a_wrong_random_search_is_refused(
    tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    spec = {"sample": {"n": 2}, "space": SPACE, **change}
    file = write(tmp_path, {k: v for k, v in spec.items() if v is not None})
    with pytest.raises(SweepError, match=message):
        run_sweep(file, tmp_path / "out", runner=lambda *a: pytest.fail("it trains"))


def test_a_larger_random_search_goes_on(tmp_path: Path) -> None:
    calls: list[str] = []

    def run(command: list[str], log: Path) -> int:
        folder = Path(command[command.index("--out") + 1])
        folder.mkdir(parents=True)
        (folder / "train.json").write_text("{}", encoding="utf-8")
        calls.append(folder.name)
        return 0

    for n in (2, 3):
        file = write(tmp_path, {"sample": {"n": n}, "space": {LR: SPACE[LR]}})
        with pytest.MonkeyPatch.context() as patch:  # the runs of this test have no recipe
            patch.setattr("tysirai.train.sweep._changed", lambda *a: None)
            rows = run_sweep(file, tmp_path / "out", runner=run)["configurations"]
    assert [r["status"] for r in rows] == ["skipped", "skipped", "done"] and len(calls) == 3
