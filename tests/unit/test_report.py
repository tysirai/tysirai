"""LaTeX tables of a paper from runs and from the published predictions of a board."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_evaluator import env, run  # noqa: F401  (fixtures shared with the evaluator tests)
from test_leaderboard import as_published, build, published, spec
from typer.testing import CliRunner

from tysirai.cli.main import app
from tysirai.runs.report import HEADER, ReportError, ReportSpec, _cells, build_report, load_report

REVISION = "c" * 40
TABLE = {
    "name": "toy",
    "metric": "word_accuracy",
    "columns": ["A", {"name": "B", "label": "$B$"}, "all", "mean"],
    "models": [{"name": "lab/toy@v1", "label": r"Toy~\cite{toy}"}],
}


def report(**table: Any) -> ReportSpec:
    return ReportSpec.model_validate(
        {
            "report": "report/1",
            "protocol": "toy/bench@v1",
            "published": {"dataset": "lab/toy-results", "revision": REVISION},
            "tables": [{**TABLE, **table}],
        }
    )


def write(env: dict[str, Any], wanted: ReportSpec, **kw: Any) -> str:  # noqa: F811
    (path,) = build_report(
        wanted,
        [env["store"]],
        env["tmp"] / "tables",
        **{"models": published(), "protocol": env["protocol"], **kw},
    )
    return path.read_bytes().decode("utf-8")


@pytest.fixture
def board(env: dict[str, Any]) -> Path:  # noqa: F811
    """A built board of the toy model whose row and predictions are also named lab/other@v2."""
    as_published(env)
    run(env)
    out: Path = env["tmp"] / "board"
    build(env, out, spec())
    row = json.loads((out / "results.jsonl").read_text(encoding="utf-8"))
    other = {**row, "model": "lab/other", "version": "v2"}
    (out / "results.jsonl").write_text(json.dumps(row) + "\n" + json.dumps(other) + "\n", "utf-8")
    (out / "predictions/lab/other").mkdir()
    (out / "predictions/lab/toy/v1").rename(out / "predictions/lab/other/v2")
    return out


BOTH = [{"name": "lab/toy@v1"}, {"name": "lab/other@v2", "label": "Other", "published": True}]


def test_a_table_from_a_run(env: dict[str, Any]) -> None:  # noqa: F811
    as_published(env)
    made = run(env)
    text = write(env, report())
    assert text.splitlines() == [
        HEADER,
        "% word_accuracy on toy/bench@v1",
        f"% lab/toy@v1: run {made.id}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Model & A & $B$ & all & mean \\",
        r"\midrule",
        r"Toy~\cite{toy} & \textbf{100.00} & \textbf{66.67} & \textbf{83.33} & \textbf{83.33} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    assert write(env, report()) == text  # its own file is replaced, with the same bytes


@pytest.mark.parametrize("folds", [None, "pooled"])
def test_the_mean_is_the_score_that_the_protocol_defines(
    env: dict[str, Any],  # noqa: F811
    folds: str | None,
) -> None:
    as_published(env)
    env["protocol"] = env["protocol"].model_copy(update={"folds": folds})
    made = run(env)
    score = 100 * made.metrics["averages"]["all"]["word_accuracy"]
    last = write(env, report()).splitlines()[-3]
    assert last.count(rf"\textbf{{{score:.2f}}}") == 2  # `all` and `mean`
    assert (f"{score:.2f}" == "83.33") == (folds is None)  # the folds have 100 and 66.67


def test_marks_follow_the_direction_and_the_printed_values() -> None:
    assert _cells([1.0, 3.0, 2.0], 1, lower=False) == ["1.0", r"\textbf{3.0}", r"\underline{2.0}"]
    assert _cells([1.0, 3.0, 2.0], 1, lower=True) == [r"\textbf{1.0}", "3.0", r"\underline{2.0}"]
    # 2.04 and 2.01 print the same number, so both are the best
    assert _cells([2.04, 2.01, 1.0], 1, lower=False) == [
        r"\textbf{2.0}", r"\textbf{2.0}", r"\underline{1.0}",
    ]  # fmt: skip


def test_published_predictions_are_scored_again(env: dict[str, Any], board: Path) -> None:  # noqa: F811
    text = write(env, report(models=BOTH), fetch=lambda name: board / name)
    toy, other = [x for x in text.splitlines() if x.startswith(("toy &", "Other &"))]
    assert toy.partition("&")[2] == other.partition("&")[2]
    assert f"% lab/other@v2: predictions of lab/toy-results at {REVISION}, scored again" in text
    assert "COW" not in text  # no label


def test_wrong_published_files_are_refused(env: dict[str, Any], board: Path) -> None:  # noqa: F811
    def fails(match: str, wanted: ReportSpec | None = None) -> None:
        with pytest.raises(ReportError, match=match):
            write(env, wanted or report(models=BOTH), fetch=lambda name: board / name)
        assert not (env["tmp"] / "tables").exists()

    path = board / "predictions/lab/other/v2/B.jsonl"
    good = path.read_text(encoding="utf-8")
    lines = good.splitlines()
    path.write_text("\n".join(lines[:-1]), encoding="utf-8")
    fails("lab/other@v2 on B: sample ids are missing, repeated or unknown")
    path.write_text("\n".join([*lines, lines[0]]), encoding="utf-8")
    fails("sample ids are missing, repeated or unknown")
    path.write_text(good.replace("YAK", "DOG"), encoding="utf-8")
    fails("lab/other@v2 on B: the scores are not the ones of the published board")
    path.write_text(good.replace('"YAK"', "null"), encoding="utf-8")
    fails("a prediction is not a text")
    path.write_text(good, encoding="utf-8")
    fails("lab/third@v1: not on the published board",
          report(models=[*BOTH, {"name": "lab/third@v1", "published": True}]))  # fmt: skip
    fails("needs a model with a run", report(models=BOTH[1:]))
    info = json.loads((board / "board.json").read_text(encoding="utf-8"))
    info["protocol"]["sha256"] = "0" * 64
    (board / "board.json").write_text(json.dumps(info), encoding="utf-8")
    fails("does not follow toy/bench@v1 with the same content")


def test_unusable_runs_and_foreign_files_stop_the_report(env: dict[str, Any]) -> None:  # noqa: F811
    with pytest.raises(ReportError, match="lab/toy@v1: no run"):
        write(env, report())
    as_published(env)
    run(env, limit=2)
    with pytest.raises(ReportError, match="limited to 2 samples"):
        write(env, report())
    assert not (env["tmp"] / "tables").exists()
    with pytest.raises(ReportError, match=r"unknown columns \['C'\]"):
        write(env, report(columns=["C"]))
    with pytest.raises(ReportError, match="'mae' is not a metric"):
        write(env, report(metric="mae"))
    (env["tmp"] / "tables").mkdir()
    (env["tmp"] / "tables/toy.tex").write_text("by hand", encoding="utf-8")
    with pytest.raises(ReportError, match=r"toy\.tex exists and was not written by this command"):
        write(env, report())


def test_a_wrong_specification_names_the_field(tmp_path: Path) -> None:
    path = tmp_path / "spec.yaml"

    def errors(**changes: Any) -> str:
        data = {"report": "report/1", "protocol": "toy/bench@v1", "tables": [TABLE], **changes}
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        with pytest.raises(ReportError) as caught:
            load_report(path)
        return str(caught.value)

    assert "tables.0.digits" in errors(tables=[{**TABLE, "digits": 9}])
    assert "not a published model pinned" in errors(tables=[{**TABLE, "models": ["lab/toy"]}])
    assert "no `published` dataset" in errors(tables=[{**TABLE, "models": BOTH}])
    assert "repeated tables" in errors(tables=[TABLE, TABLE])
    assert "published.revision" in errors(published={"dataset": "a/b", "revision": "main"})
    assert "pinned to a version" in errors(protocol="toy/bench")
    result = CliRunner().invoke(app, ["report", str(path), "--out", str(tmp_path / "out")])
    assert result.exit_code == 2 and not (tmp_path / "out").exists()


def test_the_str_specification_is_valid() -> None:
    root = Path(__file__).resolve().parents[2]
    loaded = load_report(root / "docs/packs/str/paper-tables.yaml")
    assert len(loaded.tables) == 8
    for table in loaded.tables:  # one family per table: 11 STR models from runs, 8 VLMs
        published = [m.published for m in table.models]
        assert published == ([True] * 8 if table.name.endswith("-vlm") else [False] * 11)
