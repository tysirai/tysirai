"""Physical units of metric cards (#1117): a value in `mm` or `dB` is shown as it is, with its
symbol in the head, in every place that prints values; the other units keep their texts."""

from __future__ import annotations

import json
import shutil
import subprocess
from importlib.metadata import EntryPoint
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from tysirai.cli.main import _head, _show_scores, app
from tysirai.eval.metrics import card
from tysirai.eval.protocol import Protocol
from tysirai.hosts.exporters.huggingface import board_results
from tysirai.runs.leaderboard.spec import Primary
from tysirai.runs.report import ReportSpec, _latex

ROOT = Path(__file__).resolve().parents[2]
SPACES = ROOT / "boards" / "spaces"
NODE = shutil.which("node")
CARDS = Path(card.__file__).parent / "cards"


def _mae(**changes: Any) -> dict[str, Any]:
    return yaml.safe_load((CARDS / "mae.yaml").read_text("utf-8")) | changes


@pytest.fixture
def outside(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """An outside package with cards in `mm` and `degrees` (lower is better) and `dB` (higher)."""
    folder = tmp_path / "outside_units"
    folder.mkdir()
    for name, unit, direction in (
        ("surface", "mm", "lower"), ("tilt", "degrees", "lower"), ("psnr", "dB", "higher"),
    ):  # fmt: skip
        found = _mae(name=name, unit=unit, direction=direction, scorer="outside_units:score")
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(found), encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    point = EntryPoint(name="outside", value="outside_units", group="tysirai.metrics")
    monkeypatch.setattr(card, "entry_points", lambda group: [point])
    card._registry.cache_clear()
    yield
    card._registry.cache_clear()


def test_an_unknown_unit_is_refused_with_the_list() -> None:
    for unit in ("millimeter", "deg", "db"):
        with pytest.raises(ValidationError, match="'mm', 'm', 'degrees', 'ms' or 'dB'"):
            card.MetricCard.model_validate(_mae(unit=unit))


def test_only_a_physical_unit_has_a_symbol(outside: None) -> None:
    names = ("surface", "tilt", "psnr", "mae", "cs@5", "hd95", "quadratic_kappa", "no_card")
    assert [card.unit_symbol(n) for n in names] == ["mm", "°", "dB", *[None] * 5]


def test_evaluate_prints_the_value_and_its_symbol(
    outside: None, capsys: pytest.CaptureFixture[str]
) -> None:
    values = {"surface": 1.25, "psnr": 32.5, "mae": 4.5, "cs@5": 0.5}
    _show_scores(
        {"metrics": {"averages": {"all": values}}, "id": "r1", "reused": False, "path": "p"}
    )
    out = capsys.readouterr().out
    assert all(text in out for text in ("SURFACE (mm)", "1.250", "PSNR (dB)", "32.500"))
    assert all(text in out for text in ("MAE ", "4.500", "CS@5 ", "50.00"))  # as before


def test_a_deviation_over_folds_has_the_symbol_of_its_metric(outside: None) -> None:
    heads = {"surface_std": "S (mm)", "psnr": "S (dB)", "mae_std": "S", "accuracy_std": "S"}
    assert {m: _head(m, "S") for m in heads} == heads


@pytest.mark.parametrize(
    ("metric", "value", "head", "text"),
    [
        ("psnr", 32.5, "Primary (dB)", "32.50"),  # higher is better, and not times 100
        ("surface", 1.25, "Primary (mm)", "1.25"),
        ("mae", 4.5, "Primary ", "4.50"),
        ("quadratic_kappa", 0.81, "Primary ", "81.00"),  # in percent, as on the published pages
    ],
)
def test_the_table_of_a_board(
    outside: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    metric: str, value: float, head: str, text: str,
) -> None:  # fmt: skip
    row = {"rank": 1, "rank_group": 1, "model": "lab/a", "version": "v1", "primary": value,
           "ci": [value, value], "run": "r1"}  # fmt: skip
    board = SimpleNamespace(primary=Primary(metric=metric))
    made = SimpleNamespace(out=tmp_path, rows=[row], skipped=[])
    monkeypatch.setattr("tysirai.runs.leaderboard.load_board", lambda path: board)
    monkeypatch.setattr("tysirai.runs.leaderboard.build_board", lambda *a: made)
    spec = tmp_path / "board.yaml"
    spec.touch()
    result = CliRunner().invoke(
        app, ["leaderboard", "build", str(spec), "--out", str(tmp_path)], env={"COLUMNS": "200"}
    )
    assert result.exit_code == 0, result.output
    assert head in result.output and f"{text} to {text}" in result.output


@pytest.mark.parametrize(
    ("metric", "value", "want"),
    [
        ("psnr", 32.5, r"Model & A (dB) & $B$ \\"),  # a label stays as its author wrote it
        ("tilt", 32.5, r"Model & A ($^\circ$) & $B$ \\"),
        ("mae", 32.5, r"Model & A & $B$ \\"),
        ("cs@5", 0.325, r"Model & A & $B$ \\"),
    ],
)
def test_the_latex_table(outside: None, metric: str, value: float, want: str) -> None:
    columns = ["A", {"name": "B", "label": "$B$"}]
    table = {"name": "t", "metric": metric, "columns": columns, "models": ["lab/a@v1"]}
    spec = ReportSpec.model_validate(
        {"report": "report/1", "protocol": "toy/bench@v1", "tables": [table]}
    )
    scores = {"lab/a@v1": {"A": {metric: value}, "B": {metric: value}}}
    text = _latex(spec.tables[0], scores, {"A": ["A"], "B": ["B"]}, [])
    assert want in text and r"\textbf{32.50} & \textbf{32.50}" in text


def test_the_model_readme(outside: None) -> None:
    data = yaml.safe_load((ROOT / "catalog/protocols/age/appa-real-v1.yaml").read_text("utf-8"))
    data.pop("target_std")
    protocol = Protocol.parse(data | {"metrics": ["mae", "psnr", "cs@5"], "primary": "mae"})
    values = {"mae": 4.5, "psnr": 32.5, "cs@5": 0.5}
    row = {"run": "r1", "task": "t", "datasets": {"APPA-REAL": values}, "average": values}
    results = board_results(row, protocol, board="b", repo="lab/b", snapshot="2027.1")
    assert [(r.metric_name, r.metric_value) for r in results] == [
        ("mae", 4.5), ("psnr (dB)", 32.5), ("cs@5", 50.0),
        ("mae, average", 4.5), ("psnr (dB), average", 32.5), ("cs@5, average", 50.0),
    ]  # fmt: skip


def _wrong(space: dict[str, Any]) -> list[str]:
    """The columns of a Space whose `percent` or title does not fit the unit of the card."""
    default = space.get("percent", True)
    columns = [{"key": space["metric"], "title": space["primaryTitle"]}]
    columns += space["averageColumns"] + space["datasetColumns"]
    out = []
    for column in columns:
        units = {c.unit for c in card.cards_named(column["key"])}
        percent, symbol = column.get("percent", default), card.unit_symbol(column["key"])
        if (
            (units == {"share"} and not percent)
            or (units == {"target"} and percent)
            or (symbol and (percent or not column["title"].endswith(f"({symbol})")))
        ):
            out.append(column["key"])
    return out


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_the_settings_of_every_space_fit_the_cards() -> None:
    script = (
        "const out = {}; for (const f of process.argv.slice(1)) { delete globalThis.SPACES;"
        " require(f); out[f] = globalThis.SPACES || [globalThis.SPACE]; }"
        " console.log(JSON.stringify(out));"
    )
    files = [str(f) for f in sorted(SPACES.glob("*/config.js"))]
    done = subprocess.run([str(NODE), "-e", script, *files], capture_output=True, check=True)
    spaces = json.loads(done.stdout)
    assert len(spaces) == len(files) > 5
    assert {f: [_wrong(s) for s in found] for f, found in spaces.items()} == {
        f: [[]] * len(found) for f, found in spaces.items()
    }


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_a_board_page_shows_a_physical_value_as_it_is(outside: None) -> None:
    space = {
        "metric": "psnr", "percent": False, "primaryTitle": "PSNR (dB)", "samplesTitle": "Images",
        "averageColumns": [], "datasetColumns": [{"key": "psnr", "title": "PSNR (dB)"}],
    }  # fmt: skip
    assert _wrong(space) == []
    assert _wrong({**space, "percent": True}) == ["psnr", "psnr"]
    assert _wrong({**space, "primaryTitle": "PSNR"}) == ["psnr"]
    script = (
        "globalThis.SPACE = JSON.parse(process.argv[2]); const B = require(process.argv[1]);"
        "const rows = [{model: 'lab/a', rank: 1, datasets: {d: {psnr: 32.5, n: 3}}}];"
        "console.log(JSON.stringify(B.datasetTable(rows, 'd')));"
    )
    done = subprocess.run(
        [str(NODE), "-e", script, str(SPACES / "common" / "board.js"), json.dumps(space)],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    shown = json.loads(done.stdout)
    assert shown["headers"][2] == "PSNR (dB)" and shown["rows"][0][2]["value"] == 32.5
