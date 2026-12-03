"""The data module of the STR Space (boards/spaces/str/board_data.py), without Gradio."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

SPACE = Path(__file__).parents[2] / "boards" / "spaces" / "str"
_spec = importlib.util.spec_from_file_location("str_space_board_data", SPACE / "board_data.py")
assert _spec is not None and _spec.loader is not None
data = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(data)

BOARD = {"protocol": {"ref": "str/benchmark@v1"}, "averaged": ["IIIT5K", "SVHN"]}


def row(rank: int, model: str, iiit: float, svhn: float, **extra: Any) -> dict[str, Any]:
    datasets = {
        "IIIT5K": {"n": 3000, "word_accuracy": iiit, "one_minus_ned": 0.9},
        "SVHN": {"n": 26032, "word_accuracy": svhn, "one_minus_ned": 0.8},
        "incomplete-ori": {"n": 1495, "word_accuracy": 0.5, "one_minus_ned": 0.7},
    }
    return {
        "rank": rank,
        "model": model,
        "primary": (iiit + svhn) / 2,
        "average": {"word_accuracy": (iiit + svhn) / 2, "one_minus_ned": 0.85},
        "groups": {"u14m": {"word_accuracy": 0.3}, "classic": {"word_accuracy": iiit}},
        "datasets": datasets,
        "complexity": {"parameters": 8_331_301, "flops": 1_410_287_616, "weights_bytes": 2**25},
        "year": 2017,
        "arxiv": "1507.05717",
        "paper": "CRNN",
        "licenses": {"code": "MIT", "weights": "MIT", "training_data": "unknown"},
        **extra,
    }


ROWS = [row(1, "tysirai/A-STR", 0.9, 0.5), row(2, "tysirai/B-STR", 0.8, 0.6)]


def test_editions_put_live_first_and_snapshots_newest_first() -> None:
    tags = ["2026.1", "2027.1", "2026.10", "2026.2", "v1", "draft"]
    assert data.editions(tags) == ["live", "2027.1", "2026.10", "2026.2", "2026.1"]
    assert data.revision("live") == "main" and data.revision("2026.1") == "2026.1"


def test_table_in_percent_with_links() -> None:
    headers, types, values = data.table(BOARD, ROWS)
    assert headers[:5] == ["Rank", "Model", "Average", "Classic", "Union14M"]
    assert len(types) == len(headers) == len(values[0])
    first = dict(zip(headers, values[0], strict=True))
    assert first["Model"] == "[A-STR](https://huggingface.co/tysirai/A-STR)"
    assert first["Average"] == 70.0 and first["Classic"] == 90.0
    assert (
        first["Parameters (M)"] == 8.33 and first["GFLOPs"] == 1.41 and first["Size (MB)"] == 32.0
    )
    assert first["Paper"] == "[arXiv:1507.05717](https://arxiv.org/abs/1507.05717)"
    assert first["License"] == "MIT" and first["Year"] == 2017


def test_every_dataset_in_protocol_order() -> None:
    headers, _, _ = data.table(BOARD, ROWS, every_dataset=True)
    assert headers[5:8] == ["IIIT5K", "SVHN", "incomplete-ori"]  # averaged first, then the rest


def test_dataset_table_ranks_on_one_dataset() -> None:
    headers, types, values = data.dataset_table(BOARD, ROWS, "SVHN")
    assert headers == ["Rank", "Model", "Word accuracy", "1 - NED", "Samples", "Board rank"]
    assert len(types) == len(headers)
    assert [v[1] for v in values] == [
        "[B-STR](https://huggingface.co/tysirai/B-STR)",
        "[A-STR](https://huggingface.co/tysirai/A-STR)",
    ]
    assert values[0][2] == 60.0 and values[0][4] == 26032 and values[0][5] == 2


def test_points_skip_unknown_values() -> None:
    rows = [*ROWS, row(3, "tysirai/C-STR", 0.1, 0.1, year=None)]
    by_year = data.points(rows, "Year", "Classic")
    assert [p["Model"] for p in by_year] == ["A-STR", "B-STR"]
    assert by_year[0] == {"Model": "A-STR", "Year": 2017, "Classic": 90.0}
    assert data.points(ROWS, "GFLOPs", "Average")[0]["GFLOPs"] == 1.41


@pytest.mark.parametrize(
    ("extra", "expected"),
    [({"arxiv": None, "paper": "[CITATION NEEDED]"}, ""), ({"arxiv": None}, "CRNN")],
)
def test_paper_without_arxiv(extra: dict[str, Any], expected: str) -> None:
    assert data.paper_link(row(1, "tysirai/A-STR", 0.5, 0.5, **extra)) == expected


def test_read_board_orders_rows_by_rank(tmp_path: Path) -> None:
    (tmp_path / "board.json").write_text(json.dumps(BOARD), encoding="utf-8")
    lines = [json.dumps(r) for r in reversed(ROWS)]
    (tmp_path / "results.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    board, rows = data.read_board(tmp_path)
    assert board == BOARD and [r["rank"] for r in rows] == [1, 2]
    assert data.summary(board, rows, "2026.1").endswith("(snapshot 2026.1).")


def test_space_card_and_requirements() -> None:
    text = (SPACE / "README.md").read_text(encoding="utf-8")
    front = yaml.safe_load(text.split("---")[1])
    assert front["sdk"] == "gradio" and front["app_file"] == "app.py"
    assert data.RESULTS_REPO in front["datasets"]
    assert (SPACE / "requirements.txt").is_file()
