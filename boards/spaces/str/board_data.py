"""Read the published STR board and shape it for the Space (no Gradio here, so it is tested).

The board is the dataset `tysirai/STR-Leaderboard-results`, written by
`tysirai leaderboard build`: `board.json` and `results.jsonl`. The live board is its main
branch; a snapshot is a tag. The Space only reads these files; it runs no model.

Built on: huggingface_hub.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

RESULTS_REPO = "tysirai/STR-Leaderboard-results"
LIVE = "live"
"""The edition read from the main branch."""
MODEL_URL = "https://huggingface.co/{model}"
ARXIV_URL = "https://arxiv.org/abs/{arxiv}"
GROUP_TITLES = {"classic": "Classic", "harder": "Harder", "u14m": "Union14M"}

_SNAPSHOT = re.compile(r"^\d{4}\.\d+$")


def snapshot_key(tag: str) -> tuple[int, int]:
    year, number = tag.split(".")
    return int(year), int(number)


def editions(tags: list[str]) -> list[str]:
    """The live board, then the snapshot tags (`2026.1`), newest first; other tags ignored."""
    snapshots = sorted((t for t in tags if _SNAPSHOT.match(t)), key=snapshot_key, reverse=True)
    return [LIVE, *snapshots]


def list_editions(repo: str = RESULTS_REPO) -> list[str]:
    """The editions published in the results repository."""
    from huggingface_hub import HfApi

    refs = HfApi().list_repo_refs(repo, repo_type="dataset")
    return editions([t.name for t in refs.tags])


def revision(edition: str) -> str:
    return "main" if edition == LIVE else edition


def read_board(folder: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """`board.json` and the rows of `results.jsonl` of a built board, rows in rank order."""
    board = json.loads((folder / "board.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (folder / "results.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return board, sorted(rows, key=lambda r: r["rank"])


@lru_cache(maxsize=16)
def _download_snapshot(repo: str, tag: str) -> Path:
    """A snapshot never changes, so it is downloaded once per process."""
    return _download(repo, tag)


def _download(repo: str, rev: str) -> Path:
    """`board.json` and `results.jsonl` of one commit (resolved once, so the two files always
    come from the same commit, even when the main branch moves meanwhile)."""
    from huggingface_hub import snapshot_download

    folder = snapshot_download(
        repo, repo_type="dataset", revision=rev, allow_patterns=["board.json", "results.jsonl"]
    )
    return Path(folder)


def load(edition: str, repo: str = RESULTS_REPO) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """The board of one edition; the live board is checked for changes on every call."""
    folder = _download(repo, "main") if edition == LIVE else _download_snapshot(repo, edition)
    return read_board(folder)


def _pct(value: float | None) -> float | None:
    return None if value is None else round(100 * value, 2)


def _scaled(value: float | None, unit: float) -> float | None:
    return None if value is None else round(value / unit, 2)


def model_link(row: dict[str, Any]) -> str:
    name = row["model"]
    return f"[{name.split('/', 1)[-1]}]({MODEL_URL.format(model=name)})"


def paper_link(row: dict[str, Any]) -> str:
    if row.get("arxiv"):
        return f"[arXiv:{row['arxiv']}]({ARXIV_URL.format(arxiv=row['arxiv'])})"
    paper = row.get("paper") or ""
    return "" if paper.startswith("[CITATION NEEDED]") else paper


def group_order(rows: list[dict[str, Any]]) -> list[str]:
    """Groups of the rows: the known groups first (classic, harder, u14m), then the others."""
    present = list(rows[0]["groups"]) if rows else []
    return [g for g in GROUP_TITLES if g in present] + sorted(set(present) - set(GROUP_TITLES))


def dataset_order(board: dict[str, Any], rows: list[dict[str, Any]]) -> list[str]:
    """Datasets in protocol order: the averaged ones (as `board.json` lists them), then the
    others (reported, not averaged)."""
    present = list(rows[0]["datasets"]) if rows else []
    averaged = [d for d in board.get("averaged", []) if d in present]
    return averaged + sorted(set(present) - set(averaged))


def table(
    board: dict[str, Any], rows: list[dict[str, Any]], every_dataset: bool = False
) -> tuple[list[str], list[str], list[list[Any]]]:
    """Headers, Gradio datatypes and values of the leaderboard table (accuracies in percent)."""
    groups = group_order(rows)
    datasets = dataset_order(board, rows) if every_dataset else []
    headers = ["Rank", "Model", "Average"]
    headers += [GROUP_TITLES.get(g, g) for g in groups]
    headers += datasets
    headers += ["1 - NED", "Parameters (M)", "GFLOPs", "Size (MB)", "Year", "Paper", "License"]
    types = ["number", "markdown"] + ["number"] * (len(headers) - 4) + ["markdown", "str"]
    values = []
    for r in rows:
        complexity = r.get("complexity") or {}
        line: list[Any] = [r["rank"], model_link(r), _pct(r["primary"])]
        line += [_pct(r["groups"][g]["word_accuracy"]) for g in groups]
        line += [_pct(r["datasets"][d]["word_accuracy"]) for d in datasets]
        line += [
            _pct(r["average"].get("one_minus_ned")),
            _scaled(complexity.get("parameters"), 1e6),
            _scaled(complexity.get("flops"), 1e9),
            _scaled(complexity.get("weights_bytes"), 2**20),
            r.get("year"),
            paper_link(r),
            (r.get("licenses") or {}).get("weights", ""),
        ]
        values.append(line)
    return headers, types, values


X_AXES = {
    "Parameters (M)": ("parameters", 1e6),
    "GFLOPs": ("flops", 1e9),
    "Size (MB)": ("weights_bytes", 2**20),
    "Year": ("year", 1),
}


def points(rows: list[dict[str, Any]], x: str, y: str) -> list[dict[str, Any]]:
    """One point per model with a known x value: model, x, y (accuracy in percent)."""
    key, unit = X_AXES[x]
    titles = {GROUP_TITLES.get(g, g): g for g in (rows[0]["groups"] if rows else {})}
    out = []
    for r in rows:
        raw = r.get("year") if key == "year" else (r.get("complexity") or {}).get(key)
        if raw is None:
            continue
        value = r["primary"] if y == "Average" else r["groups"][titles[y]]["word_accuracy"]
        out.append({"Model": r["model"].split("/", 1)[-1], x: round(raw / unit, 2), y: _pct(value)})
    return out


def summary(board: dict[str, Any], rows: list[dict[str, Any]], edition: str) -> str:
    """One line about the edition shown."""
    where = "live board" if edition == LIVE else f"snapshot {edition}"
    return (
        f"{len(rows)} models on `{board['protocol']['ref']}`, ranked by the mean word accuracy "
        f"over {len(board['averaged'])} datasets ({where})."
    )


def dataset_table(
    board: dict[str, Any], rows: list[dict[str, Any]], dataset: str
) -> tuple[list[str], list[str], list[list[Any]]]:
    """The models ranked on one dataset: word accuracy and 1 - NED in percent, and samples."""
    ranked = sorted(rows, key=lambda r: (-r["datasets"][dataset]["word_accuracy"], r["model"]))
    headers = ["Rank", "Model", "Word accuracy", "1 - NED", "Samples", "Board rank"]
    types = ["number", "markdown", "number", "number", "number", "number"]
    values = [
        [
            i,
            model_link(r),
            _pct(r["datasets"][dataset]["word_accuracy"]),
            _pct(r["datasets"][dataset].get("one_minus_ned")),
            r["datasets"][dataset]["n"],
            r["rank"],
        ]
        for i, r in enumerate(ranked, 1)
    ]
    return headers, types, values
