"""Release test of a board: rebuild it from the runs and compare it with the published board.

    python scripts/release_check.py catalog/boards/str.yaml --runs RUNS [--runs RUNS2]
                                    [--published DIR | --revision main] [--repo ORG/NAME]

Before a release, the board is built again with the new framework
version, from the same runs, and must give the same rows. The published board is a folder
(`--published`) or a revision of its results dataset on Hugging Face (`--revision`, default
`main`; the dataset is `tysirai/<NAME>-Leaderboard-results` unless `--repo` is given).

For every model, the rows are compared on what both builds hold: the run, the primary value,
the averages, the group averages and the scores of every dataset; the confidence interval and
the rank group too when both builds have them (`board-results/2`). A board published with
another rule for the rank groups or the intervals (its `statistics.method`) keeps them until its
next edition: they are then not compared, and the script says so. A missing or extra model,
or any difference, is printed and the script exits with 1; so is a published board that lists
a model twice. Rows are rebuilt into a temporary folder, which is
removed.

A results dataset exists only on Hugging Face, so this maintainer script calls huggingface_hub
directly, as `publish_space.py` does.

Built on: tysirai.runs.leaderboard, huggingface_hub.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

from tysirai.runs.leaderboard import build_board, load_board
from tysirai.runs.leaderboard.build import PROPORTION_NOTE, RANK_GROUPS, SHARED_NOTE
from tysirai.runs.store import RunStore

COMPARED = ("run", "primary", "average", "groups", "datasets", "ci", "rank_group")
"""Fields of a row that must not change; `ci` and `rank_group` only for a `board-results/2`
published board (a `board-results/1` board has no statistics)."""


def _rows(folder: Path) -> dict[str, dict[str, Any]]:
    """The published rows by model; a model listed twice is an error, not a match."""
    text = (folder / "results.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
    keys = [f"{r['model']}@{r['version']}" for r in rows]
    repeated = sorted({k for k in keys if keys.count(k) > 1})
    if repeated:
        raise SystemExit(f"the published board lists these models more than once: {repeated}")
    return dict(zip(keys, rows, strict=True))


def _published(args: argparse.Namespace, name: str) -> Path:
    if args.published:
        return Path(args.published)
    from huggingface_hub import snapshot_download

    repo = args.repo or f"tysirai/{name.upper()}-Leaderboard-results"
    return Path(
        snapshot_download(
            repo,
            repo_type="dataset",
            revision=args.revision,
            allow_patterns=["board.json", "results.jsonl"],
        )
    )


EMPTY_IMAGES = ("images_without_face", "predictions_without_face")
"""Counts of a detection dataset that rows published before them do not have (#964)."""


def _known(new: dict[str, Any], old: dict[str, Any]) -> dict[str, Any]:
    """The rebuilt row without the `EMPTY_IMAGES` counts that the published row lacks."""
    if "datasets" not in new:
        return new
    datasets = {
        name: {
            k: v
            for k, v in scores.items()
            if k not in EMPTY_IMAGES or k in old.get("datasets", {}).get(name, {})
        }
        for name, scores in new["datasets"].items()
    }
    return {**new, "datasets": datasets}


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) or isinstance(b, float):
        return (
            isinstance(a, (int, float))
            and isinstance(b, (int, float))
            and math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
        )
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _as_published(new: dict[str, Any], old: dict[str, Any]) -> dict[str, Any]:
    """The rebuilt `datasets` of a row without the curve `error_at_coverage` where the published
    row has none: it was published before the curve was added (#965)."""
    return {
        name: {
            k: v for k, v in scores.items() if k != "error_at_coverage" or k in old.get(name, {})
        }
        for name, scores in new.items()
    }


def compare(
    rebuilt: dict[str, dict[str, Any]],
    published: dict[str, dict[str, Any]],
    *,
    statistics: bool = True,
    groups: bool = True,
    intervals: bool = True,
) -> list[str]:
    """The differences between two boards, as lines; empty when they agree.

    `statistics` is false when the published board has no statistics (`board-results/1`); then
    `ci` and `rank_group` are not compared. Otherwise every row must have them. `groups` is
    false when it was built with another rule for `rank_group`, which is then not compared, and
    `intervals` the same for `ci`. The curve of a dataset is not compared when the published row
    does not have it.
    """
    problems = [f"{m}: not on the published board" for m in sorted(set(rebuilt) - set(published))]
    problems += [f"{m}: not rebuilt" for m in sorted(set(published) - set(rebuilt))]
    for model in sorted(set(rebuilt) & set(published)):
        old = published[model]
        new = _known(rebuilt[model], old)
        for key in COMPARED:
            if (key == "rank_group" and not groups) or (key == "ci" and not intervals):
                continue
            if key not in new or key not in old:
                if key in ("ci", "rank_group") and not statistics:
                    continue
                problems.append(f"{model}: {key} missing")
            elif not _same(
                _as_published(new[key], old[key]) if key == "datasets" else new[key], old[key]
            ):
                problems.append(f"{model}: {key} changed: {old[key]!r} -> {new[key]!r}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("spec", type=Path, help="board specification, e.g. catalog/boards/str.yaml")
    parser.add_argument("--runs", type=Path, action="append", required=True, help="run store")
    where = parser.add_mutually_exclusive_group()
    where.add_argument("--published", type=Path, help="folder of the published board")
    where.add_argument("--revision", default="main", help="revision of the results dataset")
    parser.add_argument(
        "--repo", help="results dataset (default tysirai/<NAME>-Leaderboard-results)"
    )
    args = parser.parse_args(argv)

    spec = load_board(args.spec)
    with tempfile.TemporaryDirectory() as tmp:
        report = build_board(spec, [RunStore(r) for r in args.runs], Path(tmp) / "board")
        rebuilt = {f"{r['model']}@{r['version']}": r for r in report.rows}
        made = json.loads((Path(tmp) / "board" / "board.json").read_text(encoding="utf-8"))
    folder = _published(args, spec.name)
    board = json.loads((folder / "board.json").read_text(encoding="utf-8"))
    statistics = board["schema"] != "board-results/1"
    method = (board.get("statistics") or {}).get("method", "")
    new = made["statistics"]["method"]
    # drawn once or not: the intervals and the groups change
    shared = (SHARED_NOTE in method) == (SHARED_NOTE in new)
    intervals = shared and (PROPORTION_NOTE in method) == (PROPORTION_NOTE in new)
    groups = RANK_GROUPS in method and shared
    if statistics and not groups:
        print("note: published with another rule for the rank groups; they are not compared")
    if statistics and not intervals:
        print("note: published with another rule for the intervals; they are not compared")
    problems = compare(
        rebuilt, _rows(folder), statistics=statistics, groups=groups, intervals=intervals
    )
    for line in problems:
        print(line)
    print(f"{len(rebuilt)} rows rebuilt, {len(problems)} differences")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
