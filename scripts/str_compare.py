"""Tabulate the runs of the STR models, and compare them with reference values.

    python scripts/str_compare.py [--reference FILE] [--markdown OUT]

The runs are read from the run store (`TYSIRAI_RUNS`): for each model of the STR board
(`catalog/boards/str.yaml`, at the version it pins), the latest complete run of `str/benchmark@v1`
without a limit. `--reference` is a YAML file of reference
word accuracies in percent, `{model: {dataset or group: value}}` (dataset and group names of
the protocol), for example the tables of a paper. With it, the script prints per model every
difference above 0.1 point and the number of samples it represents, and the table gives the
difference after each value. The table is printed as Markdown, or written to `--markdown OUT`.

Built on: the run store and the protocol.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from tysirai.eval.protocol import load_protocol
from tysirai.runs.leaderboard import load_board
from tysirai.runs.store import RunError, RunStore

PROTOCOL = "str/benchmark@v1"
BOARD = Path(__file__).parents[1] / "catalog" / "boards" / "str.yaml"


def latest_runs(store: RunStore, models: list[str]) -> dict[str, Any]:
    """The latest complete run without limit of each model (`org/name@version`) on the protocol.

    A run folder that cannot be read or does not match its record is reported and skipped.
    """
    runs: dict[str, Any] = {}
    for rid in store.ids():
        try:
            run = store.get(rid)
        except (RunError, OSError, ValueError) as exc:
            print(f"skipped {rid}: {exc}")
            continue
        if run is None or run.record["protocol"] != PROTOCOL or run.record["identity"]["limit"]:
            continue
        name = run.record["model"]["name"] or ""
        if name in models and (
            name not in runs or run.record["finished"] > runs[name].record["finished"]
        ):
            runs[name] = run
    return runs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    protocol = load_protocol(PROTOCOL)
    reference = yaml.safe_load(args.reference.read_text(encoding="utf-8")) if args.reference else {}
    models = load_board(BOARD).model_names
    runs = latest_runs(RunStore(), models)
    columns = [d.name for d in protocol.datasets] + [
        g for g, v in protocol.groups.items() if v.average
    ]
    lines = ["| Model | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for ref in models:
        model = ref.split("/", 1)[1].split("@")[0]  # the name of the tables and of --reference
        run = runs.get(ref)
        if run is None:
            print(f"{model}: no run")
            continue
        ours = {k: 100 * v["word_accuracy"] for k, v in run.metrics["datasets"].items()}
        ours |= {k: 100 * v["word_accuracy"] for k, v in run.metrics["averages"].items()}
        sizes = {k: v["n"] for k, v in run.metrics["datasets"].items()}
        ref = reference.get(model, {})
        cells, report, compared = [], [], 0
        for col in columns:
            value = ours[col]
            if col in ref:
                compared += 1
                diff = value - ref[col]
                cells.append(f"{value:.1f} ({diff:+.1f})")
                if abs(diff) > 0.1:
                    entry = f"{col} {diff:+.2f}"
                    if col in sizes:  # datasets only; a group average has no sample count
                        entry += f" ({round(diff / 100 * sizes[col]):+d} samples)"
                    report.append(entry)
            else:
                cells.append(f"{value:.1f}")
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
        if args.reference:
            summary = "; ".join(report) or ("all within 0.1" if compared else "no reference values")
            print(f"{model} ({run.id}): {summary}")
    table = "\n".join(lines) + "\n"
    if args.markdown:
        args.markdown.write_text(table, encoding="utf-8", newline="\n")
    else:
        print(table, end="")


if __name__ == "__main__":
    main()
