"""Tabulate the runs of the STR models, and compare them with reference values.

    python scripts/str_compare.py [--reference FILE] [--markdown OUT]

The runs are read from the run store (`TYSIRAI_RUNS`): for each model of `MODELS`, the latest
complete run of `str/benchmark@v1` without a limit. `--reference` is a YAML file of reference
word accuracies in percent, `{model: {dataset or group: value}}` (dataset and group names of
the protocol), for example the tables of a paper. With it, the script prints per model every
difference above 0.1 point and the number of samples it represents, and the table gives the
difference after each value. With `--markdown` it writes the table as Markdown.

Built on: the run store and the protocol.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml

from tysirai.eval.protocol import load_protocol
from tysirai.runs.store import RunStore

PROTOCOL = "str/benchmark@v1"
MODELS = [
    "VGG-CTC-STR",
    "CRNN-STR",
    "VGG-BiLSTM-CTC-STR",
    "ResNet-CTC-STR",
    "ResNet-TEncoder-SRN-STR",
    "TPS-ResNet-BiLSTM-CTC-STR",
    "TPS-ResNet-BiLSTM-Attn-STR",
    "TPS-ResNet-BiLSTM-Attn-CS-STR",
    "MORAN-STR",
    "DAN-STR",
]


def latest_runs(store: RunStore) -> dict[str, Any]:
    """The latest complete run without limit of each model on the protocol."""
    runs: dict[str, Any] = {}
    for rid in store.ids():
        run = store.get(rid)
        if run is None or run.record["protocol"] != PROTOCOL or run.record["identity"]["limit"]:
            continue
        name = (run.record["model"]["name"] or "").removeprefix("tysirai/").removesuffix("@v1")
        if name in MODELS and (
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
    runs = latest_runs(RunStore())
    columns = [d.name for d in protocol.datasets] + [
        g for g, v in protocol.groups.items() if v.average
    ]
    lines = ["| Model | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    for model in MODELS:
        run = runs.get(model)
        if run is None:
            print(f"{model}: no run")
            continue
        ours = {k: 100 * v["word_accuracy"] for k, v in run.metrics["datasets"].items()}
        ours |= {k: 100 * v["word_accuracy"] for k, v in run.metrics["averages"].items()}
        sizes = {k: v["n"] for k, v in run.metrics["datasets"].items()}
        ref = reference.get(model, {})
        cells, report = [], []
        for col in columns:
            value = ours[col]
            if col in ref:
                diff = value - ref[col]
                cells.append(f"{value:.1f} ({diff:+.1f})")
                if col in sizes and abs(diff) > 0.1:
                    samples = round(diff / 100 * sizes[col])
                    report.append(f"{col} {diff:+.2f} ({samples:+d} samples)")
            else:
                cells.append(f"{value:.1f}")
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
        if args.reference:
            print(f"{model} ({run.id}): " + ("; ".join(report) or "all within 0.1"))
    if args.markdown:
        args.markdown.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
