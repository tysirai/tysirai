"""Compare the VLM runs of the STR board with the predictions of the DTR study, sample by sample.

    python scripts/str_vlm_dtr.py --runs RUNS --dtr DIR [--markdown]

`DIR` holds DTR's prediction files `vlm_predictions_<model>.jsonl` (one line per sample:
`dataset`, `index`, `prediction`), where `<model>` is the last part of the repository id of
`catalog/configs/str/vlms.yaml`. For each VLM of `catalog/boards/str.yaml`, the run of its pinned
version on `str/benchmark@v1` is read from the run store and its predictions are compared with
DTR's, in dataset order:

- identical: the prediction strings are equal;
- same result: both are right or both are wrong under the protocol (word accuracy);
- the mean word accuracy over the 17 averaged datasets of the run and of DTR's predictions,
  both scored by the protocol, so the difference is due to the predictions only.

Paths are read from the arguments and never printed.

Built on: tysirai (run store, protocol), pyyaml.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from tysirai.eval.protocol import load_protocol
from tysirai.runs.leaderboard import load_board
from tysirai.runs.store import RunError, RunStore

ROOT = Path(__file__).resolve().parents[1]


def dtr_name(dataset: str) -> str:
    """DTR's name of a dataset of `str/benchmark@v1` (`curve` is `U14M-curve`)."""
    classic = {"IIIT5K", "SVT", "IC03", "IC13", "IC15", "SVTP", "CUTE80", "SVHN"}
    if dataset in classic | {"COCO-Text-V2", "TextZoom"}:
        return dataset
    return "U14M-" + dataset.replace("-", "_")


def dtr_predictions(path: Path) -> dict[str, list[str]]:
    by_dataset: dict[str, dict[int, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            by_dataset.setdefault(row["dataset"], {})[int(row["index"])] = row["prediction"]
    return {name: [rows[i] for i in sorted(rows)] for name, rows in by_dataset.items()}


def compare(run: Any, dtr: dict[str, list[str]], protocol: Any) -> dict[str, Any]:
    from tysirai.eval.metrics.text import normalize, word_correct

    norm = protocol.normalization
    total = identical = same = 0
    ours_acc, dtr_acc = [], []
    for entry in protocol.datasets:
        records = run.predictions(entry.name)
        theirs = dtr[dtr_name(entry.name)]
        if len(theirs) != len(records):
            raise SystemExit(f"{entry.name}: {len(records)} predictions, DTR has {len(theirs)}")
        labels = [entry.label_map.get(r["label"], r["label"]) for r in records]

        def right(text: str, label: str) -> bool:
            def n(s: str) -> str:
                return normalize(s, lowercase=norm.lowercase, keep=norm.keep)

            return word_correct(n(text), n(label))

        ours = [right(r["prediction"], t) for r, t in zip(records, labels, strict=True)]
        theirs_ok = [right(p, t) for p, t in zip(theirs, labels, strict=True)]
        total += len(records)
        identical += sum(r["prediction"] == p for r, p in zip(records, theirs, strict=True))
        same += sum(a == b for a, b in zip(ours, theirs_ok, strict=True))
        if protocol.groups[entry.group].average:
            ours_acc.append(sum(ours) / len(ours))
            dtr_acc.append(sum(theirs_ok) / len(theirs_ok))
    return {
        "samples": total,
        "identical": identical / total,
        "same_result": same / total,
        "ours": sum(ours_acc) / len(ours_acc),
        "dtr": sum(dtr_acc) / len(dtr_acc),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--runs", type=Path, required=True, help="run store")
    parser.add_argument("--dtr", type=Path, required=True, help="folder of DTR's predictions")
    parser.add_argument("--markdown", action="store_true", help="a Markdown table")
    options = parser.parse_args()

    vlms = yaml.safe_load((ROOT / "catalog/configs/str/vlms.yaml").read_text(encoding="utf-8"))[
        "models"
    ]
    pinned = {
        m.split("@")[0].split("/")[1]: m
        for m in load_board(ROOT / "catalog/boards/str.yaml").model_names
    }
    protocol = load_protocol("str/benchmark@v1")
    store = RunStore(options.runs)
    runs = []
    for rid in store.ids():
        try:
            runs.append(store.get(rid))
        except (RunError, OSError, ValueError) as exc:  # a broken folder must not stop the rest
            print(f"skipped {rid}: {type(exc).__name__}")
    rows = []
    for name, spec in vlms.items():
        model = pinned[name]
        found = [
            r for r in runs
            if r is not None and (r.record.get("model") or {}).get("name") == model
            and r.record.get("protocol") == protocol.ref and not r.record["identity"].get("limit")
        ]  # fmt: skip
        if not found:
            print(f"{model}: no complete run")
            continue
        path = options.dtr / f"vlm_predictions_{spec['repository'].split('/')[1]}.jsonl"
        latest = max(found, key=lambda r: r.record["finished"])  # as str_compare.py
        result = compare(latest, dtr_predictions(path), protocol)
        rows.append((model, result))
    if options.markdown:
        print("| Model | Samples | Identical | Same result | Ours | DTR | Difference |")
        print("|---|---:|---:|---:|---:|---:|---:|")
    for model, r in rows:
        cells = [model, str(r["samples"])]
        cells += [f"{100 * r[k]:.2f}" for k in ("identical", "same_result", "ours", "dtr")]
        cells.append(f"{100 * (r['ours'] - r['dtr']):+.2f}")
        print("| " + " | ".join(cells) + " |" if options.markdown else "  ".join(cells))


if __name__ == "__main__":
    main()
