"""Per-sample views of a text board (#423, piece 3): what the board Space shows besides the rows.

    python scripts/sample_views.py RESULTS [--hardest 20] [--out RESULTS/samples.json]

RESULTS is a local copy of the results dataset of the board (`board.json`, `results.jsonl` and
`predictions/<model>/<version>/<dataset>.jsonl`). The labels come from the local copies of the
datasets (`tysirai data scan`): each prediction is scored again as the protocol scores it.
The output holds no label and no image, only what is derived from them:

1. per dataset: how many of the ranked models read each sample right (a histogram), and up to
   `--hardest` samples that no model reads right, with the prediction of each model (the
   predictions are published already). Only samples that no model reads are listed: with one
   right reading among the predictions shown, the label could be told from them;
2. per model: the errors of every dataset by type, from the normalized texts: `empty` (nothing
   read), `one_character` (edit distance 1), `shorter` and `longer` (more than one character
   wrong, with fewer or more characters than the label), `other`.

Every test set of the protocol needs a complete local copy, or the script stops: the views
cover all of them or none. The rows are the models of `results.jsonl`, in rank order. Needs the
`data` and `text` extras (`pip install "tysirai[data,text]"`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

TYPES = ["empty", "one_character", "shorter", "longer", "other"]


def error_type(prediction: str, label: str) -> str:
    """The type of a wrong reading, on normalized texts."""
    from rapidfuzz.distance import Levenshtein

    if not prediction:
        return "empty"
    if Levenshtein.distance(prediction, label) == 1:
        return "one_character"
    if len(prediction) != len(label):
        return "shorter" if len(prediction) < len(label) else "longer"
    return "other"


def views(
    models: list[str],
    entries: dict[str, list[tuple[str, dict[str, str], dict[str, bool], dict[str, str]]]],
    hardest: int,
) -> dict[str, Any]:
    """The views from, per dataset, `(sample_id, label, {model: right}, {model: prediction})`
    tuples; `label` here is the normalized label, used for the error types only."""
    out: dict[str, Any] = {"models": models, "datasets": {}, "errors": {}}
    errors = {m: Counter() for m in models}
    for name, rows in entries.items():
        counts = Counter()
        ranked = []
        for sample_id, label, right, predicted in rows:
            k = sum(right[m] for m in models)
            counts[k] += 1
            ranked.append((k, sample_id, predicted))
            for m in models:
                if not right[m]:
                    errors[m][error_type(predicted[m]["normalized"], label)] += 1
        ranked = sorted(r for r in ranked if r[0] == 0)  # by sample id
        out["datasets"][name] = {
            "n": len(rows),
            "right": [counts.get(k, 0) for k in range(len(models) + 1)],
            "hardest": [
                {"sample_id": sid, "right": k, "predictions": {m: p[m]["text"] for m in models}}
                for k, sid, p in ranked[:hardest]
            ],
        }
    out["errors"] = {m: {t: errors[m].get(t, 0) for t in TYPES} for m in models}
    return out


def main() -> int:
    from tysirai.catalog.scanner import Registry
    from tysirai.data.loaders import DataNotFoundError, read_split, resolve_split
    from tysirai.eval.metrics.text import normalize
    from tysirai.eval.protocol import load_protocol

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--hardest", type=int, default=20)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.hardest < 0:
        parser.error("--hardest must be 0 or more")
    board = json.loads((args.results / "board.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (args.results / "results.jsonl").open(encoding="utf-8")]
    rows = [r for r in rows if r.get("rank") is not None]
    rows.sort(key=lambda r: r["rank"])
    models = [f"{r['model']}@{r['version']}" for r in rows]
    protocol = load_protocol(board["protocol"]["ref"])
    if not protocol.text:
        raise SystemExit(f"{protocol.ref}: a text protocol is needed")
    norm = protocol.normalization
    registry = Registry()
    entries = {}
    for entry in protocol.datasets:
        splits = entry.split if isinstance(entry.split, list) else [entry.split]
        try:
            srcs = [resolve_split(entry.dataset, s, registry=registry) for s in splits]
        except DataNotFoundError:
            raise SystemExit(f"{entry.name}: no local copy (tysirai data scan)") from None
        labels: dict[str, str] = {}
        for src in srcs:
            table = read_split(src, registry)
            labels.update(zip(table["sample_id"], table[protocol.target], strict=True))
        predicted: dict[str, dict[str, dict[str, Any]]] = {sid: {} for sid in labels}
        right: dict[str, dict[str, bool]] = {sid: {} for sid in labels}
        for row, model in zip(rows, models, strict=True):
            file = args.results / "predictions" / row["model"] / row["version"]
            file = file / f"{entry.name}.jsonl"
            if not file.resolve().is_relative_to(args.results.resolve()):
                raise SystemExit(f"{model}: a path outside {args.results}")
            records = [json.loads(line) for line in file.open(encoding="utf-8")]
            ids = [r["sample_id"] for r in records]
            if sorted(ids) != sorted(labels):
                raise SystemExit(f"{model} {entry.name}: other samples than the copy")
            texts = [r["prediction"] for r in records]
            scores = protocol.score(entry, texts, [labels[s] for s in ids])
            for sid, text, ok in zip(ids, texts, scores.correct, strict=True):
                right[sid][model] = bool(ok)
                shown = normalize(text, lowercase=norm.lowercase, keep=norm.keep)
                predicted[sid][model] = {"text": text, "normalized": shown}
        entries[entry.name] = [
            (
                sid,
                normalize(entry.label_map.get(lab, lab), lowercase=norm.lowercase, keep=norm.keep),
                right[sid],
                predicted[sid],
            )
            for sid, lab in labels.items()
        ]
    result = views(models, entries, args.hardest)
    result["protocol"] = board["protocol"]
    out = args.out or args.results / "samples.json"
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    print(f"written: {out} ({len(entries)} datasets, {len(models)} models)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
