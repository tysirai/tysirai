"""A validation split of the HUST-LBEW training clips, grouped by shot and stratified by class.

The training split of HUST-LBEW (span 13, `train`, and span 10, `train_10`) is cut into
`train-sub` and `val`. A sample id is the `path` of a clip (`training/blink/114/13/you`:
split, class, index, span, eye), and a shot is `<class>/<index>`: both eyes of a shot, and the
same shot in both spans, fall on the same side. The validation shots are drawn per class with
a fixed seed, a share `fraction` of the shots of that class, from the shots of both spans
together. Rows whose eye is not `zuo` or `you` are left out, as the reference loader does.

The packs have no movie identity, so the split is not subject-disjoint.

    python scripts/blink_validation_split.py train.parquet train_10.parquet --out splits/ \\
        --fraction 0.15 --seed 0

`--draw paper` draws as the BlinkVideoMAE paper did: one `random.Random(seed)` shuffles the
shots of each class in turn (non-blink, then blink), each list sorted as text first, and the ids
are written in the order of the parquet file. With `--fraction 0.15 --seed 0` on the `train`
and `train_10` files of revision 06c18c9 of Bekhouche/HUST-LBEW it gives the files of the paper
(#373): `span13/val.txt` 128 clips, SHA-256 711ed3b0036bcc7e..., `span13/train-sub.txt` 733,
425a0b3266cc8c3b..., `span10/val.txt` 128, c4640c499d8ca556..., `span10/train-sub.txt` 728,
ebec69b97daf5d84.... The default draw (`numpy`) uses a numpy generator and sorted ids.

The script writes one sample id per line (`<span>/train-sub.txt`, `<span>/val.txt`, the
format of the benchmark files of the catalog) and `summary.json` with the counts and the
SHA-256 of each file. The `--out` folder must be new or empty.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

CLASSES = {"blink": 1, "unblink": 0}
EYES = ("zuo", "you")


def read(path: Path) -> list[dict]:
    """The clips of one parquet split: path, label, eye, shot; refuses inconsistent rows."""
    rows = pq.read_table(path, columns=["path", "label", "eye"]).to_pylist()
    ids = [r["path"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path.name}: repeated paths")
    out = []
    for r in rows:
        if r["eye"] not in EYES:
            continue  # the reference loader drops these rows
        parts = r["path"].split("/")
        if len(parts) != 5 or parts[1] not in CLASSES or parts[4] != r["eye"]:
            raise ValueError(f"{path.name}: unexpected path {r['path']!r}")
        if CLASSES[parts[1]] != r["label"]:
            raise ValueError(f"{path.name}: {r['path']!r} has label {r['label']}")
        out.append({**r, "span": parts[3], "shot": f"{parts[1]}/{parts[2]}"})
    return out


def choose(shots: dict[str, int], fraction: float, seed: int) -> set[str]:
    """`fraction` of the shots of each class (rounded), drawn with `seed`."""
    rng = np.random.default_rng(seed)
    chosen: set[str] = set()
    for label in sorted(set(shots.values())):
        of_class = sorted(s for s, lab in shots.items() if lab == label)
        n = round(fraction * len(of_class))
        chosen |= {of_class[i] for i in rng.permutation(len(of_class))[:n]}
    return chosen


def choose_paper(shots: dict[str, int], fraction: float, seed: int) -> set[str]:
    """As `choose`, with the draw of the paper: one `random.Random(seed)` for all classes."""
    rng = random.Random(seed)
    chosen: set[str] = set()
    for label in sorted(set(shots.values())):
        of_class = sorted(s for s, lab in shots.items() if lab == label)
        rng.shuffle(of_class)
        chosen |= set(of_class[: round(fraction * len(of_class))])
    return chosen


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("parquet", nargs="+", type=Path, help="train and train_10 parquet files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draw", choices=("numpy", "paper"), default="numpy")
    args = parser.parse_args()
    if not 0 < args.fraction < 1:
        raise SystemExit("--fraction must be between 0 and 1")
    args.out.mkdir(parents=True, exist_ok=True)
    lock = args.out / ".writing"  # one run per folder: the lock is created exclusively
    try:
        lock.open("x").close()
    except FileExistsError:
        raise SystemExit(f"another run writes into {args.out}") from None
    try:
        if any(p != lock for p in args.out.iterdir()):  # never replace a verified set in part
            raise SystemExit(f"{args.out} is not empty: give a new folder")
        write(args)
    finally:
        lock.unlink()
        with contextlib.suppress(OSError):  # a refused run leaves no empty folder
            args.out.rmdir()


def write(args: argparse.Namespace) -> None:
    """Draw the shots and write the split files and the summary into `args.out`."""
    splits = {p: read(p) for p in args.parquet}
    shots = {r["shot"]: r["label"] for rows in splits.values() for r in rows}
    draw = choose_paper if args.draw == "paper" else choose
    val_shots = draw(shots, args.fraction, args.seed)
    summary: dict = {
        "fraction": args.fraction,
        "seed": args.seed,
        "draw": args.draw,
        "shots": len(shots),
        "val_shots": len(val_shots),
        "val_shots_by_class": dict(Counter(shots[s] for s in sorted(val_shots))),
        "sources": {},
    }
    span_of: dict[Path, int] = {}
    for path, rows in splits.items():  # checked before any file is written
        spans = {r["span"] for r in rows}
        if len(spans) != 1:
            raise ValueError(f"{path}: several spans {sorted(spans)}")
        span_of[path] = spans.pop()
    repeated = sorted({s for s in span_of.values() if list(span_of.values()).count(s) > 1})
    if repeated:
        raise ValueError(f"spans {repeated} come from several inputs; give one file per span")
    for path, rows in splits.items():  # a benchmark part holds at least one sample
        drawn = sum(r["shot"] in val_shots for r in rows)
        if not 0 < drawn < len(rows):
            raise ValueError(f"{path}: --fraction {args.fraction} leaves a part of it empty")
    for path, rows in splits.items():
        folder = args.out / f"span{span_of[path]}"
        folder.mkdir(parents=True, exist_ok=True)
        entry: dict = {"file": path.name, "sha256": sha256(path), "clips": len(rows)}
        for part, keep in (("train-sub", False), ("val", True)):
            ids = [r["path"] for r in rows if (r["shot"] in val_shots) == keep]
            if args.draw == "numpy":
                ids.sort()
            target = folder / f"{part}.txt"
            target.write_text("".join(f"{i}\n" for i in ids), encoding="utf-8", newline="\n")
            labels = Counter(r["label"] for r in rows if (r["shot"] in val_shots) == keep)
            entry[part] = {
                "file": f"{folder.name}/{target.name}",
                "sha256": sha256(target),
                "size": len(ids),
                "blink": labels[1],
                "non_blink": labels[0],
            }
        summary["sources"][folder.name] = entry  # one input per span: a unique key
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
