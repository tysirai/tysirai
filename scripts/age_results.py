"""Tables of the age results, made from run directories, into `docs/packs/age/results.md`.

    python scripts/age_results.py --variant VARIANT --runs RUNS [--runs RUNS2] [--doc FILE]

Reads the complete runs of the age protocols (`age/...`) on the dataset variant `VARIANT`
(`release` for the official releases) in the run folders, names each run by its graph (the hash
of the graph document, matched with `catalog/configs/age/<name>/config.json`; a run of another
graph is left out), keeps the latest run of each model and protocol, of the newest version of
the protocol that has a run (a run on `@v1` is left out when another is on `@v2`), and writes
one table per protocol between the markers `<!-- age-tables:VARIANT:start -->` and
`<!-- age-tables:VARIANT:end -->` of the document. Each table gives the average over the test
sets of the protocol (the unweighted mean, as the protocol defines it), the samples scored, the
images without a face and the answers without a number, and the dataset variant of the runs.

Built on: tysirai (load_protocol, load_document, canonical_hash), json.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from tysirai.core.schema.graph import load_document
from tysirai.eval.protocol import load_protocol
from tysirai.runs.store import canonical_hash

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "catalog" / "configs" / "age"
ORDER = ["fg-net", "utkface", "agedb", "cacd", "appa-real"]
"""Datasets in the order of the document; real age first, then the age groups."""
TITLES = {
    "mae": "MAE",
    "cs@5": "CS@5 (%)",
    "class_accuracy": "Accuracy (%)",
    "one_off": "One-off (%)",
}


def graph_names() -> dict[str, str]:
    """Graph hash (as runs record it) to the model name, for the age configurations."""
    names = {}
    for path in sorted(CONFIGS.glob("*/config.json")):
        document = json.loads(load_document(path).to_json())
        names[canonical_hash(document)] = path.parent.name
    return names


def variant_of(record: dict) -> str:
    """The dataset variant of a run (`release` when the run names none)."""
    data = record["identity"].get("data") or [{}]
    return ", ".join(sorted({d.get("variant") or "release" for d in data}))


def latest_runs(
    folders: list[Path], names: dict[str, str], variant: str | None = None
) -> dict[tuple[str, str], dict]:
    """(protocol, model) to the latest complete run on `variant` (any when None)."""
    found: dict[tuple[str, str], dict] = {}
    for folder in folders:
        for path in sorted(folder.glob("*/run.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            protocol = record.get("protocol", "")
            name = names.get(record["identity"]["model"]["graph"])
            if record.get("status") != "complete" or not protocol.startswith("age/") or not name:
                continue
            if record["identity"].get("limit"):
                continue  # a run on a few samples only
            if variant is not None and variant_of(record) != variant:
                continue
            metrics = json.loads((path.parent / "metrics.json").read_text(encoding="utf-8"))
            key = (protocol, name)
            run = {"record": record, "metrics": metrics}
            if key not in found or record["finished"] > found[key]["record"]["finished"]:
                found[key] = run
    # one table per protocol name: runs of an older version (`@v1` next to `@v2`) are left out
    newest: dict[str, int] = {}
    for protocol, _ in found:
        name, _, version = protocol.partition("@v")
        newest[name] = max(newest.get(name, 0), int(version))

    def is_newest(protocol: str) -> bool:
        name, _, version = protocol.partition("@v")
        return int(version) == newest[name]

    return {key: run for key, run in found.items() if is_newest(key[0])}


def cell(metric: str, value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.2f}" if metric == "mae" else f"{100 * value:.2f}"


def table(protocol: str, runs: dict[str, dict]) -> list[str]:
    """The table of one protocol: a row per model, best first by the primary metric."""
    p = load_protocol(protocol)
    group = next(iter(p.groups))  # the age protocols have one group of test sets
    metrics = [m for m in p.metrics if m in TITLES]
    lower = p.primary == "mae"

    def primary(item: tuple[str, dict]) -> float:
        value = item[1]["metrics"]["averages"][group].get(p.primary)
        return float("inf") if value is None else (value if lower else -value)

    variants = sorted({variant_of(r["record"]) for r in runs.values()})
    if len(variants) > 1:
        # rows of one table must be comparable: never rank runs on different images together
        raise SystemExit(f"{protocol}: runs on several dataset variants ({', '.join(variants)})")
    lines = [
        f"### `{protocol}`: {p.title}",
        "",
        f"Dataset variant: {', '.join(f'`{v}`' for v in variants)}. "
        f"{len(p.datasets)} test set{'s' if len(p.datasets) > 1 else ''}; primary metric "
        f"{TITLES[p.primary]}.",
        "",
        "| Model | " + " | ".join(TITLES[m] for m in metrics) + " | Scored | No face | No number |",
        "|---|" + "---:|" * (len(metrics) + 3),
    ]
    for name, run in sorted(runs.items(), key=primary):
        avg = run["metrics"]["averages"][group]
        sets = run["metrics"]["datasets"].values()
        n, total = sum(d["n"] for d in sets), sum(d["total"] for d in sets)
        no_face, failures = sum(d["no_face"] for d in sets), sum(d["failures"] for d in sets)
        values = " | ".join(cell(m, avg.get(m)) for m in metrics)
        lines.append(f"| {name} | {values} | {n:,} of {total:,} | {no_face:,} | {failures:,} |")
    return [*lines, ""]


def render(found: dict[tuple[str, str], dict]) -> str:
    by_protocol: dict[str, dict[str, dict]] = {}
    for (protocol, name), run in found.items():
        by_protocol.setdefault(protocol, {})[name] = run

    def rank(protocol: str) -> tuple[int, int, str]:
        base = re.sub(r"(-groups)?@.*$", "", protocol.split("/", 1)[1])
        return (
            "-groups@" in protocol,
            ORDER.index(base) if base in ORDER else len(ORDER),
            protocol,
        )

    out = []
    for protocol in sorted(by_protocol, key=rank):
        out += table(protocol, by_protocol[protocol])
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--variant", required=True, help="dataset variant, e.g. release")
    parser.add_argument("--runs", action="append", required=True, help="a folder of runs")
    parser.add_argument("--doc", default=str(ROOT / "docs" / "packs" / "age" / "results.md"))
    args = parser.parse_args()
    found = latest_runs([Path(r) for r in args.runs], graph_names(), args.variant)
    if not found:
        raise SystemExit(f"no complete age run of a known age model on {args.variant}")
    start = f"<!-- age-tables:{args.variant}:start -->"
    end = f"<!-- age-tables:{args.variant}:end -->"
    doc = Path(args.doc)
    text = doc.read_text(encoding="utf-8")
    if text.count(start) != 1 or text.count(end) != 1:
        raise SystemExit(f"{doc}: expected one {start} and one {end}")
    head, rest = text.split(start)
    _, tail = rest.split(end)
    doc.write_bytes(f"{head}{start}\n\n{render(found)}\n{end}{tail}".encode())
    print(f"{doc}: {len(found)} runs, {len({p for p, _ in found})} protocols")


if __name__ == "__main__":
    main()
