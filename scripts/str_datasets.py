"""Build the dataset cards of the STR catalog from `configs/str/datasets.yaml` and a copy.

The cards name only the official sources of the data. The copy each card is built from is a
Hugging Face dataset repository given in a separate file, `--mirrors` (`<name>: <org/repo>`),
which is not part of this repository. For each dataset, the script reads the copy at its current
commit: the SHA-256 of every parquet file (from the Hub), the split of each file (from its
name, `data/<split>-00000-of-00001*.parquet`) and the number of rows of each split (from the
parquet footers, without downloading the data). It checks these sizes against the sizes the
mirror declares in its README and against the sizes stated in the configuration (`expect`),
then writes `catalog/datasets/<name>/card.yaml`. The card describes the copy as a variant
known only by its files (no host, repository or revision), so a local copy can be recognized;
with `variant: false` in the configuration it describes no copy.

    python scripts/str_datasets.py --mirrors FILE [--check] [NAME ...]

`--check` builds the cards and compares them with the files in the catalog, without writing.
Exit status 1 if a size disagrees or a card differs.

Built on: huggingface_hub (HfApi, HfFileSystem), pyarrow.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, HfFileSystem

from tysirai.catalog.cards import CARD_FILE, DatasetCard

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "str" / "datasets.yaml"
CATALOG = ROOT / "catalog" / "datasets"
_FILE = re.compile(r"^data/(?P<split>[A-Za-z0-9_]+?)-\d{5}-of-\d{5}(?:-[0-9a-f]+)?\.parquet$")


def mirror_facts(api: HfApi, fs: HfFileSystem, repo: str) -> dict[str, Any]:
    """Revision, file checksums, files per split and rows per split of a mirror."""
    info = api.dataset_info(repo, files_metadata=True)
    files: dict[str, str] = {}
    splits: dict[str, list[str]] = defaultdict(list)
    for sib in info.siblings or []:
        match = _FILE.match(sib.rfilename)
        if not match:
            continue
        if sib.lfs is None:
            raise SystemExit(f"{repo}: {sib.rfilename} is not an LFS file; no SHA-256 on the Hub")
        files[sib.rfilename] = sib.lfs.sha256
        splits[match["split"]].append(sib.rfilename)
    rows: dict[str, int] = {}
    for split, names in splits.items():
        names.sort()
        total = 0
        for name in names:
            with fs.open(f"datasets/{repo}@{info.sha}/{name}", "rb") as handle:
                total += pq.ParquetFile(handle).metadata.num_rows
        rows[split] = total
    declared: dict[str, int] = {}
    card_data = info.card_data.to_dict() if info.card_data else {}
    dataset_info = card_data.get("dataset_info") or {}
    for entry in dataset_info if isinstance(dataset_info, list) else [dataset_info]:
        for split in entry.get("splits") or []:
            declared[split["name"]] = split["num_examples"]
    return {
        "revision": info.sha,
        "files": files,
        "splits": dict(splits),
        "rows": rows,
        "declared": declared,
    }


def build_card(name: str, entry: dict[str, Any], facts: dict[str, Any]) -> DatasetCard:
    """The card of one dataset from its configuration entry and the facts of its copy."""
    wanted = entry["splits"]
    missing = sorted(set(wanted) - set(facts["splits"]))
    if missing:
        raise SystemExit(f"{name}: splits {missing} are not in the copy")
    used = {split: facts["splits"][split] for split in wanted}
    files = {rel: facts["files"][rel] for names in used.values() for rel in names}
    splits = {split: {"size": facts["rows"][split], **(wanted[split] or {})} for split in wanted}
    return DatasetCard.parse(
        {
            "name": f"tysirai/{name}",
            "version": entry.get("version", "v1"),
            "title": entry["title"],
            "tasks": entry.get("tasks", ["str/recognition"]),
            "lineage": entry["lineage"],
            "license": entry["license"],
            "acquire": entry["acquire"],
            "governance": entry["governance"],
            "samples": {"id": "{split}/{row}", "media": {"image": "image"}},
            "layers": {
                "text": {"level": "sample", "type": "text.labels", "scheme": entry["scheme"]}
            },
            "splits": splits,
            "variants": {
                "parquet": {
                    "format": "parquet",
                    "columns": {"image": "image", "text": "text"},
                    "splits": used,
                    "files": files,
                }
            }
            if entry.get("variant", True)
            else {},
            **({"notes": entry["notes"]} if entry.get("notes") else {}),
        },
        source=f"{CONFIG.name}: {name}",
    )


def check_sizes(name: str, entry: dict[str, Any], facts: dict[str, Any]) -> list[str]:
    """Disagreements between the counted rows, the mirror README and `expect`."""
    problems = []
    for split in entry["splits"]:
        rows = facts["rows"][split]
        declared = facts["declared"].get(split)
        if declared is not None and declared != rows:
            problems.append(f"{name}.{split}: {rows} rows, the README of the copy says {declared}")
        expected = (entry.get("expect") or {}).get(split)
        if expected is not None and expected != rows:
            problems.append(f"{name}.{split}: {rows} rows, expected {expected}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("names", nargs="*", help="datasets to build (default: all)")
    parser.add_argument("--mirrors", type=Path, required=True, help="file: <name>: <org/repo>")
    parser.add_argument("--check", action="store_true", help="compare, do not write")
    args = parser.parse_args(argv)
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    if config.get("schema") != "str-datasets/1":
        raise SystemExit(f"{CONFIG}: expected schema str-datasets/1")
    entries = config["datasets"]
    unknown = sorted(set(args.names) - set(entries))
    if unknown:
        raise SystemExit(f"unknown datasets: {unknown}")
    mirrors = yaml.safe_load(args.mirrors.read_text(encoding="utf-8"))
    absent = sorted(set(args.names or entries) - set(mirrors))
    if absent:
        raise SystemExit(f"{args.mirrors.name}: no copy for {absent}")
    api, fs = HfApi(), HfFileSystem()
    status = 0
    for name in args.names or list(entries):
        entry = entries[name]
        facts = mirror_facts(api, fs, mirrors[name])
        problems = check_sizes(name, entry, facts)
        for problem in problems:
            print(f"SIZE {problem}")
        status |= bool(problems)
        card = build_card(name, entry, facts)
        target = CATALOG / name / CARD_FILE
        sizes = ", ".join(f"{k}={v.size}" for k, v in card.splits.items())
        if args.check:
            same = target.is_file() and target.read_text(encoding="utf-8") == card.to_yaml()
            print(f"{'ok  ' if same else 'DIFF'} {name}: {sizes}")
            status |= not same
        else:
            card.save(target.parent)
            print(f"wrote {name}: {sizes}")
    return status


if __name__ == "__main__":
    sys.exit(main())
