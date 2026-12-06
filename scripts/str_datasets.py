"""Build the dataset cards of the STR catalog from `catalog/configs/str/datasets.yaml` and a copy.

The cards name only the official sources of the data. The copy each card is built from is a
Hugging Face dataset repository given in a separate file, `--mirrors` (`<name>: <org/repo>`),
which is not part of this repository. For each dataset, the script reads the copy at its current
commit: the SHA-256 of every parquet file (from the Hub), the split of each file (from its
name, `data/<split>-00000-of-00001*.parquet`) and the number of rows of each split (from the
parquet footers, without downloading the data). It checks these sizes against the sizes the
mirror declares in its README and against the sizes stated in the configuration (`expect`),
then writes `catalog/datasets/<name>/card.yaml`. Every card is built and checked before any is
written, and a version is frozen: a card whose splits or files differ from the card of the same
version in the catalog is refused (raise `version` in the configuration). The card describes
the copy as a variant known only by its files (no host, repository or revision), so a local
copy can be recognized. With `variant: false` in the configuration the card describes no
copy, the copy is not read, and the configuration states the size of each split.

    python scripts/str_datasets.py --mirrors FILE [--check] [NAME ...]

`--check` builds the cards and compares them with the files in the catalog, without writing.
Exit status 1 if a check fails (nothing is written then) or a card differs.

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
CONFIG = ROOT / "catalog" / "configs" / "str" / "datasets.yaml"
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


def build_card(name: str, entry: dict[str, Any], facts: dict[str, Any] | None) -> DatasetCard:
    """The card of one dataset from its configuration entry and the facts of its copy.

    Without a copy (`variant: false`), every split of the configuration states its `size`.
    """
    wanted = entry["splits"]
    if facts is None:
        splits = {split: dict(wanted[split] or {}) for split in wanted}
        variants: dict[str, Any] = {}
    else:
        missing = sorted(set(wanted) - set(facts["splits"]))
        if missing:
            raise SystemExit(f"{name}: splits {missing} are not in the copy")
        used = {split: facts["splits"][split] for split in wanted}
        files = {rel: facts["files"][rel] for names in used.values() for rel in names}
        splits = {
            split: {"size": facts["rows"][split], **(wanted[split] or {})} for split in wanted
        }
        variants = {
            "parquet": {
                "format": "parquet",
                "columns": {"image": "image", "text": "text"},
                "splits": used,
                "files": files,
            }
        }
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
            "variants": variants,
            **({"notes": entry["notes"]} if entry.get("notes") else {}),
        },
        source=f"{CONFIG.name}: {name}",
    )


def check_sizes(name: str, entry: dict[str, Any], facts: dict[str, Any]) -> list[str]:
    """Disagreements between the counted rows, the README of the copy and `expect`."""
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


def check_frozen(card: DatasetCard, target: Path) -> list[str]:
    """A version is frozen: the same version must keep the same splits and files."""
    if not target.is_file():
        return []
    old = DatasetCard.load(target)
    if old.version != card.version:
        return []
    problems = []
    if old.splits != card.splits:
        problems.append(f"{card.short_name}: the splits changed under {card.version}")
    if old.variants != card.variants:
        problems.append(f"{card.short_name}: the files of the copy changed under {card.version}")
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
    names = args.names or list(entries)
    with_copy = [n for n in names if entries[n].get("variant", True)]
    mirrors = yaml.safe_load(args.mirrors.read_text(encoding="utf-8"))
    absent = sorted(set(with_copy) - set(mirrors))
    if absent:
        raise SystemExit(f"{args.mirrors.name}: no copy for {absent}")
    api, fs = HfApi(), HfFileSystem()
    problems: list[str] = []
    cards: list[DatasetCard] = []
    for name in names:  # build every card first; nothing is written if any check fails
        entry = entries[name]
        facts = mirror_facts(api, fs, mirrors[name]) if name in with_copy else None
        if facts is not None:
            problems += check_sizes(name, entry, facts)
        card = build_card(name, entry, facts)
        problems += check_frozen(card, CATALOG / name / CARD_FILE)
        cards.append(card)
    for problem in problems:
        print(f"FAIL {problem}")
    status = int(bool(problems))
    for card in cards:
        target = CATALOG / card.short_name / CARD_FILE
        sizes = ", ".join(f"{k}={v.size}" for k, v in card.splits.items())
        if args.check:
            # a card still written as dataset-card/1 is compared as read (migrated to /2)
            same = target.is_file() and (
                target.read_text(encoding="utf-8") == card.to_yaml()
                or DatasetCard.load(target) == card
            )
            print(f"{'ok  ' if same else 'DIFF'} {card.short_name}: {sizes}")
            status |= not same
        elif not problems:
            card.save(target.parent)
            print(f"wrote {card.short_name}: {sizes}")
    if problems and not args.check:
        print("nothing written")
    return status


if __name__ == "__main__":
    sys.exit(main())
