"""Write the manifest of a local copy of a dataset: one row per file, `split, path, sha256`.

The manifest describes a variant of a dataset card (`dataset-card/2`) whose files are many, such
as a folder of images. It holds file names and SHA-256 only, never image content. Run it on a
copy of the official release, not on a copy cropped or renamed by another pipeline.

Standard library only, so it runs where the data is, without installing tysirai:

    python make_manifest.py ROOT --out aligned.tsv --split all='UTKFace/*.jpg'
    python make_manifest.py ROOT --out release.tsv --split train='train/*' \
        --split valid='valid/*' --split test='test/*' --other 'gt_*.csv'

`--split NAME=GLOB` gives the files of a split, in path order; a file matched by two splits is
an error. `--assign FILE` gives the split of each file from a table, one `KEY<tab>SPLIT` per
line, where KEY is the end of the path (the file name, or `folder/file`; a path that differs
from one key only in case, spaces or a broken JPEG suffix such as `.pg` gets its split): for
example the folders of a cross-validation split (`python -m tysirai.packs.age.labels AgeDB`).
`--other GLOB` adds files of no split, such as annotation files. Globs are matched against the path
relative to ROOT, with `/` as separator. The script prints the SHA-256 of the manifest, for the
card, and the number of files of each split.

    python make_manifest.py ROOT --out agedb.tsv --assign agedb-splits.tsv
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import re
import sys
from pathlib import Path

HEADER = "split\tpath\tsha256"


def fold(name: str) -> str:
    """A name without case and spaces, its JPEG suffix written `.jpg` (as `read_labels`)."""
    return re.sub(r"\.(jpe?g|pg)$", ".jpg", "".join(name.casefold().split()))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest(
    root: Path,
    splits: list[tuple[str, str]],
    other: list[str],
    out: Path | None = None,
    assign: dict[str, str] | None = None,
) -> list[tuple[str, str]]:
    """`(split, path)` of every matched file, splits in the given order, paths sorted.

    `assign` maps the end of a path (file name or `folder/file`) to its split; those files
    follow the glob splits, in split then path order. `out`, the manifest being written, is
    never one of the files, even inside `root`.
    """
    skip = None if out is None else out.resolve()
    paths = sorted(
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and p.resolve() != skip
    )
    rows: list[tuple[str, str]] = []
    owner: dict[str, str] = {}
    for name, pattern in splits:
        for rel in paths:
            if fnmatch.fnmatchcase(rel, pattern):
                if rel in owner:
                    raise SystemExit(f"{rel} is in the splits {owner[rel]!r} and {name!r}")
                owner[rel] = name
                rows.append((name, rel))
    if assign:
        depths = sorted({key.count("/") + 1 for key in assign})
        folded: dict[str, str | None] = {}  # folded key to its key, if only one key folds to it
        for key in assign:
            folded[fold(key)] = None if fold(key) in folded else key
        found: dict[str, list[str]] = {}
        for rel in paths:
            ends = ["/".join(rel.split("/")[-d:]) for d in depths]
            hits = {assign[k] for k in ends if k in assign}
            if not hits:  # a release name that differs in case, spaces or a broken JPEG suffix
                loose = [folded.get(fold(k)) for k in ends]
                hits = {assign[k] for k in loose if k is not None}
            if len(hits) > 1:
                raise SystemExit(f"{rel} is assigned to the splits {sorted(hits)}")
            if hits:
                name = hits.pop()
                if rel in owner:
                    raise SystemExit(f"{rel} is in the splits {owner[rel]!r} and {name!r}")
                owner[rel] = name
                found.setdefault(name, []).append(rel)
        if not found:
            raise SystemExit("--assign: no file matches a key of the table")
        for name in sorted(found):
            rows += [(name, rel) for rel in found[name]]
            splits.append((name, "--assign"))
    for pattern in other:  # a file matched by several patterns is listed once
        for rel in paths:
            if fnmatch.fnmatchcase(rel, pattern) and rel not in owner:
                owner[rel] = ""
                rows.append(("", rel))
    for name, pattern in splits:
        if not any(n == name for n, _ in rows):
            raise SystemExit(f"split {name!r}: no file matches {pattern!r}")
    if any("\t" in rel or "\n" in rel for _, rel in rows):
        raise SystemExit("a path holds a tab or a line break")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", action="append", default=[], metavar="NAME=GLOB")
    parser.add_argument("--other", action="append", default=[], metavar="GLOB")
    parser.add_argument("--assign", type=Path, metavar="FILE", help="KEY<tab>SPLIT per line")
    args = parser.parse_args(argv)
    splits = []
    for item in args.split:
        name, sep, pattern = item.partition("=")
        if not sep or not name or not pattern:
            parser.error(f"--split expects NAME=GLOB, got {item!r}")
        splits.append((name, pattern))
    assign = None
    if args.assign is not None:
        assign = {}
        for line in args.assign.read_text(encoding="utf-8").splitlines():
            key, sep, split = line.partition("	")
            if not sep or not key or not split or key in assign:
                parser.error(f"--assign: expected one KEY<tab>SPLIT per key, got {line!r}")
            assign[key] = split
    if not splits and not assign:
        parser.error("give at least one --split or --assign")
    rows = manifest(args.root, splits, args.other, args.out, assign)
    lines = [HEADER] + [f"{s}\t{rel}\t{sha256(args.root / rel)}" for s, rel in rows]
    text = "\n".join(lines) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")
    counts: dict[str, int] = {}
    for s, _ in rows:
        counts[s or "(no split)"] = counts.get(s or "(no split)", 0) + 1
    print(f"manifest sha256: {hashlib.sha256(text.encode()).hexdigest()}")
    for s, n in counts.items():
        print(f"{s}: {n} files")
    return 0


if __name__ == "__main__":
    sys.exit(main())
