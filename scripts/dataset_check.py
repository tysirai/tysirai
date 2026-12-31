"""Compare a variant of a dataset card with the original files, for its `check.yaml` (#1012).

    python scripts/dataset_check.py CIFAR-10 release --originals FOLDER --copy FOLDER \
        --out check.yaml --page samples.html

`--originals` has the files as released, `--copy` the variant that the loader reads. The steps of
`tysirai.catalog.checks` made here are the files, the number of samples, what `load_dataset` gives
for each medium, and the labels of each layer. The other side of the comparison is a reader in this
file (`READERS`), written from the description of the dataset and without the loader, the makers and
the label readers of TysirAI, so that one error cannot be in both.

The dataset is the name of a card, or with its version (`APPA-REAL@v1`) an earlier one. The variant
of a card of the format 3 is `files`, or the name of an alternative; `--copy` is then a folder that
also has the official files that the alternative needs.

Every label is compared. The content is compared for every sample of a split of up to 100,000, else
for 10,000 random ones (`--seed`). With a difference nothing is written until `--issue` gives the
number of its issue.

A sample without a label or a file on both sides is counted as `missing`; on one side only, it is a
difference.

A copy with several media also needs the step `same_moment`, and a card with a calibration may have
its step. They are not written yet and come with the first such dataset (#1021): `same_moment` is
`not_run` until then.

`--page` writes 20 random samples with their labels, as the loader gives them, to an HTML file for
the last step, which a person does. The page holds samples of the dataset: it is not published.

Built on: numpy, pillow, tysirai.data.loaders (the side that is checked), tysirai.catalog.checks.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import hashlib
import html
import io
import re
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

import tysirai
from tysirai.catalog.cards import DatasetCard, Layer, card_folder
from tysirai.catalog.checks import _ROUNDING, ALL_UP_TO, AT_RANDOM, Check, CheckFile, copy_hash
from tysirai.catalog.scanner import Registry, scan
from tysirai.data.loaders import load_dataset

ROOT = Path(__file__).resolve().parents[1]
SHOWN = 20


@dataclass(frozen=True)
class File:
    """An original file; `md5` when the official page gives it."""

    name: str
    url: str | None = None
    md5: str | None = None


@dataclass
class Split:
    """A split as the reader of this script finds it, in the order of the rows of the card or with
    the sample ids."""

    labels: Mapping[str, Sequence[Any]]
    """Layer to one label per sample, None where the original has none."""
    content: Callable[[int], Mapping[str, np.ndarray | None]]
    """Row to its media, each as an array, None where the original has no file."""
    ids: Sequence[str] | None = None
    """The sample id of each row, for a card without an order of the rows, such as a folder tree."""


@dataclass
class Original:
    splits: dict[str, Split]
    names: dict[str, list[str]] = field(default_factory=dict)
    """Layer to its class names in the order of the numbers, from the original files."""


@dataclass(frozen=True)
class Reader:
    files: tuple[File, ...]
    read: Callable[[Path], Original]
    note: str | None = None


def _cifar10(folder: Path) -> Original:
    """Records of 3,073 bytes: the label, then the red, green and blue plane of 32 x 32."""
    parts = {}
    with tarfile.open(folder / "cifar-10-binary.tar.gz") as tar:
        for member in tar:
            if member.isfile() and (file := tar.extractfile(member)) is not None:
                parts[Path(member.name).name] = file.read()

    def split(names: list[str]) -> Split:
        rows = np.frombuffer(b"".join(parts[n] for n in names), np.uint8).reshape(-1, 3073)
        return Split(
            {"label": rows[:, 0].tolist()},
            lambda i: {"image": rows[i, 1:].reshape(3, 32, 32).transpose(1, 2, 0)},
        )

    return Original(
        {
            "train": split([f"data_batch_{i}.bin" for i in (4, 3, 2, 5, 1)]),
            "test": split(["test_batch.bin"]),
        },
        {"label": parts["batches.meta.txt"].decode().split()},
    )


# by the version, since another one can have other splits; with `#name` that of an alternative
READERS = {
    "tysirai/CIFAR-10@v1": Reader(
        (
            File(
                "cifar-10-binary.tar.gz",
                "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz",
                "c32a1d4ab5d03f1284b67883e8d87530",
            ),
        ),
        _cifar10,
        "The training rows are compared in the order data_batch_4, 3, 2, 5, 1 of the card.",
    ),
}


def _digest(path: Path, name: str) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, name).hexdigest()


def _absent(value: Any) -> bool:
    return value is None or (isinstance(value, float) and value != value)


def _array(value: Any) -> np.ndarray:
    return np.asarray(value)  # an image as it is stored: no conversion of its mode


def difference(ours: np.ndarray, theirs: np.ndarray) -> float | None:
    """The largest difference of a value, 0 when equal; None when there is no such number: another
    shape or type, two texts, or a value that is missing on one side."""
    if ours.shape != theirs.shape or ours.dtype != theirs.dtype:
        return None
    if np.array_equal(ours, theirs, equal_nan=ours.dtype.kind == "f"):
        return 0.0
    if ours.dtype.kind not in "biuf":
        return None
    gap = float(np.abs(ours.astype(np.float64) - theirs.astype(np.float64)).max())
    return gap if gap > 0 else None  # NaN on one side, or integers too large for a float


def _names(layer: Layer, names: Sequence[str]) -> bool:
    """Whether the card gives the classes `names`, all of them and in this order."""
    if layer.values:
        numbered = all(key.isdigit() for key in layer.values)
        keys = sorted(layer.values, key=int) if numbered else layer.values
        return [layer.values[key] for key in keys] == list(names)
    listed = re.escape(", ".join(names))
    said = " ".join(layer.scheme.split())
    return re.search(rf"(?<![\w-])(?<!, ){listed}(?![\w-]|, ?\w)", said) is not None


def contents(card: DatasetCard, variant: str) -> tuple[list[str], list[str], list[str]]:
    """The media, the layers and the splits of a copy: a variant, `files` or an alternative."""
    if variant in card.variants:
        spec = card.variants[variant]
        fields = [[n for n in names if n not in spec.without]
                  for names in (card.samples.media, card.layers)]  # fmt: skip
        return fields[0], fields[1], list(spec.splits)
    alternative = card.alternatives.get(variant)
    if card.files is not None and variant == "files":
        media = list(card.samples.media)
    elif alternative is not None and alternative.field is not None:
        media = [alternative.field]
    else:
        raise ValueError(f"{card.name}@{card.version} has no variant {variant}")
    return media, list(card.layers), list(card.splits)


def _pairs(ours: Any, theirs: Split, n: int) -> tuple[list[tuple[int, int]], str | None]:
    """The rows of the loader and of the original that are one sample, and what has no pair."""
    if theirs.ids is None:
        n = min(n, len(ours))
        return list(zip(range(n), range(n), strict=True)), None
    place = {name: i for i, name in enumerate(theirs.ids)}
    if len(place) != n:
        return [], "the reader does not give one id for each sample"
    pairs = [(i, place[name]) for i, name in enumerate(ours["sample_id"]) if name in place]
    lost = [len(ours) - len(pairs), n - len({j for _, j in pairs})]
    text = f"{lost[0]} samples of the loader are not in the original, and {lost[1]} the other way"
    return pairs, text if any(lost) else None


def compare(
    card: DatasetCard,
    variant: str,
    reader: Reader,
    originals: Path,
    loaded: Mapping[str, Any],
    *,
    seed: int = 0,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """The steps of a variant that a script can do, and the differences found: one line for each
    medium and each layer. `loaded` has a `datasets.Dataset` of
    the loader for each split."""
    media, layers, splits = contents(card, variant)
    problems: dict[str, list[str]] = {name: [] for name in ("files", "count", *media, *layers)}
    for file in reader.files:
        if file.md5 and _digest(originals / file.name, "md5") != file.md5:
            problems["files"].append(f"{file.name}: not the MD5 of the official page")
    original = reader.read(originals)
    # the reader knows the release: a split of the card that this copy does not have is left out
    aside = card.splits.keys() - set(splits)
    original.splits = {k: s for k, s in original.splits.items() if k not in aside}
    found = {
        name: len(next(iter(s.labels.values())) if s.ids is None else s.ids)
        for name, s in original.splits.items()
    }
    wanted = {name: card.splits[name].size for name in splits}
    less = variant in card.alternatives  # it can lack samples
    if found.keys() != wanted.keys() or any(
        found[k] > wanted[k] if less else found[k] != wanted[k] for k in found
    ):
        problems["count"].append(f"original {found}, card {wanted}")
    for name in layers:
        names = original.names.get(name)
        if names and not _names(card.layers[name], names):
            problems[name].append(f"the card does not name the classes {names}")

    lines: dict[str, dict[str, Any]] = {
        n: {"compared": 0, "missing": 0, "differ": 0} for n in (*media, *layers)
    }
    unread: set[str] = set()
    for split, theirs in original.splits.items():
        if split not in loaded:
            continue  # a problem of the count
        ours = loaded[split]
        pairs, unpaired = _pairs(ours, theirs, found[split])
        n = len(pairs)
        if unpaired:
            problems["count"].append(f"{split}: {unpaired}")
        if len(ours) != found[split]:
            problems["count"].append(f"{split}: the loader gives {len(ours)}, not {found[split]}")
        if len(set(ours["sample_id"])) != len(ours):
            problems["count"].append(f"{split}: a sample id is repeated")
        for layer in layers:
            if layer not in theirs.labels or layer not in ours.column_names:
                unread.add(layer)
                continue
            given = getattr(ours.features[layer], "names", None)
            if given and given != original.names.get(layer):
                problems[layer].append(f"{split}: the loader has the classes {given}")
            mine, truth = ours[layer][:], theirs.labels[layer]
            both = [(i, j) for i, j in pairs if not (_absent(mine[i]) and _absent(truth[j]))]
            wrong = [i for i, j in both
                     if _absent(mine[i]) or _absent(truth[j]) or mine[i] != truth[j]]  # fmt: skip
            lines[layer]["compared"] += len(both)
            lines[layer]["missing"] += n - len(both)
            lines[layer]["differ"] += len(wrong)
            if wrong:
                problems[layer].append(f"{split}: {len(wrong)} labels differ, rows {wrong[:3]}")
        rows = np.arange(n)
        if found[split] > ALL_UP_TO:
            rows = np.sort(np.random.default_rng(seed).choice(n, min(n, AT_RANDOM), replace=False))
            for medium in media:
                lines[medium]["seed"] = seed
        shown = [medium for medium in media if medium in ours.column_names]
        unread |= set(media) - set(shown)
        content = ours.select_columns(shown)
        for i, j in (pairs[k] for k in rows.tolist()) if shown else ():
            row, media_of = content[i], theirs.content(j)
            for medium in shown:
                if medium not in media_of:
                    unread.add(medium)
                    continue
                line, value, other = lines[medium], row[medium], media_of[medium]
                if value is None and other is None:
                    line["missing"] += 1
                    continue
                line["compared"] += 1
                one_side = value is None or other is None
                gap = None if one_side else difference(_array(value), other)
                if gap == 0:
                    continue
                line["differ"] += 1
                if gap is not None:
                    line["max_difference"] = max(gap, line.get("max_difference", 0.0))
                if line["differ"] <= 3:
                    what = "another size or type" if gap is None else f"by up to {gap}"
                    what = "on one side only" if one_side else what
                    problems[medium].append(f"{split} row {i} differs: {what}")

    if not less and not problems["count"] and set(splits) == set(card.splits):
        for layer in set(layers) - unread:
            line, coverage = lines[layer], card.layers[layer].coverage
            share = line["compared"] / max(1, line["compared"] + line["missing"])
            if abs(share - coverage) > _ROUNDING:
                problems[layer].append(f"coverage {share:.4f}, the card has {coverage}")

    def step(name: str) -> dict[str, Any]:
        line = lines.get(name, {})
        if problems[name]:
            return {"result": "failed", **line}
        if name in unread:
            return {"result": "not_run", "note": "No reader yet.", **line}
        if line and not line["compared"]:
            return {"result": "not_run", "note": "No sample has it.", **line}
        if line and problems["count"]:  # with a wrong number, equal rows are not enough
            return {"result": "not_run", "note": "The number of samples is wrong.", **line}
        return {"result": "passed", **line}

    steps: dict[str, dict[str, Any]] = {
        "files": step("files"),
        "count": {**step("count"), "found": found},
        "loader": {name: step(name) for name in media},
        "labels": {name: step(name) for name in layers},
    }
    if sum(card.samples.media.get(name) != "text" for name in media) > 1:
        steps["same_moment"] = {"result": "not_run", "note": "Not written yet."}
    return steps, [f"{name}: {text}" for name, given in problems.items() for text in given]


def page(card: DatasetCard, loaded: Mapping[str, Any], seed: int) -> str:
    """20 random samples of all splits with their labels, as the loader gives them."""
    places = [(split, i) for split, data in loaded.items() for i in range(len(data))]
    picked = np.random.default_rng(seed).choice(len(places), min(SHOWN, len(places)), replace=False)
    cells = []
    for split, i in (places[k] for k in sorted(picked.tolist())):
        row, shown = loaded[split][i], []
        for name, value in row.items():
            if isinstance(value, Image.Image):
                buffer = io.BytesIO()
                value.save(buffer, "PNG")
                data = base64.b64encode(buffer.getvalue()).decode()
                shown.insert(0, f'<img alt="" src="data:image/png;base64,{data}">')
                continue
            names = getattr(loaded[split].features[name], "names", None)
            text = f"{value} {names[value]}" if names and value is not None else str(value)
            shown.append(f"<div><b>{html.escape(name)}</b> {html.escape(text)}</div>")
        cells.append(f"<figure>{''.join(shown)}</figure>")
    schemes = "".join(
        f"<p><b>{html.escape(name)}</b>: {html.escape(layer.scheme)}</p>"
        for name, layer in card.layers.items()
    )
    title = html.escape(f"{card.name}@{card.version}: {len(cells)} random samples, seed {seed}")
    return (
        f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{title}</title>'
        "<style>body{font:16px sans-serif;margin:2rem}main{display:grid;gap:1rem;"
        "grid-template-columns:repeat(auto-fill,minmax(200px,1fr))}figure{margin:0}"
        "img{width:192px;height:192px;object-fit:contain;image-rendering:pixelated}</style>"
        f"<h1>{title}</h1><p>Do the labels fit the samples? This page is not published.</p>"
        f"{schemes}<main>{''.join(cells)}</main></html>"
    )


def _commit() -> str:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True
        ).stdout.strip()

    if git("status", "--porcelain", "--untracked-files=no", "--", "src", "scripts"):
        raise SystemExit("commit the changes in src and scripts first: the record names the commit")
    return git("rev-parse", "HEAD")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("dataset", help="name of the card, e.g. CIFAR-10 or APPA-REAL@v1")
    parser.add_argument("variant", help="or `files`, or an alternative, for the format 3")
    parser.add_argument("--originals", type=Path, required=True, help="folder of the release")
    parser.add_argument("--copy", type=Path, required=True, help="folder of the variant")
    parser.add_argument("--catalog", type=Path, default=ROOT / "catalog")
    parser.add_argument("--out", type=Path, help="check.yaml to write or to complete")
    parser.add_argument("--page", type=Path, help="HTML file with random samples, for step 5")
    parser.add_argument("--issue", type=int, help="number of the issue about a difference")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    name, _, version = args.dataset.partition("@")
    card = DatasetCard.load(card_folder(args.catalog / "datasets" / name, version))
    ref = f"{card.name}@{card.version}"
    if version and version != card.version:
        raise SystemExit(f"{name}@{version}: the catalog has {ref}")
    try:
        media, layers, splits = contents(card, args.variant)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    other = args.variant in card.alternatives
    reader = READERS.get(f"{ref}#{args.variant}" if other else ref)
    if reader is None:
        raise SystemExit(f"{ref} {args.variant}: no reader in this script yet")
    commit = _commit() if args.out else None
    with tempfile.TemporaryDirectory() as folder:  # not the registry of the user
        registry = Registry(Path(folder) / "data.json")
        scanned = scan([args.copy], [card], registry, verify=True)
        copies = [c for c in scanned if c.variant == args.variant]
        if len(copies) != 1 or not copies[0].complete:
            raise SystemExit(f"{ref}: no complete copy of the variant {args.variant} in --copy: "
                             f"{[c.summary() for c in copies]}")  # fmt: skip
        registry.update(scanned if other else copies, [args.copy])
        cards = [args.catalog / "datasets"]
        asked: dict[str, Any] = {"needs": [*media, *layers], "missing": "drop"} if other else {}
        loaded = {split: load_dataset(ref, split, registry=registry, catalogs=cards, **asked)
                  for split in splits}  # fmt: skip
    steps, problems = compare(card, args.variant, reader, args.originals, loaded, seed=args.seed)
    print("\n".join(problems) or "no difference")
    print(yaml.safe_dump(steps, sort_keys=False), end="")
    if args.page:
        args.page.write_text(page(card, loaded, args.seed), encoding="utf-8")
    if not args.out:
        return
    if problems and args.issue is None:
        sys.exit("not written: open an issue about the difference and give --issue")
    for step in (steps["files"], steps["count"], *steps["loader"].values(),
                 *steps["labels"].values()):  # fmt: skip
        if step["result"] == "failed":
            step["issue"] = args.issue
    entry = Check.model_validate(
        {
            "variant": args.variant,
            "copy_sha256": copy_hash(card, args.variant),
            "date": dt.date.today(),
            "tysirai": tysirai.__version__,
            "commit": commit,
            "compared_with": "original",
            "originals": [
                {"name": f.name, "url": f.url, "bytes": (args.originals / f.name).stat().st_size,
                 "sha256": _digest(args.originals / f.name, "sha256")}
                for f in reader.files
            ],
            "steps": {**steps, "by_eye": {"result": "not_run"}},
            "note": reader.note,
        }
    )  # fmt: skip
    others = []
    if args.out.is_file():
        old = CheckFile.model_validate(yaml.safe_load(args.out.read_text(encoding="utf-8")))
        others = [c for c in old.checks if c.variant != args.variant and old.card == ref]
    file = CheckFile(check="check/1", card=ref, checks=[*others, entry])
    data = file.model_dump(mode="json", exclude_none=True, exclude_defaults=False)
    args.out.write_text(yaml.safe_dump(data, sort_keys=False, width=100), encoding="utf-8")
    print(f"{args.out}: {entry.mark}")


if __name__ == "__main__":
    main()
